"""Small System One HTTP adapter. Checkpoint weights are loaded at startup."""
from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import logging
import math
import os

MAX_BODY_BYTES = 1_000_000
MAX_STATE_CHARS = 50_000
MAX_QUESTIONS = 32
MAX_OPTIONS = 512


def _probability(value):
    return value is None or (isinstance(value, (int, float)) and 0 <= value <= 1)


def _finite_json_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("JSON number is outside the finite float range")
    return value


def create_app(agent=None, checkpoint=None, device="cpu", api_key=None, *, queue_timeout_ms=50, max_queued=None,
               min_confidence=None, max_abstain_probability=None, long_reader_adapter=None, sort_choice_keys=False,
               batch_short_questions=False, pretrained_reader=None, box_model_dir=None, token_budget_fanout=False,
               prefix_cache_mib=0, image_decisions=False, yes_no_tokens=False, workflow_specialist=None,
               reuse_prefix_blocks=False):
    from contextlib import asynccontextmanager
    from anyio import fail_after
    from fastapi import FastAPI, HTTPException, Request
    from .reader_limits import ContextOverflow
    if not math.isfinite(queue_timeout_ms) or queue_timeout_ms <= 0:
        raise ValueError("queue_timeout_ms must be finite and positive")
    if max_queued is not None and (type(max_queued) is not int or max_queued < 0):
        raise ValueError("max_queued must be a nonnegative integer")
    if not _probability(min_confidence) or not _probability(max_abstain_probability):
        raise ValueError("server probability thresholds must be between 0 and 1")
    use_long_reader = long_reader_adapter is not None or pretrained_reader is not None
    specialist_only = workflow_specialist is not None and agent is None and checkpoint is None and not use_long_reader
    if specialist_only and max_abstain_probability not in (None, 1):
        raise ValueError("the workflow specialist has no learned abstention probability")
    if use_long_reader:
        if agent is not None or checkpoint is not None or (long_reader_adapter is not None and pretrained_reader is not None):
            raise ValueError("select exactly one reader or checkpoint")
        if max_abstain_probability not in (None, 1):
            raise ValueError("the long reader has no learned abstention probability")
    if (sort_choice_keys or batch_short_questions) and not use_long_reader:
        raise ValueError("sorting or batching questions requires a long reader")
    if token_budget_fanout and not use_long_reader:
        raise ValueError("token-budget fanout requires a long reader")
    if yes_no_tokens and not use_long_reader:
        raise ValueError("yes/no token scoring requires a long reader")
    if type(prefix_cache_mib) is not int or prefix_cache_mib < 0 or (prefix_cache_mib and not use_long_reader):
        raise ValueError("prefix_cache_mib must be nonnegative and requires a long reader when enabled")
    if reuse_prefix_blocks and not prefix_cache_mib:
        raise ValueError("reusing prefix blocks requires a positive prefix cache size")
    queue_timeout = queue_timeout_ms / 1000
    api_key = api_key if api_key is not None else os.environ.get("LEAFANT_API_KEY")
    holder = {"agent": agent}
    lock = asyncio.Lock()
    pending = 0

    def release_slot():
        nonlocal pending
        pending -= 1
        lock.release()

    @asynccontextmanager
    async def lifespan(app):
        if workflow_specialist is not None:
            from .workflow_specialist import WorkflowSpecialist
            if isinstance(workflow_specialist, str) and workflow_specialist.startswith("hf://"):
                holder["specialist"] = WorkflowSpecialist.from_pretrained(workflow_specialist.removeprefix("hf://"))
            else:
                holder["specialist"] = WorkflowSpecialist.load(workflow_specialist)
            if specialist_only:
                holder["agent"] = holder["specialist"]
        if holder["agent"] is None:
            if not use_long_reader:
                from .agent import LeafAnt
                holder["agent"] = LeafAnt.load(checkpoint, device)
            else:
                from .long_reader import LongReader
                if pretrained_reader is None:
                    holder["agent"] = LongReader.load_adapter(long_reader_adapter, device)
                else:
                    holder["agent"] = LongReader.load_pretrained(pretrained_reader, device)
                holder["agent"].sort_choice_keys = sort_choice_keys
                holder["agent"].batch_short_questions = batch_short_questions
                if yes_no_tokens:
                    holder["agent"].use_yes_no_tokens()
                if prefix_cache_mib:
                    holder["agent"].set_prefix_cache(prefix_cache_mib * 1024**2, reuse_blocks=reuse_prefix_blocks)
        if box_model_dir is not None:
            from .box_reader import BoxReader
            holder["box"] = BoxReader(box_model_dir, device)
        if image_decisions:
            from .image_decisions import ImageDecisionReader
            holder["visual"] = ImageDecisionReader(device)
        yield
    from . import __version__, PUBLISHER, PUBLISHER_URLS
    app = FastAPI(title="Leaf Ant Flash", version=__version__, lifespan=lifespan)
    # Request is imported lazily so the core package does not require FastAPI.
    globals()["Request"] = Request

    def authorize(request):
        if api_key and not hmac.compare_digest(
            request.headers.get("authorization", "").encode("utf-8"),
            ("Bearer " + api_key).encode("utf-8")):
            raise HTTPException(401, "invalid or missing bearer token")

    @app.get("/health")
    async def health():
        model = holder["agent"]
        config = model.config if model is not None else {}
        return {"ready": model is not None, "device": device, "version": __version__,
                "model": config.get("model_name", "leafant-legacy") if model is not None else None,
                "publisher": PUBLISHER, "publisher_urls": list(PUBLISHER_URLS),
                **({"box_enabled": True} if "box" in holder else {}),
                **({"image_decisions_enabled": True} if "visual" in holder else {}),
                **({"workflow_specialist_enabled": True} if "specialist" in holder else {}),
                **{k: config[k] for k in ("backbone", "backbone_revision") if k in config},
                **({"context_limits": config["context_limits"]} if "context_limits" in config else {})}

    def validate_text(body, questions, uses_token_budget, *, has_image=False):
        if not has_image and isinstance(body["state"], dict) and "viewport_screenshot" in body["state"]:
            raise HTTPException(422, "screenshots are not supported by this text model")
        if not uses_token_budget and len(json.dumps(body["state"], ensure_ascii=False)) > MAX_STATE_CHARS:
            raise HTTPException(413, "state too large")
        options = 0
        for question in questions.values():
            if not isinstance(question, dict):
                raise HTTPException(422, "each question must be an object")
            if question.get("type") == "noul":
                if question.get("labels") is not None and not isinstance(question["labels"], dict):
                    raise HTTPException(422, "boolean labels must be an object")
                options += 2
            else:
                criteria = question.get("criteria")
                if not isinstance(criteria, (dict, list)):
                    raise HTTPException(422, "criteria must be an object or list")
                options += len(criteria)
        if not (token_budget_fanout and uses_token_budget) and options > MAX_OPTIONS:
            raise HTTPException(413, "too many options in one request")
        from .question_schema import normalize_questions
        try:
            normalize_questions(questions)
        except (ValueError, TypeError, KeyError):
            raise HTTPException(422, "invalid question") from None

    def predict_text(model, state, questions, confidence, abstain):
        expert = holder.get("specialist")
        if expert is not None and abstain in (None, 1) and expert.supports(state, questions):
            usage = None
            if "context_limits" in model.config:
                from .long_reader import request_usage
                usage = request_usage(*model.prepare(state, questions))
            result = expert.predict(state, questions, min_confidence=confidence, min_abstain_probability=abstain)
            if usage is not None:
                result["usage"] = usage
            result["model"] = expert.config["model_name"]
            return result
        if specialist_only:
            raise HTTPException(422, "workflow specialist does not support this state, question schema, or threshold")
        return model.predict(state, questions, min_confidence=confidence, min_abstain_probability=abstain)

    @app.post("/v1/systemone")
    async def systemone(request: Request):
        nonlocal pending
        authorize(request)
        parts, count = [], 0
        async for part in request.stream():
            count += len(part)
            if count > MAX_BODY_BYTES:
                raise HTTPException(413, "request body too large")
            parts.append(part)
        try:
            body = json.loads(b"".join(parts), parse_float=_finite_json_float, parse_constant=_finite_json_float)
        except (ValueError, UnicodeDecodeError, RecursionError):
            raise HTTPException(400, "request body must be JSON with finite numbers") from None
        if not isinstance(body, dict) or not isinstance(body.get("state"), (str, dict, list)):
            raise HTTPException(422, "state must be text, a JSON object, or an array")
        questions = body.get("questions")
        if not isinstance(questions, dict) or not questions:
            raise HTTPException(422, "questions must be a nonempty object")
        model = holder["agent"]
        uses_token_budget = model is not None and "context_limits" in model.config
        image_request = bool(body.get("assets")) or any(isinstance(q, dict) and q.get("type") == "box"
                                                        for q in questions.values())
        if (not token_budget_fanout or image_request) and len(questions) > MAX_QUESTIONS:
            raise HTTPException(413, "too many questions")
        if image_request:
            if "box" not in holder and "visual" not in holder:
                raise HTTPException(422, "image inputs require an enabled image reader")
            if request.headers.get("typesafe-danger-zone-images", "").lower() != "true":
                raise HTTPException(400, "image requests require TypeSafe-Danger-Zone-Images: true")
            from .box_reader import BoxInputError, box_phrases, image_answers, image_reference
            try:
                field, image_asset = image_reference(body["state"], body.get("assets"))
                boxes = {key:q for key,q in questions.items() if isinstance(q,dict) and q.get("type")=="box"}
                if boxes and "box" not in holder:
                    raise HTTPException(422, "Box localization requires an enabled Box reader")
                phrases = box_phrases(field, boxes)
                typed = {key:q for key,q in questions.items() if key not in boxes}
                if typed:
                    if "visual" not in holder:
                        raise HTTPException(422, "typed image questions require an enabled image decision reader")
                    validate_text(body, typed, False, has_image=True)
            except BoxInputError as error:
                raise HTTPException(error.status, str(error)) from None
        else:
            validate_text(body, questions, uses_token_budget)
        requested_confidence = body.get("min_confidence")
        requested_abstain = body.get("min_abstain_probability")
        if not _probability(requested_confidence) or not _probability(requested_abstain):
            raise HTTPException(422, "probability thresholds must be between 0 and 1")
        confidence = requested_confidence
        if min_confidence is not None:
            confidence = max(min_confidence, requested_confidence if requested_confidence is not None else 0)
        abstain = requested_abstain
        if max_abstain_probability is not None:
            abstain = min(max_abstain_probability, requested_abstain if requested_abstain is not None else 1)
        if (uses_token_budget or image_request) and abstain not in (None, 1):
            raise HTTPException(422, "this reader has no learned abstention probability")
        if max_queued is not None and pending >= max_queued + 1:
            raise HTTPException(429, "model is busy; retry later")
        pending += 1
        owns_slot = False
        call = None
        try:
            try:
                with fail_after(queue_timeout):
                    await lock.acquire()
            except TimeoutError:
                raise HTTPException(429, "model is busy; retry later") from None
            owns_slot = True
            if image_request:
                work = asyncio.to_thread(image_answers, image_asset, questions, phrases, holder.get("box"),
                                         holder.get("visual"), confidence)
            else:
                work = asyncio.to_thread(predict_text, model, body["state"], questions, confidence, abstain)
            call = asyncio.create_task(work)
            result = await asyncio.shield(call)
            if any(answer.get("box" if answer.get("type")=="box" else "decision") is None
                   for answer in result["answers"].values()):
                raise HTTPException(422, detail={"reason": "model declined a decision", "answers": result["answers"]})
            return result
        except HTTPException:
            raise
        except ContextOverflow as error:
            raise HTTPException(422, detail=error.detail) from None
        except (ValueError, TypeError, KeyError) as error:
            if image_request and isinstance(error, BoxInputError):
                raise HTTPException(error.status, str(error)) from None
            raise HTTPException(422, "invalid question, state, or threshold") from None
        except Exception:
            logging.getLogger(__name__).exception("inference failed")
            raise HTTPException(500, "inference failed") from None
        finally:
            if call is not None and not call.done():
                # Request cancellation cannot stop the inference thread. Its task
                # owns the slot until completion, even if the request is cancelled again.
                def release_after_worker(future):
                    try:
                        if not future.cancelled():
                            error = future.exception()
                            if error is not None:
                                logging.getLogger(__name__).error("inference failed after request cancellation",
                                    exc_info=(type(error), error, error.__traceback__))
                    finally:
                        release_slot()
                call.add_done_callback(release_after_worker)
            elif owns_slot:
                release_slot()
            else:
                pending -= 1
    return app


def main(argv=None):
    from importlib.util import find_spec
    from .reader_limits import DEFAULT_TEXT_READER, PRETRAINED_READERS, default_device
    parser = argparse.ArgumentParser(description=__doc__)
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--checkpoint")
    checkpoint.add_argument("--long-reader-adapter", help="Experimental native 32K reader adapter")
    checkpoint.add_argument("--pretrained-reader", choices=sorted(PRETRAINED_READERS), help="Use the pinned backbone's original answer-code predictions")
    parser.add_argument("--sort-choice-keys", action="store_true", help="Read named Choice options in stable key order")
    parser.add_argument("--batch-short-questions", action="store_true", help="Evaluate short question suffixes together after reading the shared state")
    parser.add_argument("--token-budget-fanout", action="store_true",
                        help="Use the long reader's token budgets in place of aggregate text question and option count caps")
    parser.add_argument("--prefix-cache-mib", type=int, default=0,
                        help="Maximum device MiB to keep a single repeated state's KV tensors between text requests")
    parser.add_argument("--reuse-prefix-blocks", action="store_true",
                        help="Reuse unchanged leading blocks of 512 tokens when the previous text state is edited")
    parser.add_argument("--yes-no-tokens", action="store_true",
                        help="Use No and Yes as the native text reader's Boolean answer codes")
    parser.add_argument("--box-model-dir", help="Enable single-image Box requests with a local Grounding DINO Tiny snapshot or pinned cached model")
    parser.add_argument("--image-decisions", action="store_true",
                        help="Load the pinned cached Qwen3-VL image reader for single-image Choice, Noul and Score questions")
    parser.add_argument("--workflow-specialist", help="Load workflow weights from a local ZIP or hf://owner/repository")
    parser.add_argument("--device", help="Defaults to CUDA when available for the default reader, CPU for an explicit reader")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--queue-timeout-ms", type=float, default=50, help="Maximum wait for the inference worker in milliseconds")
    parser.add_argument("--max-queued", type=int, help="Maximum requests waiting behind the active inference")
    parser.add_argument("--min-confidence", type=float, help="Minimum answer probability for every request")
    parser.add_argument("--max-abstain-probability", type=float, help="Maximum abstention probability for every request")
    args = parser.parse_args(argv)
    if any(find_spec(module) is None for module in ("fastapi", "uvicorn")):
        parser.error('Install the server with pip install "leafant[serve]".')
    default_reader = not any((args.checkpoint, args.long_reader_adapter, args.pretrained_reader, args.workflow_specialist))
    if args.image_decisions or args.box_model_dir is not None:
        if any(find_spec(module) is None for module in ("torch", "transformers", "PIL", "torchvision")):
            parser.error('Install image serving with pip install "leafant[vision,serve]".')
    elif default_reader or any((args.checkpoint, args.long_reader_adapter, args.pretrained_reader)):
        if any(find_spec(module) is None for module in ("torch", "transformers")):
            parser.error('Use --workflow-specialist for CPU inference or install the general reader with pip install "leafant[text,serve]".')
    if default_reader:
        args.pretrained_reader = DEFAULT_TEXT_READER
        if args.device is None:
            args.device = default_device()
    import uvicorn
    uvicorn.run(create_app(checkpoint=args.checkpoint, device=args.device or "cpu", queue_timeout_ms=args.queue_timeout_ms,
                           long_reader_adapter=args.long_reader_adapter, pretrained_reader=args.pretrained_reader,
                           box_model_dir=args.box_model_dir, token_budget_fanout=args.token_budget_fanout,
                           prefix_cache_mib=args.prefix_cache_mib, image_decisions=args.image_decisions, yes_no_tokens=args.yes_no_tokens,
                           workflow_specialist=args.workflow_specialist, reuse_prefix_blocks=args.reuse_prefix_blocks,
                           max_queued=args.max_queued,
                           sort_choice_keys=args.sort_choice_keys, batch_short_questions=args.batch_short_questions,
                           min_confidence=args.min_confidence,
                           max_abstain_probability=args.max_abstain_probability), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
