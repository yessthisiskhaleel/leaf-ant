"""Request validation and cancelled-worker isolation; no model training."""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from leafant.serve import create_app


def test_token_budget_fanout_admits_many_typed_questions_and_checks_their_total(monkeypatch):
    import torch
    from leafant.long_reader import LongReader

    reader = LongReader.__new__(LongReader)
    torch.nn.Module.__init__(reader)
    reader.config = {"context_limits": {"per_question_tokens": 32000, "request_tokens": 64000}}
    reader.codes = [chr(65+i) for i in range(16)]
    reader.control_text = ()
    reader.chat_prefix = reader.chat_suffix = ""
    reader.encode = str.split
    inferred = []

    def logits(prefix, suffixes, typed, shared):
        inferred.append(len(typed))
        return [torch.zeros(len(question["options"])) for question in typed]

    reader.logits = logits
    monkeypatch.setattr(LongReader, "load_pretrained", lambda *args: reader)
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    choices = [f"label-{n}" for n in range(16)]
    query = {f"q{i}": {"type":"choice", "instructions":f"Route record {i}", "criteria":choices} for i in range(33)}
    body = {"state":"working", "questions":query}
    with TestClient(create_app(pretrained_reader=model)) as client:
        assert client.post("/v1/systemone",json=body).status_code == 413
    with TestClient(create_app(pretrained_reader=model, token_budget_fanout=True)) as client:
        response = client.post("/v1/systemone",json=body)
        assert response.status_code == 200
        assert list(response.json()["answers"]) == list(query)
        assert all(set(answer["probabilities"]) == set(choices) for answer in response.json()["answers"].values())
        for question in query.values():
            question["instructions"] += " word" * 2000
        response = client.post("/v1/systemone",json=body)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["reason"] == "max_tokens_exceeded" and detail["largest_pair_tokens"] < 32000 < 64000 < detail["request_tokens"]
        assert client.post("/v1/systemone", json=dict(body,assets={"asset":{}})).status_code == 413
    assert inferred == [33]
    with pytest.raises(ValueError,match="requires a long reader"):
        create_app(checkpoint="tiny",token_budget_fanout=True)


def test_long_reader_http_token_boundaries_and_typed_answers(monkeypatch):
    import torch

    from leafant.long_reader import LongReader
    from scripts.check_serving_checkpoint import check_answers

    reader = LongReader.__new__(LongReader)
    torch.nn.Module.__init__(reader)
    reader.config = {"model_name": "test-long-reader",
                     "context_limits": {"per_question_tokens": 32000, "request_tokens": 64000}}
    reader.codes, reader.control_text = "ABC", ()
    reader.chat_prefix = reader.chat_suffix = ""
    reader.encode = str.split
    calls = []

    def logits(prefix, suffixes, typed, shared):
        calls.append((len(prefix), [len(suffix) for suffix in suffixes], shared))
        return [torch.arange(len(question["options"]), dtype=torch.float32) for question in typed]

    reader.logits = logits
    monkeypatch.setattr(LongReader, "load_adapter", lambda checkpoint, device: reader)

    state = "state " * 23999

    def questions(*lengths):
        return {f"q{i}": {"type": "choice", "instructions": "word " * length, "criteria": ["x", "y"]}
                for i, length in enumerate(lengths)}

    _, short, _ = reader.prepare(state, questions(1))
    overhead = len(short[0]) - 1
    size = 8000 - overhead
    with TestClient(create_app(long_reader_adapter="adapter.pt")) as client:
        assert client.get("/health").json()["context_limits"] == reader.config["context_limits"]
        query = questions(*([size] * 5))
        accepted = client.post("/v1/systemone", json={"state": state, "questions": query})
        assert accepted.status_code == 200
        assert accepted.json()["usage"] == {"state_tokens": 24000, "state_truncated": False,
                                            "largest_pair_tokens": 32000, "request_tokens": 64000}
        assert check_answers(accepted.json(), query)["q0"]["choice"] == "y"

        for lengths, pair, total in (([size + 1], 32001, 32001),
                                     ([size] * 4 + [4000 - overhead, 4001 - overhead], 32000, 64001)):
            rejected = client.post("/v1/systemone", json={"state": state, "questions": questions(*lengths)})
            assert rejected.status_code == 422
            assert rejected.json()["detail"] == {"reason": "max_tokens_exceeded", "state_tokens": 24000,
                                                  "largest_pair_tokens": pair, "request_tokens": total,
                                                  "per_question_limit": 32000, "request_limit": 64000}
        assert calls == [(24000, [8000] * 5, True)]

        # Replacing the first option with an output-only ID still uses the full caller budget.
        first = query['q0']
        first.update(criteria={'opaque one': 'x', 'two': 'y'}, choice_definitions_only=True,
                     instructions='word ' * (size - 3))
        response = client.post("/v1/systemone", json={"state": state, "questions": query})
        assert response.status_code == 200
        assert response.json()['usage'] == accepted.json()['usage']
        answer = response.json()['answers']['q0']
        assert answer['choice'] == answer['decision'] == 'two'
        assert answer['type'] == 'choice'
        assert answer['confidence'] == pytest.approx(2 * max(answer['probabilities'].values()) - 1)
        assert list(answer['probabilities']) == ['opaque one', 'two']
        assert calls[-1] == (24000, [7997] + [8000] * 4, True)

        first['criteria'] = {'one more token': 'x', 'two': 'y'}
        rejected = client.post("/v1/systemone", json={"state": state, "questions": query})
        assert rejected.status_code == 422
        assert rejected.json()['detail']['largest_pair_tokens'] == 32001
        assert rejected.json()['detail']['request_tokens'] == 64001
        assert len(calls) == 2

        typed = {"severity": {"type": "score", "criteria": ["low", "medium", "high"]},
                 "passed": {"type": "noul", "instructions": "Did the check pass?"}}
        result = client.post("/v1/systemone", json={"state": "yes", "questions": typed})
        assert result.status_code == 200
        check_answers(result.json(), typed)
        answers = result.json()['answers']
        severity = answers['severity']
        assert severity['type'] == 'score' and severity['legend'] == {'0':'low','1':'medium','2':'high'}
        spread = 2 * severity['probabilities']['0'] + severity['probabilities']['1']
        assert severity['confidence'] == pytest.approx(1 - spread / (2 / 3))
        assert answers['passed']['type'] == 'noul'
        state = ["Customer opened a ticket.", {"reply": "Already approved."}]
        policy = {"type": "noul", "instructions": "Does this qualify?",
                  "criteria": {"false": ["missing approval"], "true": {"requires": "approved"}}}
        prefix, packed, normalized = reader.prepare(state, {"q": policy})
        assert prefix == ("State:\n" + json.dumps(state)).split()
        assert normalized[0]["options"] == ['false: ["missing approval"]', 'true: {"requires": "approved"}']
        from leafant.format import normalize_questions
        short, = normalize_questions({"q": policy})
        assert short["instructions"] == "Does this qualify?\nDecision criteria: " + json.dumps(policy["criteria"])
        assert short["options"] == ["false: no, the statement does not hold", "true: yes, the statement holds"]
        assert '{"requires":' in packed[0]
        result = client.post("/v1/systemone", json={"state": state, "questions": {"q": policy}})
        assert result.status_code == 200
        assert result.json()["usage"]["largest_pair_tokens"] == len(prefix) + len(packed[0])
        media = client.post("/v1/systemone", json={"state": ["photo"], "questions": {"q": policy},
                                                   "assets": {"photo": {"type": "image"}}})
        assert media.status_code == 422
        declined = client.post("/v1/systemone", json={"state": "yes", "questions": typed, "min_confidence": 1})
        assert declined.status_code == 422
        assert all(answer["decision"] is None for answer in declined.json()["detail"]["answers"].values())


def test_native_reader_http_confidence_gate_distinguishes_high_logit_margins():
    import torch

    from leafant.long_reader import LongReader

    reader = LongReader.__new__(LongReader)
    torch.nn.Module.__init__(reader)
    reader.config = {"context_limits": {"per_question_tokens": 32000, "request_tokens": 64000}}
    reader.codes, reader.control_text = "AB", ()
    reader.chat_prefix = reader.chat_suffix = ""
    reader.encode = str.split

    def logits(prefix, suffixes, typed, shared):
        return [torch.tensor([0., 20. if question["id"] == "condition" else 24.]) for question in typed]

    reader.logits = logits
    questions = {
        "condition": {"type": "noul", "instructions": "Did it pass?"},
        "route": {"type": "choice", "criteria": ["review", "assign"]},
        "severity": {"type": "score", "criteria": ["low", "high"]},
    }
    cutoff = 1 - 1e-9
    with TestClient(create_app(agent=reader, min_confidence=cutoff)) as client:
        response = client.post("/v1/systemone", json={"state": "log", "questions": questions})
    assert response.status_code == 422
    answers = response.json()["detail"]["answers"]
    condition, route, severity = (answers[key] for key in questions)
    assert condition["decision"] is None and condition["abstention"] == "abstained"
    assert condition["noul"] == condition["answer_confidence"] == condition["probabilities"]["true"]
    assert 0 < condition["probabilities"]["false"] < 1e-8
    assert condition["answer_confidence"] < cutoff < route["answer_confidence"] < 1
    assert route["decision"] == "assign" and route["answer_confidence"] == route["probabilities"]["assign"]
    assert severity["decision"] == 1 and severity["answer_confidence"] == severity["probabilities"]["1"]
    assert severity["answer_confidence"] == route["answer_confidence"]


def asgi_request(state):
    async def receive():
        return {"type": "http.request", "body": json.dumps({"state": state, "questions": {
            "q": {"type": "choice", "criteria": ["a", "b"]}}}).encode(), "more_body": False}

    return Request({"type": "http", "method": "POST", "path": "/v1/systemone", "headers": []}, receive)


@pytest.mark.parametrize("question", [
    {"type": "choice", "criteria": None},
    {"type": "choice", "criteria": 7},
    {"type": "choice", "criteria": "abc"},
    {"type": "noul", "labels": ["no", "yes"]},
    {"type": "noul", "criteria": {"typo": "qualifies"}},
    {"type": "noul", "criteria": {"false": 7}},
    {"criteria": ["yes", "no"], "choice_definitions_only": True},
    {"criteria": {"a": "same", "b": " same "}, "choice_definitions_only": True},
    {"criteria": {"a": "text", "b": "  "}, "choice_definitions_only": True},
    {"criteria": {"a": "text", "b": 2}, "choice_definitions_only": True},
    {"criteria": {"a": "text", "b": "more"}, "choice_definitions_only": "false"},
    {"type": "score", "criteria": ["low", "high"], "choice_definitions_only": True},
    {"type": "noul", "choice_definitions_only": True},
    None,
])
def test_invalid_question_is_client_error_before_model_execution(question):
    calls = []
    agent = SimpleNamespace(config={}, predict=lambda *args, **kwargs: calls.append(args))
    with TestClient(create_app(agent), raise_server_exceptions=False) as client:
        response = client.post("/v1/systemone", json={"state": "x", "questions": {"q": question}})
    assert response.status_code == 422
    assert not calls


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_unrepresentable_json_numbers_rejected_before_inference(number):
    calls = []

    def predict(state, questions, **kwargs):
        calls.append(state)
        legend = dict(enumerate(questions["q"]["criteria"]))
        return {"answers": {"q": {"decision": 0, "legend": legend}}}

    agent = SimpleNamespace(config={}, predict=predict)
    request = '{"state": "case", "questions": {"q": {"type": "score", "criteria": [{"min": 0}, {"min": NUMBER}]}}}'
    with TestClient(create_app(agent), raise_server_exceptions=False) as client:
        def post(value):
            return client.post("/v1/systemone", content=request.replace("NUMBER", value),
                               headers={"Content-Type": "application/json"})

        assert post(number).status_code == 400
        assert not calls
        response = post("1.25e2")
        assert response.status_code == 200
        assert response.json()["answers"]["q"]["legend"]["1"] == {"min": 125.0}
        assert calls == ["case"]


def test_server_thresholds_apply_to_all_requests_and_allow_tightening():
    observed = []

    def predict(*args, **kwargs):
        observed.append(kwargs)
        return {"answers": {"q": {"decision": "a"}}}

    agent = SimpleNamespace(config={}, predict=predict)
    with TestClient(create_app(agent, min_confidence=.85, max_abstain_probability=.3)) as client:
        body = {"state": "x", "questions": {"q": {"type": "choice", "criteria": ["a", "b"]}}}
        assert client.post("/v1/systemone", json=body).status_code == 200
        for confidence, abstain in ((None, None), (0, 1), (.95, .1)):
            assert client.post("/v1/systemone", json=dict(body, min_confidence=confidence,
                                                           min_abstain_probability=abstain)).status_code == 200
        assert client.post("/v1/systemone", json=dict(body, min_confidence=1.5)).status_code == 422
    assert observed == [{"min_confidence": .85, "min_abstain_probability": .3}] * 3 + [
        {"min_confidence": .95, "min_abstain_probability": .1}]


def test_invalid_server_probability_threshold_rejected_at_startup():
    with pytest.raises(ValueError, match="probability thresholds"):
        create_app(min_confidence=float("nan"))


def test_repeated_request_cancellation_keeps_running_worker_isolated():
    async def exercise():
        started = asyncio.Event()
        finish = threading.Event()
        loop = asyncio.get_running_loop()
        calls = []

        def predict(*args, **kwargs):
            calls.append(args)
            loop.call_soon_threadsafe(started.set)
            assert finish.wait(timeout=5)
            return {"answers": {"q": {"decision": "a"}}}

        app = create_app(SimpleNamespace(config={}, predict=predict))
        endpoint = next(route.endpoint for route in app.routes if route.path == "/v1/systemone")

        first = asyncio.create_task(endpoint(asgi_request("first")))
        second = None
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            first.cancel()
            await asyncio.sleep(0)
            first.cancel()
            await asyncio.sleep(0)
            second = asyncio.create_task(endpoint(asgi_request("second")))
            await asyncio.sleep(.1)
            assert second.done(), "another request entered the still-running model worker"
            with pytest.raises(HTTPException) as busy:
                await second
            assert busy.value.status_code == 429
            assert len(calls) == 1
        finally:
            finish.set()
            await asyncio.gather(*[task for task in (first, second) if task is not None], return_exceptions=True)
            # The shielded worker may complete after its cancelled request task.
            await asyncio.sleep(.05)
        response = await endpoint(asgi_request("second"))
        assert response["answers"]["q"]["decision"] == "a"
        assert len(calls) == 2

    asyncio.run(exercise())


@pytest.mark.parametrize("cancel_waiter", [True, False])
def test_queue_limit_and_deadline_release_waiting_capacity(cancel_waiter):
    async def exercise():
        started = asyncio.Event()
        finish = threading.Event()
        calls = []
        loop = asyncio.get_running_loop()

        def predict(state, *args, **kwargs):
            calls.append(state)
            if state == "running":
                loop.call_soon_threadsafe(started.set)
                assert finish.wait(timeout=5)
            return {"answers": {"q": {"decision": "a"}}}

        timeout = 1000 if cancel_waiter else 100
        app = create_app(SimpleNamespace(config={}, predict=predict), queue_timeout_ms=timeout, max_queued=1)
        endpoint = next(route.endpoint for route in app.routes if route.path == "/v1/systemone")
        running = asyncio.create_task(endpoint(asgi_request("running")))
        waiting = replacement = None
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            waiting = asyncio.create_task(endpoint(asgi_request("waiting")))
            await asyncio.sleep(0)
            with pytest.raises(HTTPException) as full:
                await endpoint(asgi_request("queue full"))
            assert full.value.status_code == 429 and not waiting.done()
            if cancel_waiter:
                waiting.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiting
            else:
                with pytest.raises(HTTPException) as expired:
                    await waiting
                assert expired.value.status_code == 429
            replacement = asyncio.create_task(endpoint(asgi_request("replacement")))
            await asyncio.sleep(0)
            assert not replacement.done() and calls == ["running"]
            finish.set()
            await asyncio.wait_for(asyncio.gather(running, replacement), timeout=2)
            assert calls == ["running", "replacement"]
        finally:
            finish.set()
            await asyncio.gather(*(task for task in (running, waiting, replacement) if task is not None), return_exceptions=True)

    asyncio.run(exercise())
@pytest.mark.parametrize("semantic_boolean", [False, True])
def test_pretrained_reader_serves_pinned_original_weights(monkeypatch, semantic_boolean):
    import torch
    transformers = pytest.importorskip("transformers")
    from leafant.long_reader import PRETRAINED_READERS
    name = "Qwen/Qwen2.5-1.5B-Instruct"
    revision = PRETRAINED_READERS[name]
    config = transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32768)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        model = transformers.Qwen2ForCausalLM(config).eval()
    tokenizer = SimpleNamespace(all_special_tokens=[], encode=lambda s, **kwargs: {"Yes":[61],"No":[62]}.get(s,[ord(c)%63 for c in s]),
        apply_chat_template=lambda messages, **kwargs: messages[-1]["content"]+" reply")
    def pinned_tokenizer(repo, **kwargs):
        assert repo == name and kwargs["revision"] == revision and not kwargs["trust_remote_code"]
        return tokenizer
    def pinned_backbone(repo, **kwargs):
        assert repo == name and kwargs["revision"] == revision and kwargs["use_safetensors"]
        return model
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", pinned_tokenizer)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", pinned_backbone)
    with TestClient(create_app(pretrained_reader=name, batch_short_questions=True, yes_no_tokens=semantic_boolean)) as client:
        health = client.get("/health").json()
        assert health["backbone_revision"] == revision and health["model"] == name
        assert health["context_limits"] == {"per_question_tokens":32000, "request_tokens":64000}
        response = client.post("/v1/systemone",json={"state":"passed","questions":{
            "test":{"type":"noul","instructions":"Did the test pass?"},
            "route":{"type":"choice","criteria":{"a":"rerun","b":"release"}}}})
        assert response.status_code == 200 and response.json()["answers"]["test"]["type"] == "noul"
    with pytest.raises(ValueError):
        create_app(pretrained_reader=name,long_reader_adapter="local.pt")


@pytest.mark.parametrize(
    "arguments,cuda_available,expected_reader,expected_device",
    [
        ([], True, "default", "cuda"),
        ([], False, "default", "cpu"),
        (["--device", "cpu"], True, "default", "cpu"),
        (["--workflow-specialist", "weights.zip"], True, None, "cpu"),
        (["--pretrained-reader", "Qwen/Qwen2.5-1.5B-Instruct"], True, "Qwen/Qwen2.5-1.5B-Instruct", "cpu"),
    ],
)
def test_serve_cli_selects_default_reader_and_preserves_explicit_selection(
    monkeypatch, arguments, cuda_available, expected_reader, expected_device,
):
    import torch
    import uvicorn
    from leafant import serve
    from leafant.reader_limits import DEFAULT_TEXT_READER

    launch = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(serve, "create_app", lambda **options: options)
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: launch.update(app, **options))
    serve.main(arguments)

    assert launch["pretrained_reader"] == (DEFAULT_TEXT_READER if expected_reader == "default" else expected_reader)
    assert launch["device"] == expected_device
    assert launch["workflow_specialist"] == ("weights.zip" if "--workflow-specialist" in arguments else None)
    assert launch["host"] == "127.0.0.1"


def test_python_quickstart_loads_the_same_default_reader(monkeypatch):
    from leafant import load_reader
    from leafant import long_reader
    from leafant.reader_limits import DEFAULT_TEXT_READER

    monkeypatch.setattr(long_reader, "default_device", lambda: "cuda")
    monkeypatch.setattr(long_reader.LongReader, "load_pretrained", lambda model, device: (model, device))

    assert load_reader() == (DEFAULT_TEXT_READER, "cuda")
    assert load_reader(device="cpu") == (DEFAULT_TEXT_READER, "cpu")
