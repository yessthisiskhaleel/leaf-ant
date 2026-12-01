"""Freeze public test splits, evaluate identical cases, and compare paired results."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import PackageNotFoundError, version as installed_version
import random
import time
from pathlib import Path

import numpy as np

from .data import read_jsonl, write_jsonl
from .datasets import MASSIVE_LANGUAGES, XNLI_LANGUAGES, mapped, validate_rows
from .evals import collect_predictions, metrics_from_predictions, attach_distribution_metrics
from .benchmarks import majority_baseline, bootstrap_ci


def optional_package_version(name):
    try:
        return installed_version(name)
    except PackageNotFoundError:
        return None


def suite_hash(rows):
    # Insertion order is preserved: option order is part of an inference request.
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def require_ground_truth(rows, name):
    if not rows:
        raise ValueError(f"{name}: no held-out cases")
    for index, row in enumerate(rows):
        missing = [qid for qid in row["questions"]
                   if qid not in row.get("expected", {}) or row["expected"][qid] is None]
        if missing:
            raise ValueError(f"{name}[{index}]: missing expected answers for {missing}")


def freeze_suites(out_dir, per_suite=1000, per_language=200, all_languages=False, extra_dir=None):
    if per_suite < 1 or per_language < 1:
        raise ValueError("suite sample sizes must be positive")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = [(name, name, "validation" if name == "boolq" else "test", {})
             for name in ["ag_news", "banking77", "clinc150", "emotion", "sst5", "boolq", "typed_decisions"]]
    xnli_languages = XNLI_LANGUAGES if all_languages else ["en", "hi", "es", "de", "fr", "ar", "zh"]
    massive_languages = MASSIVE_LANGUAGES if all_languages else ["en", "hi", "es", "de", "fr", "ar", "zh-CN"]
    specs += [(f"xnli.{lang}", "xnli", "test", {"lang": lang}) for lang in xnli_languages]
    for family in ["massive", "massive_scenario"]:
        specs += [(f"{family}.{lang}", family, "test", {"lang": lang, "options": 20})
                  for lang in massive_languages]
    specs += [("massive_full60.en", "massive", "test", {"lang": "en"})]
    manifest = {"format": "leafant-frozen-suites/1", "published_numbers_are_not_comparisons": True,
                "all_languages": all_languages, "suites": {}, "unavailable": {}}
    for name, mapper, split, kwargs in specs:
        try:
            rows = mapped(mapper, split, limit=per_language if kwargs.get("lang") else per_suite, **kwargs)
            require_ground_truth(rows, name)
            write_jsonl(out / (name + ".jsonl"), rows)
            manifest["suites"][name] = {"rows": len(rows), "questions": sum(len(r["questions"]) for r in rows),
                                       "sha256": suite_hash(rows), "split": split, "mapper": mapper, **kwargs}
            print(f"{name}: {len(rows)} frozen rows", flush=True)
        except Exception as exc:
            manifest["unavailable"][name] = f"{type(exc).__name__}: {exc}"
            print(f"{name}: UNAVAILABLE ({type(exc).__name__})", flush=True)
    if extra_dir:
        for path in sorted(Path(extra_dir).glob("*.jsonl")):
            rows = read_jsonl(path)
            validate_rows(rows, path.name)
            require_ground_truth(rows, path.name)
            name = "extra." + path.stem
            write_jsonl(out / (name + ".jsonl"), rows)
            manifest["suites"][name] = {"rows": len(rows), "sha256": suite_hash(rows), "split": "user-supplied heldout"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _failed_predictions(row, row_index, message):
    return [attach_distribution_metrics({"qid": qid, "qtype": q.get("type", "choice"), "correct": False, "confidence": 0.0,
             "probs": {}, "abstain": 1.0, "expected": row.get("expected", {}).get(qid),
             "answer": {}, "row_index": row_index, "language": row.get("language", "und"),
             "error": message, "gold_probs": row.get("gold", {}).get(qid),
             "gold_score": row.get("gold_scores", {}).get(qid)}) for qid, q in row["questions"].items()]


def evaluate(model_kind, identifier, suite_dir, out_dir, device="cpu", jev_url=None, revision=None):
    from .agent import LeafAnt
    from .compare_laya import _normalize_pred
    from .compare_jev import _post
    import torch
    if model_kind == "leafant":
        agent = LeafAnt.load(identifier, device)
    elif model_kind == "laya":
        import laya
        agent = laya.load(identifier, device=device, **({"revision": revision} if revision else {}))
    elif model_kind == "laya-vega":
        import laya
        agent = laya.load(vegaml=identifier, device=device, revision=revision)
    elif model_kind == "gliner":
        from .compare_gliner import GLiNERDecisions
        agent = GLiNERDecisions.load(identifier, device, revision)
    else:
        if not jev_url:
            raise ValueError("Jev evaluation needs --jev-url or JEVA_URL")
        agent = None
    source = Path(suite_dir)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    output = Path(out_dir)
    (output / "raw_predictions").mkdir(parents=True, exist_ok=True)
    report = {"model_kind": model_kind, "model": identifier, "device": device, "suites": {},
              "unavailable": manifest.get("unavailable", {}), "environment": {
                  "python": platform.python_version(), "torch": torch.__version__,
                  "transformers": optional_package_version("transformers"), "numpy": np.__version__,
                  "gpu": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else None}}
    if model_kind == "leafant":
        model_file = Path(identifier) / "model.pt" if Path(identifier).is_dir() else Path(identifier)
        digest = hashlib.sha256()
        with model_file.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        report["checkpoint_sha256"] = digest.hexdigest()
    elif model_kind in {"laya", "laya-vega"}:
        report["checkpoint_revision"] = getattr(agent, "revision", None)
        report["laya_version"] = getattr(laya, "__version__", None)
        if model_kind == "laya-vega":
            import vegaml
            report["vegaml_version"] = getattr(vegaml, "__version__", None)
            report["requested_checkpoint_revision"] = revision
            report["engine"] = "current Laya default Vega reader; no fitting on evaluation cases"
    elif model_kind == "gliner":
        report.update(checkpoint_revision=agent.revision, gliner2_version=optional_package_version("gliner2"),
                      engine="zero-shot GLiNER classification; ordinal scores use the expected level")
    for name, specification in manifest["suites"].items():
        rows = read_jsonl(source / (name + ".jsonl"))
        if suite_hash(rows) != specification["sha256"]:
            raise ValueError(f"frozen suite {name} changed")
        predictions, latency, errors = [], [], 0
        for row_index, row in enumerate(rows):
            start = time.perf_counter()
            try:
                if model_kind == "leafant":
                    part = collect_predictions(agent, [row], batch_size=1)
                else:
                    response = agent.predict(row["state"], row["questions"]) if agent is not None else _post(
                        jev_url, {"model": identifier, "state": row["state"], "questions": row["questions"]},
                        os.environ.get("JEVA_API_KEY"))
                    part = _normalize_pred({"ok": True, "answers": response.get("answers", {})}, row)
                for prediction in part:
                    prediction["row_index"] = row_index
                    prediction["language"] = row.get("language", "und")
            except Exception as exc:
                part = _failed_predictions(row, row_index, f"{type(exc).__name__}: {exc}"[:250])
            errors += int(any(prediction.get("error") for prediction in part))
            elapsed = (time.perf_counter() - start) * 1000
            latency.append(elapsed)
            for prediction in part:
                prediction["latency_ms"] = elapsed
            predictions.extend(part)
        metrics = metrics_from_predictions(predictions, name)
        metrics.update(rows=len(rows), errors=errors, suite_sha256=specification["sha256"],
                       baseline_majority=majority_baseline(rows),
                       baseline_majority_mode=majority_baseline(rows, metric="mode_accuracy"),
                       accuracy_ci95=bootstrap_ci([p["correct"] for p in predictions]),
                       latency_p50_ms=float(np.percentile(latency, 50)) if latency else None,
                       latency_p95_ms=float(np.percentile(latency, 95)) if latency else None)
        report["suites"][name] = metrics
        write_jsonl(output / "raw_predictions" / (name + ".jsonl"), predictions)
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(name, metrics.get("overall"), "errors", errors, flush=True)
    return report


def compare_reports(candidate_dir, baseline_dir, out_path, repeats=2000, metric="accuracy", *, excluded_rows=None):
    if metric not in {"accuracy", "mode_accuracy"}:
        raise ValueError("comparison metric must be accuracy or mode_accuracy")
    candidate, baseline = Path(candidate_dir), Path(baseline_dir)
    a = json.loads((candidate / "report.json").read_text(encoding="utf-8"))
    b = json.loads((baseline / "report.json").read_text(encoding="utf-8"))
    result = {"candidate": a["model"], "baseline": b["model"], "metric": metric, "suites": {},
              "missing": sorted(set(a["suites"]) ^ set(b["suites"])),
              "unavailable": {**a.get("unavailable", {}), **b.get("unavailable", {})},
              "comparison_scope": "The paired delta and verdict count failures as wrong. The quality verdict requires both models to complete the suite.",
              "latency_note": "API network latency and local model latency are separate deployment measurements"}
    rng = np.random.RandomState(13)
    excluded_rows = excluded_rows or {}
    for name in sorted(set(a["suites"]) & set(b["suites"])):
        if a["suites"][name]["suite_sha256"] != b["suites"][name]["suite_sha256"]:
            raise ValueError(f"{name}: compared cases differ")
        pa = read_jsonl(candidate / "raw_predictions" / (name + ".jsonl"))
        pb = read_jsonl(baseline / "raw_predictions" / (name + ".jsonl"))
        keys_a = [(p["row_index"], p["qid"]) for p in pa]
        keys_b = [(p["row_index"], p["qid"]) for p in pb]
        if keys_a != keys_b or not pa:
            raise ValueError(f"{name}: compared predictions differ or are empty")
        excluded = set(excluded_rows.get(name, ()))
        if not excluded.issubset(row_index for row_index, _ in keys_a):
            raise ValueError(f"{name}: excluded row is missing from predictions")
        if excluded:
            pa = [p for p in pa if p["row_index"] not in excluded]
            pb = [p for p in pb if p["row_index"] not in excluded]
            if not pa:
                raise ValueError(f"{name}: row exclusions leave no predictions")
        key = "mode_correct" if metric == "mode_accuracy" else "correct"
        if any(key not in p for p in pa + pb):
            raise ValueError(f"{name}: missing {metric} predictions; re-evaluate both models")
        delta = np.array([int(x[key]) - int(y[key]) for x, y in zip(pa, pb)])
        # Resample states as clusters, since multiple questions share a state.
        groups = {}
        for prediction, difference in zip(pa, delta):
            groups.setdefault(prediction["row_index"], []).append(int(difference))
        grouped = list(groups.values())
        sums = np.array([sum(group) for group in grouped], dtype=float)
        sizes = np.array([len(group) for group in grouped], dtype=float)
        drawn = rng.randint(0, len(grouped), (repeats, len(grouped)))
        samples = sums[drawn].sum(axis=1) / sizes[drawn].sum(axis=1)
        lo, hi = np.percentile(samples, [2.5, 97.5])
        candidate_errors, baseline_errors = a["suites"][name]["errors"], b["suites"][name]["errors"]
        if excluded:
            candidate_errors, baseline_errors = (len({p["row_index"] for p in predictions if p.get("error")})
                                                 for predictions in (pa, pb))
        comparable = candidate_errors == baseline_errors == 0
        verdict = "win" if lo > 0 else "loss" if hi < 0 else "inconclusive"
        result["suites"][name] = {"accuracy_delta": float(delta.mean()), "paired_ci95": [float(lo), float(hi)],
                                  "verdict": verdict, "quality_comparable": comparable,
                                  "quality_verdict": verdict if comparable else "inconclusive",
                                  "candidate_errors": candidate_errors, "baseline_errors": baseline_errors}
        if excluded:
            result["suites"][name]["excluded_rows"] = sorted(excluded)
    result["wins_every_evaluated_suite"] = bool(result["suites"]) and not result["missing"] and not result["unavailable"] and all(
        value["verdict"] == "win" for value in result["suites"].values())
    result["wins_every_quality_suite"] = result["wins_every_evaluated_suite"] and all(
        value["quality_comparable"] for value in result["suites"].values())
    Path(out_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--out", required=True)
    freeze.add_argument("--per-suite", type=int, default=1000)
    freeze.add_argument("--per-language", type=int, default=200)
    freeze.add_argument("--all-languages", action="store_true")
    freeze.add_argument("--extra-dir")
    evaluate_ = commands.add_parser("eval")
    evaluate_.add_argument("--kind", choices=["leafant", "laya", "laya-vega", "gliner", "jev"], required=True)
    evaluate_.add_argument("--model", required=True)
    evaluate_.add_argument("--suites", required=True)
    evaluate_.add_argument("--out", required=True)
    evaluate_.add_argument("--device", default="cpu")
    evaluate_.add_argument("--revision", help="pin a competitor checkpoint to a Hugging Face commit")
    evaluate_.add_argument("--jev-url", default=os.environ.get("JEVA_URL"))
    compare = commands.add_parser("compare")
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--out", required=True)
    compare.add_argument("--metric", choices=["accuracy", "mode_accuracy"], default="accuracy")
    args = parser.parse_args(argv)
    if args.command == "freeze":
        freeze_suites(args.out, args.per_suite, args.per_language, args.all_languages, args.extra_dir)
    elif args.command == "eval":
        evaluate(args.kind, args.model, args.suites, args.out, args.device, args.jev_url, args.revision)
    else:
        print(json.dumps(compare_reports(args.candidate, args.baseline, args.out, metric=args.metric), indent=2))


if __name__ == "__main__":
    main()
