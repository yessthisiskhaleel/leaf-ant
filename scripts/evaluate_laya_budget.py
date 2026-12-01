"""Evaluate frozen suites with explicit Laya budgets and resumable saved predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from leafant.competition import _failed_predictions, suite_hash
from leafant.compare_laya import _normalize_pred
from leafant.data import read_jsonl, write_jsonl
from leafant.evals import metrics_from_predictions


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_predictions(path, predictions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    write_jsonl(temporary, predictions)
    temporary.replace(path)


def evaluate(suites, out, model, revision, names=None, device="cpu", max_len=1024,
             head_max_len=192, snapshot_every=25, resume=False, cpu_threads=2):
    if max_len < 32 or not 0 < head_max_len <= max_len or snapshot_every < 1 or cpu_threads < 1:
        raise ValueError("invalid context, head, snapshot or thread budget")
    source, out = Path(suites), Path(out)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    selected = sorted(names or manifest["suites"])
    cases = {}
    for name in selected:
        rows = read_jsonl(source / (name + ".jsonl"))
        if not rows or suite_hash(rows) != manifest["suites"][name]["sha256"]:
            raise ValueError("frozen suite changed: " + name)
        cases[name] = rows
    identity = dict(model=model, revision=revision, device=device, max_len=max_len,
                    head_max_len=head_max_len, cpu_threads=cpu_threads,
                    suites={name: manifest["suites"][name]["sha256"] for name in selected})
    report_path = out / "report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not resume or report.get("run_identity") != identity:
            raise ValueError("existing evaluation needs matching --resume settings or a new output directory")
    else:
        report = dict(model=model + "-context" + str(max_len) + "-head" + str(head_max_len),
                      requested_checkpoint_revision=revision, run_identity=identity, suites={}, unavailable={},
                      fitting_performed=False, complete=False)
        # Test destination creation/writing before loading weights or running inference.
        atomic_json(report_path, report)
        atomic_predictions(out / "raw_predictions" / ".write-check.jsonl", [])
        (out / "raw_predictions" / ".write-check.jsonl").unlink()
    import laya
    import torch
    if device == "cpu":
        torch.set_num_threads(cpu_threads)
    agent = laya.load(model, device=device, revision=revision)
    if device == "cpu":
        torch.set_num_threads(cpu_threads)
    resolved_revision = getattr(agent, "revision", None)
    if resolved_revision is not None and resolved_revision != revision:
        raise ValueError("loaded checkpoint revision differs from the requested revision")
    report.update(checkpoint_revision=resolved_revision, torch_version=str(torch.__version__),
                  effective_cpu_threads=torch.get_num_threads() if device == "cpu" else None)
    for name, rows in cases.items():
        raw_path = out / "raw_predictions" / (name + ".jsonl")
        saved = report["suites"].get(name)
        predictions, errors, cursor = [], 0, 0
        if saved:
            snapshot_path = raw_path.with_name(saved.get("predictions_file", raw_path.name))
            if not snapshot_path.resolve().is_relative_to(raw_path.parent.resolve()):
                raise ValueError("prediction snapshot must remain in its output directory")
            predictions = read_jsonl(snapshot_path)
            cursor, errors = saved["rows"], saved["errors"]
            if hashlib.sha256(snapshot_path.read_bytes()).hexdigest() != saved["predictions_sha256"] or \
                    suite_hash(rows[:cursor]) != saved["prefix_sha256"] or \
                    [(p["row_index"], p["qid"]) for p in predictions] != [
                        (index, qid) for index, row in enumerate(rows[:cursor]) for qid in row["questions"]]:
                raise ValueError("saved prediction prefix changed: " + name)
            atomic_predictions(raw_path, predictions)
        def snapshot(count):
            snapshot_path = raw_path.with_name(name + f".rows-{count:06d}.jsonl")
            atomic_predictions(snapshot_path, predictions)
            metrics = metrics_from_predictions(predictions, name)
            metrics.update(rows=count, errors=errors, suite_sha256=manifest["suites"][name]["sha256"],
                           prefix_sha256=suite_hash(rows[:count]), incomplete=count != len(rows),
                           predictions_sha256=hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
                           predictions_file=snapshot_path.name)
            report["suites"][name] = metrics
            atomic_json(report_path, report)
            atomic_predictions(raw_path, predictions)
            print(name, str(count) + "/" + str(len(rows)), metrics["overall"], "errors", errors, flush=True)
        for index in range(cursor, len(rows)):
            row = rows[index]
            try:
                response = agent.predict(row["state"], row["questions"], max_len=max_len, head_max_len=head_max_len)
                part = _normalize_pred({"ok": True, "answers": response.get("answers", {})}, row)
                for prediction in part:
                    prediction["row_index"] = index
            except Exception as error:
                part = _failed_predictions(row, index, str(error)[:250])
            errors += int(any(prediction.get("error") for prediction in part))
            predictions.extend(part)
            if (index + 1) % snapshot_every == 0 or index + 1 == len(rows):
                snapshot(index + 1)
    report["complete"] = all(not spec["incomplete"] for spec in report["suites"].values()) and \
        set(report["suites"]) == set(selected)
    atomic_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="english")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--suite", action="append")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--head-max-len", type=int, default=192)
    parser.add_argument("--snapshot-every", type=int, default=25)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    evaluate(args.suites, args.out, args.model, args.revision, args.suite, args.device,
             args.max_len, args.head_max_len, args.snapshot_every, args.resume, args.cpu_threads)


if __name__ == "__main__":
    main()
