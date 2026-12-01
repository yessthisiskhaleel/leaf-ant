"""Exercise interrupted persistence with a fake provider; no weights or training."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from leafant.competition import suite_hash
from leafant.data import read_jsonl, write_jsonl


def module():
    path = Path(__file__).resolve().parents[1] / "scripts/evaluate_laya_budget.py"
    spec = importlib.util.spec_from_file_location("budget_evaluator", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def panel(path):
    path.mkdir()
    rows = [{"state": f"case {index}", "questions": {"q": {"type": "choice", "criteria": {"a": None, "b": None}}},
             "expected": {"q": "a"}} for index in range(6)]
    write_jsonl(path / "clinc150.jsonl", rows)
    (path / "manifest.json").write_text(json.dumps({"suites": {"clinc150": {
        "sha256": suite_hash(rows), "rows": len(rows)}}, "unavailable": {}}))


class Provider:
    revision = "a" * 40
    def __init__(self, interrupt_after=None):
        self.calls = []
        self.interrupt_after = interrupt_after
    def predict(self, state, questions, **budgets):
        if len(self.calls) == self.interrupt_after:
            raise KeyboardInterrupt("simulated interruption")
        self.calls.append((state, budgets))
        return {"answers": {"q": {"choice": "a", "probabilities": {"a": .9, "b": .1}}}}


def test_nested_destination_is_created_and_interrupted_prefix_resumes(tmp_path, monkeypatch):
    source, out = tmp_path / "suites", tmp_path / "nested/results/baseline"
    panel(source)
    first = Provider(interrupt_after=3)
    monkeypatch.setitem(sys.modules, "laya", SimpleNamespace(load=lambda *args, **kwargs: first))
    evaluator = module()
    with pytest.raises(KeyboardInterrupt):
        evaluator.evaluate(source, out, "english", first.revision, snapshot_every=2)
    saved = json.loads((out / "report.json").read_text())
    assert saved["complete"] is False and saved["suites"]["clinc150"]["rows"] == 2
    assert len(read_jsonl(out / "raw_predictions/clinc150.jsonl")) == 2
    second = Provider()
    monkeypatch.setitem(sys.modules, "laya", SimpleNamespace(load=lambda *args, **kwargs: second))
    complete = evaluator.evaluate(source, out, "english", second.revision, snapshot_every=2, resume=True)
    assert complete["complete"] and complete["suites"]["clinc150"]["rows"] == 6
    assert [call[0] for call in second.calls] == ["case 2", "case 3", "case 4", "case 5"]
    assert all(call[1] == {"max_len": 1024, "head_max_len": 192} for call in first.calls + second.calls)
    assert [row["row_index"] for row in read_jsonl(out / "raw_predictions/clinc150.jsonl")] == list(range(6))


def test_changed_budget_cannot_reuse_saved_results(tmp_path, monkeypatch):
    source, out = tmp_path / "suites", tmp_path / "results"
    panel(source)
    provider = Provider()
    monkeypatch.setitem(sys.modules, "laya", SimpleNamespace(load=lambda *args, **kwargs: provider))
    evaluator = module()
    evaluator.evaluate(source, out, "english", provider.revision, snapshot_every=2)
    calls = len(provider.calls)
    with pytest.raises(ValueError, match="matching --resume"):
        evaluator.evaluate(source, out, "english", provider.revision, max_len=512, resume=True)
    assert len(provider.calls) == calls


def test_report_write_failure_preserves_previous_committed_snapshot(tmp_path, monkeypatch):
    source, out = tmp_path / "suites", tmp_path / "nested/results"
    panel(source)
    provider = Provider()
    monkeypatch.setitem(sys.modules, "laya", SimpleNamespace(load=lambda *args, **kwargs: provider))
    evaluator = module()
    original = evaluator.atomic_json
    def fail_later_report(path, report):
        if report.get("suites", {}).get("clinc150", {}).get("rows") == 4:
            raise OSError("simulated late report write failure")
        original(path, report)
    monkeypatch.setattr(evaluator, "atomic_json", fail_later_report)
    with pytest.raises(OSError, match="late report"):
        evaluator.evaluate(source, out, "english", provider.revision, snapshot_every=2)
    saved = json.loads((out / "report.json").read_text())
    assert saved["suites"]["clinc150"]["rows"] == 2
    assert len(read_jsonl(out / "raw_predictions" / saved["suites"]["clinc150"]["predictions_file"])) == 2
    monkeypatch.setattr(evaluator, "atomic_json", original)
    resumed = Provider()
    monkeypatch.setitem(sys.modules, "laya", SimpleNamespace(load=lambda *args, **kwargs: resumed))
    result = evaluator.evaluate(source, out, "english", resumed.revision, snapshot_every=2, resume=True)
    assert result["complete"] and len(read_jsonl(out / "raw_predictions/clinc150.jsonl")) == 6
