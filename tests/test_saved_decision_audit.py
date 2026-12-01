"""Gate-accounting regressions with fixtures only; no models, inference or fitting."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

from leafant.competition import suite_hash
from leafant.data import write_jsonl


def module():
    path = Path(__file__).resolve().parents[1] / "scripts/audit_saved_decisions.py"
    spec = importlib.util.spec_from_file_location("saved_decision_audit", path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def fixture(tmp_path):
    question = {"type": "choice", "criteria": ["a", "b"]}
    rows = [
        {"state": "accepted boolean false and score zero", "questions": {
            "bool": {"type": "noul"}, "score": {"type": "score", "criteria": ["low", "high"]}},
         "expected": {"bool": False, "score": 0}},
        {"state": "accepted wrong choice", "questions": {"choice": question}, "expected": {"choice": "a"}},
        {"state": "partially declined request", "questions": {"one": question, "two": question},
         "expected": {"one": "a", "two": "a"}},
        {"state": "inference failure", "questions": {"choice": question}, "expected": {"choice": "a"}}]
    answers = [
        {"decision": False, "noul": .1, "abstention": "passed"},
        {"decision": 0, "rounded_score": 0, "score": .2, "abstention": "passed"},
        {"decision": "b", "choice": "b", "abstention": "passed"},
        {"decision": "a", "choice": "a", "abstention": "passed"},
        {"decision": None, "choice": "b", "abstention": "abstained"},
        None]
    predictions = []
    for index, row in enumerate(rows):
        for qid, q in row["questions"].items():
            answer = answers[len(predictions)]
            predictions.append(dict(row_index=index, qid=qid, qtype=q["type"], expected=row["expected"][qid],
                                    answer=answer, error="inference failed" if answer is None else None))
    suites, evaluation = tmp_path / "suites", tmp_path / "evaluation"
    suites.mkdir()
    (evaluation / "raw_predictions").mkdir(parents=True)
    write_jsonl(suites / "fixture.jsonl", rows)
    write_jsonl(evaluation / "raw_predictions/fixture.jsonl", predictions)
    specification = dict(rows=len(rows), sha256=suite_hash(rows))
    (suites / "manifest.json").write_text(json.dumps(dict(suites={"fixture": specification}, unavailable={})))
    report = dict(model_kind="leafant", checkpoint_sha256="a" * 64, unavailable={},
                  suites={"fixture": dict(rows=len(rows), suite_sha256=specification["sha256"], errors=1)})
    (evaluation / "report.json").write_text(json.dumps(report))
    return suites, evaluation, predictions


def test_decision_and_entire_request_risk_use_actual_gates(tmp_path):
    suites, evaluation, _ = fixture(tmp_path)
    result = module().audit(evaluation, suites, tmp_path / "audit.json")
    decisions, requests = result["overall"]["decisions"], result["overall"]["requests"]
    assert decisions["total"] == 6 and decisions["accepted"] == 4
    assert decisions["accepted_correct"] == 3 and decisions["accepted_incorrect"] == 1
    assert decisions["declined"] == 1 and decisions["inference_errors"] == 1
    assert decisions["accepted_accuracy"] == .75
    assert requests["total"] == 4 and requests["accepted"] == 2
    assert requests["accepted_correct"] == 1 and requests["accepted_accuracy"] == .5
    assert requests["declined"] == 1 and requests["inference_errors"] == 1


def test_all_declined_does_not_report_perfect_accepted_accuracy(tmp_path):
    suites, evaluation, predictions = fixture(tmp_path)
    for prediction in predictions:
        if not prediction["error"]:
            prediction["answer"].update(decision=None, abstention="abstained")
    write_jsonl(evaluation / "raw_predictions/fixture.jsonl", predictions)
    result = module().audit(evaluation, suites, tmp_path / "audit.json")
    assert result["overall"]["decisions"]["accepted_accuracy"] is None
    assert result["overall"]["requests"]["accepted_error_rate"] is None
    assert result["overall"]["requests"]["acceptance_rate"] == 0


def test_independent_audit_requires_documented_unavailable_suite(tmp_path):
    suites, evaluation, _ = fixture(tmp_path)
    unavailable = {"typed_decisions": "Published split was used during development"}
    for path in (suites / "manifest.json", evaluation / "report.json"):
        data = json.loads(path.read_text())
        data["unavailable"] = unavailable
        path.write_text(json.dumps(data))
    audit = module().audit
    with pytest.raises(ValueError, match="complete Leaf Ant report"):
        audit(evaluation, suites, tmp_path / "audit.json")
    result = audit(evaluation, suites, tmp_path / "audit.json", known_unavailable=unavailable)
    assert result["unavailable"] == unavailable
    assert result["overall"]["requests"]["total"] == 4


def test_confidence_floor_replay_preserves_request_gate_and_marks_boundaries(tmp_path):
    suites, evaluation, records = fixture(tmp_path)
    records[0]["answer"]["probabilities"] = {"false": .9, "true": .1}
    records[1]["answer"]["probabilities"] = {"0": .8, "1": .2}
    records[2]["answer"]["probabilities"] = {"a": .15, "b": .85}
    records[3]["answer"]["probabilities"] = {"a": .91, "b": .09}
    write_jsonl(evaluation / "raw_predictions/fixture.jsonl", records)
    result = module().audit(evaluation, suites, tmp_path / "floor.json", confidence_floor=.85)
    assert result["requests_with_ambiguous_confidence"] == 1
    assert result["overall"]["requests"]["accepted"] == 0
    assert result["overall"]["requests"]["inference_errors"] == 1
    assert result["overall"]["decisions"]["accepted_correct"] == 2


@pytest.mark.parametrize("change", ["missing", "duplicate", "reference", "gate", "boolean", "schema"])
def test_incomplete_or_inconsistent_evidence_is_rejected(tmp_path, change):
    suites, evaluation, original = fixture(tmp_path)
    predictions = copy.deepcopy(original)
    if change == "missing":
        predictions.pop()
    elif change == "duplicate":
        predictions.append(predictions[-1])
    elif change == "reference":
        predictions[0]["expected"] = True
    elif change == "gate":
        predictions[0]["answer"]["abstention"] = "abstained"
    elif change == "boolean":
        predictions[0]["answer"]["decision"] = 0
    else:
        predictions[2]["answer"].update(decision="unknown", choice="unknown")
    write_jsonl(evaluation / "raw_predictions/fixture.jsonl", predictions)
    with pytest.raises(ValueError):
        module().audit(evaluation, suites, tmp_path / "audit.json")
