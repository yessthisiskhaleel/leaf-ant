"""Audit actual decision gates on saved frozen predictions, without inference or fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from leafant.competition import suite_hash
from leafant.data import read_jsonl


def _counts():
    return dict(total=0, accepted=0, declined=0, inference_errors=0,
                accepted_correct=0, accepted_incorrect=0)


def _record(counts, outcome, correct=False):
    counts["total"] += 1
    counts[outcome] += 1
    if outcome == "accepted":
        counts["accepted_correct" if correct else "accepted_incorrect"] += 1


def _rates(counts):
    accepted, total = counts["accepted"], counts["total"]
    return dict(counts, acceptance_rate=accepted / total if total else None,
                accepted_accuracy=counts["accepted_correct"] / accepted if accepted else None,
                accepted_error_rate=counts["accepted_incorrect"] / accepted if accepted else None,
                correct_accepted_fraction=counts["accepted_correct"] / total if total else None)


def _decision_outcome(prediction, question, expected):
    if prediction.get("error"):
        return "inference_errors", False
    answer = prediction.get("answer")
    if not isinstance(answer, dict) or "decision" not in answer:
        raise ValueError("saved predictions must contain explicit Leaf Ant decisions")
    decision, gate = answer["decision"], answer.get("abstention")
    if decision is None:
        if gate != "abstained":
            raise ValueError("a missing decision must record an explicit abstention")
        return "declined", False
    if gate != "passed":
        raise ValueError("an accepted decision must record a passed gate")
    kind = question.get("type", "choice")
    if kind == "choice":
        labels = question["criteria"]
        if decision not in labels or decision != answer.get("choice"):
            raise ValueError("saved choice decision does not match its schema or answer")
        correct = str(decision) == str(expected)
    elif kind == "noul":
        if type(decision) is not bool or type(expected) is not bool:
            raise ValueError("boolean decision and reference must be booleans")
        if decision != (float(answer["noul"]) >= .5):
            raise ValueError("saved boolean decision differs from its probability")
        correct = decision == expected
    elif kind == "score":
        if type(decision) is not int or decision != answer.get("rounded_score") or \
                decision != int(round(float(answer["score"]))):
            raise ValueError("saved score decision differs from its rounded score")
        correct = decision == int(round(float(expected)))
    else:
        raise ValueError("unsupported decision type: " + kind)
    return "accepted", correct


def audit(evaluation, suites, output, *, known_unavailable=None, confidence_floor=None):
    evaluation, suites, output = Path(evaluation), Path(suites), Path(output)
    report = json.loads((evaluation / "report.json").read_text(encoding="utf-8"))
    manifest = json.loads((suites / "manifest.json").read_text(encoding="utf-8"))
    known_unavailable = known_unavailable or {}
    if confidence_floor is not None and not 0 <= confidence_floor <= 1:
        raise ValueError("confidence floor must be between 0 and 1")
    if report.get("model_kind") != "leafant" or report.get("unavailable", {}) != known_unavailable or \
            manifest.get("unavailable", {}) != known_unavailable or \
            set(report["suites"]) != set(manifest["suites"]):
        raise ValueError("audit requires a complete Leaf Ant report on the identical frozen panel")
    result = dict(format="leafant-saved-gate-audit/1", checkpoint_sha256=report["checkpoint_sha256"],
                  fitting_performed=False, new_inference_performed=False,
                  frozen_manifest_sha256=hashlib.sha256((suites / "manifest.json").read_bytes()).hexdigest(),
                  request_definition="accepted only when every question passes; any error fails the request",
                  accuracy_definition="actual accepted decisions versus reference; declined cases excluded from accepted accuracy",
                  evidence_scope="empirical fixed-panel library gates; HTTP behavior and deployment quality need separate checks",
                  suites={})
    if known_unavailable:
        result["unavailable"] = known_unavailable
    if confidence_floor is not None:
        result.update(confidence_floor=confidence_floor, confidence_rounding_tolerance=1e-8,
                      requests_with_ambiguous_confidence=0)
    decisions_total, requests_total = _counts(), _counts()
    for name, specification in manifest["suites"].items():
        rows = read_jsonl(suites / (name + ".jsonl"))
        saved = report["suites"][name]
        if suite_hash(rows) != specification["sha256"] or saved["suite_sha256"] != specification["sha256"] or \
                saved["rows"] != len(rows) or specification["rows"] != len(rows):
            raise ValueError("frozen suite identity or row count changed: " + name)
        predictions_path = evaluation / "raw_predictions" / (name + ".jsonl")
        predictions = read_jsonl(predictions_path)
        keys = [(index, qid) for index, row in enumerate(rows) for qid in row["questions"]]
        if [(prediction["row_index"], prediction["qid"]) for prediction in predictions] != keys:
            raise ValueError("saved predictions are missing, duplicated or out of order: " + name)
        decisions, requests = _counts(), _counts()
        outcomes = {index: [] for index in range(len(rows))}
        ambiguous_requests = set()
        for prediction in predictions:
            index, qid = prediction["row_index"], prediction["qid"]
            row = rows[index]
            question, expected = row["questions"][qid], row["expected"][qid]
            if prediction["qtype"] != question.get("type", "choice") or \
                    json.dumps(prediction["expected"]) != json.dumps(expected):
                raise ValueError("saved reference or question type changed: " + name)
            outcome, correct = _decision_outcome(prediction, question, expected)
            if confidence_floor is not None and outcome == "accepted":
                answer = prediction["answer"]
                probabilities = answer["probabilities"]
                confidence = probabilities[str(answer["rounded_score"])] if prediction["qtype"] == "score" else max(probabilities.values())
                if abs(confidence - confidence_floor) <= result["confidence_rounding_tolerance"]:
                    ambiguous_requests.add(index)
                if confidence <= confidence_floor + result["confidence_rounding_tolerance"]:
                    outcome = "declined"
            _record(decisions, outcome, correct)
            outcomes[index].append((outcome, correct))
        for parts in outcomes.values():
            outcome = "inference_errors" if any(part[0] == "inference_errors" for part in parts) else \
                "declined" if any(part[0] == "declined" for part in parts) else "accepted"
            _record(requests, outcome, all(part[1] for part in parts))
        if requests["inference_errors"] != saved["errors"]:
            raise ValueError("saved inference error count changed: " + name)
        result["suites"][name] = dict(decisions=_rates(decisions), requests=_rates(requests),
                                     suite_sha256=specification["sha256"],
                                     predictions_sha256=hashlib.sha256(predictions_path.read_bytes()).hexdigest())
        if confidence_floor is not None:
            result["suites"][name]["requests_with_ambiguous_confidence"] = len(ambiguous_requests)
            result["requests_with_ambiguous_confidence"] += len(ambiguous_requests)
        for destination, counts in [(decisions_total, decisions), (requests_total, requests)]:
            for key in destination:
                destination[key] += counts[key]
    result["overall"] = dict(decisions=_rates(decisions_total), requests=_rates(requests_total))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--suites", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.evaluation, args.suites, args.out)["overall"], indent=2))


if __name__ == "__main__":
    main()
