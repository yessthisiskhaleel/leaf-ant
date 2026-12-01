"""The release probe must reject invalid model responses; no training."""
import importlib.util
from pathlib import Path

import pytest


def probe_module():
    path = Path(__file__).resolve().parents[1] / "scripts/check_serving_checkpoint.py"
    spec = importlib.util.spec_from_file_location("serving_checkpoint_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_probe_rejects_a_successful_response_that_omits_a_question():
    response = {"answers": {"category": {"choice": "a", "decision": "a", "probabilities": {"a": .8, "b": .2}}}}
    with pytest.raises(ValueError, match="missing or unexpected answers"):
        probe_module().check_answers(response, {"category": {"criteria": ["a", "b"]}, "severity": {"criteria": ["a", "b"]}})


@pytest.mark.parametrize("probabilities", [
    {"a": float("nan"), "b": .2},
    {"a": float("inf"), "b": .2},
    {"a": -.1, "b": 1.1},
    {"a": .4, "b": .4},
])
def test_probe_rejects_invalid_distributions_even_when_a_decision_is_present(probabilities):
    response = {"answers": {"category": {"decision": "a", "probabilities": probabilities}}}
    with pytest.raises(ValueError, match="probabilities"):
        probe_module().check_answers(response, {"category": {"criteria": ["a", "b"]}})


def test_probe_accepts_all_required_finite_distributions():
    response = {"answers": {
        "category": {"choice": "a", "decision": "a", "probabilities": {"a": .8, "b": .2}},
        "severity": {"decision": 1, "score": .9, "rounded_score": 1, "probabilities": {"0": .1, "1": .9}},
        "duplicate": {"decision": True, "noul": .8, "probabilities": {"false": .2, "true": .8}},
    }}
    questions = {"category": {"criteria": ["a", "b"]}, "severity": {"type": "score", "criteria": ["low", "high"]},
                 "duplicate": {"type": "noul"}}
    assert probe_module().check_answers(response, questions) == response["answers"]


def test_probe_rejects_probabilities_for_labels_outside_the_question_schema():
    response = {"answers": {"category": {"choice": "other", "decision": "other", "probabilities": {"other": 1.0}}}}
    with pytest.raises(ValueError, match="labels that differ"):
        probe_module().check_answers(response, {"category": {"criteria": ["a", "b"]}})


def test_probe_rejects_text_decisions_for_ordinal_scores():
    response = {"answers": {"severity": {
        "decision": "high", "score": .9, "rounded_score": 1, "probabilities": {"0": .1, "1": .9}}}}
    with pytest.raises(ValueError, match="invalid severity score"):
        probe_module().check_answers(response, {"severity": {"type": "score", "criteria": ["low", "high"]}})


def test_probe_accepts_and_records_a_calibrated_refusal_with_valid_probabilities():
    answer = {"choice": "a", "decision": None, "abstention": "abstained", "probabilities": {"a": .6, "b": .4}}
    response = {"detail": {"reason": "model declined a decision", "answers": {"category": answer}}}
    parsed, declined = probe_module().check_http_prediction(422, response, {"category": {"criteria": ["a", "b"]}})
    assert declined is True and parsed["category"] == answer


def test_probe_does_not_accept_invalid_request_errors_as_calibrated_refusals():
    with pytest.raises(ValueError, match="unexpected HTTP 422"):
        probe_module().check_http_prediction(422, {"detail": "invalid criteria"}, {"category": {"criteria": ["a", "b"]}})
