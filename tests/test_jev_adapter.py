"""Missing Jev answers must not create successful boolean decisions."""
from unittest.mock import patch

import pytest

from leafant.compare_jev import evaluate_jev


def test_official_version_and_score_confidence():
    row = {"state": "a", "questions": {"q": {"type": "score", "criteria": ["low", "high"]}},
           "expected": {"q": 1}}
    result = {"model": "jev-1.14.0", "answers": {"q": {"score": .8, "confidence": .71,
                                                       "probabilities": {"0": .2, "1": .8}}}}
    with patch.dict("os.environ", {"TYPESAFE_API_KEY": "test"}, clear=True), \
         patch("leafant.compare_jev._post", return_value=result) as post:
        report = evaluate_jev([row])
        url, payload, credential = post.call_args.args
        assert url == "https://api.typesafe.ai/v1/systemone" and credential == "test"
        assert payload["model"] == report["requested_model"] == "jev-1.14.0"
        assert report["score"]["mean_confidence"] == .71 and report["errors"] == 0
        result["model"] = "jev-1.13.0"
        assert evaluate_jev([row])["errors"] == 1


def test_custom_endpoint_does_not_receive_official_credential():
    row = {"state":"case", "questions":{"q":{"type":"noul"}}, "expected":{"q":True}}
    with patch.dict("os.environ", {"JEVA_URL": "https://unit.test", "TYPESAFE_API_KEY": "test"}, clear=True), \
         patch("leafant.compare_jev._post", return_value={"answers":{"q":{"noul":1}}}) as post:
        evaluate_jev([row])
        assert post.call_args.args[2] is None
        assert "model" not in post.call_args.args[1]


@pytest.mark.parametrize("response", [{"answers": {}}, {"answers": {"q": {"probabilities": {"true": .9, "false": .1}}}}])
def test_jev_missing_boolean_answer_stays_in_denominator(response):
    row = {"state": "x", "questions": {"q": {"type": "noul"}}, "expected": {"q": True},
           "gold": {"q": {"false": .1, "true": .9}}}
    with patch.dict("os.environ", {"JEVA_URL": "https://unit.test/v1/systemone"}), \
         patch("leafant.compare_jev._post", return_value=response):
        report = evaluate_jev([row])
    assert report["overall"]["accuracy"] == 0
    assert report["errors"] == 1
    assert report["soft_benchmark"]["complete"] is False
    assert report["soft_benchmark"]["missing_distributions"] == 1
