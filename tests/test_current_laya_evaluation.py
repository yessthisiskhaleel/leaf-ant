"""Current Laya default selection and retained failures; no model training."""
import json
import sys
from types import SimpleNamespace

from leafant.competition import compare_reports, evaluate, suite_hash


def frozen_panel(path):
    rows = [{"state": state, "questions": {"q": {"type": "choice", "criteria": ["a", "b"]}},
             "expected": {"q": "a"}} for state in ["first", "second"]]
    path.mkdir()
    (path / "fixture.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    (path / "manifest.json").write_text(json.dumps({"suites": {
        "fixture": {"rows": 2, "sha256": suite_hash(rows)}}, "unavailable": {}}), encoding="utf-8")
    return path


def test_current_laya_vega_uses_its_engine_and_requested_revision(monkeypatch, tmp_path):
    loaded = []
    agent = SimpleNamespace(predict=lambda state, questions: {"answers": {
        "q": {"choice": "a", "probabilities": {"a": .9, "b": .1}}}})
    def load(**kwargs):
        loaded.append(kwargs)
        return agent
    monkeypatch.setitem(sys.modules, "laya", SimpleNamespace(load=load, __version__="0.5.4"))
    monkeypatch.setitem(sys.modules, "vegaml", SimpleNamespace(__version__="0.20.0"))
    report = evaluate("laya-vega", "nandakishorm/vega-U", frozen_panel(tmp_path / "suites"),
                      tmp_path / "evaluation", revision="a" * 40)
    assert loaded == [{"vegaml": "nandakishorm/vega-U", "device": "cpu", "revision": "a" * 40}]
    assert report["model_kind"] == "laya-vega" and report["laya_version"] == "0.5.4"
    assert report["requested_checkpoint_revision"] == "a" * 40
    assert report["suites"]["fixture"]["overall"]["accuracy"] == 1.0


def test_vega_inference_failure_remains_in_the_frozen_case_denominator(monkeypatch, tmp_path):
    def predict(state, questions):
        if state == "second":
            raise RuntimeError("model could not answer the case")
        return {"answers": {"q": {"choice": "a", "probabilities": {"a": .9, "b": .1}}}}
    monkeypatch.setitem(sys.modules, "laya", SimpleNamespace(
        load=lambda **kwargs: SimpleNamespace(predict=predict), __version__="0.5.4"))
    monkeypatch.setitem(sys.modules, "vegaml", SimpleNamespace(__version__="0.20.0"))
    report = evaluate("laya-vega", "nandakishorm/vega-U", frozen_panel(tmp_path / "suites"), tmp_path / "evaluation")
    metrics = report["suites"]["fixture"]
    assert metrics["rows"] == 2 and metrics["errors"] == 1
    assert metrics["overall"]["accuracy"] == .5


def test_inference_failures_do_not_count_as_a_benchmark_quality_win(monkeypatch, tmp_path):
    def load(model, **kwargs):
        def predict(state, questions):
            if model == "unavailable":
                raise RuntimeError("model could not answer the case")
            return {"answers": {"q": {"choice": "a", "probabilities": {"a": .9, "b": .1}}}}

        return SimpleNamespace(predict=predict)

    monkeypatch.setitem(sys.modules, "laya", SimpleNamespace(load=load, __version__="0.5.4"))
    suite = frozen_panel(tmp_path / "suites")
    left, right = tmp_path / "candidate", tmp_path / "baseline"
    evaluate("laya", "complete", suite, left)
    evaluate("laya", "unavailable", suite, right)
    report = compare_reports(left, right, tmp_path / "comparison.json", repeats=20)
    score = report["suites"]["fixture"]
    assert score["accuracy_delta"] == 1.0 and score["paired_ci95"] == [1.0, 1.0]
    assert score["baseline_errors"] == 2 and score["candidate_errors"] == 0
    assert score["verdict"] == "win" and score["quality_verdict"] == "inconclusive"
    assert not score["quality_comparable"] and not report["wins_every_quality_suite"]
