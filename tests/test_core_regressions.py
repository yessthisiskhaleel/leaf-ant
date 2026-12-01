"""Inference and cloud-control regressions. These tests never train model weights."""
import json
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from leafant import LeafAnt, MultiTaskConfig
from leafant.calibrate import fit_abstention_thresholds
from leafant.checkpoint import atomic_save, load_resume, RESUME_FORMAT, rng_state, restore_rng
from leafant.competition import compare_reports, suite_hash
from leafant.data import write_jsonl
from leafant.evals import by_language, collect_predictions, selective_metrics
from leafant.extract import answer_excerpt, answer_number, sentence_spans
from leafant.format import encode_batch, normalize_questions, slot_target_from
from leafant.losses import rps_loss
from leafant.multitask import _make_batches, resolve_amp, split_training_rows
from leafant.train import _permute_item

CFG = {"d_model": 32, "n_heads": 2, "set_layers": 1, "dropout": 0.0,
       "tokenizer": {"kind": "hash", "vocab_size": 512},
       "tower": {"kind": "tiny", "vocab_size": 512, "d_model": 32, "n_layers": 1, "dropout": 0.0}}
Q = {"q": {"type": "choice", "criteria": ["a", "b"]}}


def agent():
    return LeafAnt.build(CFG)


def fixed(states, norm):
    k = len(norm[0][0]["options"])
    p = [.9, .1] if k == 2 else [.1, .8, .1]
    return SimpleNamespace(q_k=torch.tensor([k]), qtype=torch.tensor([norm[0][0]["qtype"]])), {}, np.array([p]), np.array([.3])


def test_temperature_changes_served_probabilities():
    a = agent()
    a.tmap = {"choice:2": 20.0}
    with patch.object(a, "_forward", fixed):
        answer = a.predict("x", Q)["answers"]["q"]
    expected = np.exp(np.log([.9, .1]) / 20)
    expected /= expected.sum()
    assert answer["probabilities"]["a"] == pytest.approx(expected[0], abs=1e-7)


def test_checkpoint_gate_and_schema_cannot_emit_declined_value():
    a = agent()
    a.atmap = {"choice:2": .95}
    with patch.object(a, "_forward", fixed):
        result = a.decide("x", {"q": {"type": "string", "enum": ["a", "b"]}})
    assert result["values"]["q"] is None
    assert result["answers"]["q"]["abstention"] == "abstained"


def test_threshold_fails_closed_when_no_accepted_set_meets_error_target():
    records = [{"qtype": 0, "k": 2, "logits": [5., 0.], "mask": [True, True], "target": [0., 1.]}] * 100
    assert fit_abstention_thresholds(records, {"choice:2": 1.0})["choice:2"] > 1


def test_integer_projection_offsets_level():
    a = agent()
    with patch.object(a, "_forward", fixed):
        result = a.decide("x", {"q": {"type": "integer", "minimum": 10, "maximum": 12}})
    assert result["values"]["q"] == 11


def test_cross_attention_preserves_reference_with_padding():
    a = agent()
    batch = encode_batch(a.tokenizer, ["alpha beta", "alpha"], [normalize_questions(Q)] * 2)
    with torch.no_grad():
        states = a.model.state_tower(batch.state_ids, batch.state_mask)
        options = a.model.opt_tower(batch.opt_ids, batch.opt_mask)
        rows = batch.q_row[batch.opt_qidx]
        reference, _ = a.model.cross(options, states[rows], states[rows],
                                     key_padding_mask=~batch.state_mask[rows].bool(), need_weights=False)
        optimized = a.model._cross_attention(options, states, batch)
    torch.testing.assert_close(reference, optimized, atol=2e-6, rtol=2e-5)


def test_separate_questions_preserve_late_instruction_tokens():
    q1 = {"q": {"type": "choice", "instructions": "word " * 40 + "alpha", "criteria": ["a", "b"]}}
    q2 = {"q": {"type": "choice", "instructions": "word " * 40 + "beta", "criteria": ["a", "b"]}}
    a = LeafAnt.build({**CFG, "separate_question_encoding": True})
    batch = encode_batch(a.tokenizer, ["x", "x"], [normalize_questions(q1), normalize_questions(q2)],
                         max_opt_len=16, separate_questions=True)
    assert not torch.equal(batch.question_ids[0], batch.question_ids[1])
    # The options have no repeated copy of the long question.
    assert torch.equal(batch.opt_ids[0], batch.opt_ids[2])
    with torch.no_grad():
        assert torch.isfinite(a.model(batch)["logits"]).all()


def test_all_batch_tensors_move_device():
    a = agent()
    batch = encode_batch(a.tokenizer, ["x"], [normalize_questions(Q)], separate_questions=True)
    batch.decision_target = torch.tensor([0])
    batch.to("meta")
    for name in ["q_k", "qtype", "state_ids", "opt_ids", "question_ids", "question_mask", "decision_target"]:
        assert getattr(batch, name).device.type == "meta"


def test_rps_is_zero_for_perfect_ordinal_prediction():
    mask, target = torch.ones(1, 3, dtype=torch.bool), torch.tensor([2.])
    assert float(rps_loss(torch.tensor([[0., 0., 1.]]), target, mask)) == 0
    assert float(rps_loss(torch.tensor([[1., 0., 0.]]), target, mask)) > 0


def test_extraction_rejects_fabricated_candidates_and_preserves_offsets():
    a = agent()
    with pytest.raises(ValueError, match="exact span"):
        answer_excerpt(a, "Alpha. Beta.", {"candidates": [("FAKE", 0, 4), ("OTHER", 5, 10)]})
    state = "  First sentence.  Second sentence.  "
    for text, start, end in sentence_spans(state):
        assert state[start:end] == text


def test_duplicate_numbers_and_missing_requested_fact():
    a = agent()
    assert answer_number(a, "7 old and 7 new", {})["offsets"] == [0, 10]
    result = answer_number(a, "We have 7 reward points.", {"instructions": "What is the refund amount?"})
    assert result["abstained"] and result["number"] is None


def test_error_metrics_reward_correct_ranking_and_keep_language():
    metrics = selective_metrics([.9, .8, .2, .1], [1, 1, 0, 0])
    assert metrics["auroc_error"] == 1
    assert metrics["auprc_error"] == 1
    a = agent()
    rows = [{"state": s, "questions": Q, "expected": {"q": "a"}, "language": lang}
            for s, lang in [("hello", "en"), ("bonjour", "fr")]]
    assert by_language(collect_predictions(a, rows))["languages"] == 2


def test_option_permutation_handles_different_widths():
    qs = normalize_questions({"small": {"type": "choice", "criteria": ["a", "b"]},
                              "large": {"type": "choice", "criteria": ["x", "y", "z"]}})
    targets, levels = slot_target_from({"small": "a", "large": "z"}, qs)
    result = _permute_item({"questions": qs, "slot_target": targets, "level_target": levels}, random.Random(0))
    for i, q in enumerate(result["questions"]):
        assert q["labels"][int(result["slot_target"][i].argmax())] == ["a", "z"][i]


def test_proportional_epoch_covers_all_items_and_bounds_options():
    rows = [{"task": "a" if i < 20 else "b",
             "questions": [{"options": ["x"] * (77 if i % 2 else 2)}]} for i in range(25)]
    cfg = MultiTaskConfig(batch_size=4, max_batch_options=80)
    batches = _make_batches(rows, cfg, random.Random(5))
    assert sorted(i for b in batches for i in b) == list(range(len(rows)))
    assert all(sum(len(rows[i]["questions"][0]["options"]) for i in b) <= 80 for b in batches)


def test_split_keeps_duplicate_states_out_of_other_splits():
    rows = [{"state": str(i // 2), "task": str(i % 3)} for i in range(90)]
    sets = [{r["state"] for r in group} for group in split_training_rows(rows, MultiTaskConfig())]
    assert sets[0] and sets[1] and sets[2]
    assert not sets[0] & sets[1] and not sets[0] & sets[2] and not sets[1] & sets[2]


def test_rng_and_restricted_resume_roundtrip(tmp_path):
    rng = random.Random(8)
    state = rng_state(rng)
    expected = [rng.random(), random.random(), float(np.random.rand()), float(torch.rand(()))]
    restore_rng(state, rng)
    actual = [rng.random(), random.random(), float(np.random.rand()), float(torch.rand(()))]
    assert expected == actual
    atomic_save({"format": RESUME_FORMAT, "signature": "abc", "rng": state}, tmp_path / "last.ckpt")
    assert load_resume(tmp_path, "abc")["signature"] == "abc"
    with pytest.raises(ValueError, match="configuration changed"):
        load_resume(tmp_path, "wrong")


def test_t4_amp_uses_fp16_and_bf16_is_rejected():
    with patch("torch.cuda.is_bf16_supported", return_value=False):
        assert resolve_amp("auto", "cuda:0") == "fp16"
        with pytest.raises(ValueError, match="does not support"):
            resolve_amp("bf16", "cuda:0")
    assert resolve_amp("auto", "cpu") == "none"


def test_hf_checkpoint_is_self_contained_without_hub(tmp_path):
    pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from leafant.model import LeafAntModel
    from leafant.tokenizer import HFTokenizerAdapter
    cfg = {**CFG, "tokenizer": {"kind": "hf", "name": "unavailable-test-model"},
           "tower": {"kind": "hf", "name": "unavailable-test-model", "d_model": 32, "max_len": 64}}
    encoder_config = {"model_type": "bert", "vocab_size": 8, "hidden_size": 32,
                      "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 64,
                      "max_position_embeddings": 64}
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "a": 4, "b": 5, "x": 6, "q": 7},
        unk_token="[UNK]"))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    a = LeafAnt(LeafAntModel(cfg, encoder_config), HFTokenizerAdapter(raw), cfg)
    a.save(str(tmp_path))
    with patch("transformers.AutoModel.from_pretrained", side_effect=AssertionError("network")), \
         patch("transformers.AutoConfig.from_pretrained", side_effect=AssertionError("network")):
        b = LeafAnt.load(str(tmp_path))
    assert a.predict("x", Q)["answers"] == b.predict("x", Q)["answers"]


def test_paired_comparison_counts_failures_and_cannot_claim_missing_suites(tmp_path):
    rows = [{"state": str(i), "questions": Q, "expected": {"q": "a"}} for i in range(30)]
    for name, ok in [("candidate", True), ("baseline", False)]:
        directory = tmp_path / name
        (directory / "raw_predictions").mkdir(parents=True)
        report = {"model": name, "suites": {"one": {"suite_sha256": suite_hash(rows), "errors": 0 if ok else 30}},
                  "unavailable": {"required_task": "not fetched"}}
        (directory / "report.json").write_text(json.dumps(report), encoding="utf-8")
        write_jsonl(directory / "raw_predictions" / "one.jsonl",
                    [{"row_index": i, "qid": "q", "correct": ok} for i in range(30)])
    compared = compare_reports(tmp_path / "candidate", tmp_path / "baseline", tmp_path / "comparison.json", repeats=20)
    assert compared["suites"]["one"]["verdict"] == "win"
    assert compared["suites"]["one"]["baseline_errors"] == 30
    assert not compared["wins_every_evaluated_suite"]


def test_paired_comparison_excludes_both_models_and_recounts_errors(tmp_path):
    for name in ("candidate", "baseline"):
        directory = tmp_path / name
        (directory / "raw_predictions").mkdir(parents=True)
        report = {"model": name, "suites": {"test": {"suite_sha256": "same", "errors": int(name == "baseline")}}}
        (directory / "report.json").write_text(json.dumps(report), encoding="utf-8")
        predictions = [{"row_index": 0, "qid": qid, "correct": name == "candidate",
                        "error": "failure" if name == "baseline" else None} for qid in ("one", "two")]
        predictions.append({"row_index": 1, "qid": "one", "correct": True})
        write_jsonl(directory / "raw_predictions/test.jsonl", predictions)
    args = (tmp_path / "candidate", tmp_path / "baseline", tmp_path / "filtered.json")
    report = compare_reports(*args, repeats=20, excluded_rows={"test": [0]})
    suite = report["suites"]["test"]
    assert suite["excluded_rows"] == [0]
    assert suite["quality_comparable"] and suite["baseline_errors"] == 0
    assert suite["accuracy_delta"] == 0
    with pytest.raises(ValueError, match="excluded row is missing"):
        compare_reports(*args, repeats=20, excluded_rows={"test": [2]})


def test_http_adapter_checks_auth_and_declines_before_client_can_act():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from leafant.serve import create_app
    a = agent()
    a.atmap = {"choice:2": .95}
    with patch.object(a, "_forward", fixed), TestClient(create_app(a, api_key="unit-test")) as client:
        request = {"state": "x", "questions": Q}
        assert client.post("/v1/systemone", json=request).status_code == 401
        response = client.post("/v1/systemone", json=request, headers={"authorization": "Bearer unit-test"})
        assert response.status_code == 422
        assert response.json()["detail"]["answers"]["q"]["decision"] is None
        assert client.get("/health").json()["ready"]


def test_threshold_ties_do_not_accept_only_correct_members_of_tie():
    records = [{"qtype": 0, "k": 2, "logits": [2., 0.], "mask": [True, True],
                "target": [1., 0.] if i < 20 else [0., 1.]} for i in range(100)]
    assert fit_abstention_thresholds(records, {"choice:2": 1.0})["choice:2"] > 1


def test_constant_error_score_has_base_rate_average_precision():
    assert selective_metrics([.5, .5, .5, .5], [1, 1, 0, 0])["auprc_error"] == .5

def test_cloud_data_preparation_uses_explicit_language_splits_and_removes_overlap(tmp_path):
    import importlib.util
    from pathlib import Path
    script = Path(__file__).resolve().parents[1] / "scripts/train_cloud.py"
    spec = importlib.util.spec_from_file_location("test_cloud_preparation", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    def mapper(name, split, limit=None, **kwargs):
        calls.append((name, split, limit, kwargs))
        states = [kwargs["lang"] + ".train", "overlap"] if split == "train" else ["overlap"]
        return [{"state": state, "questions": Q, "expected": {"q": "a"}, "task": name} for state in states]
    cfg = {"run": {"seed": 42}, "data": {"datasets": ["xnli"], "languages": ["en", "hi"],
            "per_language_train": 2, "per_task_train": 2, "synthetic_rows": 0}}
    with patch.object(module, "mapped", mapper):
        rows, manifest = module.prepare_data(cfg, tmp_path)
    assert len(rows) == 2
    assert manifest["removed_overlap_or_duplicates"] == 2
    assert all(row["state"] != "overlap" for row in rows)
    assert calls == [("xnli", "train", 2, {"lang": "en"}), ("xnli", "test", None, {"lang": "en"}),
                     ("xnli", "train", 2, {"lang": "hi"}), ("xnli", "test", None, {"lang": "hi"})]


def test_hf_padding_is_taken_from_tokenizer():
    tokenizers = pytest.importorskip("tokenizers")
    from leafant.tokenizer import HFTokenizerAdapter
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5, "x": 6, "q": 7},
        unk_token="<unk>"))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = HFTokenizerAdapter(raw)
    batch = encode_batch(tokenizer, ["a b", "x"], [normalize_questions(Q)] * 2, separate_questions=True)
    assert batch.state_ids[1, -1].item() == 1
    assert tokenizer.specials["cls"] == 0


def test_tied_model_weights_share_cpu_checkpoint_storage():
    from leafant.checkpoint import cpu_model_state
    a = agent()
    values = cpu_model_state(a.model)
    assert values["state_tower.embed.weight"].data_ptr() == values["opt_tower.embed.weight"].data_ptr()

def test_soft_ordinal_targets_have_zero_rps_at_the_target_distribution():
    probabilities = torch.tensor([[.1, .2, .7]])
    mask = torch.ones(1, 3, dtype=torch.bool)
    assert float(rps_loss(probabilities, torch.tensor([2.]), mask, probabilities)) == 0
    questions = normalize_questions({"q": {"type": "score", "criteria": ["low", "medium", "high"]}})
    targets, _ = slot_target_from({"q": 2}, questions, gold_probs={"q": {"0": .1, "1": .2, "2": .7}})
    torch.testing.assert_close(targets, probabilities)


def test_ordinal_logits_loss_is_finite_at_extreme_values():
    from leafant.losses import coral_loss
    logits = torch.tensor([[-1000., 1000., 0.]])
    assert torch.isfinite(coral_loss(logits, torch.tensor([1.]), torch.ones(1, 3, dtype=torch.bool)))


def test_http_adapter_explicitly_rejects_screenshot_inputs():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from leafant.serve import create_app
    with TestClient(create_app(agent())) as client:
        response = client.post("/v1/systemone", json={"state": {"viewport_screenshot": {}}, "questions": Q})
    assert response.status_code == 422

def test_score_selection_and_accuracy_use_same_expected_value_for_all_models():
    from leafant.evals import metrics_from_predictions
    a = agent()
    q = {"q": {"type": "score", "criteria": ["0", "1", "2", "3", "4"]}}
    def distribution(states, norm):
        return SimpleNamespace(q_k=torch.tensor([5]), qtype=torch.tensor([1])), {}, np.array([[.4, 0, 0, .3, .3]]), np.array([.3])
    with patch.object(a, "_forward", distribution):
        result = a.predict("x", q)["answers"]["q"]
        predictions = collect_predictions(a, [{"state": "x", "questions": q, "expected": {"q": 2}}])
        projected = a.decide("x", {"q": {"type": "integer", "minimum": 10, "maximum": 14}})
    assert result["level"] == 0
    assert result["rounded_score"] == 2 and result["decision"] == 2
    assert result["answer_confidence"] == 0
    assert projected["values"]["q"] == 12
    metrics = metrics_from_predictions(predictions)["score"]
    assert metrics["accuracy"] == 1 and metrics["mode_accuracy"] == 0



def test_benchmarks_require_ground_truth_instead_of_treating_missing_bool_as_false():
    from leafant.competition import require_ground_truth
    with pytest.raises(ValueError, match="missing expected"):
        require_ground_truth([{"state": "x", "questions": {"q": {"type": "noul"}},
                               "gold": {"q": {"false": 1.0}}}], "suite")


def test_training_data_fingerprint_preserves_state_and_option_order():
    from leafant.checkpoint import fingerprint
    first = {"state": {"first": "a", "second": "b"}, "questions": Q}
    second = {"state": {"second": "b", "first": "a"}, "questions": Q}
    assert fingerprint(first, sort_keys=False) != fingerprint(second, sort_keys=False)


def test_calibration_batches_respect_option_budget_without_training():
    a = agent()
    seen = []
    def forward(states, normalized):
        questions = [q for row in normalized for q in row]
        ks = [len(q["options"]) for q in questions]
        seen.append(sum(ks))
        width = max(ks)
        return SimpleNamespace(q_k=torch.tensor(ks), qtype=torch.zeros(len(ks), dtype=torch.long)), {
            "logits": torch.zeros(len(ks), width)}, np.array([[1 / k] * k for k in ks]), np.zeros(len(ks))
    rows = [{"state": str(i), "questions": {"q": {"type": "choice",
                    "criteria": {str(j): None for j in range(64)}}}, "expected": {"q": "0"}}
            for i in range(8)]
    with patch.object(a, "_forward", forward):
        records = a.calibration_records(rows, batch_size=4, max_batch_options=100)
    assert len(records) == len(rows)
    assert all(options <= 100 for options in seen)


def test_legacy_numeric_checkpoint_metadata_stays_restricted(tmp_path):
    from leafant.checkpoint import load_model_payload
    a = agent()
    a.calibration = {"temperature": {"choice:2": np.float64(1.2)}}
    a.save(str(tmp_path))
    payload = torch.load(tmp_path / "model.pt", weights_only=True)
    assert type(payload["calibration"]["temperature"]["choice:2"]) is float
    payload["calibration"]["temperature"]["choice:2"] = np.float64(1.5)
    torch.save(payload, tmp_path / "legacy.pt")
    restored = load_model_payload(tmp_path / "legacy.pt")
    assert type(restored["calibration"]["temperature"]["choice:2"]) is float
    assert LeafAnt.load(str(tmp_path / "legacy.pt")).tmap["choice:2"] == 1.5


def test_numeric_compatibility_does_not_allow_arbitrary_pickle_globals(tmp_path):
    import pickle
    from leafant.checkpoint import load_model_payload
    payload = {"numeric": np.float64(1.0), "forbidden": eval}
    torch.save(payload, tmp_path / "foreign.pt")
    with pytest.raises(pickle.UnpicklingError):
        load_model_payload(tmp_path / "foreign.pt")


def test_missing_baseline_primitives_count_as_errors_instead_of_default_yes():
    from leafant.compare_laya import _normalize_pred
    row = {"state": "x", "questions": {"choice": {"type": "choice"},
           "bool": {"type": "noul"}, "level": {"type": "score"}},
           "expected": {"choice": "a", "bool": True, "level": 0}}
    for answers in [{}, {qid: {"confidence": .99} for qid in row["questions"]}]:
        predictions = _normalize_pred({"ok": True, "answers": answers}, row)
        assert len(predictions) == 3
        assert all(not prediction["correct"] and prediction["error"] for prediction in predictions)


def test_prediction_collection_rejects_missing_rows_or_answers():
    a = agent()
    row = {"state": "x", "questions": Q, "expected": {"q": "a"}}
    for predictions in [[], [{"answers": {}}], [{"answers": {"q": {"confidence": .9}}}]]:
        with patch.object(a, "predict_batch", return_value=predictions):
            with pytest.raises(ValueError, match="number of rows|omitted"):
                collect_predictions(a, [row])


def test_competition_counts_incomplete_baseline_response_in_denominator(tmp_path):
    import sys
    from leafant.competition import evaluate
    suite_dir = tmp_path / "suites"
    suite_dir.mkdir()
    rows = [{"state": "x", "questions": {"q": {"type": "noul"}}, "expected": {"q": True}}]
    write_jsonl(suite_dir / "one.jsonl", rows)
    (suite_dir / "manifest.json").write_text(json.dumps({"suites": {
        "one": {"rows": 1, "sha256": suite_hash(rows)}}}), encoding="utf-8")
    fake = SimpleNamespace(predict=lambda state, questions: {"answers": {}})
    with patch.dict(sys.modules, {"laya": SimpleNamespace(load=lambda *args, **kwargs: fake)}):
        report = evaluate("laya", "fake", suite_dir, tmp_path / "evaluation")
    assert report["suites"]["one"]["errors"] == 1
    assert report["suites"]["one"]["n"] == 1
    assert report["suites"]["one"]["overall"]["accuracy"] == 0.0


def test_massive_sampling_preserves_full_option_vocabulary():
    datasets = pytest.importorskip("datasets")
    from leafant.datasets import map_massive
    source = datasets.Dataset.from_dict({"text": [f"utterance {i}" for i in range(60)],
                                        "label_text": [f"intent_{i}" for i in range(60)]})
    with patch("datasets.load_dataset", return_value=source):
        full = list(map_massive(lang="en", limit=3))
        shortlist = list(map_massive(lang="en", limit=3, options=20))
    assert len(full) == len(shortlist) == 3
    assert all(len(row["questions"]["label"]["criteria"]) == 60 for row in full)
    assert all(len(row["questions"]["label"]["criteria"]) == 20 for row in shortlist)
    assert all(row["expected"]["label"] in row["questions"]["label"]["criteria"]
               for row in full + shortlist)


def test_multilingual_holdout_splits_retain_each_language_and_disjoint_states():
    rows = [{"state": f"{lang}.{i}", "language": lang, "task": "massive"}
            for lang in ["en", "am"] for i in range(40)]
    groups = split_training_rows(rows, MultiTaskConfig())
    assert all({row["language"] for row in group} == {"en", "am"} for group in groups)
    states = [{row["state"] for row in group} for group in groups]
    assert not states[0] & states[1] and not states[0] & states[2] and not states[1] & states[2]


def test_validation_reports_weak_language_without_dilution_by_larger_language():
    from leafant.multitask import _validation_slices, _validation_metrics
    rows = [{"state": f"{lang}.{i}", "language": lang, "task": "massive", "questions": Q,
             "expected": {"q": "a"}} for lang, count in [("en", 200), ("am", 4)] for i in range(count)]
    slices = _validation_slices(rows, MultiTaskConfig(val_max_per_task=10))
    assert {key: len(values) for key, values in slices.items()} == {("massive", "en"): 10, ("massive", "am"): 4}
    a = agent()
    def predictions(states, questions, batch_size):
        return [{"answers": {"q": {"choice": "a" if state.startswith("en") else "b",
                "answer_confidence": .9, "probabilities": {"a": .9, "b": .1}}}} for state in states]
    with patch.object(a, "predict_batch", side_effect=predictions):
        tasks, languages = _validation_metrics(a, slices)
    assert tasks == {"massive": .5}
    assert languages == {"massive": {"en": 1., "am": 0.}}


def test_soft_benchmark_and_gold_mean_survive_modal_label_difference():
    from leafant.evals import metrics_from_predictions
    p = {"qid": "q", "qtype": "score", "correct": False, "confidence": .35, "abstain": 0.,
         "expected": 0, "gold_score": .9, "gold_probs": {"0": .4, "1": .35, "2": .2, "3": .05},
         "probs": {"0": .4, "1": .35, "2": .2, "3": .05}, "answer": {"score": .9}}
    report = metrics_from_predictions([p])
    assert report["score"]["accuracy"] == 0
    assert report["score"]["mode_accuracy"] == 1 and report["score"]["mae"] == 0
    assert report["soft_benchmark"]["complete"]
    assert report["soft_benchmark"]["kl_from_gold"] == pytest.approx(0., abs=1e-12)
    assert report["soft_benchmark"]["brier"] == pytest.approx(0., abs=1e-12)
    assert report["soft_benchmark"]["ece"] == pytest.approx(.6)


def test_soft_benchmark_keeps_failed_question_and_refuses_partial_quality_scores():
    from leafant.evals import metrics_from_predictions
    p = {"qid": "q", "qtype": "choice", "correct": True, "confidence": .7, "abstain": 0.,
         "expected": "a", "gold_probs": {"a": .7, "b": .3}, "probs": {"a": .7, "b": .3},
         "answer": {"choice": "a"}}
    failed = {**p, "probs": {}, "answer": {}, "correct": False, "error": "missing answer"}
    report = metrics_from_predictions([p, failed])["soft_benchmark"]
    assert report["n"] == 2 and report["accuracy"] == .5
    assert not report["complete"] and report["missing_distributions"] == 1
    assert report["kl_from_gold"] is None and report["brier"] is None


def test_typed_mapper_keeps_continuous_gold_score_and_modal_label():
    pytest.importorskip("datasets")
    from leafant.datasets import map_typed_decisions
    source = [{"state": '{"value": 1}', "workflow": "example",
               "questions": json.dumps({"q": {"type": "score", "criteria": ["0", "1", "2", "3"]}}),
               "gold": json.dumps({"q": {"label": "0", "score": .9,
                                    "probabilities": {"0": .4, "1": .35, "2": .2, "3": .05}}})}]
    with patch("datasets.load_dataset", return_value=source):
        row = next(map_typed_decisions(limit=None))
    assert row["expected"]["q"] == .9 and row["gold_scores"]["q"] == .9
    assert row["gold_labels"]["q"] == "0"
    assert row["gold"]["q"]["0"] == .4


def test_paired_comparison_selects_mode_accuracy_and_rejects_old_raw_results(tmp_path):
    for name, correct, mode in [("candidate", False, True), ("baseline", True, False)]:
        directory = tmp_path / name
        (directory / "raw_predictions").mkdir(parents=True)
        (directory / "report.json").write_text(json.dumps({"model": name,
            "suites": {"one": {"suite_sha256": "same", "errors": 0}}}), encoding="utf-8")
        write_jsonl(directory / "raw_predictions/one.jsonl",
                    [{"row_index": i, "qid": "q", "correct": correct, "mode_correct": mode} for i in range(30)])
    ordinary = compare_reports(tmp_path / "candidate", tmp_path / "baseline", tmp_path / "ordinary.json", repeats=20)
    modal = compare_reports(tmp_path / "candidate", tmp_path / "baseline", tmp_path / "modal.json",
                            repeats=20, metric="mode_accuracy")
    assert ordinary["suites"]["one"]["verdict"] == "loss"
    assert modal["suites"]["one"]["verdict"] == "win" and modal["metric"] == "mode_accuracy"
    write_jsonl(tmp_path / "baseline/raw_predictions/one.jsonl",
                [{"row_index": i, "qid": "q", "correct": True} for i in range(30)])
    with pytest.raises(ValueError, match="re-evaluate"):
        compare_reports(tmp_path / "candidate", tmp_path / "baseline", tmp_path / "old.json", metric="mode_accuracy")


def test_error_targets_preserve_explicit_labels_and_served_score_mean():
    from leafant.format import decision_target_from
    from leafant.model import correctness
    qs = normalize_questions({"choice": {"type": "choice", "criteria": ["a", "b"]},
                              "yes": {"type": "noul"}, "no": {"type": "noul"},
                              "score": {"type": "score", "criteria": ["0", "1", "2", "3"]}})
    expected = {"choice": "b", "yes": True, "no": False, "score": .9}
    gold = {"choice": {"a": .5, "b": .5}, "yes": {"false": .5, "true": .5},
            "no": {"false": .5, "true": .5}, "score": {"0": .4, "1": .35, "2": .2, "3": .05}}
    slot, level = slot_target_from(expected, qs, gold_probs=gold)
    targets = decision_target_from(expected, qs, slot)
    batch = SimpleNamespace(qtype=torch.tensor([q["qtype"] for q in qs]), slot_target=slot,
                            level_target=level, decision_target=targets)
    assert correctness(slot, batch, {}).tolist() == [False, True, False, True]
    item = {"questions": qs, "slot_target": slot, "level_target": level, "decision_target": targets}
    permuted = _permute_item(item, SimpleNamespace(shuffle=lambda order: order.reverse()))
    assert permuted["questions"][0]["labels"][int(permuted["decision_target"][0])] == "b"
    assert qs[0]["labels"][int(targets[0])] == "b"


def test_calibration_keeps_soft_gold_and_compares_actual_served_decision():
    a = agent()
    q = {"q": {"type": "score", "criteria": ["0", "1", "2", "3"]}}
    probabilities = np.array([[.4, .35, .2, .05]])
    def forward(states, norm):
        return SimpleNamespace(q_k=torch.tensor([4]), qtype=torch.tensor([1])), {
            "logits": torch.tensor(np.log(probabilities))}, probabilities, np.array([.1])
    row = {"state": "x", "questions": q, "expected": {"q": .9},
           "gold": {"q": {"0": .4, "1": .35, "2": .2, "3": .05}}}
    with patch.object(a, "_forward", forward):
        record = a.calibration_records([row])[0]
    assert record["target"] == pytest.approx([.4, .35, .2, .05])
    assert record["target_decision"] == 1
    cutoff = fit_abstention_thresholds([record] * 100, {"score:3-5": 1.}, target_error=0.)
    assert cutoff["score:3-5"] == pytest.approx(.35)


def test_cloud_cached_data_refuses_old_mapping_before_any_training(tmp_path):
    import importlib.util
    from pathlib import Path
    pytest.importorskip("yaml")
    script = Path(__file__).resolve().parents[1] / "scripts/train_cloud.py"
    spec = importlib.util.spec_from_file_location("cloud_cached_mapping_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    configuration = {"data": {"datasets": []}}
    config_file = tmp_path / "config.yaml"
    config_file.write_text(json.dumps(configuration), encoding="utf-8")
    output = tmp_path / "run"
    (output / "data").mkdir(parents=True)
    (output / "data/data_manifest.json").write_text(json.dumps({
        "config_sha256": module.fingerprint(configuration["data"]), "mapper_sha256": "old-mapping"}), encoding="utf-8")
    with pytest.raises(ValueError, match="data mapper changed"):
        module.main(["--config", str(config_file), "--out", str(output), "--prepare-only"])


def test_majority_reference_uses_matching_ordinal_decision_rule():
    from leafant.benchmarks import majority_baseline
    distributions = [[.4, .35, .2, .05], [.45, .2, .2, .15], [.4, 0., .3, .3], [.35, 0., .31, .34]]
    rows = [{"questions": {"q": {"type": "score"}},
             "expected": {"q": sum(index * value for index, value in enumerate(p))},
             "gold": {"q": {str(index): value for index, value in enumerate(p)}}} for p in distributions]
    assert majority_baseline(rows) == .5
    assert majority_baseline(rows, metric="mode_accuracy") == 1.
