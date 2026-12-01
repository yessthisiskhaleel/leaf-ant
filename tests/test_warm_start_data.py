"""Data-only regressions. No checkpoint weights are loaded or model trained."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from leafant.checkpoint import fingerprint
from leafant.data import write_jsonl
from leafant.format import serialize_state
from leafant.model import cloud_model_config
from leafant.multitask import split_training_rows
from leafant.warm_start import (_split_config, make_warm_start_splits, prepare_warm_start,
                               read_warm_start_splits)


def configuration():
    return yaml.safe_load((Path(__file__).resolve().parents[1] / "colab/config.yaml").read_text(encoding="utf-8-sig"))


def rows(start=0, stop=120):
    return [{"state": f"training utterance {i}", "questions": {
        "intent": {"type": "choice", "criteria": {"alpha": None, "beta": None}}},
        "expected": {"intent": "alpha" if i % 2 else "beta"},
        "task": "banking77", "language": "en"} for i in range(start, stop)]


def cloud_entrypoint():
    path = Path(__file__).resolve().parents[1] / "scripts/train_cloud.py"
    spec = importlib.util.spec_from_file_location("cloud_data_checks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def base_run(path, config):
    prior = rows()
    splits = split_training_rows(prior, _split_config(config))
    manifest = {"rows": len(prior), "sha256": fingerprint(prior, sort_keys=False),
                "config_sha256": fingerprint(config["data"]), "unavailable": {}}
    (path / "data").mkdir(parents=True)
    (path / "checkpoint").mkdir()
    write_jsonl(path / "data/train.jsonl", prior)
    (path / "training_summary.json").write_text(json.dumps({"history": {
        "training_complete": True, "steps": 3999,
        **dict(zip(["n_train", "n_val", "n_calib"], map(len, splits)))}, "data_manifest": manifest}))
    (path / "experiment_config.json").write_text(json.dumps(config))
    (path / "checkpoint/config.json").write_text(json.dumps({"config": cloud_model_config(config)}))
    (path / "checkpoint/model.pt").write_bytes(b"metadata test; not a checkpoint")
    return prior


def test_task_caps_and_language_aliases_match_the_prepared_mix():
    config = configuration()
    config["data"].update(datasets=["boolq", "xnli", "massive"], languages=["en", "zh-CN"],
                          per_dataset_train={"boolq": 9000, "xnli": 1500})
    sources = list(cloud_entrypoint().data_sources(config))
    assert [(name, language, limit) for name, language, limit, _ in sources] == [
        ("boolq", "en", 9000), ("xnli", "en", 1500), ("xnli", "zh", 1500),
        ("massive", "en", 300), ("massive", "zh-CN", 300)]


@pytest.mark.parametrize("overrides", [{"unknown": 500}, {"boolq": True}, {"boolq": 0}, {"boolq": 1.5}, []])
def test_invalid_caps_fail_before_data_download(overrides):
    config = configuration()
    config["data"]["per_dataset_train"] = overrides
    with pytest.raises(ValueError):
        list(cloud_entrypoint().data_sources(config))


def test_prior_training_and_calibration_never_enter_validation():
    config = configuration()
    prior = rows()
    expanded = prior + rows(120, 360)
    old_train, old_val, old_cal = split_training_rows(prior, _split_config(config))
    training, validation, calibration = make_warm_start_splits(expanded, prior, config, config)
    state_sets = [{serialize_state(row["state"]) for row in part} for part in [training, validation, calibration]]
    assert not state_sets[0] & state_sets[1] and not state_sets[0] & state_sets[2]
    assert not state_sets[1] & state_sets[2]
    for old, new in zip([old_train, old_val, old_cal], state_sets):
        assert {serialize_state(row["state"]) for row in old} <= new
    assert len(validation) > len(old_val) and len(calibration) > len(old_cal)


def test_changed_original_labels_are_rejected():
    config = configuration()
    prior = rows()
    expanded = copy.deepcopy(prior) + rows(120, 180)
    expanded[0]["expected"]["intent"] = "alpha"
    with pytest.raises(ValueError, match="source or label drift"):
        make_warm_start_splits(expanded, prior, config, config)


def test_warm_start_does_not_accept_an_incomplete_base(tmp_path):
    (tmp_path / "training_summary.json").write_text(json.dumps({"history": {"training_complete": False}}))
    with pytest.raises(ValueError, match="completed original"):
        prepare_warm_start(tmp_path, rows(), configuration(), tmp_path.parent / "stage-two")


def test_saved_splits_are_verified_on_resume_and_cannot_be_replaced(tmp_path):
    config = configuration()
    base, out = tmp_path / "base", tmp_path / "new"
    prior = base_run(base, config)
    expanded = prior + rows(120, 360)
    first = prepare_warm_start(base, expanded, config, out)
    resumed = read_warm_start_splits(out, expanded, config)
    assert first == resumed
    assert first[3]["base_optimizer_steps"] == 3999
    assert first[3]["optimizer_reset"] is True
    write_jsonl(out / "warm_validation.jsonl", rows(400, 410))
    with pytest.raises(ValueError, match="validation split changed"):
        read_warm_start_splits(out, expanded, config)
    with pytest.raises(ValueError, match="validation split changed"):
        prepare_warm_start(base, expanded, config, out)


def test_wrong_original_split_config_and_architecture_are_rejected(tmp_path):
    config = configuration()
    base, out = tmp_path / "base", tmp_path / "new"
    prior = base_run(base, config)
    changed = copy.deepcopy(config)
    changed["model"]["set_layers"] = 2
    with pytest.raises(ValueError, match="architecture differs"):
        prepare_warm_start(base, prior, changed, out)
    original = copy.deepcopy(config)
    original["training"]["calib_frac"] = .2
    (base / "experiment_config.json").write_text(json.dumps(original))
    with pytest.raises(ValueError, match="training counts"):
        prepare_warm_start(base, prior, config, out)


def test_existing_training_requires_resume_and_original_weights_are_preserved(tmp_path):
    config = configuration()
    base, out = tmp_path / "base", tmp_path / "new"
    prior = base_run(base, config)
    (out / "checkpoint").mkdir(parents=True)
    (out / "checkpoint/model.pt").write_bytes(b"new experiment already started")
    with pytest.raises(ValueError, match="already trained"):
        prepare_warm_start(base, prior, config, out)
    assert (base / "checkpoint/model.pt").read_bytes() == b"metadata test; not a checkpoint"


def completed_explicit_base(path, config, prior, splits, record):
    (path / "data").mkdir()
    (path / "checkpoint").mkdir()
    write_jsonl(path / "data/train.jsonl", prior)
    manifest = {"rows": len(prior), "sha256": fingerprint(prior, sort_keys=False),
                "config_sha256": fingerprint(config["data"]), "unavailable": {}}
    (path / "training_summary.json").write_text(json.dumps({"history": {
        "training_complete": True, "steps": 2125,
        **dict(zip(["n_train", "n_val", "n_calib"], map(len, splits)))},
        "data_manifest": manifest, "warm_start": record}))
    (path / "experiment_config.json").write_text(json.dumps(config))
    (path / "checkpoint/config.json").write_text(json.dumps({"config": cloud_model_config(config)}))
    (path / "checkpoint/model.pt").write_bytes(b"explicit metadata test; not a checkpoint")


def test_repeated_warm_start_preserves_actual_saved_partitions(tmp_path):
    config = configuration()
    original, first, second = tmp_path / "original", tmp_path / "first", tmp_path / "second"
    base_run(original, config)
    expanded = rows(0, 360)
    first_splits = prepare_warm_start(original, expanded, config, first)
    completed_explicit_base(first, config, expanded, first_splits[:3], first_splits[3])
    # Explicit combined partitions differ from a fresh split of the same data.
    standard = split_training_rows(expanded, _split_config(config))
    assert list(map(len, standard)) != list(map(len, first_splits[:3]))
    next_config = copy.deepcopy(config)
    next_config["training"]["lr"] *= .5
    next_splits = prepare_warm_start(first, rows(0, 600), next_config, second)
    for previous, current in zip(first_splits[:3], next_splits[:3]):
        assert {serialize_state(row["state"]) for row in previous} <= {
            serialize_state(row["state"]) for row in current}
    assert next_splits[3]["base_explicit_splits_sha256"] == fingerprint(first_splits[3])
    assert next_splits[3]["base_optimizer_steps"] == 2125


def test_missing_explicit_base_partitions_cannot_be_silently_reconstructed(tmp_path):
    config = configuration()
    original, first = tmp_path / "original", tmp_path / "first"
    base_run(original, config)
    expanded = rows(0, 360)
    splits = prepare_warm_start(original, expanded, config, first)
    completed_explicit_base(first, config, expanded, splits[:3], splits[3])
    (first / "warm_start_splits.json").unlink()
    with pytest.raises(ValueError, match="cannot be reconstructed"):
        prepare_warm_start(first, rows(0, 600), config, tmp_path / "second")


def test_consistently_hashed_partitions_still_cannot_overlap(tmp_path):
    config = configuration()
    original, out = tmp_path / "original", tmp_path / "first"
    base_run(original, config)
    expanded = rows(0, 360)
    training, _, calibration, record = prepare_warm_start(original, expanded, config, out)
    calibration[0] = training[0]
    write_jsonl(out / "warm_calibration.jsonl", calibration)
    record["splits"]["calibration"]["sha256"] = fingerprint(calibration, sort_keys=False)
    (out / "warm_start_splits.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="overlap"):
        read_warm_start_splits(out, expanded, config)


def test_unchanged_verified_tasks_reuse_data_and_changed_tasks_recheck_official_holdout(tmp_path, monkeypatch):
    module = cloud_entrypoint()
    config = configuration()
    config["data"].update(datasets=["banking77", "boolq"], synthetic_rows=0)
    prior = rows(0, 20)
    manifest = {"sha256": fingerprint(prior, sort_keys=False), "unavailable": {},
                "config_sha256": fingerprint(config["data"]), "mapper_sha256": module.data_mapper_fingerprint(),
                "datasets": {"banking77.en": {"train": 20, "official_holdout": 10},
                             "boolq.en": {"train": 0, "official_holdout": 10}}}
    expanded = copy.deepcopy(config)
    expanded["data"]["per_dataset_train"] = {"boolq": 9000}
    calls = []
    def mapped(name, split, limit, **kwargs):
        calls.append((name, split, limit))
        candidate = [{**row, "task": "boolq"} for row in rows(40, 60)]
        return candidate if split == "train" else [candidate[0]]
    monkeypatch.setattr(module, "mapped", mapped)
    prepared, result = module.prepare_data(expanded, tmp_path, reuse_data=(config, manifest, prior))
    assert calls == [("boolq", "train", 9000), ("boolq", "validation", None)]
    assert len([row for row in prepared if row["task"] == "banking77"]) == 20
    assert len([row for row in prepared if row["task"] == "boolq"]) == 19
    assert result["reused_original_data_sha256"] == manifest["sha256"]
