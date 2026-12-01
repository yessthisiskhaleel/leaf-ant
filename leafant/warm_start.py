"""Verified lineage and disjoint held-outs for a new cloud training experiment.

These helpers inspect data and checkpoint metadata; they never load model weights
or train a model. Original training/validation/calibration states stay in their
roles, and newly added rows receive separate held-outs before fitting.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .checkpoint import fingerprint
from .data import read_jsonl, write_jsonl
from .datasets import validate_rows
from .format import serialize_state
from .model import cloud_model_config
from .multitask import MultiTaskConfig, split_training_rows


SPLIT_FILES = {"training": "warm_train.jsonl", "validation": "warm_validation.jsonl",
               "calibration": "warm_calibration.jsonl"}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_config(config):
    return MultiTaskConfig(**config["training"], seed=config["run"]["seed"], device="cpu",
                           max_state_len=config["data"]["max_state_len"],
                           max_opt_len=config["data"]["max_opt_len"])


def _identity(row):
    return fingerprint([serialize_state(row["state"]), row["questions"]])


def _validate_partitions(parts, source_rows):
    if len(parts) != 3 or any(not part for part in parts):
        raise ValueError("warm start requires nonempty disjoint training, validation and calibration")
    source = {_identity(row): fingerprint(row) for row in source_rows}
    for name, part in zip(SPLIT_FILES, parts):
        for row in part:
            if source.get(_identity(row)) != fingerprint(row):
                raise ValueError(f"saved {name} partition contains a changed or unknown source row")
    validate_rows(parts[0], "saved training", check_cross_split=parts[1:])
    validate_rows(parts[1], "saved validation", check_cross_split=[parts[2]])
    validate_rows(parts[2], "saved calibration")


def make_warm_start_splits(rows, prior_rows, prior_config, config, prior_splits=None):
    """Prevent prior training examples from becoming apparently unseen validation."""
    validate_rows(rows, "expanded data")
    validate_rows(prior_rows, "prior data")
    if prior_splits is None:
        prior_splits = split_training_rows(prior_rows, _split_config(prior_config))
    _validate_partitions(prior_splits, prior_rows)
    prior_training, prior_validation, prior_calibration = prior_splits
    prior_states = {serialize_state(row["state"]) for row in prior_rows}
    prior_training_states = {serialize_state(row["state"]) for row in prior_training}
    current = {_identity(row): fingerprint(row) for row in rows}
    for row in prior_rows:
        identity = _identity(row)
        if identity not in current:
            raise ValueError("expanded data must retain the original mapped rows for rehearsal and held-out integrity")
        if current[identity] != fingerprint(row):
            raise ValueError("an original mapped row changed; refusing source or label drift")
    added = [row for row in rows if serialize_state(row["state"]) not in prior_states]
    new_training, new_validation, new_calibration = split_training_rows(added, _split_config(config))
    training = [row for row in rows if serialize_state(row["state"]) in prior_training_states] + new_training
    validation = prior_validation + new_validation
    calibration = prior_calibration + new_calibration
    validate_rows(training, "warm training", check_cross_split=[validation, calibration])
    validate_rows(validation, "warm validation", check_cross_split=[calibration])
    if not training or not validation or not calibration:
        raise ValueError("warm start requires nonempty disjoint training, validation and calibration")
    return training, validation, calibration


def prepare_warm_start(base_run, rows, config, out, base_config_path=None):
    base_run, out = Path(base_run).resolve(), Path(out).resolve()
    if out == base_run or out.is_relative_to(base_run):
        raise ValueError("warm start requires a separate output directory")
    if (out / "checkpoint/model.pt").exists():
        raise ValueError("experiment has already trained; use --resume")
    summary = json.loads((base_run / "training_summary.json").read_text(encoding="utf-8"))
    if summary.get("history", {}).get("training_complete") is not True:
        raise ValueError("warm start requires a completed original training schedule")
    manifest = summary.get("data_manifest", {})
    if manifest.get("unavailable") or not manifest.get("sha256"):
        raise ValueError("warm start requires the complete original data manifest")
    if base_config_path:
        import yaml
        base_config = yaml.safe_load(Path(base_config_path).read_text(encoding="utf-8-sig"))
    else:
        original_config = base_run / "experiment_config.json"
        if not original_config.is_file():
            raise ValueError("original run needs --warm-start-config to verify and reconstruct its data splits")
        base_config = json.loads(original_config.read_text(encoding="utf-8"))
    if fingerprint(base_config["data"]) != manifest.get("config_sha256"):
        raise ValueError("original data configuration does not match the completed run")
    prior_rows = read_jsonl(base_run / "data/train.jsonl")
    if len(prior_rows) != manifest.get("rows") or fingerprint(prior_rows, sort_keys=False) != manifest["sha256"]:
        raise ValueError("original training data changed")
    base_splits_record = None
    if (base_run / "warm_start_splits.json").is_file():
        prior_splits, base_splits_record = read_warm_start_splits(base_run, prior_rows, base_config)[:3], \
            json.loads((base_run / "warm_start_splits.json").read_text(encoding="utf-8"))
        if summary.get("warm_start") != base_splits_record:
            raise ValueError("completed base run's recorded explicit partitions differ from its saved manifest")
    elif summary.get("warm_start"):
        raise ValueError("completed base run requires its saved explicit partitions; they cannot be reconstructed")
    else:
        prior_splits = split_training_rows(prior_rows, _split_config(base_config))
    expected_counts = [len(part) for part in prior_splits]
    actual_counts = [summary["history"].get(key) for key in ["n_train", "n_val", "n_calib"]]
    if expected_counts != actual_counts:
        raise ValueError("original split configuration does not reproduce the recorded training counts")
    checkpoint_config = json.loads((base_run / "checkpoint/config.json").read_text(encoding="utf-8"))["config"]
    expected = cloud_model_config(config)
    allowed_changes = {"max_state_len", "max_opt_len", "max_question_len", "encoder_cache_bytes", "joint_state_question_encoding"}
    for key, value in expected.items():
        if key not in allowed_changes and checkpoint_config.get(key) != value:
            raise ValueError(f"warm start architecture differs at {key}; a compatible checkpoint is required")
    for key, value in cloud_model_config(base_config).items():
        if checkpoint_config.get(key) != value:
            raise ValueError(f"original model configuration differs at {key}")
    splits = make_warm_start_splits(rows, prior_rows, base_config, config, prior_splits=prior_splits)
    record = {"format": "leafant-warm-start/1", "base_model_sha256": file_sha256(base_run / "checkpoint/model.pt"),
              "base_data_sha256": manifest["sha256"], "base_optimizer_steps": summary["history"]["steps"],
              "base_config_sha256": fingerprint(base_config), "config_sha256": fingerprint(config),
              "expanded_data_sha256": fingerprint(rows, sort_keys=False),
              "optimizer_reset": True, "old_calibration_discarded": True,
              "original_held_out_states_preserved": True, "prior_training_states_in_held_out": 0,
              "splits": {name: {"file": SPLIT_FILES[name], "rows": len(part),
                                 "sha256": fingerprint(part, sort_keys=False)}
                         for name, part in zip(SPLIT_FILES, splits)}}
    if base_splits_record is not None:
        record["base_explicit_splits_sha256"] = fingerprint(base_splits_record)
    existing = out / "warm_start_splits.json"
    if existing.exists():
        if json.loads(existing.read_text(encoding="utf-8")) != record:
            raise ValueError("cached warm-start configuration or base model changed; choose a new output directory")
        return (*read_warm_start_splits(out, rows, config)[:3], record)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in zip(SPLIT_FILES, splits):
        write_jsonl(out / SPLIT_FILES[name], part)
    existing.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return (*splits, record)


def read_warm_start_splits(out, rows, config):
    out = Path(out)
    record = json.loads((out / "warm_start_splits.json").read_text(encoding="utf-8"))
    if record.get("format") != "leafant-warm-start/1" or record["config_sha256"] != fingerprint(config):
        raise ValueError("warm-start configuration changed; choose a new output directory")
    if record["expanded_data_sha256"] != fingerprint(rows, sort_keys=False):
        raise ValueError("expanded training data changed")
    splits = []
    for name, filename in SPLIT_FILES.items():
        part = read_jsonl(out / filename)
        saved = record["splits"][name]
        if saved["file"] != filename or saved["rows"] != len(part) or saved["sha256"] != fingerprint(part, sort_keys=False):
            raise ValueError(f"cached warm-start {name} split changed")
        splits.append(part)
    _validate_partitions(splits, rows)
    return (*splits, record)
