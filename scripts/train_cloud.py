"""Prepare data and train on a free Kaggle/Colab GPU. Never runs on import."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from leafant.checkpoint import fingerprint
from leafant.competition import suite_hash
from leafant.data import build_demo_data, read_jsonl, write_jsonl
from leafant.datasets import MASSIVE_LANGUAGES, XNLI_LANGUAGES, mapped, validate_rows
from leafant.format import serialize_state


def data_mapper_fingerprint():
    package = Path(__file__).resolve().parents[1] / "leafant"
    return fingerprint({name: (package / name).read_text(encoding="utf-8-sig")
                        for name in ["datasets.py", "data.py", "format.py"]})


def data_sources(config):
    """Resolve task/language caps identically for planning and preparation."""
    data = config["data"]
    overrides = data.get("per_dataset_train", {})
    if not isinstance(overrides, dict) or set(overrides) - set(data["datasets"]):
        raise ValueError("per_dataset_train must map selected dataset names to positive row caps")
    for limit in [data["per_task_train"], data["per_language_train"], *overrides.values()]:
        if type(limit) is not int or limit < 1:
            raise ValueError("training row caps must be positive integers")
    for name in data["datasets"]:
        if name in {"massive", "massive_scenario"}:
            languages = MASSIVE_LANGUAGES if data["languages"] == "all" else data["languages"]
        elif name == "xnli":
            languages = XNLI_LANGUAGES if data["languages"] == "all" else [
                "zh" if lang == "zh-CN" else lang for lang in data["languages"]
                if lang in XNLI_LANGUAGES or lang == "zh-CN"]
        else:
            languages = ["en"]
        for language in dict.fromkeys(languages):
            multilingual = name in {"xnli", "massive", "massive_scenario"}
            default = data["per_language_train"] if multilingual else data["per_task_train"]
            yield name, language, overrides.get(name, default), ({"lang": language} if multilingual else {})


def read_reader_supplement(directory, expected_manifest_sha256):
    directory = Path(directory)
    manifest_bytes = (directory / "manifest.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != expected_manifest_sha256:
        raise ValueError("reader supplement manifest does not match the configured hash")
    manifest = json.loads(manifest_bytes)
    if (manifest.get("format") != "leafant-reader-training-supplement/1" or
            manifest.get("official_training_splits_only") is not True or manifest.get("prohibited_state_overlap") != 0):
        raise ValueError("reader supplement must record verified official training splits")
    path = directory / "training.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["training_file_sha256"]:
        raise ValueError("reader supplement training data changed")
    rows = read_jsonl(path)
    validate_rows(rows, "reader supplement", reject_duplicates=True)
    tasks = {"multirc", "typed_multiwoz_hotel"}
    if (set(row["task"] for row in rows) != tasks or suite_hash(rows) != manifest["cases_sha256"] or
            {task: sum(row["task"] == task for row in rows) for task in tasks} != manifest["rows"]):
        raise ValueError("reader supplement task counts or case identities changed")
    return rows, {"manifest_sha256": expected_manifest_sha256, "training_file_sha256": manifest["training_file_sha256"],
                  "rows": manifest["rows"], "source_manifest_sha256": manifest["source_manifest_sha256"]}


def prepare_data(config, output, allow_missing=False, reuse_data=None, reader_supplement=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    training, heldout, unavailable, sizes = [], [], {}, {}
    data = config["data"]
    prior_rows, prior_caps, prior_sizes = {}, {}, {}
    if reuse_data:
        prior_config, prior_manifest, rows = reuse_data
        if prior_manifest.get("unavailable") or prior_manifest.get("mapper_sha256") != data_mapper_fingerprint():
            raise ValueError("cached original data needs the same complete mapper before reuse")
        if prior_manifest.get("config_sha256") != fingerprint(prior_config["data"]) or \
                prior_manifest.get("sha256") != fingerprint(rows, sort_keys=False):
            raise ValueError("cached original data or configuration changed")
        for row in rows:
            prior_rows.setdefault((row["task"], row.get("language", "en")), []).append(row)
        prior_caps = {(name, language): limit for name, language, limit, _ in data_sources(prior_config)}
        prior_sizes = prior_manifest["datasets"]
    for name, language, limit, kwargs in data_sources(config):
        key = name + "." + language
        if prior_caps.get((name, language)) == limit and key in prior_sizes:
            training.extend(prior_rows.get((name, language), []))
            sizes[key] = dict(prior_sizes[key])
            print(key, sizes[key], "reused verified original data", flush=True)
            continue
        try:
            train = mapped(name, "train", limit=limit, **kwargs)
            test = mapped(name, "validation" if name == "boolq" else "test", limit=None, **kwargs)
            training.extend(train)
            heldout.extend(test)
            sizes[key] = {"train": len(train), "official_holdout": len(test)}
            print(key, sizes[key], flush=True)
        except Exception as exc:
            unavailable[key] = f"{type(exc).__name__}: {exc}"
            print(key, "UNAVAILABLE", unavailable[key], flush=True)
    synthetic_train, synthetic_test = build_demo_data(seed=config["run"]["seed"])
    count = data.get("synthetic_rows", 0)
    if count:
        training.extend({**row, "task": "synthetic_support", "language": "en"}
                        for row in synthetic_train[:count])
        for name, rows in synthetic_test.items():
            if name != "orderflip":
                heldout.extend(rows)
    _, standard_synthetic_test = build_demo_data(seed=7)
    for name, standard_rows in standard_synthetic_test.items():
        if name != "orderflip":
            heldout.extend(standard_rows)
    test_states = {serialize_state(row["state"]) for row in heldout}
    supplement_evidence = None
    expected_supplement = data.get("reader_supplement_manifest_sha256")
    if expected_supplement or reader_supplement:
        if not expected_supplement or reader_supplement is None:
            raise ValueError("new data preparation requires both a reader supplement and its configured manifest hash")
        rows, supplement_evidence = read_reader_supplement(reader_supplement, expected_supplement)
        original_states = {serialize_state(row["state"]) for row in training}
        if any(serialize_state(row["state"]) in original_states or serialize_state(row["state"]) in test_states
               for row in rows):
            raise ValueError("reader supplement overlaps the prepared training or official held-out data")
        training.extend(rows)
    deduplicated, seen, removed = [], set(), 0
    for row in training:
        state = serialize_state(row["state"])
        identity = fingerprint([state, row["questions"]])
        if state in test_states or identity in seen:
            removed += 1
            continue
        seen.add(identity)
        deduplicated.append(row)
    random.Random(config["run"]["seed"]).shuffle(deduplicated)
    validate_rows(deduplicated, "cloud training", check_cross_split=[heldout])
    write_jsonl(output / "train.jsonl", deduplicated)
    manifest = {"format": "leafant-cloud-data/1", "rows": len(deduplicated), "removed_overlap_or_duplicates": removed,
                "sha256": fingerprint(deduplicated, sort_keys=False), "datasets": sizes, "unavailable": unavailable,
                "config_sha256": fingerprint(data), "mapper_sha256": data_mapper_fingerprint()}
    if reuse_data:
        manifest["reused_original_data_sha256"] = reuse_data[1]["sha256"]
    if supplement_evidence is not None:
        manifest["reader_supplement"] = supplement_evidence
    (output / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if unavailable and not allow_missing:
        raise RuntimeError("some required datasets are unavailable; see data_manifest.json. "
                           "Use --allow-missing only to run an explicitly incomplete experiment.")
    return deduplicated, manifest


def plan(config):
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA GPU"
    n_rows = config["data"].get("synthetic_rows", 0)
    for _, _, limit, _ in data_sources(config):
        n_rows += limit
    train_fraction = (1 - config["training"].get("val_fraction", .1)) * (1 - config["training"].get("calib_frac", .1))
    presentations = n_rows * config["training"]["epochs"] * train_fraction
    report = {"device_detected": gpu, "model_name": config["model"].get("model_name", "leafant"),
              "architecture_version": config["model"].get("architecture_version"), "backbone": config["model"]["backbone"],
              "micro_batch": config["training"]["batch_size"], "gradient_accumulation": config["training"]["grad_accum"],
              "rows_upper_estimate": n_rows, "training_presentations_estimate": round(presentations),
              "session_limit_hours": config["training"]["max_seconds"] / 3600,
              "planning_only_not_measured": True, "train_hours_at_assumed_rows_per_second": {
                  str(rate): round(presentations / rate / 3600, 1) for rate in [1, 3, 10]},
              "recommended": "one supported CUDA GPU with 16 GB; use the runtime's preinstalled PyTorch"}
    print(json.dumps(report, indent=2))
    return report


def main(argv=None):
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="colab/config.yaml")
    parser.add_argument("--out", default="results/cloud-run")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume")
    initialization.add_argument("--warm-start-run", help="Completed run to initialize a new experiment; optimizer is reset")
    parser.add_argument("--warm-start-config", help="Original YAML config, verified against the completed run's data manifest")
    parser.add_argument("--reader-supplement", type=Path, help="Verified reader training supplement directory")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8-sig"))
    if args.warm_start_config and not args.warm_start_run:
        parser.error("--warm-start-config requires --warm-start-run")
    if args.reader_supplement and not config["data"].get("reader_supplement_manifest_sha256"):
        parser.error("--reader-supplement requires reader_supplement_manifest_sha256 in the data configuration")
    if args.plan_only:
        plan(config)
        return
    import torch
    if not args.prepare_only and not torch.cuda.is_available():
        raise RuntimeError("cloud training requires an enabled CUDA GPU; CPU training is disabled in this entry point")
    out = Path(args.out)
    if args.warm_start_run and (out.resolve() == Path(args.warm_start_run).resolve()
                               or out.resolve().is_relative_to(Path(args.warm_start_run).resolve())):
        raise ValueError("a warm-start experiment needs a separate output directory")
    data_dir = out / "data"
    manifest_path = data_dir / "data_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["config_sha256"] != fingerprint(config["data"]):
            raise ValueError("cached data configuration changed; choose a new output directory")
        if manifest.get("mapper_sha256") != data_mapper_fingerprint():
            raise ValueError("cached data mapper changed; choose a new output directory or restore the matching source bundle")
        if manifest.get("reader_supplement", {}).get("manifest_sha256") != config["data"].get("reader_supplement_manifest_sha256"):
            raise ValueError("cached reader supplement provenance differs from the data configuration")
        if args.reader_supplement:
            read_reader_supplement(args.reader_supplement, config["data"]["reader_supplement_manifest_sha256"])
        rows = read_jsonl(data_dir / "train.jsonl")
        if fingerprint(rows, sort_keys=False) != manifest["sha256"]:
            raise ValueError("cached training data changed")
        if manifest["unavailable"] and not args.allow_missing:
            raise RuntimeError("cached experiment is missing datasets; inspect data_manifest.json")
    else:
        reuse_data = None
        if args.warm_start_run:
            base = Path(args.warm_start_run)
            previous = json.loads((base / "training_summary.json").read_text(encoding="utf-8"))
            if previous.get("history", {}).get("training_complete") is not True:
                raise ValueError("warm start requires a completed original training schedule")
            if args.warm_start_config:
                previous_config = yaml.safe_load(Path(args.warm_start_config).read_text(encoding="utf-8-sig"))
            else:
                previous_config = json.loads((base / "experiment_config.json").read_text(encoding="utf-8"))
            reuse_data = (previous_config, previous["data_manifest"], read_jsonl(base / "data/train.jsonl"))
        rows, manifest = prepare_data(config, data_dir, args.allow_missing, reuse_data, args.reader_supplement)
    validation_rows = calibration_rows = None
    warm_start = None
    split_path = out / "warm_start_splits.json"
    if args.warm_start_run:
        from leafant.warm_start import prepare_warm_start
        rows, validation_rows, calibration_rows, warm_start = prepare_warm_start(
            args.warm_start_run, rows, config, out, args.warm_start_config)
    elif split_path.exists():
        if not args.resume:
            raise ValueError("existing warm-start experiment requires --resume or --warm-start-run")
        from leafant.warm_start import read_warm_start_splits
        rows, validation_rows, calibration_rows, warm_start = read_warm_start_splits(out, rows, config)
    if args.prepare_only:
        return
    (out / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    from leafant import LeafAnt, MultiTaskConfig, finetune_multitask
    from leafant.util import seed_everything
    seed_everything(config["run"]["seed"])
    device = "cuda:0"
    from leafant.model import cloud_model_config
    model_cfg = cloud_model_config(config)
    training = dict(config["training"])
    if args.dry_run:
        rows = rows[:500]
        validation_rows = validation_rows[:64] if validation_rows is not None else None
        calibration_rows = calibration_rows[:64] if calibration_rows is not None else None
        training.update(max_steps=20, checkpoint_every_steps=10, max_seconds=1800)
    cfg = MultiTaskConfig(**training, seed=config["run"]["seed"], device=device,
                          max_state_len=config["data"]["max_state_len"], max_opt_len=config["data"]["max_opt_len"])
    checkpoint_dir = out / ("dry-checkpoint" if args.dry_run else "checkpoint")
    if args.resume:
        if not (checkpoint_dir / "model.pt").is_file():
            raise ValueError("resume requires the saved model in this experiment's checkpoint directory")
        agent = LeafAnt.load(checkpoint_dir, device)
    elif warm_start:
        agent = LeafAnt.load(str(Path(args.warm_start_run) / "checkpoint"), device)
        agent.config.update({key: model_cfg[key] for key in ["max_state_len", "max_opt_len", "max_question_len", "joint_state_question_encoding"]
                             if key in model_cfg})
        agent.model.config.update(agent.config)
        agent.calibration = {}
        agent.tmap, agent.bmap, agent.atmap = {}, {}, {}
    else:
        agent = LeafAnt.build(model_cfg, device)
    started = time.monotonic()
    agent, history = finetune_multitask(rows, cfg, agent=agent, out_dir=str(checkpoint_dir), resume=args.resume,
                                      validation_rows=validation_rows, calibration_rows=calibration_rows,
                                      initialize_best_from_agent=warm_start is not None)
    completed = history["training_complete"]
    summary = {"history": history, "data_manifest": manifest, "warm_start": warm_start,
               "elapsed_seconds": time.monotonic() - started, "checkpoint": str(checkpoint_dir),
               "status": "complete" if completed else "session budget reached; resume last.ckpt",
               "accuracy_claim": "no competitor wins established by training completion"}
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"history", "data_manifest"}}, indent=2))


if __name__ == "__main__":
    main()
