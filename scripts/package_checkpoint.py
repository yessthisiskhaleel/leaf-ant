"""Export a completed Flash training run for offline self-hosting.

This performs CPU inference checks only. It never trains or downloads a model.
Benchmark superiority and production readiness are separate release evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import zipfile
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def completed_run(run):
    run = Path(run).resolve()
    summary = json.loads((run / "training_summary.json").read_text(encoding="utf-8"))
    history = summary.get("history", {})
    steps = history.get("steps")
    if history.get("training_complete") is not True or not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("Export requires a completed training schedule with optimizer steps; resume the unfinished run")
    manifest = summary.get("data_manifest", {})
    if not manifest.get("datasets") or manifest.get("unavailable") or not manifest.get("rows", 0):
        raise ValueError("Export requires the complete required training-data mix")
    from leafant.datasets import MASSIVE_LANGUAGES, XNLI_LANGUAGES
    required = {name + ".en" for name in ["ag_news", "banking77", "clinc150", "emotion", "sst5", "boolq", "typed_decisions"]}
    required.update("xnli." + language for language in XNLI_LANGUAGES)
    required.update(f"{family}.{language}" for family in ["massive", "massive_scenario"] for language in MASSIVE_LANGUAGES)
    if not required.issubset(manifest["datasets"]) or any(
            manifest["datasets"][name].get("train", 0) < 1 or manifest["datasets"][name].get("official_holdout", 0) < 1
            for name in required):
        raise ValueError("Export requires all configured task/language training and held-out sources")
    if not history.get("loss") or not all(math.isfinite(value) for value in history["loss"]):
        raise ValueError("Export requires finite recorded training losses")
    if history.get("best_score") is None:
        raise ValueError("Export requires validation-selected weights")
    job = json.loads((run / "job_status.json").read_text(encoding="utf-8"))
    if job.get("stage") != "training_complete" or job.get("optimizer_steps") != steps:
        raise ValueError("The cloud launcher has not verified completion of this training run")
    gpu = json.loads((run / "gpu_environment.json").read_text(encoding="utf-8"))
    if not gpu.get("cuda_version") or not gpu.get("name"):
        raise ValueError("Cloud GPU execution evidence is missing")
    return run, summary, job, gpu


def package_checkpoint(run, output):
    from leafant import PUBLISHER_URL, PUBLISHER_URLS

    run, summary, job, gpu = completed_run(run)
    checkpoint = run / "checkpoint"
    config_file = checkpoint / "config.json"
    specification = json.loads(config_file.read_text(encoding="utf-8"))
    config = specification.get("config", {})
    if config.get("model_name") != "leaf-ant-flash" or config.get("architecture_version") != "flash/1":
        raise ValueError("This exporter requires a Flash checkpoint, not a legacy reference model")
    publisher_urls = config.get("publisher_urls")
    if not isinstance(publisher_urls, list) or PUBLISHER_URL not in publisher_urls:
        raise ValueError("The checkpoint publisher metadata does not match the Flash release")
    output = Path(output).resolve()
    if output.exists() or output.is_relative_to(run):
        raise ValueError("Use a new archive path outside the run directory")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0", USE_TORCH="1")
    import torch
    from leafant import LeafAnt, __version__
    from leafant.checkpoint import load_model_payload

    payload = load_model_payload(checkpoint / "model.pt")
    if payload.get("config") != config or payload.get("tokenizer_spec", {}).get("local") is not True:
        raise ValueError("Checkpoint metadata differs or tokenizer artifacts are not local")
    best = torch.load(checkpoint / "best.ckpt", map_location="cpu", weights_only=True)
    if best.get("format") != "leafant-best/1" or best.get("score") != summary["history"]["best_score"]:
        raise ValueError("Best-checkpoint selection evidence differs from the completed run")
    weights = payload["state_dict"]
    if weights.keys() != best["model"].keys() or any(not torch.equal(value, best["model"][key]) for key, value in weights.items()):
        raise ValueError("The exported model does not contain the validation-selected weights")
    if any(value.is_floating_point() and not torch.isfinite(value).all() for value in weights.values()):
        raise ValueError("Nonfinite model weights cannot be exported")
    del payload, best, weights

    model = LeafAnt.load(checkpoint, "cpu")
    model.configure_encoder_cache(0)
    questions = {
        "category": {"type": "choice", "instructions": "Choose the supported category.", "criteria": ["a", "b"]},
        "score": {"type": "score", "instructions": "Choose the supported level.", "criteria": ["low", "medium", "high"]},
        "boolean": {"type": "noul", "instructions": "Does the state support this claim?"}}
    state = "Offline export contract check. This is an inference fixture, not an accuracy benchmark."
    response = model.predict(state, questions)
    if set(response["answers"]) != set(questions):
        raise ValueError("Offline inference returned incomplete answers")
    for qid, answer in response["answers"].items():
        probabilities = answer["probabilities"]
        if not probabilities or any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities.values()):
            raise ValueError(f"Invalid {qid} probabilities during offline inference")
        if abs(sum(probabilities.values()) - 1) > 1e-6:
            raise ValueError(f"Unnormalized {qid} probabilities during offline inference")
    permuted = {**questions, "category": {**questions["category"], "criteria": ["b", "a"]}}
    repeated = model.predict(state, permuted)
    drift = max(abs(response["answers"]["category"]["probabilities"][label] -
                    repeated["answers"]["category"]["probabilities"][label]) for label in ["a", "b"])
    if drift > 1e-5:
        raise ValueError("Loaded model failed option-permutation probability parity")
    parameters = sum(parameter.numel() for parameter in model.model.parameters())
    del model

    files = {"checkpoint/model.pt": checkpoint / "model.pt", "checkpoint/config.json": config_file,
             "runtime/pyproject.toml": PACKAGE / "pyproject.toml",
             "decision_policy.md": PACKAGE / "prompts/decision_policy.md"}
    for directory in [checkpoint / "tokenizer", PACKAGE / "leafant"]:
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if directory == PACKAGE / "leafant" and path.suffix != ".py":
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError("Export artifacts must stay inside their source directories")
            prefix = "checkpoint/tokenizer" if directory == checkpoint / "tokenizer" else "runtime/leafant"
            files[prefix + "/" + path.relative_to(directory).as_posix()] = path
    hashes = {name: {"sha256": sha256_file(path), "bytes": path.stat().st_size} for name, path in files.items()}
    manifest = {"format": "leafant-selfhost-artifact/1", "model": "Leaf Ant Flash", "version": __version__,
                "architecture_version": "flash/1", "publisher": "PlutoAI", "publisher_urls": list(PUBLISHER_URLS),
                "training_source_sha256": job["source_sha256"], "training_complete": True,
                "optimizer_steps": summary["history"]["steps"], "best_validation_score": summary["history"]["best_score"],
                "training_data_sha256": summary["data_manifest"]["sha256"], "training_gpu": gpu,
                "parameters": parameters, "model_bytes": hashes["checkpoint/model.pt"]["bytes"],
                "offline_cpu_contract_check": True, "option_permutation_max_drift": drift,
                "benchmark_superiority_established": False, "production_readiness": "requires quality and deployment evidence",
                "files": hashes}
    readme = f"""# Leaf Ant Flash by PlutoAI

{PUBLISHER_URL}

Install from the extracted runtime directory:

    python -m pip install -e ".[hf,serve]"

Then run from the extracted artifact root:

    python -m leafant.serve --checkpoint checkpoint --device cpu

The server listens on localhost:8000. Set LEAFANT_API_KEY in its environment to
require bearer authentication. Use --device cuda:0 on a compatible CUDA host.
The optional --min-confidence and --max-abstain-probability settings enforce
thresholds for every request. Clients can ask for stricter thresholds. Select
server thresholds on development data and validate error and coverage on
held-out requests before enabling automated decisions.
Python, PyTorch and inference dependencies require their own environment space.
Model weights and tokenizer artifacts load offline after dependencies are installed.

This archive contains the validation-selected model and runtime source. Training
data, optimizer state and resume checkpoints remain in the original run directory.
The inference checks establish loading/probability contracts; benchmark quality,
calibration under deployment shift and production load limits require separate evidence.
See manifest.json for exact file hashes, source identity and measured model bytes.
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, path in files.items():
                archive.write(path, name)
            archive.writestr("manifest.json", json.dumps(manifest, indent=2))
            archive.writestr("README.md", readme)
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("Export archive failed integrity verification")
            for name, expected in hashes.items():
                digest = hashlib.sha256()
                with archive.open(name) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != expected["sha256"]:
                    raise ValueError(f"Exported file changed: {name}")
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return {"archive": str(output), "sha256": sha256_file(output), "bytes": output.stat().st_size,
            "model_bytes": manifest["model_bytes"], "parameters": parameters,
            "offline_cpu_contract_check": True, "training_complete": True,
            "benchmark_superiority_established": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(json.dumps(package_checkpoint(args.run, args.out), indent=2))
