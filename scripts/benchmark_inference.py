"""Measure uncached, cold-cache and warm-cache inference without training."""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from leafant import LeafAnt
from leafant.util import native_cuda_bf16_supported


def _synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def inference_precision(requested, device):
    """Report the precision that LeafAnt._forward actually selects."""
    effective = "none"
    if torch.device(device).type == "cuda":
        effective = "bf16" if native_cuda_bf16_supported() else "fp16"
    if requested != "auto" and requested != effective:
        raise ValueError(f"This model selects {effective} inference on {device}; requested {requested} would mislabel the measurement")
    return effective


def _questions(k, mixed=False):
    result = {"selection": {"type": "choice", "instructions": "Which option matches the query?",
              "criteria": {f"opt_{i:03d}": f"describes matter {i}" for i in range(k)}}}
    if mixed:
        result["urgent"] = {"type": "noul", "instructions": "Does the query require urgent attention?"}
        result["priority"] = {"type": "score", "instructions": "How urgent is this query?",
                              "criteria": ["low", "medium", "high"]}
    return result


def _inputs(index, batch_size, words, k):
    return [("context " * max(1, words - 8)) +
            f"query mentions opt_{k // 2:03d} request {index} row {row}"
            for row in range(batch_size)]


def _equivalence(first, second):
    drift, same = 0.0, True
    for row_a, row_b in zip(first, second):
        same = same and row_a["answers"].keys() == row_b["answers"].keys()
        for qid, answer_a in row_a["answers"].items():
            answer_b = row_b["answers"][qid]
            same = same and answer_a["decision"] == answer_b["decision"]
            for label, value in answer_a["probabilities"].items():
                drift = max(drift, abs(value - answer_b["probabilities"][label]))
    return same, drift


def benchmark(agent, ks=(2, 16, 64, 150), repetitions=30, warmup=3,
              cache_bytes=64 * 1024 * 1024, batch_size=1, words=64, mixed=False):
    if repetitions < 1 or warmup < 0 or batch_size < 1 or any(k < 2 or k > 512 for k in ks):
        raise ValueError("benchmark sizes must be positive and option counts in 2..512")
    device = agent.device
    report = {"scope": "inference only; no optimizer, backward pass, or training",
              "model_config": agent.config, "device": str(device), "repetitions": repetitions,
              "warmup": warmup, "batch_size": batch_size, "input_words": words,
              "cache_bytes": cache_bytes, "mixed_primitives": mixed,
              "cold_definition": "empty encoder cache; loaded model and warmed device kernels",
              "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                              "cpu_threads": torch.get_num_threads(),
                              "gpu": torch.cuda.get_device_name(torch.device(device)) if str(device).startswith("cuda") else None},
              "workloads": {}}
    for k in ks:
        questions = _questions(k, mixed)
        workloads, baseline_predictions = {}, []
        for mode in ["uncached", "cold_cache", "warm_cache"]:
            agent.configure_encoder_cache(0 if mode == "uncached" else cache_bytes)
            for index in range(warmup):
                states = _inputs(-1-index, batch_size, words, k)
                agent.predict_batch(states, [questions] * batch_size, batch_size=batch_size)
            if mode == "warm_cache":
                agent.predict_batch(_inputs(-100, batch_size, words, k), [questions] * batch_size,
                                    batch_size=batch_size)
            _synchronize(device)
            if str(device).startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(device)
            times, drifts, identical = [], [], True
            usage = None
            for index in range(repetitions):
                if mode == "cold_cache":
                    agent.clear_encoder_cache()
                states = _inputs(index, batch_size, words, k)
                _synchronize(device)
                started = time.perf_counter()
                predictions = agent.predict_batch(states, [questions] * batch_size, batch_size=batch_size)
                _synchronize(device)
                times.append((time.perf_counter() - started) * 1000)
                usage = predictions[0]["usage"]
                if mode == "uncached":
                    baseline_predictions.append(predictions)
                else:
                    same, drift = _equivalence(baseline_predictions[index], predictions)
                    identical = identical and same
                    drifts.append(drift)
            result = {"p50_ms": statistics.median(times), "p95_ms": float(np.percentile(times, 95)),
                      "rows_per_second": batch_size * repetitions / (sum(times) / 1000),
                      "same_decisions_as_uncached": identical,
                      "probability_max_abs_drift": max(drifts, default=0.0),
                      "last_request_usage": usage, "cache": agent.encoder_cache_stats()}
            if str(device).startswith("cuda"):
                result["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
                result["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
            workloads[mode] = result
        workloads["warm_speedup_vs_uncached"] = workloads["uncached"]["p50_ms"] / workloads["warm_cache"]["p50_ms"]
        workloads["equivalence_passed"] = all(value["same_decisions_as_uncached"] and
            value["probability_max_abs_drift"] <= 1e-5 for value in
            [workloads["cold_cache"], workloads["warm_cache"]])
        report["workloads"][str(k)] = workloads
        print(f"K={k}: uncached {workloads['uncached']['p50_ms']:.2f} ms; "
              f"cold {workloads['cold_cache']['p50_ms']:.2f} ms; "
              f"warm {workloads['warm_cache']['p50_ms']:.2f} ms; "
              f"warm speedup {workloads['warm_speedup_vs_uncached']:.2f}x; "
              f"equivalence {workloads['equivalence_passed']}", flush=True)
    report["equivalence_passed"] = all(value["equivalence_passed"] for value in report["workloads"].values())
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--config", help="profile an untrained head on the configured pretrained encoder")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ks", default="2,16,64,150")
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--input-words", type=int, default=64)
    parser.add_argument("--cache-mib", type=int, default=64)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--amp", choices=["none", "fp16", "bf16", "auto"], default="auto",
                        help="verify the model's automatic inference precision; unsupported overrides are rejected")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if str(args.device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("enable a supported cloud GPU, or choose --device cpu for inference only")
        torch.cuda.set_device(args.device)
    precision = inference_precision(args.amp, args.device)
    torch.set_num_threads(args.cpu_threads)
    started = time.perf_counter()
    if args.checkpoint:
        agent = LeafAnt.load(args.checkpoint, args.device)
        identity = {"checkpoint": args.checkpoint}
    else:
        import yaml
        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        from leafant.model import cloud_model_config
        shape = cloud_model_config(config)
        agent = LeafAnt.build(shape, args.device)
        identity = {"backbone": config["model"]["backbone"], "head_status": "untrained; speed/memory profiling only"}
    _synchronize(args.device)
    load_ms = (time.perf_counter() - started) * 1000
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.autocast(torch.device(args.device).type, dtype=dtype, enabled=precision != "none"):
        report = benchmark(agent, ks=tuple(int(x) for x in args.ks.split(",")), repetitions=args.repetitions,
                           warmup=args.warmup, cache_bytes=args.cache_mib * 2**20,
                           batch_size=args.batch_size, words=args.input_words, mixed=args.mixed)
    report.update(identity=identity, model_load_ms=load_ms, inference_precision=precision,
                  requested_inference_precision=args.amp,
                  precision_policy="LeafAnt._forward uses automatic CUDA autocast and FP32 on CPU")
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["equivalence_passed"]:
        raise SystemExit("cache changed decisions or exceeded numerical tolerance; inspect the report")


if __name__ == "__main__":
    main()
