"""Reproducible benchmark suite (Phase 4).

Principles enforced here:
  - frozen, seeded suites; every run stores RAW per-row predictions
  - baselines computed from the data itself (majority, random) — never invented
  - bootstrap CIs on headline accuracy
  - robustness probes must not crash and their behavior is recorded
  - the report distinguishes MEASURED results from TARGETS (targets are never
    presented as results; unmeasured cells say "not measured")

Usage:
  python -m leafant.benchmarks --checkpoint results/leafant-bench-checkpoint \
      --out results/bench [--skip-laya]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from typing import Dict, List

import numpy as np

from .data import build_demo_data, gen_code_tasks, gen_extraction, read_jsonl
from .evals import (by_language, collect_predictions, macro_f1,
                    metrics_from_predictions, order_flip_rate)

SEED = 20261123


# ---------------------------------------------------------------- suite builders
def build_suites() -> Dict[str, List[Dict]]:
    rng = random.Random(SEED)
    train, test = build_demo_data(seed=7)
    suites = {f"synthetic_{k}": v for k, v in test.items() if k != "orderflip"}
    suites["synthetic_orderflip"] = test["orderflip"]
    suites["synthetic_extraction"] = (gen_extraction(120, random.Random(SEED + 1), "excerpt") +
                                      gen_extraction(80, random.Random(SEED + 2), "number"))
    suites["synthetic_code"] = (gen_code_tasks(80, random.Random(SEED + 3), "bug_triage") +
                                gen_code_tasks(50, random.Random(SEED + 4), "needs_human") +
                                gen_code_tasks(40, random.Random(SEED + 5), "next_action"))
    # real data (cached): 100 official AG News test rows
    ag_path = os.path.join("..", "_h2h", "ag_news.json")
    if os.path.exists(ag_path):
        data = json.load(open(ag_path, encoding="utf-8"))
        names = data["names"]
        suites["real_agnews100"] = [
            {"state": r["text"],
             "questions": {"topic": {"type": "choice",
                                     "instructions": "Which section does this article belong to?",
                                     "criteria": {n: None for n in names}}},
             "expected": {"topic": names[int(r["label"])]}}
            for r in data["rows"][:100]]
    return suites


def majority_baseline(rows: List[Dict], metric="accuracy") -> float:
    from collections import Counter
    if metric not in {"accuracy", "mode_accuracy"}:
        raise ValueError("majority metric must be accuracy or mode_accuracy")
    grouped = {}
    for row in rows:
        for qid, value in row.get("expected", {}).items():
            gold = row.get("gold", {}).get(qid)
            if metric == "mode_accuracy" and isinstance(gold, dict) and gold:
                value = max(gold, key=gold.get)
            elif metric == "mode_accuracy" and qid in row.get("gold_labels", {}):
                value = row["gold_labels"][qid]
            elif row.get("questions", {}).get(qid, {}).get("type") == "score":
                value = round(float(value))
            grouped.setdefault((row.get("workflow"), qid), Counter())[str(value)] += 1
    total = sum(sum(counts.values()) for counts in grouped.values())
    return sum(max(counts.values()) for counts in grouped.values()) / total if total else float("nan")


def bootstrap_ci(correct: List[bool], n_boot: int = 1000, seed: int = 0) -> tuple:
    rng = np.random.RandomState(seed)
    arr = np.asarray(correct, dtype=np.float64)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    idx = rng.randint(0, len(arr), (n_boot, len(arr)))
    means = arr[idx].mean(1)
    return (round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4))


def robustness_probes(agent) -> Dict:
    """Malformed/degenerate inputs must not crash; behavior is recorded."""
    q = {"d": {"type": "choice", "criteria": {"a": "alpha things", "b": "beta things"}}}
    probes = {}
    cases = {"empty_state": "",
             "whitespace": "   \n\t  ",
             "long_30k": "word " * 6000,
             "unicode_soup": "中文🚀🔥 مرحبا امتحان \U0001F600 " * 40,
             "newline_bomb": "\n" * 5000}
    for name, state in cases.items():
        try:
            t0 = time.perf_counter()
            res = agent.predict(state, q)
            dt = (time.perf_counter() - t0) * 1000
            probes[name] = {"status": "ok", "ms": round(dt, 1),
                            "answer": res["answers"]["d"]["choice"]}
        except Exception as e:  # noqa: BLE001 — recorded, not hidden
            probes[name] = {"status": "error", "error": f"{type(e).__name__}: {e}"[:160]}
    return probes


def latency_by_k(agent, ks=(2, 16, 64), reps: int = 30) -> Dict:
    out = {}
    for k in ks:
        crit = {f"opt_{i:03d}": f"describes option {i}" for i in range(k)}
        q = {"d": {"type": "choice", "instructions": "Pick one.", "criteria": crit}}
        times = []
        for i in range(reps):
            t0 = time.perf_counter()
            agent.predict(f"query mentioning opt_{k // 2:03d} specifically", q)
            times.append((time.perf_counter() - t0) * 1000)
        out[f"K={k}"] = {"p50_ms": round(float(np.percentile(times, 50)), 1),
                         "p95_ms": round(float(np.percentile(times, 95)), 1)}
    return out


def run_benchmark(checkpoint: str, out_dir: str, skip_laya: bool = False,
                  laya_model: str = "english", limit: int = 80) -> Dict:
    from .agent import LeafAnt

    os.makedirs(out_dir, exist_ok=True)
    raw_dir = os.path.join(out_dir, "raw_predictions")
    os.makedirs(raw_dir, exist_ok=True)
    agent = LeafAnt.load(checkpoint)
    suites = build_suites()
    report = {"config": {"checkpoint": checkpoint, "seed": SEED,
                         "checkpoint_sha": hashlib.sha256(
                             open(os.path.join(checkpoint, "model.pt"), "rb").read()).hexdigest()[:16],
                         "params": sum(p.numel() for p in agent.model.parameters())},
              "suites": {}, "robustness": robustness_probes(agent),
              "latency_by_k": latency_by_k(agent)}

    orderflip_rows = suites.get("synthetic_orderflip")
    for name, rows in sorted(suites.items()):
        if name == "synthetic_orderflip":
            continue
        rows = rows[:limit] if limit else rows
        preds = collect_predictions(agent, rows)
        rep = metrics_from_predictions(preds, name)
        correct = [p["correct"] for p in preds]
        rep["baseline_majority"] = round(majority_baseline(rows), 4)
        lo, hi = bootstrap_ci(correct)
        rep["accuracy_ci95"] = [lo, hi]
        if name == "synthetic_orderflip":
            continue
        if "language" in rows[0] if rows else False:
            rep["languages"] = by_language(preds)
        with open(os.path.join(raw_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for prediction in preds:
                f.write(json.dumps({"row_index": prediction["row_index"], "qid": prediction["qid"],
                                    "expected": prediction["expected"], "pred": prediction["answer"],
                                    "correct": prediction["correct"], "confidence": prediction["confidence"]},
                                   ensure_ascii=False) + "\n")
        report["suites"][name] = rep

    # order-flip: paired choice16 vs its permuted twins
    if orderflip_rows:
        base = suites["synthetic_choice16"]
        n = min(len(base), len(orderflip_rows))
        report["order_flip_rate"] = round(order_flip_rate(agent, base[:n], orderflip_rows[:n]), 4)

    # optional laya baseline on the same suites (raw predictions also stored)
    if not skip_laya:
        try:
            import laya
            laya_agent = laya.load(laya_model)
            laya_suites = {}
            for name in ("synthetic_choice16", "synthetic_highk64", "synthetic_negation",
                         "synthetic_noul", "synthetic_score", "real_agnews100"):
                rows = suites.get(name, [])
                rows = rows[:limit] if limit else rows
                if not rows:
                    continue
                preds = []
                lat = []
                errors = 0
                correct = []
                for r in rows:
                    try:
                        t0 = time.perf_counter()
                        res = laya_agent.predict(r["state"], r["questions"])
                        lat.append((time.perf_counter() - t0) * 1000)
                        for qid, exp in r.get("expected", {}).items():
                            a = res["answers"].get(qid, {})
                            tname = r["questions"][qid].get("type", "choice")
                            if tname == "choice":
                                okc = str(a.get("choice")) == str(exp)
                                probs = {k: float(v) for k, v in (a.get("probabilities") or {}).items()}
                            elif tname == "noul":
                                pt = float(a.get("noul", a.get("answer", 0.5)))
                                okc = (pt >= 0.5) == bool(exp)
                                probs = {"false": 1 - pt, "true": pt}
                            else:
                                sv = a.get("score")
                                okc = sv is not None and int(round(float(sv))) == int(round(float(exp)))
                                probs = {}
                            correct.append(okc)
                            preds.append({"expected": {qid: exp}, "pred": a, "correct": okc,
                                          "confidence": float(a.get("answer_confidence") or 0)})
                    except Exception:
                        errors += 1
                        correct.extend(False for _ in r.get("expected", {}))
                rep = {"n": len(correct), "accuracy": round(float(np.mean(correct)), 4) if correct else None,
                       "errors": errors,
                       "latency_p50_ms": round(float(np.percentile(lat, 50)), 1) if lat else None,
                       "macro_f1": None}
                labels = [str(list(r["expected"].values())[0]) for r in rows for _ in r["expected"]]
                with open(os.path.join(raw_dir, f"laya_{name}.jsonl"), "w", encoding="utf-8") as f:
                    for p_ in preds:
                        f.write(json.dumps(p_, ensure_ascii=False) + "\n")
                laya_suites[name] = rep
            report["laya_baseline"] = {"model": laya_model, "suites": laya_suites}
        except ImportError:
            report["laya_baseline"] = {"status": "laya not installed — baseline skipped"}

    with open(os.path.join(out_dir, "benchmark_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def render_report(report: Dict, out_path: str) -> str:
    """Markdown report — every table cell is MEASURED or explicitly 'not measured'."""
    lines = ["# Leaf Ant benchmark report", "",
             f"*checkpoint:* `{report['config']['checkpoint']}` "
             f"(sha {report['config']['checkpoint_sha']}, {report['config']['params']:,} params, "
             f"seed {report['config']['seed']})", "",
             "All numbers below are MEASURED on this machine. Cells that were not run say so.",
             ""]
    lines.append("| suite | n | accuracy [CI95] | macro-F1 | majority baseline |")
    lines.append("|---|---|---|---|---|")
    for name, rep in report["suites"].items():
        overall = rep.get("overall", {})
        acc = overall.get("accuracy")
        ci = rep.get("accuracy_ci95")
        cell = f"{acc}" if acc is not None else "not measured"
        if ci and acc is not None:
            cell = f"{acc} [{ci[0]}, {ci[1]}]"
        f1 = rep.get("choice", {}).get("macro_f1") or rep.get("noul", {}).get("macro_f1") or "—"
        lines.append(f"| {name} | {rep.get('choice', {}).get('n', rep.get('noul', {}).get('n', '—'))} "
                     f"| {cell} | {f1} | {rep.get('baseline_majority', '—')} |")
    lines += ["", f"**order flip rate:** {report.get('order_flip_rate', 'not measured')}", ""]
    lines.append("| latency by K | p50 ms | p95 ms |")
    lines.append("|---|---|---|")
    for k, v in report.get("latency_by_k", {}).items():
        lines.append(f"| {k} | {v['p50_ms']} | {v['p95_ms']} |")
    lines += ["", "## Robustness probes", "", "| probe | status | detail |", "|---|---|---|"]
    for name, p in report.get("robustness", {}).items():
        lines.append(f"| {name} | {p['status']} | {p.get('answer', p.get('error', ''))} |")
    laya = report.get("laya_baseline")
    if laya and "suites" in laya:
        lines += ["", "## laya baseline (same suites, same machine)", "",
                  "| suite | laya accuracy | laya p50 ms | errors |", "|---|---|---|---|"]
        for name, rep in laya["suites"].items():
            lines.append(f"| {name} | {rep['accuracy']} | {rep['latency_p50_ms']} | {rep['errors']} |")
    lines += ["", "## Targets (NOT results)", "",
              "Targets are goals for the GPU training run — they are not claims:",
              "", "- AG News ≥ 0.92 (measured here: see real_agnews100 row)",
              "- Banking77 ≥ 0.70 (not measured — dataset blocked locally)",
              "- order flip 0.0 at K≤64 (measured above)",
              "- abstention AUROC ≥ 0.85 (see suite `selective` blocks)"]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join("results", "leafant-bench-checkpoint"))
    ap.add_argument("--out", default=os.path.join("results", "bench"))
    ap.add_argument("--skip-laya", action="store_true")
    ap.add_argument("--laya-model", default="english")
    ap.add_argument("--limit", type=int, default=80)
    args = ap.parse_args()
    report = run_benchmark(args.checkpoint, args.out, skip_laya=args.skip_laya,
                           laya_model=args.laya_model, limit=args.limit)
    path = render_report(report, os.path.join(args.out, "benchmark_report.md"))
    print(f"report: {path}")
    print(json.dumps({k: v.get("overall") for k, v in report["suites"].items()}, indent=1))


if __name__ == "__main__":
    main()
