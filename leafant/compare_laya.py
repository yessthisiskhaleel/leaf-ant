"""Head-to-head adapter: run the SAME frozen JSONL suite through laya.

laya is a hard dependency here — guarded import. Every suite row is answered
byte-identically; rows where laya refuses (its option-budget guard raises on
questions whose markers don't fit) are counted as `errors`, which is itself
the cliff evidence: leafant answers the same rows.

Usage:
    python -m leafant.compare_laya suites/choice16.jsonl --model english [--limit 100]
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List

import numpy as np

from .data import read_jsonl
from .evals import metrics_from_predictions, attach_distribution_metrics


def _laya_predict(agent, rows: List[Dict]) -> List[Dict]:
    preds = []
    for r in rows:
        try:
            t0 = time.perf_counter()
            res = agent.predict(r["state"], r["questions"])
            dt = (time.perf_counter() - t0) * 1000.0
            preds.append({"ok": True, "answers": res.get("answers", {}), "ms": dt})
        except Exception as e:  # noqa: BLE001 — refusals are data, not crashes
            preds.append({"ok": False, "error": f"{type(e).__name__}: {e}", "answers": {}})
    return preds


def _normalize_pred(pred: Dict, row: Dict) -> List[Dict]:
    out = []
    for qid, q in row["questions"].items():
        tname = q.get("type", "choice")
        ans = pred["answers"].get(qid, {})
        field = {"choice": "choice", "noul": "noul", "score": "score"}[tname]
        value = ans.get(field) if isinstance(ans, dict) else None
        if tname == "noul" and value is None and isinstance(ans, dict):
            value = ans.get("answer")
        if not pred["ok"] or value is None:
            out.append({"qid": qid, "qtype": tname, "correct": False, "confidence": 0.0,
                        "probs": {}, "abstain": 0.5, "expected": row.get("expected", {}).get(qid),
                        "tags": row.get("tags", []), "slice": row.get("slice", "main"),
                        "answer": {}, "error": pred.get("error") or
                        f"model omitted the {field} answer for question {qid!r}"})
            continue
        exp = row.get("expected", {}).get(qid)
        confidence = ans.get("answer_confidence")
        if confidence is None:
            confidence = ans.get("confidence")
        if tname == "choice":
            correct = str(ans.get("choice")) == str(exp)
            conf = float(confidence or 0.0)
            probs = {k: float(v) for k, v in (ans.get("probabilities") or {}).items()}
        elif tname == "noul":
            p_true = ans.get("noul")
            if p_true is None:  # some versions report under 'answer'
                p_true = ans["answer"]
            p_true = float(p_true)
            correct = (p_true >= 0.5) == bool(exp)
            conf = float(max(p_true, 1 - p_true) if confidence is None else confidence)
            probs = {k: float(v) for k, v in (ans.get("probabilities") or
                     {"false": 1 - p_true, "true": p_true}).items()}
        else:
            score_val = ans.get("score")
            correct = score_val is not None and int(round(float(score_val))) == int(round(float(exp)))
            conf = float(confidence or 0.0)
            probs = {k: float(v) for k, v in (ans.get("probabilities") or {}).items()}
        out.append({"qid": qid, "qtype": tname, "correct": correct, "confidence": conf,
                    "probs": probs, "abstain": 0.5, "expected": exp,
                    "tags": row.get("tags", []), "slice": row.get("slice", "main"),
                    "answer": ans})
    for prediction in out:
        qid = prediction["qid"]
        prediction["gold_probs"] = row.get("gold", {}).get(qid)
        prediction["gold_score"] = row.get("gold_scores", {}).get(qid)
    return [attach_distribution_metrics(prediction) for prediction in out]


def evaluate_laya(rows: List[Dict], model: str = "english", batch: bool = False) -> Dict:
    try:
        import laya  # noqa: F401
    except ImportError as e:
        raise RuntimeError("laya is not installed — pip install laya") from e
    if hasattr(laya, "load"):
        agent = laya.load(model)
    else:
        from laya import Agent
        agent = Agent(model)
    preds_raw = _laya_predict(agent, rows)
    flat = []
    lat = []
    errors = 0
    for row, pred in zip(rows, preds_raw):
        if not pred["ok"]:
            errors += 1
        else:
            lat.append(pred["ms"])
        flat.extend(_normalize_pred(pred, row))
    rep = metrics_from_predictions(flat, f"laya:{model}")
    rep["errors"] = errors
    rep["latency_p50_ms"] = round(float(np.percentile(lat, 50)), 1) if lat else None
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("--model", default="english")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = read_jsonl(args.suite)[: args.limit]
    rep = evaluate_laya(rows, args.model)
    print(json.dumps(rep, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
