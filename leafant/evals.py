"""Evaluation harness — the metrics laya's BENCHMARKS.md reports, computed the
same way, so numbers are comparable: accuracy, ECE (15 bins on max-prob),
Brier, mean confidence, score MAE/within-1, order-flip rate, selective AUROC,
plus abstention-head AUROC (laya's act head reads AUROC 0.30 — dead).

Pure numpy at the metric layer (torch only via the agent), like laya-evals.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .calibrate import ece_score, selective_auroc


def _answer_confidence(ans: Dict) -> float:
    return float(ans.get("answer_confidence", ans.get("calibrated_confidence", 0.0)) or 0.0)


def _is_correct(ans: Dict, expected, qtype: str) -> bool:
    if qtype == "choice":
        return str(ans.get("choice")) == str(expected)
    if qtype == "noul":
        p_true = float(ans.get("noul", 0.5))
        return (p_true >= 0.5) == bool(expected)
    if qtype == "score":
        value = ans.get("score", ans.get("level", 0))
        return int(round(float(value))) == int(round(float(expected)))
    return False


def attach_distribution_metrics(prediction):
    """Keep benchmark mode/distribution metrics separate from served decisions."""
    result = dict(prediction)
    result.update(mode_correct=False, mode_confidence=0.0, soft_metrics=None)
    probs = prediction.get("probs") or {}
    if prediction.get("error") or not probs:
        return result
    if prediction["qtype"] == "noul":
        probs = {{"yes": "true", "no": "false"}.get(str(key), str(key)): value for key, value in probs.items()}
        result["probs"] = probs
    gold_probs = prediction.get("gold_probs") or {}
    labels = list(gold_probs) if gold_probs else list(probs)
    values = np.array([float(probs.get(label, 0.0)) for label in labels], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        return result
    values /= values.sum()
    selected = int(values.argmax())
    result["mode_confidence"] = float(values.max())
    if gold_probs:
        gold = np.array([float(gold_probs[label]) for label in labels], dtype=float)
        if not np.isfinite(gold).all() or (gold < 0).any() or gold.sum() <= 0:
            raise ValueError("gold probabilities must be finite, nonnegative and have positive mass")
        # Match the public typed-decisions scorer: retain rounded gold masses,
        # normalize predictions on gold keys, and use its 1e-9 KL floor.
        result["mode_correct"] = selected == int(gold.argmax())
        positive = gold > 0
        result["soft_metrics"] = {
            "kl_from_gold": float((gold[positive] * np.log(gold[positive] / np.maximum(values[positive], 1e-9))).sum()),
            "brier": float(((values - gold) ** 2).sum()),
            "tv": float(.5 * np.abs(values - gold).sum()),
            "expected_agreement": float((values * gold).sum())}
    else:
        result["mode_correct"] = str(labels[selected]) == _gold_key(prediction, prediction["qtype"])
    return result


def soft_benchmark_metrics(predictions):
    """Typed-decisions scoring; missing distributions prevent a complete report."""
    selected = [p for p in predictions if p.get("gold_probs")]
    if not selected:
        return None
    valid = [p for p in selected if p.get("soft_metrics") is not None]
    complete = len(valid) == len(selected)
    report = {"n": len(selected), "complete": complete, "missing_distributions": len(selected) - len(valid),
              "accuracy": float(np.mean([p["mode_correct"] for p in selected])),
              "accuracy_definition": "distribution mode agreement with gold distribution mode",
              "kl_floor": 1e-9, "ece_bins": 10}
    for name in ["kl_from_gold", "brier", "tv", "expected_agreement"]:
        report[name] = float(np.mean([p["soft_metrics"][name] for p in valid])) if complete else None
    report["ece"] = None
    if complete:
        conf = np.array([p["mode_confidence"] for p in selected])
        correct = np.array([p["mode_correct"] for p in selected], dtype=float)
        bins = np.minimum((conf * 10).astype(int), 9)
        report["ece"] = float(sum(np.mean(bins == index) * abs(correct[bins == index].mean() - conf[bins == index].mean())
                                  for index in range(10) if (bins == index).any()))
    return report


def collect_predictions(agent, rows: List[Dict], batch_size: int = 32) -> List[Dict]:
    """[{qid, qtype, correct, confidence, probs, abstain, expected, tags, slice}]"""
    states = [r["state"] for r in rows]
    qlist = [r["questions"] for r in rows]
    out = []
    preds = agent.predict_batch(states, qlist, batch_size=batch_size)
    if len(preds) != len(rows):
        raise ValueError("model returned a different number of rows than requested")
    for row_index, (r, p) in enumerate(zip(rows, preds)):
        for qid, q in r["questions"].items():
            tname = q.get("type", "choice")
            ans = p["answers"].get(qid)
            field = {"choice": "choice", "noul": "noul", "score": "score"}[tname]
            if not isinstance(ans, dict) or ans.get(field) is None:
                raise ValueError(f"model omitted the {field} answer for question {qid!r}")
            exp = r.get("expected", {}).get(qid)
            out.append(attach_distribution_metrics({"qid": qid, "qtype": tname, "correct": _is_correct(ans, exp, tname),
                        "confidence": _answer_confidence(ans),
                        "probs": ans.get("probabilities", {}), "abstain": float(ans.get("abstain_probability", 0.5)),
                        "expected": exp, "tags": r.get("tags", []), "slice": r.get("slice", "main"),
                        "answer": ans, "row_index": row_index, "state": r["state"],
                        "language": r.get("language", "und"), "gold_probs": r.get("gold", {}).get(qid),
                        "gold_score": r.get("gold_scores", {}).get(qid)}))
    return out


def metrics_from_predictions(preds: List[Dict], name: str = "suite") -> Dict:
    preds = [attach_distribution_metrics(p) for p in preds]
    rep: Dict = {"suite": name, "n": len(preds)}
    if not preds:
        return rep
    for tname in ("choice", "noul", "score"):
        sel = [p for p in preds if p["qtype"] == tname]
        if not sel:
            continue
        acc = float(np.mean([p["correct"] for p in sel]))
        conf = np.array([p["confidence"] for p in sel])
        cor = np.array([p["correct"] for p in sel], dtype=np.float64)
        entry = {"n": len(sel), "accuracy": round(acc, 4),
                 "mode_accuracy": round(float(np.mean([p["mode_correct"] for p in sel])), 4),
                 "mean_confidence": round(float(conf.mean()), 4),
                 "ece": round(ece_score(conf, cor), 4),
                 "macro_f1": round(macro_f1(
                     [_gold_key(p, tname) for p in sel],
                     [_pred_key(p, tname) for p in sel]), 4),
                 "selective": selective_metrics(conf, cor),
                 "auroc_confidence": round(selective_auroc(conf, cor.astype(np.int64)), 4),
                 "auroc_abstain_head": round(selective_auroc(
                     np.array([p["abstain"] for p in sel]),
                     (1 - cor).astype(np.int64)), 4)}
        if tname == "score":
            mae = float(np.mean([abs(float(p["answer"].get("score", 0)) - float(p["gold_score"] if p.get("gold_score") is not None else p["expected"]))
                                 for p in sel]))
            within1 = float(np.mean([abs(float(p["answer"].get("score", 0)) - float(p["gold_score"] if p.get("gold_score") is not None else p["expected"])) <= 1
                                     for p in sel]))
            entry["accuracy_definition"] = "rounded predicted expected score equals rounded gold score or level"
            entry["mae"] = round(mae, 4)
            entry["within_1"] = round(within1, 4)
            entry["qwk"] = round(quadratic_weighted_kappa(
                [int(round(float(p["expected"]))) for p in sel],
                [int(round(float(p["answer"].get("score", p["answer"].get("level", 0)))))
                 for p in sel], k=max(2, max(len(p["probs"]) for p in sel))), 4)
        if tname in ("choice", "noul", "score"):
            briers = []
            for p in sel:
                probs = p["probs"]
                if not probs:
                    continue
                if tname == "noul":
                    gold_key = "true" if bool(p["expected"]) else "false"
                elif tname == "score":
                    gold_key = str(int(round(float(p["expected"]))))
                else:
                    gold_key = str(p["expected"])
                briers.append(sum((float(v) - (1.0 if k == gold_key else 0.0)) ** 2
                                  for k, v in probs.items()))
            entry["brier"] = round(float(np.mean(briers)), 4) if briers else None
        rep[tname] = entry
    accs = [p["correct"] for p in preds]
    rep["overall"] = {"accuracy": round(float(np.mean(accs)), 4)}
    rep["overall"]["mode_accuracy"] = round(float(np.mean([p["mode_correct"] for p in preds])), 4)
    benchmark = soft_benchmark_metrics(preds)
    if benchmark is not None:
        rep["soft_benchmark"] = benchmark
    return rep


def evaluate_suite(agent, rows: List[Dict], name: str = "suite", batch_size: int = 32) -> Dict:
    return metrics_from_predictions(collect_predictions(agent, rows, batch_size), name)


def order_flip_rate(agent, rows_a: List[Dict], rows_b: List[Dict], batch_size: int = 32) -> float:
    """Fraction of paired cases where the argmax answer changes under option
    permutation. laya: 0.150 at 20 options (MASSIVE-en), 0.23 multilingual."""
    preds_a = agent.predict_batch([r["state"] for r in rows_a],
                                  [r["questions"] for r in rows_a], batch_size)
    preds_b = agent.predict_batch([r["state"] for r in rows_b],
                                  [r["questions"] for r in rows_b], batch_size)
    flips = total = 0
    for pa, pb, rb in zip(preds_a, preds_b, rows_b):
        for qid, q in rb["questions"].items():
            if q.get("type", "choice") != "choice":
                continue
            aa, ab = pa["answers"].get(qid), pb["answers"].get(qid)
            if not aa or not ab:
                continue
            total += 1
            if aa.get("choice") != ab.get("choice"):
                flips += 1
    return flips / max(total, 1)


def probability_drift(agent, rows_a: List[Dict], rows_b: List[Dict], batch_size: int = 32) -> float:
    """Mean L1 drift of the probability vector under permutation (0 = invariant)."""
    preds_a = agent.predict_batch([r["state"] for r in rows_a],
                                  [r["questions"] for r in rows_a], batch_size)
    preds_b = agent.predict_batch([r["state"] for r in rows_b],
                                  [r["questions"] for r in rows_b], batch_size)
    drifts = []
    for pa, pb, rb in zip(preds_a, preds_b, rows_b):
        for qid, q in rb["questions"].items():
            if q.get("type", "choice") != "choice":
                continue
            aa, ab = pa["answers"].get(qid), pb["answers"].get(qid)
            if not aa or not ab:
                continue
            keys = sorted(aa["probabilities"].keys())
            drifts.append(sum(abs(aa["probabilities"][k] - ab["probabilities"].get(k, 0.0))
                              for k in keys))
    return float(np.mean(drifts)) if drifts else 0.0


def full_eval(agent, test_suites: Dict[str, List[Dict]], batch_size: int = 32) -> Dict:
    """Standard demo battery: every suite + order-flip on the twin pair."""
    report: Dict[str, Dict] = {}
    for name, rows in test_suites.items():
        if name == "orderflip":
            continue
        report[name] = evaluate_suite(agent, rows, name, batch_size)
    if "orderflip" in test_suites:
        base = test_suites.get("choice16")
        if base is not None:
            n = min(len(base), len(test_suites["orderflip"]))
            report["order_flip_rate"] = round(order_flip_rate(
                agent, base[:n], test_suites["orderflip"][:n], batch_size), 4)
            report["probability_drift_l1"] = round(probability_drift(
                agent, base[:n], test_suites["orderflip"][:n], batch_size), 4)
    return report


# ---------------------------------------------------------------------------
# Phase 2D/2E metric extensions: macro-F1, QWK, risk-coverage, AUPRC, language

def _confusion(y_true, y_pred, labels):
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1
    return cm, labels


def macro_f1(y_true, y_pred, labels=None) -> float:
    """Macro-averaged F1. Labels default to the union observed."""
    y_true = [str(x) for x in y_true]
    y_pred = [str(x) for x in y_pred]
    labels = [str(l) for l in labels] if labels else sorted(set(y_true) | set(y_pred))
    f1s = []
    for l in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == l and p == l)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != l and p == l)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == l and p != l)
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def quadratic_weighted_kappa(y_true, y_pred, k: int) -> float:
    """QWK over ordinal levels 0..k-1. Returns NaN if either empty/degenerate."""
    y_true = np.asarray([int(x) for x in y_true])
    y_pred = np.asarray([int(x) for x in y_pred])
    if len(y_true) == 0:
        return float("nan")
    O = np.zeros((k, k), dtype=np.float64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < k and 0 <= p < k:
            O[t, p] += 1
    O /= O.sum()
    w = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            w[i, j] = (i - j) ** 2 / max(k - 1, 1) ** 2
    t_hist = O.sum(1, keepdims=True)
    p_hist = O.sum(0, keepdims=True)
    E = t_hist @ p_hist
    num = (w * O).sum()
    den = (w * E).sum()
    if den == 0:
        return float("nan")
    return float(1 - num / den)


def risk_coverage_curve(conf, correct):
    """Sorted-descending selective risk/coverage. Returns (coverages, risks)."""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    order = np.argsort(-conf, kind="mergesort")
    c = correct[order]
    n = len(c)
    covered = np.arange(1, n + 1)
    risks = 1.0 - np.cumsum(c) / covered  # errors / covered
    return covered / max(n, 1), risks


def auprc_error(score, correct) -> float:
    """Average precision for ERROR detection given an error score (1-correct
    ranking quality of the abstention signal). 1.0 = perfect, ~base rate = useless."""
    score = np.asarray(score, dtype=np.float64)
    err = 1 - np.asarray(correct, dtype=np.float64)
    pos = err.sum()
    if pos == 0 or pos == len(err):
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    sorted_score, sorted_errors = score[order], err[order]
    total_true, total_seen, ap, start = 0.0, 0, 0.0, 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_score[end] == sorted_score[start]:
            end += 1
        group_true = sorted_errors[start:end].sum()
        total_true += group_true
        total_seen += end - start
        ap += group_true * total_true / total_seen
        start = end
    return float(ap / pos)



def selective_metrics(conf, correct, coverages=(0.5, 0.7, 0.8, 0.9)) -> dict:
    """Full selective-prediction summary: AUROC/AUPRC of error detection and
    risk at fixed coverages."""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    cov, risks = risk_coverage_curve(conf, correct)
    out = {"n": int(len(conf)),
           "auroc_error": round(selective_auroc(1 - conf, 1 - correct), 4),
           "auprc_error": round(auprc_error(1 - conf, correct), 4)}
    for c in coverages:
        idx = int(np.searchsorted(cov, c, side="left"))  # first index with coverage >= c
        idx = min(idx, len(risks) - 1)
        out[f"risk_at_{int(c * 100)}"] = round(float(risks[idx]), 4)
    out["curve"] = {"coverage": [round(float(x), 4) for x in cov[:: max(1, len(cov) // 20)]],
                    "risk": [round(float(x), 4) for x in risks[:: max(1, len(risks) // 20)]]}
    return out


def by_language(preds: List[Dict]) -> Dict:
    """Per-language metric breakdown (rows carry an optional `language` field)."""
    langs = {}
    for p in preds:
        langs.setdefault(p.get("language") or "und", []).append(p)
    out = {}
    for lang, group in sorted(langs.items()):
        out[lang] = {"n": len(group),
                     "accuracy": round(float(np.mean([p["correct"] for p in group])), 4)}
    macro = float(np.mean([v["accuracy"] for v in out.values()])) if out else 0.0
    return {"per_language": out, "languages": len(out), "macro_accuracy": round(macro, 4)}

def _gold_key(p: Dict, tname: str) -> str:
    exp = p["expected"]
    if tname == "noul":
        return "true" if bool(exp) else "false"
    if tname == "score":
        return str(int(round(float(exp))))
    return str(exp)


def _pred_key(p: Dict, tname: str) -> str:
    a = p["answer"]
    if tname == "noul":
        return "true" if float(a.get("noul", 0.5)) >= 0.5 else "false"
    if tname == "score":
        return str(int(round(float(a.get("score", a.get("level", 0))))))
    return str(a.get("choice"))
