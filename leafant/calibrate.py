"""Calibration — per-(type, k-bucket) temperature, ECE, histogram binning,
abstention thresholds. Ships *fitted* temperatures with every checkpoint:
laya's multilingual checkpoint ships none, and its [0.5, 5] clamp cannot
express what its own zh data needs (T=10.23). Clamp range here is wider and
configurable.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

TEMP_MIN, TEMP_MAX = 0.2, 20.0


def k_bucket(k: int) -> str:
    if k <= 2:
        return "2"
    if k <= 5:
        return "3-5"
    if k <= 10:
        return "6-10"
    if k <= 20:
        return "11-20"
    return "21+"


def temp_bucket(qtype: int, k: int) -> str:
    return f"{('choice', 'score', 'noul')[qtype]}:{k_bucket(k)}"


def ece_score(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """Equal-width Expected Calibration Error over max-prob confidence."""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        sel = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if sel.any():
            ece += sel.mean() * abs(conf[sel].mean() - correct[sel].mean())
    return float(ece)


def fit_one_temperature(z: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                        min_n: int = 10) -> float:
    """LBFGS on log-temperature minimizing NLL of softmax(z / T) vs target."""
    if z.numel() == 0 or z.shape[0] < min_n:
        return 1.0
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        t = log_t.exp().clamp(TEMP_MIN, TEMP_MAX)
        loss = torch.nn.functional.cross_entropy(
            (z / t).masked_fill(~mask, -1e4), target)
        loss.backward()
        return loss

    try:
        opt.step(closure)
    except Exception:
        return 1.0
    return float(log_t.exp().clamp(TEMP_MIN, TEMP_MAX).item())


def fit_temperature_map(records: List[Dict], min_bucket_n: int = 200, min_type_n: int = 10,
                        ece_holdout_frac: float = 0.2, seed: int = 20260922) -> Dict:
    """records: [{qtype, k, logits(list), target(list), mask(list)}].

    Fits one temperature per (type, k-bucket) with a type-level fallback, and
    reports ECE before/after on a stratified holdout slice.
    """
    buckets: Dict[str, List[Dict]] = {}
    for r in records:
        buckets.setdefault(temp_bucket(r["qtype"], r["k"]), []).append(r)
    rng = np.random.RandomState(seed)
    fit_buckets, eval_buckets = {}, {}
    for bucket, group in buckets.items():
        order = rng.permutation(len(group))
        n_eval = max(1, int(len(group) * ece_holdout_frac)) if len(group) >= 5 else 0
        eval_buckets[bucket] = [group[i] for i in order[:n_eval]]
        fit_buckets[bucket] = [group[i] for i in order[n_eval:]]
    types: Dict[int, List[Dict]] = {}
    for group in fit_buckets.values():
        for r in group:
            types.setdefault(r["qtype"], []).append(r)

    tmap: Dict[str, float] = {}
    report: Dict[str, Dict] = {}
    for tname, trecs in types.items():
        t_fit = fit_type_temperature(trecs, min_type_n)
        tmap[f"{('choice','score','noul')[tname]}:default"] = t_fit
    for bname, brecs in buckets.items():
        fit_recs = fit_buckets[bname]
        if len(fit_recs) >= min_bucket_n:
            t_fit = fit_bucket_temperature(fit_recs)
        else:
            t_fit = tmap[f"{('choice','score','noul')[brecs[0]['qtype']]}:default"]
        tmap[bname] = t_fit
        heldout = eval_buckets[bname]
        before, after = _ece_before_after(heldout, t_fit, 1.0, seed) if heldout else (None, None)
        report[bname] = {"n": len(brecs), "n_fit": len(fit_recs), "n_ece_holdout": len(heldout), "temperature": t_fit,
                         "ece_before": round(before, 4) if before is not None else None,
                         "ece_after": round(after, 4) if after is not None else None}
    return {"temperature": tmap, "report": report}


def _stack(recs: List[Dict]):
    kmax = max(len(r["logits"]) for r in recs)
    z = torch.full((len(recs), kmax), -1e4)
    mask = torch.zeros(len(recs), kmax, dtype=torch.bool)
    tgt = torch.zeros(len(recs), kmax)
    for i, r in enumerate(recs):
        n = len(r["logits"])
        z[i, :n] = torch.tensor(r["logits"], dtype=torch.float32)
        mask[i, :n] = torch.tensor(r["mask"], dtype=torch.bool)
        tgt[i, :n] = torch.tensor(r["target"], dtype=torch.float32)
    return z, tgt, mask


def fit_type_temperature(recs: List[Dict], min_n: int = 10) -> float:
    if recs[0]["qtype"] == 1:  # score rows calibrate on level argmax NLL proxy: skip
        return 1.0
    z, tgt, mask = _stack(recs)
    return fit_one_temperature(z, tgt, mask, min_n=min_n)


def fit_bucket_temperature(recs: List[Dict]) -> float:
    if recs[0]["qtype"] == 1:
        return 1.0
    z, tgt, mask = _stack(recs)
    return fit_one_temperature(z, tgt, mask)


def _record_probs(record: Dict, temperature: float = 1.0):
    if record["qtype"] == 1:
        if "probabilities" not in record:
            raise ValueError("score calibration needs the model's ordinal probabilities")
        p = np.asarray(record["probabilities"], dtype=np.float64)
        return p / p.sum()
    logits = np.asarray(record["logits"], dtype=np.float64)
    mask = np.asarray(record["mask"], dtype=bool)
    z = (logits - logits[mask].max()) / temperature
    p = np.where(mask, np.exp(z), 0.0)
    return p / p.sum()


def _confidence_and_prediction(record, probabilities):
    if record["qtype"] == 1:
        index = int(round(float(np.arange(len(probabilities)) @ probabilities)))
    elif record["qtype"] == 2:
        index = int(probabilities[1] >= .5)
    else:
        index = int(probabilities.argmax())
    return float(probabilities[index]), index


def _target_decision(record):
    if record.get("target_decision") is not None:
        return int(record["target_decision"])
    return int(np.asarray(record["target"])[np.asarray(record["mask"], dtype=bool)].argmax())


def _ece_before_after(recs: List[Dict], temperature: float, holdout_frac: float, seed: int):
    n_eval = max(1, int(len(recs) * holdout_frac))
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(recs))[:n_eval]
    conf_b, cor_b, conf_a, cor_a = [], [], [], []
    for i in idx:
        r = recs[i]
        z = np.asarray(r["logits"], dtype=np.float64)
        m = np.asarray(r["mask"], dtype=bool)
        t = np.asarray(r["target"], dtype=np.float64)
        pb = _record_probs(r)
        pa = _record_probs(r, temperature)
        gold = _target_decision(r)
        before_conf, before_pred = _confidence_and_prediction(r, pb)
        after_conf, after_pred = _confidence_and_prediction(r, pa)
        conf_b.append(before_conf); cor_b.append(int(before_pred == gold))
        conf_a.append(after_conf); cor_a.append(int(after_pred == gold))
    return ece_score(np.array(conf_b), np.array(cor_b)), ece_score(np.array(conf_a), np.array(cor_a))


def fit_histogram_binning(records: List[Dict], tmap: Dict[str, float], bins: int = 15,
                          min_n: int = 200) -> Dict[str, Dict]:
    """Per-bucket histogram binning over calibrated max-prob → empirical accuracy."""
    buckets: Dict[str, List[Dict]] = {}
    for r in records:
        buckets.setdefault(temp_bucket(r["qtype"], r["k"]), []).append(r)
    bmap: Dict[str, Dict] = {}
    for bname, recs in buckets.items():
        if len(recs) < min_n:
            continue
        T = tmap.get(bname, tmap.get(f"{('choice','score','noul')[recs[0]['qtype']]}:default", 1.0))
        conf, cor = [], []
        for r in recs:
            z = np.asarray(r["logits"], dtype=np.float64)
            m = np.asarray(r["mask"], dtype=bool)
            t = np.asarray(r["target"], dtype=np.float64)
            p = _record_probs(r, T)
            confidence, prediction = _confidence_and_prediction(r, p)
            conf.append(confidence)
            cor.append(int(prediction == _target_decision(r)))
        edges = np.linspace(0.0, 1.0, bins + 1)
        mapping = []
        for i in range(bins):
            sel = [j for j in range(len(conf)) if edges[i] <= conf[j] <= edges[i + 1]]
            mapping.append(float(np.mean([cor[j] for j in sel])) if sel else (edges[i] + edges[i + 1]) / 2)
        bmap[bname] = {"bins": bins, "edges": edges.tolist(), "values": mapping}
    return bmap


def apply_histogram(bmap: Dict, bucket: str, conf: float) -> float:
    entry = bmap.get(bucket)
    if not entry:
        return conf
    b = min(int(conf * entry["bins"]), entry["bins"] - 1)
    return float(entry["values"][b])


def fit_abstention_thresholds(records: List[Dict], tmap: Dict[str, float],
                              target_error: float = 0.10, min_n: int = 100) -> Dict[str, float]:
    """Smallest confidence cutoff whose accepted-set error ≤ target, per bucket."""
    buckets: Dict[str, List[Dict]] = {}
    for r in records:
        buckets.setdefault(temp_bucket(r["qtype"], r["k"]), []).append(r)
    out: Dict[str, float] = {}
    for bname, recs in buckets.items():
        if len(recs) < min_n:
            continue
        T = tmap.get(bname, 1.0)
        conf, cor = [], []
        for r in recs:
            z = np.asarray(r["logits"], dtype=np.float64)
            m = np.asarray(r["mask"], dtype=bool)
            t = np.asarray(r["target"], dtype=np.float64)
            p = _record_probs(r, T)
            confidence, prediction = _confidence_and_prediction(r, p)
            conf.append(confidence)
            cor.append(int(prediction == _target_decision(r)))
        pairs = sorted(zip(conf, cor), reverse=True)
        n_acc = n_err = 0
        tau = 0.0
        best = None
        from itertools import groupby
        for confidence, tied in groupby(pairs, key=lambda pair: pair[0]):
            group = list(tied)
            n_acc += len(group)
            n_err += sum(1 - int(ok) for _, ok in group)
            if n_acc >= 20 and n_err / n_acc <= target_error:
                best = confidence
        out[bname] = float(best) if best is not None else 1.000001
    return out


def selective_auroc(conf: np.ndarray, correct: np.ndarray) -> float:
    """AUROC of confidence as an error predictor (risk-coverage quality).

    Tie-aware Mann–Whitney U, no scipy dependency. laya's es-phone gate
    measures AUROC 0.72; the trained abstention head should beat it.
    """
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.int64)
    pos = int(correct.sum())
    neg = len(correct) - pos
    if pos == 0 or neg == 0 or len(conf) == 0:
        return 0.5
    order = np.argsort(conf, kind="mergesort")
    sorted_c = conf[order]
    ranks = np.empty(len(conf), dtype=np.float64)
    i = 0
    r = 1
    while i < len(sorted_c):
        j = i
        while j + 1 < len(sorted_c) and sorted_c[j + 1] == sorted_c[i]:
            j += 1
        avg = (r + (r + (j - i))) / 2.0
        ranks[order[i:j + 1]] = avg
        r = j + 2
        i = j + 1
    return float((ranks[correct == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))
