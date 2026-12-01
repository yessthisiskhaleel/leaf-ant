"""Training objectives.

Primary loss is soft cross-entropy against target distributions (teacher soft
labels or smoothed one-hot) plus a Brier term — laya's own Gate D ablation
(research/scripts/step4_benchmark/GATE_D_RESULTS.md) found its RLCD policy
gradient added +0.0002 paired accuracy over soft-CE, i.e. nothing. We skip the
GRPO machinery entirely. Ordinal rows train the CORAL cumulative head with
binary CEs; an optional ranked-probability-score term sharpens ordinal shape.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

NEG = -1e4


def soft_ce_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits.masked_fill(~mask, NEG), dim=-1)
    return -(target * logp * mask.float()).sum(-1).mean()


def brier_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(logits.float().masked_fill(~mask, NEG), dim=-1)
    diff = (p - target) * mask.float()
    return (diff * diff).sum(-1).mean()


def coral_loss(cum_logits: torch.Tensor, level_target: torch.Tensor, slot_mask: torch.Tensor,
               target_probs: torch.Tensor = None) -> torch.Tensor:
    """Binary CEs on the cumulative targets P(y ≤ i) for i = 0..k-2.

    cum_logits already include the model's per-level CORAL bias; thresholds are
    slots 0..k-2 of each row.
    """
    k = slot_mask.sum(-1)
    idx = torch.arange(cum_logits.size(1), device=cum_logits.device)
    is_thr = (idx[None] < (k[:, None] - 1)) & slot_mask
    # cum_i = P(y ≤ i): 1 once the level index i reaches y
    gold_cdf = torch.cumsum(target_probs.float(), dim=-1) if target_probs is not None else \
        (idx[None] >= level_target.round()[:, None]).float()
    loss = F.binary_cross_entropy_with_logits(cum_logits.float(), gold_cdf, reduction="none")
    loss = loss * is_thr.float()
    denom = is_thr.float().sum().clamp(min=1.0)
    return loss.sum() / denom


def rps_loss(probs: torch.Tensor, level_target: torch.Tensor, slot_mask: torch.Tensor,
             target_probs: torch.Tensor = None) -> torch.Tensor:
    """Ranked probability score on the derived level distribution (ordinal rows)."""
    k = slot_mask.sum(-1).long()
    gold_cdf = (torch.arange(probs.size(1), device=probs.device)[None]
                >= level_target.round()[:, None]).float()
    if target_probs is not None:
        gold_cdf = torch.cumsum(target_probs.float(), dim=-1)
    pred_cdf = torch.cumsum(probs, dim=-1)
    sq = (pred_cdf - gold_cdf) ** 2
    thresholds = slot_mask & (torch.arange(probs.size(1), device=probs.device)[None] < (k[:, None] - 1))
    return ((sq * thresholds).sum(-1) / (k - 1).clamp_min(1)).mean()


def abstention_loss(act_logits: torch.Tensor, correct: torch.Tensor) -> torch.Tensor:
    """0 = decide, 1 = abstain. Target abstain = NOT correct (error detector)."""
    target = (~correct).long()
    return F.cross_entropy(act_logits, target)


def decision_loss(out: dict, batch, brier_w: float = 0.25, rps_w: float = 0.0) -> dict:
    """Unified loss over a mixed batch: soft-CE(+Brier) for choice/noul,
    CORAL(+optional RPS) for score. Returns dict of scalars."""
    logits, slot_mask, qtype = out["logits"], out["slot_mask"], batch.qtype
    losses = {}
    total = logits.new_zeros(())
    choice_sel = (qtype == 0) | (qtype == 2)
    if choice_sel.any():
        ce = soft_ce_loss(logits[choice_sel], batch.slot_target[choice_sel], slot_mask[choice_sel])
        br = brier_loss(logits[choice_sel], batch.slot_target[choice_sel], slot_mask[choice_sel])
        losses["soft_ce"] = ce.detach()
        losses["brier"] = br.detach()
        total = total + ce + brier_w * br
    score_sel = qtype == 1
    if score_sel.any() and not torch.isnan(batch.level_target[score_sel]).all():
        co = coral_loss(out["cum_logits"][score_sel], batch.level_target[score_sel],
                        slot_mask[score_sel], batch.slot_target[score_sel])
        losses["coral"] = co.detach()
        total = total + co
        if rps_w > 0:
            rps = rps_loss(out["dprobs"][score_sel], batch.level_target[score_sel],
                           slot_mask[score_sel], batch.slot_target[score_sel])
            losses["rps"] = rps.detach()
            total = total + rps_w * rps
    return {"total": total, **losses}
