"""Training loop.

Soft-CE + Brier against target distributions (label-smoothed one-hot from
`expected`, or teacher `gold` probabilities), CORAL for ordinal rows, BCE for
the abstention head against online top-1 correctness. Calibration holdout is
split BEFORE training; temperatures, histogram binning and abstention
thresholds are fitted on it after the last epoch and shipped in the
checkpoint — laya ships no fitted temperatures on its multilingual checkpoint.
"""
from __future__ import annotations

import math
import os
import random
import time

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from .agent import LeafAnt
from .format import encode_batch, normalize_questions, slot_target_from
from .losses import abstention_loss, decision_loss
from .model import LeafAntModel, correctness


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 32
    lr: float = 1e-3                 # tiny from-scratch default; 5e-3+ oscillates at the uniform saddle
    hf_lr: float = 2e-5              # used automatically when an HF tower is present
    weight_decay: float = 0.01
    label_smoothing: float = 0.05
    brier_w: float = 0.25
    rps_w: float = 0.1
    abstain_w: float = 0.5
    shuffle_options: bool = True
    calib_frac: float = 0.1
    calib_max: int = 800
    max_state_len: int = 160
    max_opt_len: int = 48
    seed: int = 42
    grad_clip: float = 1.0
    device: str = "cpu"
    log_every: int = 100
    grad_accum: int = 1
    amp: str = "none"
    gradient_checkpointing: bool = True
    warmup_steps: int = 50
    checkpoint_every_steps: int = 100
    max_steps: Optional[int] = None
    max_seconds: Optional[float] = None


def _pad_slot(t: torch.Tensor, Kmax: int) -> torch.Tensor:
    """Pad a [M, k] slot-target matrix to [M, Kmax] for batch concat."""
    if t.size(1) == Kmax:
        return t
    if t.size(1) > Kmax:
        return t[:, :Kmax]
    out = torch.zeros(t.size(0), Kmax)
    out[:, :t.size(1)] = t
    return out


def _is_hf(model: LeafAntModel) -> bool:
    return model.config.get("tower", {}).get("kind") == "hf" or \
        model.config.get("state_tower", {}).get("kind") == "hf"


def _permute_item(item: Dict, rng: random.Random) -> Dict:
    """Permute choice option slots + matching target columns (regularizer)."""
    out = dict(item)
    qs, slot, level = item["questions"], item["slot_target"], item["level_target"]
    new_qs, new_slot = [], slot.clone()
    decision = item.get("decision_target")
    new_decision = decision.clone() if decision is not None else None
    for qi, q in enumerate(qs):
        if q["qtype"] == 0 and len(q["options"]) > 1:
            order = list(range(len(q["options"])))
            rng.shuffle(order)
            permuted = {**q, "options": [q["options"][i] for i in order]}
            if "labels" in q:
                permuted["labels"] = [q["labels"][i] for i in order]
            new_qs.append(permuted)
            new_slot[qi, :len(order)] = slot[qi, order]
            if new_decision is not None:
                new_decision[qi] = order.index(int(decision[qi]))
        else:
            new_qs.append(q)
    out["questions"], out["slot_target"] = new_qs, new_slot
    if new_decision is not None:
        out["decision_target"] = new_decision
    return out


def finetune(train_rows: List[Dict], config: TrainConfig, model: Optional[LeafAntModel] = None,
             agent: Optional[LeafAnt] = None, out_dir: Optional[str] = None,
             eval_rows: Optional[List[Dict]] = None, quiet: bool = False,
             resume: Optional[str] = None) -> tuple:
    """Use the same resumable trainer for single-task and mixed-task runs."""
    from .multitask import MultiTaskConfig, finetune_multitask
    if agent is None and model is not None:
        agent = LeafAnt(model, build_tok_for(model), model.config, None, config.device)
    cfg = MultiTaskConfig(**vars(config))
    return finetune_multitask(train_rows, cfg, agent=agent, out_dir=out_dir,
                              resume=resume, quiet=quiet, validation_rows=eval_rows)


def build_tok_for(model: LeafAntModel):
    from .tokenizer import build_tokenizer
    return build_tokenizer(model.config.get("tokenizer", {"kind": "hash", "vocab_size": 8192}))
