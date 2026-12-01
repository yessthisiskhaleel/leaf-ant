"""Question normalization + bi-encoder batch encoding.

Core design difference vs laya: the state is encoded ONCE per row in its own
tower; every option is encoded as its own short sequence (full per-option
budget, never competing for a shared `head_max_len`). A cross-attention layer
lets option tokens read the state. This is what removes the option-count cliff
that caps laya at ~4 tokens/option on 77-way questions.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence

import torch

from .tokenizer import CLS, SEP

from .question_schema import (
    CHOICE, SCORE, NOUL, QTYPES, QTYPE_NAMES, MAX_OPTIONS, MAX_SCORE_LEVELS, add_answer_metadata,
    choice_definitions, labeled_choice_options, normalize_question, normalize_questions, serialize_state,
)


def _encode_option_prefix(tokenizer, q: Dict) -> str:
    tname = QTYPE_NAMES[q["qtype"]]
    ins = q["instructions"].replace("[MASK]", " ").strip()
    return f"{tname} question: {ins} | option: " if ins else f"{tname} question | option: "


class EncodedBatch:
    """Flat question-major batch: N total options across M questions across B rows."""

    def __init__(self, state_ids, state_mask, opt_ids, opt_mask, opt_qidx, q_row, q_k, qtype,
                 questions: List[Dict], n_rows: int, slot_target: Optional[torch.Tensor] = None,
                 level_target: Optional[torch.Tensor] = None, opt_slot: Optional[torch.Tensor] = None,
                 decision_target: Optional[torch.Tensor] = None):
        self.state_ids, self.state_mask = state_ids, state_mask
        self.opt_ids, self.opt_mask = opt_ids, opt_mask
        self.opt_qidx, self.q_row, self.q_k, self.qtype = opt_qidx, q_row, q_k, qtype
        self.questions = questions
        self.n_rows = n_rows
        self.slot_target = slot_target      # [M, Kmax] prob distribution over option slots
        self.level_target = level_target    # [M] float level (score rows only, else NaN)
        self.opt_slot = opt_slot            # [N] position of each option within its question
        self.decision_target = decision_target  # [M] hard target for the served decision rule

    def to(self, device):
        for name in ("state_ids", "state_mask", "opt_ids", "opt_mask", "opt_qidx", "q_row", "q_k", "qtype"):
            setattr(self, name, getattr(self, name).to(device))
        if getattr(self, "question_ids", None) is not None:
            self.question_ids = self.question_ids.to(device)
            self.question_mask = self.question_mask.to(device)
        if self.opt_slot is not None:
            self.opt_slot = self.opt_slot.to(device)
        if self.slot_target is not None:
            self.slot_target = self.slot_target.to(device)
        if self.level_target is not None:
            self.level_target = self.level_target.to(device)
        if self.decision_target is not None:
            self.decision_target = self.decision_target.to(device)
        return self


def encode_batch(tokenizer, states: Sequence, questions_per_row: List[List[Dict]],
                 max_state_len: int = 256, max_opt_len: int = 64, device="cpu",
                 separate_questions: bool = False, max_question_len: int = 128) -> EncodedBatch:
    if len(states) != len(questions_per_row):
        raise ValueError("states and questions must have the same length")
    if not states:
        raise ValueError("encode_batch requires at least one state")
    if max_state_len < 1 or max_opt_len < 8:
        raise ValueError("token budgets must be positive; max_opt_len must be at least 8")
    state_texts = [serialize_state(s) for s in states]
    # states
    full_state_ids = [tokenizer.encode(t) for t in state_texts]
    s_ids = [ids[:max_state_len] or [tokenizer.specials.get("[UNK]", 3)] for ids in full_state_ids]
    Ls = max(len(x) for x in s_ids)
    sep = tokenizer.specials.get("sep", SEP)
    cls = tokenizer.specials.get("cls", CLS)
    pad = tokenizer.specials.get("pad", tokenizer.specials.get("[PAD]", 0))
    state_ids = torch.full((len(s_ids), Ls + 2), pad, dtype=torch.long)
    state_mask = torch.zeros(len(s_ids), Ls + 2, dtype=torch.long)
    for i, ids in enumerate(s_ids):
        state_ids[i, 0] = cls
        state_ids[i, 1:len(ids) + 1] = torch.tensor(ids, dtype=torch.long)
        state_ids[i, len(ids) + 1] = sep
        state_mask[i, :len(ids) + 2] = 1
    # options: per question, prefix tokens shared; option text appended
    opt_ids_l: List[List[int]] = []
    opt_qidx_l: List[int] = []
    opt_slot_l: List[int] = []
    questions: List[Dict] = []
    question_ids_l = []
    question_truncated = []
    q_row_l: List[int] = []
    q_k_l: List[int] = []
    qtype_l: List[int] = []
    for b, qs in enumerate(questions_per_row):
        for q in qs:
            m = len(questions)
            question_tokens = tokenizer.encode(_encode_option_prefix(tokenizer, q))
            question_ids_l.append(question_tokens[:max_question_len] or [3])
            question_truncated.append(len(question_tokens) > (max_question_len if separate_questions else max(4, max_opt_len // 4)))
            prefix = f"{QTYPE_NAMES[q['qtype']]} option:" if separate_questions else _encode_option_prefix(tokenizer, q)
            pre_ids = tokenizer.encode(prefix)[:max(4, max_opt_len // 4)]
            for si, opt_text in enumerate(q["options"]):
                o = tokenizer.encode(opt_text)[:max_opt_len - len(pre_ids)] or [3]
                opt_ids_l.append(pre_ids + o)
                opt_qidx_l.append(m)
                opt_slot_l.append(si)
            questions.append(q)
            q_row_l.append(b)
            q_k_l.append(len(q["options"]))
            qtype_l.append(q["qtype"])
    if not opt_ids_l:  # no questions at all — degenerate but must not crash
        opt_ids_l = [[3]]
        opt_qidx_l = [0]
        opt_slot_l = [0]
        questions = [normalize_question("_dummy", {"type": "choice", "criteria": ["a", "b"]})]
        q_row_l = [0]
        q_k_l = [2]
        qtype_l = [CHOICE]
    Lo = max(len(x) for x in opt_ids_l)
    N = len(opt_ids_l)
    opt_ids = torch.full((N, Lo), pad, dtype=torch.long)
    opt_mask = torch.zeros(N, Lo, dtype=torch.long)
    for i, ids in enumerate(opt_ids_l):
        opt_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        opt_mask[i, :len(ids)] = 1
    M = len(questions)
    Kmax = max(q_k_l)
    batch = EncodedBatch(
        state_ids, state_mask, opt_ids, opt_mask,
        torch.tensor(opt_qidx_l, dtype=torch.long),
        torch.tensor(q_row_l, dtype=torch.long),
        torch.tensor(q_k_l, dtype=torch.long),
        torch.tensor(qtype_l, dtype=torch.long),
        questions, len(states),
        opt_slot=torch.tensor(opt_slot_l, dtype=torch.long))
    if separate_questions and question_ids_l:
        width = max(len(ids) for ids in question_ids_l)
        batch.question_ids = torch.full((len(question_ids_l), width), pad, dtype=torch.long)
        batch.question_mask = torch.zeros_like(batch.question_ids)
        for i, ids in enumerate(question_ids_l):
            batch.question_ids[i, :len(ids)] = torch.tensor(ids)
            batch.question_mask[i, :len(ids)] = 1
    batch.opt_cache_keys = [(tuple(ids), tuple([1] * len(ids))) for ids in opt_ids_l]
    if separate_questions and question_ids_l:
        batch.question_cache_keys = [(tuple(ids), tuple([1] * len(ids))) for ids in question_ids_l]
    batch.question_truncated = question_truncated
    batch.state_original_lengths = [len(ids) for ids in full_state_ids]
    batch.state_used_lengths = [min(len(ids), max_state_len) for ids in full_state_ids]
    if device not in (None, "cpu"):
        batch = batch.to(torch.device(device))
    return batch


def slot_target_from(expected, questions: List[Dict], label_smoothing: float = 0.0,
                     gold_probs: Optional[Dict] = None):
    """Build [M, Kmax] soft targets and [M] level targets from expected answers.

    `expected` is laya-compatible: {qid: label|True|False|level}. `gold_probs`
    optionally carries teacher distributions {qid: {label: p} | {"true"/"false": p}}.
    """
    M = len(questions)
    Kmax = max(len(q["options"]) for q in questions)
    slot = torch.zeros(M, Kmax)
    level = torch.full((M,), float("nan"))
    for m, q in enumerate(questions):
        k = len(q["options"])
        qid = q["id"]
        if q["qtype"] == SCORE:
            raw = expected.get(qid)
            if raw is None:
                raise ValueError(f"missing expected for {qid!r}")
            lvl = float(raw)
            if not 0 <= lvl <= k - 1:
                raise ValueError(f"score target for {qid!r} must be in 0..{k - 1}")
            lo = int(lvl)
            frac = lvl - lo
            if lo >= k - 1 and frac > 0:
                lo, frac = k - 2, 1.0
            slot[m, min(lo, k - 1)] += (1.0 - frac)
            if frac > 0:
                slot[m, min(lo + 1, k - 1)] += frac
            level[m] = lvl
            score_gold = gold_probs.get(qid) if gold_probs else None
            if isinstance(score_gold, dict):
                slot[m, :k] = torch.tensor([float(score_gold.get(str(i), 0.0)) for i in range(k)])
        elif q["qtype"] == NOUL:
            raw = expected.get(qid)
            if gold_probs and qid in gold_probs and isinstance(gold_probs[qid], dict):
                p_true = float(gold_probs[qid].get("true", 1.0 - float(gold_probs[qid].get("false", 0.0))))
                slot[m, 1] = p_true
                slot[m, 0] = 1.0 - p_true
            else:
                if raw is None:
                    raise ValueError(f"missing expected for {qid!r}")
                if not isinstance(raw, bool):
                    raise ValueError(f"noul target for {qid!r} must be boolean")
                p_true = 1.0 if raw else 0.0 if raw is not None else 0.5
                slot[m, 1] = p_true
                slot[m, 0] = 1.0 - p_true
        else:
            labels = q.get("labels") or [o.split(":")[0].strip() for o in q["options"]]
            gp = gold_probs.get(qid) if gold_probs else None
            if isinstance(gp, dict):
                for lab, p in gp.items():
                    if lab in labels:
                        slot[m, labels.index(lab)] = float(p)
            else:
                idx = labels.index(str(expected.get(qid)))
                slot[m, idx] = 1.0
            if label_smoothing > 0:
                slot[m, :k] = (1 - label_smoothing) * slot[m, :k] + label_smoothing / k
        if not torch.isfinite(slot[m, :k]).all() or (slot[m, :k] < 0).any():
            raise ValueError(f"invalid target probabilities for {qid!r}")
        total = slot[m, :k].sum()
        if total <= 0:
            raise ValueError(f"target distribution for {qid!r} has no mass on offered labels")
        slot[m, :k] /= total
    return slot, level


def decision_target_from(expected, questions, soft_target=None):
    """Separate hard decision labels from probability-distribution supervision."""
    result = []
    for index, q in enumerate(questions):
        value = expected.get(q["id"])
        if q["qtype"] == SCORE:
            target = int(round(float(value)))
        elif q["qtype"] == NOUL and isinstance(value, bool):
            target = int(value)
        elif q["qtype"] == CHOICE and value is not None:
            target = q["labels"].index(str(value))
        elif soft_target is not None:
            target = int(soft_target[index, :len(q["options"])].argmax())
        else:
            raise ValueError(f"missing hard decision target for {q['id']!r}")
        result.append(target)
    return torch.tensor(result, dtype=torch.long)
