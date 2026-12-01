"""LeafAntModel — the decision architecture.

Per question: options are scored independently (option tower + cross-attention
into the state), then a permutation-equivariant set mixer lets options compare
against each other. No positional encoding over option slots ⇒ option-order
invariance is structural, not trained-in (laya measures 15–23% order flips at
20 options; here a permutation of options reproduces the same distribution by
construction).

Ordinal `score` questions use a CORAL-style cumulative head: P(level ≤ i) =
sigmoid(logit_i + bias_i), which enforces a valid monotone-CDF distribution —
the fix for laya's slot-0 suppression prior and weak ordinal behavior.

The abstention head consumes the state vector plus decision statistics
(top-1, top1−top2 gap, normalized entropy, k) and is TRAINED against online
correctness labels — laya's shipped act head is constant (AUROC 0.30).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import build_tower
from .set_mixer import AdaptiveSetMixer
from .joint_reader import joint_inputs

NEG = -1e4
CORAL_MAX_LEVELS = 32  # bias table size; slices per question


def cloud_model_config(config):
    """Use one architecture mapping for cloud training and inference profiling."""
    raw = config["model"]
    fields = ["d_model", "n_heads", "set_layers", "separate_question_encoding", "max_question_len",
              "encoder_cache_bytes", "set_mixer", "set_inducing_points", "set_exact_threshold",
              "set_latent_train_probability", "question_conditioned_abstention", "model_name", "architecture_version", "publisher",
              "publisher_url", "publisher_urls", "joint_state_question_encoding"]
    result = {key: raw[key] for key in fields if key in raw}
    result.update(tokenizer={"kind": "hf", "name": raw["backbone"]},
                  tower={"kind": "hf", "name": raw["backbone"], "d_model": raw["d_model"], "max_len": 512},
                  max_state_len=config["data"]["max_state_len"], max_opt_len=config["data"]["max_opt_len"])
    return result


class LeafAntModel(nn.Module):
    def __init__(self, config: Dict, encoder_config: Dict = None):
        super().__init__()
        self.config = dict(config)
        if config.get("question_conditioned_abstention", False) and not config.get("separate_question_encoding", False):
            raise ValueError("question-conditioned abstention requires separate question encoding")
        if config.get("joint_state_question_encoding", False) and not config.get("separate_question_encoding", False):
            raise ValueError("joint reading requires separate question encoding")
        d = int(config.get("d_model", 128))
        self.d_model = d
        state_spec = dict(config.get("tower") or config.get("state_tower") or {})
        state_spec.setdefault("d_model", d)
        self.state_tower = build_tower(state_spec, use_positions=True, encoder_config=encoder_config)
        # ONE shared tower for states and options (standard bi-encoder practice):
        # the same word then has identical representations on both sides, so
        # cross-attention sees token overlap directly. Two unrelated embedding
        # tables would force the model to learn the mapping from scratch.
        self.opt_tower = self.state_tower
        n_heads = int(config.get("n_heads", 4))
        self.cross = nn.MultiheadAttention(d, n_heads, dropout=float(config.get("dropout", 0.1)),
                                           batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        set_kind = config.get("set_mixer", "transformer")
        if set_kind == "adaptive_latent":
            self.mixer = AdaptiveSetMixer(d, n_heads, layers=int(config.get("set_layers", 1)),
                inducing_points=int(config.get("set_inducing_points", 16)),
                exact_threshold=int(config.get("set_exact_threshold", 256)),
                latent_train_probability=float(config.get("set_latent_train_probability", .25)),
                ffn_mult=int(config.get("ffn_mult", 4)), dropout=float(config.get("dropout", .1)))
        elif set_kind == "transformer":
            set_layer = nn.TransformerEncoderLayer(
                d, n_heads, int(config.get("ffn_mult", 4)) * d, float(config.get("dropout", 0.1)),
                batch_first=True, norm_first=True, activation="gelu")
            self.mixer = nn.TransformerEncoder(set_layer, int(config.get("set_layers", 1)),
                                               enable_nested_tensor=False)
        else:
            raise ValueError(f"unknown option set mixer: {set_kind!r}")
        self.scorer = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.coral_bias = nn.Parameter(torch.linspace(-1.0, 1.0, CORAL_MAX_LEVELS))
        self.act_head = nn.Sequential(nn.Linear(d + 4, 64), nn.GELU(), nn.Linear(64, 2))

    # -- pieces -------------------------------------------------------------
    def _pool(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1.0)

    def _cross_attention(self, options, states, batch, state_mask=None, state_rows=None):
        """Project state keys/values once per row instead of once per option."""
        d = self.d_model
        weight = self.cross.in_proj_weight
        bias = self.cross.in_proj_bias
        q = F.linear(options, weight[:d], bias[:d] if bias is not None else None)
        k = F.linear(states, weight[d:2*d], bias[d:2*d] if bias is not None else None)
        v = F.linear(states, weight[2*d:], bias[2*d:] if bias is not None else None)
        heads, width = self.cross.num_heads, d // self.cross.num_heads
        q = q.reshape(q.size(0), q.size(1), heads, width).transpose(1, 2)
        k = k.reshape(k.size(0), k.size(1), heads, width).transpose(1, 2)
        v = v.reshape(v.size(0), v.size(1), heads, width).transpose(1, 2)
        rows = batch.q_row[batch.opt_qidx] if state_rows is None else state_rows
        state_mask = batch.state_mask if state_mask is None else state_mask
        attended = torch.zeros_like(q)
        for row in range(states.size(0)):
            selected = (rows == row).nonzero(as_tuple=True)[0]
            if selected.numel() == 0:
                continue
            n = selected.numel()
            allowed = state_mask[row:row+1, None, None, :].bool()
            attention = F.scaled_dot_product_attention(
                q[selected], k[row:row+1].expand(n, -1, -1, -1),
                v[row:row+1].expand(n, -1, -1, -1), attn_mask=allowed,
                dropout_p=self.cross.dropout if self.training else 0.0)
            attended[selected] = attention
        attended = attended.transpose(1, 2).reshape(options.size(0), options.size(1), d)
        return self.cross.out_proj(attended)

    def forward(self, batch, Kmax=None, option_hidden=None, question_hidden=None, reader_cache=None):
        # Kmax: optional precomputed max option count. Data-dependent .item()
        # calls break torch.export/ONNX tracing; callers with dynamic shapes
        # pass it explicitly, eager callers omit it.
        joint = self.config.get("joint_state_question_encoding", False)
        if joint:
            reader_ids, reader_mask, reader_states, reader_questions = joint_inputs(batch, self.state_tower.max_len)
            Hs = (self.state_tower(reader_ids, reader_mask) if reader_cache is None else
                  reader_cache.encode(self.state_tower, reader_ids, reader_mask))  # [M, Lr, d]
        else:
            Hs = self.state_tower(batch.state_ids, batch.state_mask)       # [B, Ls, d]
        Ho = self.opt_tower(batch.opt_ids, batch.opt_mask) if option_hidden is None else option_hidden
        if self.config.get("separate_question_encoding", False):
            if question_hidden is None:
                question_hidden = self.state_tower(batch.question_ids, batch.question_mask)
            question_pool = self._pool(question_hidden, batch.question_mask)
            Ho = Ho + question_pool[batch.opt_qidx, None, :]
        ca = self._cross_attention(Ho, Hs, batch, state_mask=reader_mask, state_rows=batch.opt_qidx) if joint else \
            self._cross_attention(Ho, Hs, batch)
        Ho2 = self.cross_norm(Ho + ca)
        v = self._pool(Ho2, batch.opt_mask)                                  # [N, d]

        M = int(batch.q_k.shape[0])
        Kmax = int(batch.q_k.max().item()) if Kmax is None else int(Kmax)
        S = torch.zeros(M, Kmax, self.d_model, device=v.device, dtype=v.dtype)
        S[batch.opt_qidx, batch.opt_slot] = v
        slot_mask = torch.arange(Kmax, device=v.device)[None] < batch.q_k[:, None]

        S = self.mixer(S, src_key_padding_mask=~slot_mask)
        logits = self.scorer(S).squeeze(-1)                                  # [M, Kmax]
        logits = logits.masked_fill(~slot_mask, NEG)

        spq = self._pool(Hs, reader_mask) if joint else self._pool(Hs, batch.state_mask)[batch.q_row]
        if self.config.get("question_conditioned_abstention", False):
            spq = spq + question_pool
        probs = torch.softmax(logits.float(), dim=-1)
        live = slot_mask.float()
        k = batch.q_k.clamp(min=2).float()
        top2 = probs.topk(2, dim=-1).values
        top1 = top2[:, 0]
        gap = (top2[:, 0] - top2[:, 1]).clamp(min=0.0)
        with torch.no_grad():
            ent = -(probs * torch.log(probs.clamp_min(1e-9))).sum(-1) / torch.log(k)
        feats = torch.stack([top1, gap, ent, batch.q_k.float() / 64.0], dim=-1)
        act_logits = self.act_head(torch.cat([spq, feats], dim=-1))
        K = logits.size(1)
        b = self.coral_bias[: min(K, CORAL_MAX_LEVELS)]
        if b.size(0) < K:  # choice rows can exceed the CORAL table; bias unused there
            b = torch.cat([b, torch.zeros(K - b.size(0), device=logits.device, dtype=b.dtype)])
        cum_logits = logits + b
        out = {"logits": logits, "cum_logits": cum_logits, "slot_mask": slot_mask, "probs": probs,
               "act_logits": act_logits, "state_pool": spq, "k": batch.q_k,
               "qtype": batch.qtype}
        if joint:
            out.update(reader_state_tokens=reader_states, reader_question_tokens=reader_questions)
        out["dprobs"] = self._decision_probs(out)
        return out

    # -- probability extraction ----------------------------------------------
    def _decision_probs(self, out: Dict) -> torch.Tensor:
        """[M, Kmax] probabilities per question.

        choice/noul: softmax over slots. score: CORAL — cum_p(i) = sigmoid(l_i + b_i)
        for i < k-1, then differences; guaranteed valid + ordered.
        """
        raw, k, qtype = out["logits"].float(), out["k"], out["qtype"]
        cum = out["cum_logits"].float()
        slot_mask = out["slot_mask"]
        probs = torch.zeros_like(raw)
        for t, name in ((0, "choice"), (1, "score"), (2, "noul")):
            sel = qtype == t
            if not sel.any():
                continue
            if name == "score":
                l = cum[sel]
                kk = k[sel]
                idx = torch.arange(l.size(1), device=l.device)
                is_thr = idx[None] < (kk[:, None] - 1)          # slots 0..k-2 are thresholds
                cdf = torch.sigmoid(l)
                cdf = torch.where(is_thr, cdf, torch.ones_like(cdf))
                cdf = torch.cummax(cdf, dim=-1).values           # enforce monotone CDF
                prev = torch.cat([torch.zeros(l.size(0), 1, device=l.device), cdf[:, :-1]], dim=-1)
                p = (cdf - prev).clamp_min(0.0)
                p = p * slot_mask[sel].float()                   # zero beyond each question's k
                p = p / p.sum(-1, keepdim=True).clamp_min(1e-9)
                probs[sel] = p
            else:
                probs[sel] = torch.softmax(raw[sel], dim=-1)
        return probs

    def decision_probs(self, out: Dict) -> torch.Tensor:
        return self._decision_probs(out)


def correctness(probs: torch.Tensor, batch, out: Dict) -> torch.Tensor:
    """Served-decision correctness, separate from soft distribution targets."""
    pred = probs.argmax(-1)
    qtype = batch.qtype
    correct = torch.zeros_like(pred, dtype=torch.bool)
    for t, name in ((0, "choice"), (1, "score"), (2, "noul")):
        sel = qtype == t
        if not sel.any():
            continue
        if getattr(batch, "decision_target", None) is not None:
            gold = batch.decision_target[sel]
        elif name == "score":
            gold = batch.level_target[sel].round().long().clamp_min(0)
        elif name == "noul":
            gold = batch.slot_target[sel][:, 1].round().long()
        else:
            gold = batch.slot_target[sel].argmax(-1)
        if name == "score":
            expected_level = (probs[sel] * torch.arange(probs.size(1), device=probs.device)).sum(-1).round().long()
            correct[sel] = expected_level == gold
        elif name == "noul":
            correct[sel] = (probs[sel, 1] >= .5).long() == gold
        else:
            correct[sel] = pred[sel] == gold
    return correct
