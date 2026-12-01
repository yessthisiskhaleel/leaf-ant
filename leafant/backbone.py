"""Backbone towers.

`TinyTower` — a small trainable-from-scratch transformer used by the CPU demo;
`HFTower` wraps an HF encoder (multilingual-e5-small for the Flash cloud
candidate). Both return per-token hidden states; pooling is decided by the caller
so the decision head can cross-attend over the full state sequence.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict


class Tower(nn.Module):
    """Embeddings + pre-norm transformer encoder. No pooling, no positional bias
    beyond learned absolute positions (state tower only)."""

    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 3, n_heads: int = 4,
                 ffn_mult: int = 4, dropout: float = 0.1, max_len: int = 512, use_positions: bool = True):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model) if use_positions else None
        self.max_len = max_len
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, ffn_mult * d_model, dropout, batch_first=True, norm_first=True,
            activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids)
        if self.pos is not None:
            pos = torch.arange(ids.size(1), device=ids.device).clamp_max(self.max_len - 1)
            h = h + self.pos(pos)[None]
        h = self.encoder(h, src_key_padding_mask=~attention_mask.bool())
        return self.norm(h)


class TinyTower(Tower):
    pass


class HFTower(nn.Module):
    """Any HF encoder (AutoModel) + projection to d_model if hidden sizes differ."""

    def __init__(self, name_or_path: str, d_model: int, max_len: int = 512, use_positions: bool = True,
                 encoder_config: Dict = None):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        if encoder_config is None:
            cfg = AutoConfig.from_pretrained(name_or_path)
            self.inner = AutoModel.from_pretrained(name_or_path)
        else:
            config_args = dict(encoder_config)
            model_type = config_args.pop("model_type")
            cfg = AutoConfig.for_model(model_type, **config_args)
            self.inner = AutoModel.from_config(cfg)
        self.hidden = self.inner.config.hidden_size
        self.max_len = min(max_len, getattr(cfg, "max_position_embeddings", max_len))
        self.proj = nn.Identity() if self.hidden == d_model else nn.Linear(self.hidden, d_model)

    @property
    def d_model(self) -> int:
        return self.hidden

    def forward(self, ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.inner(input_ids=ids, attention_mask=attention_mask.int())
        return self.proj(out.last_hidden_state)


def build_tower(spec: Dict, **kw) -> nn.Module:  # noqa: F821
    kind = spec.get("kind", "tiny")
    if kind == "tiny":
        return TinyTower(spec.get("vocab_size", 8192), spec.get("d_model", 128), spec.get("n_layers", 3),
                         spec.get("n_heads", 4), spec.get("ffn_mult", 4), spec.get("dropout", 0.1),
                         spec.get("max_len", 512), use_positions=kw.get("use_positions", True))
    if kind == "hf":
        return HFTower(spec["name"], spec.get("d_model", 256), spec.get("max_len", 512),
                       use_positions=kw.get("use_positions", True), encoder_config=kw.get("encoder_config"))
    raise ValueError(f"unknown tower kind: {kind!r}")
