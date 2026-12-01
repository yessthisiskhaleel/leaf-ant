"""Adaptive option-set attention inspired by Set Transformer inducing points.

Large sets exchange information through a fixed number of learned summaries,
using O(K * R) attention pairs per layer. Small sets use full attention.
The branch is selected per question, preserving batch-composition independence.
This is a trainable architecture, not an accuracy claim.
Reference: https://arxiv.org/abs/1810.00825
"""
from __future__ import annotations

import torch
from torch import nn


class InducedSetLayer(nn.Module):
    def __init__(self, d_model, n_heads, inducing_points=16, ffn_mult=4, dropout=.1):
        super().__init__()
        self.summaries = nn.Parameter(torch.empty(1, inducing_points, d_model))
        nn.init.normal_(self.summaries, std=.02)
        self.read = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.write = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(4)])
        self.summary_ffn = nn.Sequential(nn.Linear(d_model, ffn_mult * d_model), nn.GELU(),
                                         nn.Dropout(dropout), nn.Linear(ffn_mult * d_model, d_model))
        self.option_ffn = nn.Sequential(nn.Linear(d_model, ffn_mult * d_model), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(ffn_mult * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, options, padding_mask):
        summaries = self.summaries.expand(options.shape[0], -1, -1)
        read, _ = self.read(summaries, options, options, key_padding_mask=padding_mask,
                            need_weights=False)
        summaries = self.norms[0](summaries + self.drop(read))
        summaries = self.norms[1](summaries + self.drop(self.summary_ffn(summaries)))
        write, _ = self.write(options, summaries, summaries, need_weights=False)
        options = self.norms[2](options + self.drop(write))
        options = self.norms[3](options + self.drop(self.option_ffn(options)))
        return options.masked_fill(padding_mask.unsqueeze(-1), 0)


class AdaptiveSetMixer(nn.Module):
    def __init__(self, d_model, n_heads, layers=1, inducing_points=16,
                 exact_threshold=256, ffn_mult=4, dropout=.1, latent_train_probability=.25):
        super().__init__()
        if layers < 1 or inducing_points < 1 or exact_threshold < 2:
            raise ValueError("set layers/inducing points must be positive and exact threshold at least two")
        if not 0 <= latent_train_probability <= 1:
            raise ValueError("latent training probability must be in [0, 1]")
        self.exact_threshold = exact_threshold
        self.latent_train_probability = float(latent_train_probability)
        exact = nn.TransformerEncoderLayer(d_model, n_heads, ffn_mult * d_model, dropout,
                                            batch_first=True, norm_first=True, activation="gelu")
        self.small = nn.TransformerEncoder(exact, layers, enable_nested_tensor=False)
        self.large = nn.ModuleList([InducedSetLayer(d_model, n_heads, inducing_points, ffn_mult, dropout)
                                    for _ in range(layers)])

    def forward(self, options, src_key_padding_mask):
        # Leaf Ant packs each question's live option slots before padding.
        mask = src_key_padding_mask.bool()
        if options.ndim != 3 or mask.shape != options.shape[:2]:
            raise ValueError("set mixer expects matching option and padding-mask dimensions")
        live = (~mask).sum(dim=1)
        if (live < 1).any():
            raise ValueError("every question requires at least one live option")
        expected_mask = torch.arange(options.shape[1], device=options.device)[None] >= live[:, None]
        if not torch.equal(mask, expected_mask):
            raise ValueError("live option slots must precede trailing padding")
        result = torch.zeros_like(options)
        use_latent = live > self.exact_threshold
        if self.training and self.latent_train_probability:
            # Train the scalable branch on real small-schema rows too. Torch RNG
            # state is already included in interrupted-training resume checkpoints.
            use_latent = use_latent | (torch.rand(live.shape, device=live.device) < self.latent_train_probability)
        small = (~use_latent).nonzero(as_tuple=True)[0]
        large = use_latent.nonzero(as_tuple=True)[0]
        if small.numel():
            width = int(live[small].max().item())
            values = self.small(options[small, :width], src_key_padding_mask=mask[small, :width])
            result[small, :width] = values.masked_fill(mask[small, :width, None], 0)
        if large.numel():
            width = int(live[large].max().item())
            values = options[large, :width]
            for layer in self.large:
                values = layer(values, mask[large, :width])
            result[large, :width] = values
        return result
