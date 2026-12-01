"""ONNX export + parity (Phase 5). Best-effort with honest failure reporting.

Exports the model forward as a graph over plain tensors (state/option ids,
masks, index maps) with dynamic batch and option-count axes, then verifies
logit parity against eager torch on a fixed example. If the environment cannot
export, the failure is recorded verbatim — never papered over.
"""
from __future__ import annotations

import os
from typing import Dict

import numpy as np
import torch

from .agent import LeafAnt
from .format import encode_batch, normalize_questions


class _ExportWrapper(torch.nn.Module):
    def __init__(self, model, kmax: int):
        super().__init__()
        self.model = model
        self.kmax = kmax  # exported per option-count bucket (dynamic K is eager-only)

    def forward(self, state_ids, state_mask, opt_ids, opt_mask, opt_qidx, q_row, q_k, qtype, opt_slot):
        from .format import EncodedBatch

        batch = EncodedBatch(state_ids, state_mask, opt_ids, opt_mask, opt_qidx, q_row,
                             q_k, qtype, [], int(state_ids.shape[0]), opt_slot=opt_slot)
        out = self.model(batch, Kmax=self.kmax)
        return out["logits"], out["act_logits"]


def export_onnx(agent: LeafAnt, out_path: str, opset: int = 17,
                max_state_len: int = 96, max_opt_len: int = 32) -> Dict:
    """Export + parity check. Returns {"ok": bool, "parity_max_abs_diff": ...}."""
    Q = {"d": {"type": "choice", "criteria": {"billing": "refunds", "technical": "bugs"}}}
    states = ["refund invoice double charged", "app crashes with error message"]
    norm = [normalize_questions(Q) for _ in states]
    batch = encode_batch(agent.tokenizer, states, norm,
                         max_state_len=max_state_len, max_opt_len=max_opt_len)
    args = tuple(getattr(batch, n) for n in ("state_ids", "state_mask", "opt_ids", "opt_mask",
                                             "opt_qidx", "q_row", "q_k", "qtype", "opt_slot"))
    kmax = int(batch.q_k.max().item())
    wrapper = _ExportWrapper(agent.model, kmax).eval()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    try:
        torch.onnx.export(
            wrapper, args, out_path, opset_version=opset, input_names=[
                "state_ids", "state_mask", "opt_ids", "opt_mask", "opt_qidx",
                "q_row", "q_k", "qtype", "opt_slot"],
            output_names=["logits", "act_logits"],
            dynamic_axes={"state_ids": {0: "batch", 1: "state_len"},
                          "opt_ids": {0: "options", 1: "opt_len"},
                          "opt_qidx": {0: "options"}, "q_row": {0: "questions"},
                          "q_k": {0: "questions"}, "qtype": {0: "questions"},
                          "opt_slot": {0: "options"}})
    except Exception as e:  # noqa: BLE001 — recorded verbatim, never hidden
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:400]}
    import onnxruntime as ort

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    feeds = {n: t.numpy() for n, t in zip(["state_ids", "state_mask", "opt_ids", "opt_mask",
                                           "opt_qidx", "q_row", "q_k", "qtype", "opt_slot"], args)}
    onnx_logits, onnx_act = sess.run(None, feeds)
    with torch.no_grad():
        torch_out = wrapper(*args)
    diff = float(np.abs(onnx_logits - torch_out[0].numpy()).max())
    act_diff = float(np.abs(onnx_act - torch_out[1].numpy()).max())
    return {"ok": True, "parity_max_abs_diff": round(diff, 6),
            "act_parity_max_abs_diff": round(act_diff, 6),
            "note": "parity verified on the export example; dynamic axes accepted by the "
                    "runtime but not exhaustively tested across shapes"}
