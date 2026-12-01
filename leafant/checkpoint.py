"""Atomic, restricted checkpoint I/O for resumable cloud training."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

RESUME_FORMAT = "leafant-resume/2"


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def rng_state(rng):
    state = np.random.get_state()
    return {"python": random.getstate(), "sampler": rng.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": [state[0], state[1].tolist(), int(state[2]), int(state[3]), float(state[4])]}


def restore_rng(state, rng):
    random.setstate(state["python"])
    rng.setstate(state["sampler"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        for index, value in enumerate(state["cuda"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(value.cpu(), index)
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))


def fingerprint(value, sort_keys=True):
    return hashlib.sha256(json.dumps(value, sort_keys=sort_keys, ensure_ascii=False,
                                    default=str).encode("utf-8")).hexdigest()


def load_resume(path, signature=None):
    path = Path(path)
    if path.is_dir():
        path = path / "last.ckpt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != RESUME_FORMAT:
        raise ValueError("resume needs a leafant-resume/2 checkpoint; start older runs from model.pt")
    if signature is not None and payload.get("signature") != signature:
        raise ValueError("resume data, model, or training configuration changed; refusing an incompatible resume")
    return payload



def cpu_model_state(model):
    """Clone tied parameters once, preserving sharing in checkpoint storage."""
    shared, result = {}, {}
    for name, value in model.state_dict().items():
        key = (value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.dtype)
        if key not in shared:
            shared[key] = value.detach().cpu().clone()
        result[name] = shared[key]
    return result


def plain_metadata(value):
    """Replace numeric NumPy scalars without copying tensor weight storage."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {plain_metadata(key): plain_metadata(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(plain_metadata(item) for item in value)
    if isinstance(value, list):
        return [plain_metadata(item) for item in value]
    return value


def load_model_payload(path):
    """Load tensors and primitive metadata, including older numeric scalar metadata."""
    import pickle
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as error:
        message = str(error)
        if "numpy._core.multiarray.scalar" not in message and "numpy.core.multiarray.scalar" not in message:
            raise
    scalar = np._core.multiarray.scalar if hasattr(np, "_core") else np.core.multiarray.scalar
    types = [np.dtype, scalar, (scalar, "numpy.core.multiarray.scalar")]
    types += [type(np.dtype(name)) for name in [
        "float16", "float32", "float64", "int8", "int16", "int32", "int64",
        "uint8", "uint16", "uint32", "uint64", "bool"]]
    with torch.serialization.safe_globals(types):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    return plain_metadata(payload)
