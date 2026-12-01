"""Bounded reuse of immutable encoder outputs during inference.

Only the shipped per-sequence tiny encoder and fixed-position BERT/RoBERTa
encoders are eligible. Gradients, training mode, precision/device changes and
parameter/buffer mutations bypass or invalidate the cache.
"""
from __future__ import annotations

from collections import OrderedDict
from threading import RLock

import torch

from .backbone import Tower


class EncoderCache:
    def __init__(self, max_bytes=0):
        if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes < 0:
            raise ValueError("encoder cache size must be a nonnegative integer")
        self.max_bytes = max_bytes
        self._values = OrderedDict()
        self._bytes = 0
        self._signature = None
        self._lock = RLock()
        self._counts = dict(hits=0, misses=0, reused_in_batch=0, encoded_sequences=0, invalidations=0)

    @property
    def enabled(self):
        return self.max_bytes > 0

    @staticmethod
    def supported(tower):
        if isinstance(tower, Tower):
            return True
        config = getattr(getattr(tower, "inner", None), "config", None)
        return getattr(config, "model_type", None) in {"bert", "roberta", "xlm-roberta"}

    def clear(self, reset_stats=False):
        with self._lock:
            self._values.clear()
            self._bytes = 0
            self._signature = None
            if reset_stats:
                self._counts = {key: 0 for key in self._counts}

    def stats(self):
        with self._lock:
            return {"enabled": self.enabled, **self._counts,
                    "entries": len(self._values), "resident_bytes": self._bytes,
                    "max_bytes": self.max_bytes}

    def _identity(self, tower, device):
        tensors = list(tower.parameters()) + list(tower.buffers())
        return (id(tower), str(device), torch.is_autocast_enabled(device.type),
                str(torch.get_autocast_dtype(device.type)),
                tuple((id(t), t._version, str(t.device), str(t.dtype)) for t in tensors))

    def encode(self, tower, ids, mask, keys=None):
        with self._lock:
            if ids.ndim != 2 or mask.shape != ids.shape or ids.shape[0] == 0:
                raise ValueError("encoder cache expects nonempty matching ID/mask matrices")
            if not self.enabled or torch.is_grad_enabled() or not self.supported(tower) or any(
                    module.training for module in tower.modules()):
                if self._values:
                    self.clear()
                    self._counts["invalidations"] += 1
                self._counts["encoded_sequences"] += ids.shape[0]
                return tower(ids, mask)
            identity = self._identity(tower, ids.device)
            if self._signature is not None and identity != self._signature:
                self._values.clear()
                self._bytes = 0
                self._counts["invalidations"] += 1
            self._signature = identity
            if keys is None:
                keys = []
                for tokens, live in zip(ids.detach().cpu().tolist(), mask.detach().cpu().tolist()):
                    positions = [i for i, value in enumerate(live) if value]
                    if not positions:
                        raise ValueError("encoder cache requires a live token in each sequence")
                    end = positions[-1] + 1
                    keys.append((tuple(tokens[:end]), tuple(live[:end])))
            if len(keys) != ids.shape[0]:
                raise ValueError("cache keys must match encoded sequences")

            values = {}
            missing = []
            missing_indices = []
            for index, key in enumerate(keys):
                if key in values:
                    self._counts["reused_in_batch"] += 1
                elif key in self._values:
                    values[key] = self._values[key]
                    self._values.move_to_end(key)
                    self._counts["hits"] += 1
                else:
                    values[key] = None
                    missing.append(key)
                    missing_indices.append(index)
                    self._counts["misses"] += 1
            if missing:
                indices = torch.tensor(missing_indices, dtype=torch.long, device=ids.device)
                hidden = tower(ids[indices], mask[indices])
                self._counts["encoded_sequences"] += len(missing)
                for index, key in enumerate(missing):
                    value = hidden[index, :len(key[0])].detach()
                    size = value.numel() * value.element_size()
                    if size <= self.max_bytes:
                        # Compact clones avoid retaining the storage of an entire encoder batch.
                        value = value.clone(memory_format=torch.contiguous_format)
                        while self._values and self._bytes + size > self.max_bytes:
                            _, evicted = self._values.popitem(last=False)
                            self._bytes -= evicted.numel() * evicted.element_size()
                        self._values[key] = value
                        self._bytes += size
                    values[key] = value
            example = values[keys[0]]
            result = example.new_zeros((ids.shape[0], ids.shape[1], example.shape[-1]))
            for index, key in enumerate(keys):
                value = values[key]
                result[index, :value.shape[0]] = value
            return result
