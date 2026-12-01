"""LeafAnt agent — checkpoint I/O, decoding, prediction API.

Output contract mirrors laya's so the comparison adapters can score both
systems with the same code: answers[qid] = {choice|noul|score, probabilities,
answer_confidence, confidence, abstain_probability, ...}.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np
import torch

from .calibrate import apply_histogram, temp_bucket
from .format import (CHOICE, NOUL, SCORE, add_answer_metadata, encode_batch, normalize_questions,
                     serialize_state)
from .model import LeafAntModel
from .inference_cache import EncoderCache
from .checkpoint import load_model_payload, plain_metadata
from .tokenizer import build_tokenizer, restore_tokenizer
from .util import native_cuda_bf16_supported


class LeafAnt:
    def __init__(self, model: LeafAntModel, tokenizer, config: Dict,
                 calibration: Optional[Dict] = None, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.config = dict(config)
        self.calibration = calibration or {}
        self.device = device
        self.tmap: Dict[str, float] = self.calibration.get("temperature", {})
        self.bmap: Dict[str, Dict] = self.calibration.get("binning", {})
        self.atmap: Dict[str, float] = self.calibration.get("abstention", {})
        self._encoder_cache = EncoderCache(int(self.config.get("encoder_cache_bytes", 0)))

    # ------------------------------------------------------------ lifecycle
    @classmethod
    def build(cls, config: Dict, device: str = "cpu") -> "LeafAnt":
        tok = build_tokenizer(config.get("tokenizer", {"kind": "hash", "vocab_size": 8192}))
        model = LeafAntModel(config)
        return cls(model, tok, config, None, device)

    def save(self, out_dir: str) -> str:
        os.makedirs(out_dir, exist_ok=True)
        payload = {"format": self.FORMAT, "config": self.config,
                   "tokenizer_spec": self.tokenizer.to_dict() if hasattr(self.tokenizer, "to_dict")
                   else {"kind": "hash", "vocab_size": 8192},
                   "calibration": self.calibration,
                   "state_dict": self.model.state_dict()}
        if hasattr(self.model.state_tower, "inner"):
            payload["encoder_config"] = self.model.state_tower.inner.config.to_dict()
            tokenizer_dir = os.path.join(out_dir, "tokenizer")
            os.makedirs(tokenizer_dir, exist_ok=True)
            if hasattr(self.tokenizer.tok, "save_pretrained"):
                self.tokenizer.tok.save_pretrained(tokenizer_dir)
                payload["tokenizer_spec"] = {"kind": "hf", "name": "tokenizer", "local": True}
            else:
                self.tokenizer.tok.save(os.path.join(tokenizer_dir, "tokenizer.json"))
                payload["tokenizer_spec"] = {"kind": "tokenizers", "name": "tokenizer/tokenizer.json", "local": True}
        tmp = os.path.join(out_dir, "model.pt.tmp")
        torch.save(plain_metadata(payload), tmp)
        os.replace(tmp, os.path.join(out_dir, "model.pt"))  # atomic on same volume
        with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"format": self.FORMAT, "config": self.config,
                       "calibration_keys": list(self.calibration.keys())},
                      f, indent=2)
        return out_dir

    FORMAT = "leafant-checkpoint/1"

    @classmethod
    def load(cls, path_or_dir: str, device: str = "cpu", strict: bool = True) -> "LeafAnt":
        p = path_or_dir
        if os.path.isdir(p):
            p = os.path.join(p, "model.pt")
        payload = load_model_payload(p)
        if not isinstance(payload, dict):
            raise ValueError("checkpoint payload must be a mapping")
        fmt = payload.get("format")
        if fmt not in (cls.FORMAT, "prama-checkpoint/1"):  # pre-rename checkpoints
            raise ValueError(f"not a leaf ant checkpoint: format={fmt!r} in {p!r} "
                             f"(expected {cls.FORMAT!r}); refusing to load foreign or corrupt weights")
        config = payload.get("config")
        if not isinstance(config, dict) or "tower" not in config and "state_tower" not in config:
            raise ValueError(f"checkpoint at {p!r} has a malformed config; refusing to load")
        tokenizer_spec = dict(payload.get("tokenizer_spec") or config.get("tokenizer",
                                                                       {"kind": "hash", "vocab_size": 8192}))
        if tokenizer_spec.pop("local", False):
            base = os.path.dirname(os.path.abspath(p))
            artifact = os.path.abspath(os.path.join(base, tokenizer_spec["name"]))
            if os.path.commonpath([base, artifact]) != base:
                raise ValueError("tokenizer artifact must be within the checkpoint directory")
            tokenizer_spec["name"] = artifact
        tok = restore_tokenizer(tokenizer_spec)
        model = LeafAntModel(config, encoder_config=payload.get("encoder_config"))
        model.load_state_dict(payload["state_dict"], strict=strict)
        return cls(model, tok, config, payload.get("calibration"), device)

    # ------------------------------------------------------------ inference
    def _forward(self, states, questions_per_row):
        state_budget = int(self.config.get("max_state_len", 256))
        tower_limit = getattr(self.model.state_tower, "max_len", None)
        if tower_limit is not None:
            state_budget = min(state_budget, int(tower_limit) - 2)
        batch = encode_batch(self.tokenizer, states, questions_per_row,
                             max_state_len=state_budget,
                             max_opt_len=min(int(self.config.get("max_opt_len", 64)), int(tower_limit)) if tower_limit else int(self.config.get("max_opt_len", 64)),
                             device=self.device,
                             separate_questions=self.config.get("separate_question_encoding", False),
                             max_question_len=min(int(self.config.get("max_question_len", 128)), int(tower_limit)) if tower_limit else int(self.config.get("max_question_len", 128)))
        amp_enabled = str(self.device).startswith("cuda")
        dtype = torch.bfloat16 if amp_enabled and native_cuda_bf16_supported() else torch.float16
        with torch.inference_mode(), torch.autocast(
                device_type="cuda" if amp_enabled else "cpu", dtype=dtype, enabled=amp_enabled):
            before = self._encoder_cache.stats()
            if self._encoder_cache.enabled and self._encoder_cache.supported(self.model.state_tower):
                options = self._encoder_cache.encode(self.model.opt_tower, batch.opt_ids, batch.opt_mask,
                                                     getattr(batch, "opt_cache_keys", None))
                questions = None
                if self.config.get("separate_question_encoding", False):
                    questions = self._encoder_cache.encode(
                        self.model.state_tower, batch.question_ids, batch.question_mask,
                        getattr(batch, "question_cache_keys", None))
                out = self.model(batch, option_hidden=options, question_hidden=questions,
                                 reader_cache=self._encoder_cache)
            else:
                out = self.model(batch)
            after = self._encoder_cache.stats()
            out["encoder_cache"] = {key: after[key] - before[key]
                for key in ("hits", "misses", "reused_in_batch", "encoded_sequences", "invalidations")}
            out["encoder_cache"].update(enabled=self._encoder_cache.enabled,
                                         resident_bytes=after["resident_bytes"], max_bytes=after["max_bytes"])
            dprobs = out["dprobs"]
            act = torch.softmax(out["act_logits"], dim=-1)[:, 1]  # P(should abstain)
        return batch, out, dprobs.float().cpu().numpy(), act.float().cpu().numpy()

    def predict_batch(self, states: List, questions_list: List[Dict], batch_size: int = 32,
                      min_confidence: float = None, min_abstain_probability: float = None) -> List[Dict]:
        """Batch prediction.

        `min_confidence`: gate on calibrated max-probability — gated answers carry
        `abstention: "abstained"` and `decision: None` (probabilities preserved).
        `min_abstain_probability`: gate on the trained abstention head — answers
        where P(abstain) exceeds the threshold are declined. Thresholds should be
        selected on validation data, never on the test set.
        """
        if len(states) != len(questions_list):
            raise ValueError("states and questions_list must have the same length")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        for threshold in (min_confidence, min_abstain_probability):
            if threshold is not None and not 0 <= threshold <= 1:
                raise ValueError("gating thresholds must be in [0, 1]")
        results: List[Dict] = []
        for i in range(0, len(states), batch_size):
            results.extend(self._predict_chunk(states[i:i + batch_size],
                                               questions_list[i:i + batch_size],
                                               min_confidence=min_confidence,
                                               min_abstain_probability=min_abstain_probability))
        return results

    def _predict_chunk(self, states, questions_list, min_confidence=None,
                       min_abstain_probability=None) -> List[Dict]:
        norm = [normalize_questions(q) for q in questions_list]
        if not any(norm):
            return [{"answers": {}, "usage": {"forward_passes": 0}} for _ in states]
        batch, out, dprobs, act = self._forward(states, norm)
        reader_states = out["reader_state_tokens"].cpu().tolist() if "reader_state_tokens" in out else None
        reader_questions = out["reader_question_tokens"].cpu().tolist() if "reader_question_tokens" in out else None
        answers_per_row: List[Dict] = [dict() for _ in states]
        m = 0
        for b, qs in enumerate(norm):
            for q, raw_question in zip(qs, questions_list[b].values(), strict=True):
                k = int(batch.q_k[m])
                p = dprobs[m, :k].astype(np.float64)
                bucket = temp_bucket(int(batch.qtype[m]), k)
                T = self.tmap.get(bucket, self.tmap.get(
                    f"{('choice', 'score', 'noul')[int(batch.qtype[m])]}:default", 1.0))
                if T != 1.0:
                    if not np.isfinite(T) or T <= 0:
                        raise ValueError(f"invalid calibration temperature for {bucket}: {T}")
                    z = np.log(np.clip(p, 1e-12, 1.0)) / T
                    e = np.exp(z - z.max())
                    p = e / e.sum()
                if not np.isfinite(p).all() or p.sum() <= 0:
                    raise FloatingPointError("non-finite or empty inference probabilities")
                p /= p.sum()
                score_index = int(round(float((np.arange(k) * p).sum()))) if q["qtype"] == SCORE else None
                conf = float(p[score_index]) if score_index is not None else float(p.max())
                cal_conf = apply_histogram(self.bmap, bucket, conf) if self.bmap else conf
                abstain_p = float(act[m])
                ans = {"question_truncated": bool(getattr(batch, "question_truncated", [False] * len(dprobs))[m]),
                       "answer_confidence": round(conf, 4),
                       "calibrated_confidence": round(cal_conf, 4),
                       "abstain_probability": round(abstain_p, 4)}
                if reader_states is not None:
                    ans["state_tokens_for_question"] = reader_states[m]
                    ans["state_truncated_for_question"] = reader_states[m] < batch.state_original_lengths[b]
                    ans["question_truncated"] |= reader_questions[m] < int(batch.question_mask[m].sum().item())
                if self.atmap:
                    tau = self.atmap.get(bucket, 0.0)
                    ans["abstention"] = "passed" if conf >= tau else "abstained"
                    ans["abstention_threshold"] = tau
                if q["qtype"] == CHOICE:
                    labels = q.get("labels") or [o.split(":")[0].strip() for o in q["options"]]
                    idx = int(p.argmax())
                    ans["choice"] = labels[idx]
                    ans["probabilities"] = {labels[j]: round(float(p[j]), 8) for j in range(k)}
                    decision = labels[idx]
                elif q["qtype"] == NOUL:
                    ans["noul"] = round(float(p[1]), 8)
                    ans["probabilities"] = {"false": round(float(p[0]), 8),
                                            "true": round(float(p[1]), 8)}
                    decision = bool(float(p[1]) >= 0.5)
                else:
                    levels = list(range(k))
                    ans["score"] = float((np.arange(k) * p).sum())
                    ans["level"] = int(p.argmax())
                    ans["probabilities"] = {str(levels[j]): round(float(p[j]), 8) for j in range(k)}
                    ans["rounded_score"] = score_index
                    decision = score_index
                # explicit gating: the model DECLINES when thresholds (fit on
                # validation data, never test) are not met — probabilities kept
                gated = ans.get("abstention") == "abstained" or \
                        (min_confidence is not None and conf < min_confidence) or \
                        (min_abstain_probability is not None and abstain_p > min_abstain_probability)
                if gated:
                    ans["abstention"] = "abstained"
                    ans["decision"] = None
                else:
                    if "abstention" not in ans:  # atmap result, if any, stands
                        ans["abstention"] = "passed"
                    ans["decision"] = decision
                add_answer_metadata(ans, raw_question)
                answers_per_row[b][q["id"]] = ans
                m += 1
        original = getattr(batch, "state_original_lengths", [0] * len(states))
        used = getattr(batch, "state_used_lengths", original)
        if reader_states is not None:
            used = [max((reader_states[m] for m, row in enumerate(batch.q_row.cpu().tolist()) if row == i), default=0)
                    for i in range(len(states))]
        return [{"answers": a, "usage": {"forward_passes": 1,
                 "state_tokens": used[i], "state_tokens_before_truncation": original[i],
                 "state_truncated": original[i] > used[i],
                 "batch_encoder_cache": out.get("encoder_cache", {})}}
                for i, a in enumerate(answers_per_row)]

    def predict(self, state, questions: Dict, min_confidence: float = None,
                min_abstain_probability: float = None) -> Dict:
        return self.predict_batch([state], [questions], min_confidence=min_confidence,
                                  min_abstain_probability=min_abstain_probability)[0]

    def rank(self, state, questions: Dict) -> Dict:
        """Candidate ranking: every choice question's options sorted by
        probability, best first. No candidates are dropped."""
        res = self.predict(state, questions)
        ranked = {}
        for qid, q in res["answers"].items():
            probs = q.get("probabilities")
            if not probs:
                continue
            ranked[qid] = [{"label": lab, "probability": val}
                           for lab, val in sorted(probs.items(), key=lambda kv: -kv[1])]
        return {"ranked": ranked, "answers": res["answers"]}

    # ---------------------------------------------------------- structured API
    def decide(self, state, schema: Dict, min_confidence: float = None,
               min_abstain_probability: float = None) -> Dict:
        """Schema-driven typed decisions — no training needed for new schemas.

        schema: {"field": {"type": "boolean"} | {"type": "string", "enum": [...]}
                 | {"type": "integer", "minimum": 0, "maximum": 9}}
        Returns {field: projected value or None when gated}, with a `confidence`
        map and explicit errors for unsupported schema shapes.
        """
        questions, projection = {}, {}
        for field, spec in schema.items():
            ftype = spec.get("type")
            if ftype == "boolean":
                questions[field] = {"type": "noul",
                                    "instructions": spec.get("instructions", f"Is {field} true for this state?")}
                projection[field] = ("noul", None)
            elif ftype == "string" and "enum" in spec:
                enum = list(spec["enum"])
                if len(enum) < 2:
                    raise ValueError(f"{field!r}: enum needs >= 2 values")
                questions[field] = {"type": "choice",
                                    "instructions": spec.get("instructions", f"Which {field} fits this state?"),
                                    "criteria": {str(v): spec.get("descriptions", {}).get(str(v))
                                                 for v in enum}}
                projection[field] = ("choice", enum)
            elif ftype == "integer" and "minimum" in spec and "maximum" in spec:
                lo, hi = int(spec["minimum"]), int(spec["maximum"])
                if hi - lo < 1 or hi - lo + 1 > 32:
                    raise ValueError(f"{field!r}: integer range must span 2..32 levels")
                levels = [spec.get("criteria", [f"level {i}" for i in range(lo, hi + 1)])[i - lo]
                          if isinstance(spec.get("criteria"), list) else f"level {i}"
                          for i in range(lo, hi + 1)]
                questions[field] = {"type": "score",
                                    "instructions": spec.get("instructions", f"What is the {field}?"),
                                    "criteria": levels}
                projection[field] = ("score", (lo, hi))
            else:
                raise ValueError(f"{field!r}: unsupported schema type {ftype!r} "
                                 f"(supported: boolean, string+enum, integer with min/max)")
        res = self.predict(state, questions, min_confidence=min_confidence,
                           min_abstain_probability=min_abstain_probability)
        values, confidences = {}, {}
        for field, (kind, extra) in projection.items():
            ans = res["answers"][field]
            confidences[field] = ans["answer_confidence"]
            if ans.get("decision") is None:
                values[field] = None
                continue
            if kind == "noul":
                values[field] = bool(ans["decision"])
            elif kind == "choice":
                value = str(ans["decision"])
                if extra is not None and value not in [str(v) for v in extra]:
                    raise ValueError(f"{field!r}: model returned {value!r} which is not "
                                     f"in the schema enum — refusing to fabricate")
                values[field] = next(v for v in extra if str(v) == value) if extra is not None else value
            else:
                lo, hi = extra
                values[field] = lo + int(ans["decision"])
        return {"values": values, "confidence": confidences, "answers": res["answers"]}

    def configure_encoder_cache(self, max_bytes=64 * 1024 * 1024):
        """Enable bounded inference reuse without changing model weights."""
        self._encoder_cache = EncoderCache(max_bytes)

    def clear_encoder_cache(self):
        self._encoder_cache.clear(reset_stats=True)

    def encoder_cache_stats(self):
        return self._encoder_cache.stats()

    # ------------------------------------------------------------ evaluation
    def calibration_records(self, rows: List[Dict], batch_size: int = 4, max_batch_options: int = 192) -> List[Dict]:
        """Eval-mode logits/targets per question — input to temperature fitting."""
        records = []
        chunks, chunk, option_count = [], [], 0
        for row in rows:
            count = sum(2 if q.get("type") == "noul" else len(q.get("criteria", []))
                        for q in row["questions"].values())
            if chunk and (len(chunk) >= batch_size or option_count + count > max_batch_options):
                chunks.append(chunk)
                chunk, option_count = [], 0
            chunk.append(row)
            option_count += count
        if chunk:
            chunks.append(chunk)
        for chunk in chunks:
            states = [r["state"] for r in chunk]
            norm = [normalize_questions(r["questions"]) for r in chunk]
            batch, out, dprobs, _ = self._forward(states, norm)
            from .format import slot_target_from, decision_target_from
            expected = [r.get("expected", {}) for r in chunk]
            gold = [r.get("gold") for r in chunk]
            slot_t, level_t, decision_t = [], [], []
            for j, qs in enumerate(norm):
                st, lt = slot_target_from(expected[j], qs, 0.0, gold[j])
                slot_t.append(st)
                level_t.append(lt)
                decision_t.append(decision_target_from(expected[j], qs, st))
            m = 0
            for j, qs in enumerate(norm):
                st, lt = slot_t[j], level_t[j]
                for lm, q in enumerate(qs):
                    k = int(batch.q_k[m])
                    records.append({"qtype": int(batch.qtype[m]), "k": k,
                                    "logits": out["logits"][m, :k].float().cpu().tolist(),
                                    "mask": [True] * k,
                                    "probabilities": dprobs[m, :k].tolist(),
                                    "target": st[lm, :k].tolist(),
                                    "target_decision": int(decision_t[j][lm])})
                    m += 1
        return records
