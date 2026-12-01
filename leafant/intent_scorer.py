"""Offline experimental banking-intent classifier over caller-supplied descriptions."""
import math
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class IntentScorer:
    def __init__(self, directory, device="cpu"):
        directory = Path(directory)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            directory, local_files_only=True, use_safetensors=True).to(device).eval()
        if self.model.config.num_labels != 1:
            raise ValueError("Expected a single-logit pair scorer")

    @torch.inference_mode()
    def rank(self, text, criteria):
        """Score each intent against the message. Probabilities are uncalibrated."""
        if not isinstance(text, str) or not isinstance(criteria, dict) or len(criteria) < 2:
            raise ValueError("Expected a message and at least two named intent descriptions")
        if not all(isinstance(v, str) and v.strip() for v in criteria.values()):
            raise ValueError("Every intent needs a nonempty description")
        descriptions = list(criteria.values())
        logits = []
        for start in range(0, len(descriptions), 32):
            options = descriptions[start:start + 32]
            inputs = self.tokenizer([text] * len(options), options, padding=True, truncation=False, return_tensors="pt")
            if inputs["input_ids"].shape[1] > self.model.config.max_position_embeddings:
                raise ValueError("Message plus intent description exceeds the pair scorer's context")
            logits.append(self.model(**inputs.to(self.model.device)).logits.reshape(-1).float())
        scores = torch.cat(logits)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Invalid intent scores")
        probabilities = dict(zip(criteria, scores.softmax(0).cpu().tolist(), strict=True))
        return {"choice": max(probabilities, key=probabilities.get), "probabilities": probabilities}

    def rerank(self, text, criteria, first_stage_probabilities, top_k=5):
        """Reallocate the shortlist's probability mass while retaining all caller options."""
        if type(top_k) is not int or top_k < 2:
            raise ValueError("top_k must be an integer of at least two")
        if set(first_stage_probabilities) != set(criteria):
            raise ValueError("First-stage identifiers must match the intent schema")
        values = first_stage_probabilities.values()
        if not all(isinstance(p, (int, float)) and 0 <= p <= 1 for p in values):
            raise ValueError("Invalid first-stage probabilities")
        total = sum(values)
        if not math.isclose(total, 1, abs_tol=1e-5):
            raise ValueError("First-stage probabilities must sum to one")
        keys = sorted(criteria, key=first_stage_probabilities.__getitem__, reverse=True)[:top_k]
        result = self.rank(text, {k:criteria[k] for k in keys})
        probabilities = {k:first_stage_probabilities[k]/total for k in criteria}
        mass = sum(probabilities[k] for k in keys)
        for k in keys:
            probabilities[k] = mass * result["probabilities"][k]
        return {"choice":result["choice"], "probabilities":probabilities}
