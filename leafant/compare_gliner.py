"""Adapt the GLiNER2 classification API to Leaf Ant's three decision types."""
from __future__ import annotations

import math

from .format import CHOICE, NOUL, SCORE, normalize_questions, serialize_state


class GLiNERDecisions:
    def __init__(self, classifier, schema_type, config, revision):
        self.classifier = classifier
        self.schema_type = schema_type
        self.config = config
        self.revision = revision

    @classmethod
    def load(cls, identifier, device, revision):
        from gliner2.classification import ClassificationConfig, ClassificationSchema, Classifier

        if not revision:
            raise ValueError("GLiNER evaluation requires an explicit checkpoint revision")
        model = Classifier.from_pretrained(identifier, device=device, revision=revision).eval()
        config = ClassificationConfig(candidate_threshold=0, max_candidates_per_task=512)
        return cls(model, ClassificationSchema, config, revision)

    def predict(self, state, questions):
        schema = self.schema_type()
        prepared = []
        for question in normalize_questions(questions):
            qid, kind = question["id"], question["qtype"]
            task = f"decision_{len(prepared)}"
            labels = ("false", "true") if kind == NOUL else question["labels"]
            if kind == CHOICE:
                criteria = questions[qid]["criteria"]
                descriptions = {str(label): str(text) if text else None for label, text in criteria.items()} \
                    if isinstance(criteria, dict) else dict.fromkeys(labels)
            elif kind == NOUL:
                descriptions = dict(zip(labels, question["options"], strict=True))
            else:
                descriptions = dict(zip(labels, (str(level) for level in questions[qid]["criteria"]), strict=True))
            add_task = schema.ordinal if kind == SCORE else schema.single
            add_task(task, descriptions, instruction=question["instructions"] or None)
            prepared.append((qid, kind, task, labels))
        result = self.classifier.classify(serialize_state(state), schema, config=self.config).to_dict()
        if not result["_meta"]["feasible"]:
            raise ValueError("GLiNER could not decode the requested schema")
        answers = {}
        for qid, kind, task, labels in prepared:
            prediction = result[task]
            probabilities = prediction["probabilities"]
            if set(probabilities) != set(labels) or prediction["value"] not in labels or any(
                    not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities.values()) or \
                    abs(sum(probabilities.values()) - 1) > 1e-5:
                raise ValueError(f"GLiNER returned an invalid distribution for {qid!r}")
            answer = dict(probabilities=probabilities, answer_confidence=prediction["confidence"])
            if kind == CHOICE:
                answer["choice"] = prediction["value"]
            elif kind == NOUL:
                answer["noul"] = probabilities["true"]
            else:
                answer["score"] = sum(int(label) * probability for label, probability in probabilities.items())
            answers[qid] = answer
        return {"answers": answers}
