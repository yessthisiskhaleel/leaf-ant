"""Opt-in CPU scorer for the English Civil Comments toxicity question."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer


WEIGHTS_SHA256 = "12f18e3134c305d3df68d495f5fb0107635a246252e18132cc32db887841aab8"


class CivilToxicityScorer:
    """Apply the frozen Civil Comments classifier and its development-set flagging threshold."""

    def __init__(self, weights: str | Path):
        data = Path(weights).read_bytes()
        if sha256(data).hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Weights do not match the verified Civil Comments checkpoint")
        with np.load(BytesIO(data), allow_pickle=False) as saved:
            self.coef = saved["coef"]
            self.intercept = saved["intercept"]
            self.scale = saved["scale"].item()
            self.bias = saved["bias"].item()
            self.threshold = saved["threshold"].item()

        options = dict(alternate_sign=False, dtype=np.float32, binary=True, norm="l2", lowercase=True)
        self.word = HashingVectorizer(n_features=2**18, ngram_range=(1, 2), **options)
        self.char = HashingVectorizer(n_features=2**19, analyzer="char_wb", ngram_range=(3, 5), **options)

    def predict_many(self, texts: Sequence[str]) -> list[dict]:
        """Return calibrated probabilities, Boolean answers and policy flags in input order."""
        if not isinstance(texts, Sequence) or isinstance(texts, (str, bytes)):
            raise TypeError("Expected a sequence of comment strings")
        answers = []
        for start in range(0, len(texts), 1024):
            batch = texts[start:start + 1024]
            if not all(isinstance(text, str) for text in batch):
                raise TypeError("Expected each comment to be a string")
            features = hstack([self.word.transform(batch), self.char.transform(batch)], format="csr")
            raw = (features @ self.coef.T).ravel() + self.intercept
            probabilities = expit(self.scale * raw.astype(np.float64) + self.bias)
            for value in probabilities:
                p = float(value)
                answers.append({"noul": p, "decision": p >= 0.5, "policy_threshold": self.threshold,
                                "policy_flagged": p >= self.threshold})
        return answers

    def predict(self, text: str) -> dict:
        """Score one English comment."""
        return self.predict_many([text])[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="Path to the verified civil-toxicity weights.npz")
    parser.add_argument("text", nargs="?", help="Comment to score (reads standard input when omitted)")
    args = parser.parse_args(argv)
    try:
        scorer = CivilToxicityScorer(args.weights)
        answer = scorer.predict(args.text if args.text is not None else sys.stdin.read())
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(answer, allow_nan=False))


if __name__ == "__main__":
    main()
