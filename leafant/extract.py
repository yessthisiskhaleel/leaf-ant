"""Extraction primitives — span scoring, never generation.

Excerpt, number and citation answers are produced by scoring CANDIDATES that
are extracted from the state itself (sentences / numeric tokens) with the same
bi-encoder used for choice questions. The model can only ever point at text
that exists in the state — fabricating an excerpt is impossible by
construction. Missing evidence is an explicit, empty result, never a guess.

Public API:
  sentence_spans(state)          -> [(text, start, end)]
  numeric_candidates(state)      -> [(text, start, end, value)]
  answer_excerpt(agent, state, question)  -> {excerpt, offsets, probability, ...}
  answer_number(agent, state, question)   -> {number, raw, offsets, ...}
  answer_citations(agent, state, claim)   -> [{sentence, offsets, p_support}]
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_NUM_RE = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?%?")


def sentence_spans(state: str) -> List[Tuple[str, int, int]]:
    """Split into sentence-like spans with character offsets. Falls back to the
    whole state when nothing splits (single span). Never returns spans that are
    not exact substrings."""
    spans = []
    pos = 0
    for part in _SENT_SPLIT.split(state):
        if not part or not part.strip():
            pos += len((part or "")) + 1
            continue
        start = state.find(part, pos)
        if start < 0:
            start = pos
        leading = len(part) - len(part.lstrip())
        start += leading
        spans.append((part.strip(), start, start + len(part.strip())))
        pos = start + len(part)
    if not spans and state.strip():
        start = len(state) - len(state.lstrip())
        spans.append((state.strip(), start, start + len(state.strip())))
    return [(t, s, e) for (t, s, e) in spans if t]


def numeric_candidates(state: str) -> List[Tuple[str, int, int, float]]:
    """Numeric tokens with offsets and a normalized value (commas dropped,
    currency symbols ignored, % preserved as the raw token's suffix)."""
    out = []
    for m in _NUM_RE.finditer(state):
        raw = m.group(0)
        cleaned = raw.replace(",", "").replace("$", "").replace("%", "")
        try:
            val = float(cleaned)
        except ValueError:
            continue
        out.append((raw, m.start(), m.end(), val))
    return out


def find_offsets(state: str, span: str) -> List[int]:
    """All start offsets of `span` in `state` (ambiguous spans return several)."""
    if not span:
        return []
    out, start = [], 0
    while True:
        i = state.find(span, start)
        if i < 0:
            break
        out.append(i)
        start = i + 1
    return out


def _excerpt_question(question: Dict, spans: List[Tuple[str, int, int]], instruction: str) -> Dict:
    if len(spans) < 2:
        raise ValueError("excerpt needs >= 2 candidate sentences in the state; "
                         "missing evidence must be handled by the caller, not fabricated")
    return {"type": "choice", "instructions": instruction,
            "criteria": {t: None for (t, _s, _e) in spans}}


def answer_excerpt(agent, state: str, question: Dict, min_probability: float = None) -> Dict:
    """Score candidate sentences and return the argmax span, verbatim.

    `question`: {"instructions": "...", "candidates": optional list of spans}.
    The returned excerpt is always an exact substring of the state. When
    `min_probability` is set and the best span's probability is below it, the
    answer is explicitly declined (excerpt=None, abstained=True).
    """
    spans = [(c, s, e) for (c, s, e) in
             (question.get("candidates") or sentence_spans(state))]
    for text, start, end in spans:
        if not isinstance(text, str) or not 0 <= start <= end <= len(state) or state[start:end] != text:
            raise ValueError("every excerpt candidate must match its exact span in the state")
    if len({text for text, _, _ in spans}) < 2:
        return {"excerpt": None, "offsets": [], "abstained": True,
                "reason": "at least two distinct candidate sentences are required for scoring"}
    q = _excerpt_question(question, spans, question.get("instructions", "Which sentence states the answer?"))
    res = agent.predict(state, {"target": q})
    ans = res["answers"]["target"]
    if ans.get("decision") is None:
        return {"excerpt": None, "offsets": [], "abstained": True,
                "probabilities": ans["probabilities"], "reason": "decision gate declined the excerpt"}
    best = ans["choice"]
    offsets = find_offsets(state, best)
    out = {"excerpt": best, "offsets": offsets, "probability": ans["answer_confidence"],
           "probabilities": ans["probabilities"], "abstained": False}
    if min_probability is not None and ans["answer_confidence"] < min_probability:
        out.update({"excerpt": None, "abstained": True,
                    "reason": f"best candidate probability {ans['answer_confidence']} < {min_probability}"})
    return out


def answer_number(agent, state: str, question: Dict, min_probability: float = None) -> Dict:
    """Score numeric candidates and return the normalized value.

    The returned number is always one of the numeric tokens present in the
    state (parsed from its exact text). Ambiguous repeats return all offsets.
    """
    cands = numeric_candidates(state)
    if len(cands) < 1:
        return {"number": None, "raw": None, "offsets": [], "abstained": True,
                "reason": "no numeric candidates in the state — refusing to fabricate"}
    if len({raw for raw, _, _, _ in cands}) == 1:
        if question.get("instructions"):
            return {"number": None, "raw": None, "offsets": [], "abstained": True,
                    "reason": "a single number does not establish that the requested fact is present"}
        raw, s, e, val = cands[0]
        return {"number": val, "raw": raw, "offsets": [start for _, start, _, _ in cands], "abstained": False,
                "single_candidate": True}
    q = {"type": "choice", "instructions": question.get("instructions", "Which number does the question ask for?"),
         "criteria": {raw: None for (raw, _s, _e, _v) in cands}}
    res = agent.predict(state, {"target": q})
    ans = res["answers"]["target"]
    if ans.get("decision") is None:
        return {"number": None, "raw": None, "offsets": [], "abstained": True,
                "probabilities": ans["probabilities"], "reason": "decision gate declined the number"}
    raw = ans["choice"]
    value = next(v for (r, _s, _e, v) in cands if r == raw)
    offsets = [s for (r, s, _e, _v) in cands if r == raw]
    out = {"number": value, "raw": raw, "offsets": offsets,
           "probability": ans["answer_confidence"], "probabilities": ans["probabilities"],
           "abstained": False}
    if min_probability is not None and ans["answer_confidence"] < min_probability:
        out.update({"number": None, "raw": None, "abstained": True,
                    "reason": f"best candidate probability {ans['answer_confidence']} < {min_probability}"})
    return out


def answer_citations(agent, state: str, claim: str, threshold: float = 0.5) -> Dict:
    """Per-sentence support scoring for a claim: each sentence is asked a
    yes/no question against the claim (batched in one call). Citations are the
    sentences whose P(support) >= threshold — possibly none, which is reported,
    never padded with a weak sentence."""
    spans = sentence_spans(state)
    if not spans:
        return {"citations": [], "per_sentence": [], "abstained": True,
                "reason": "empty state"}
    questions = []
    for text, _s, _e in spans:
        questions.append({"support": {"type": "noul",
                                      "instructions": f"Does this sentence support the claim: {claim}?"}})
    states = [f"claim: {claim}\nsentence: {text}" for (text, _s, _e) in spans]
    preds = agent.predict_batch(states, questions)
    per = []
    for (text, s, e), p in zip(spans, preds):
        p_true = float(p["answers"]["support"]["noul"])
        per.append({"sentence": text, "offsets": [s], "p_support": round(p_true, 4),
                    "cited": p_true >= threshold})
    cited = [c for c in per if c["cited"]]
    return {"citations": cited, "per_sentence": per, "abstained": len(cited) == 0}
