"""Typed question normalization and response metadata shared by all readers."""
import json
from typing import Dict, List

CHOICE, SCORE, NOUL = 0, 1, 2
QTYPES = {"choice": CHOICE, "score": SCORE, "noul": NOUL}
QTYPE_NAMES = ("choice", "score", "noul")

MAX_OPTIONS = 512
MAX_SCORE_LEVELS = 32


def add_answer_metadata(answer, question):
    """Add the public type, score legend and distribution-based confidence."""
    kind = question.get("type", "choice")
    answer["type"] = kind
    if kind == "noul":
        return
    probabilities = answer["probabilities"]
    n = len(probabilities)
    if kind == "score":
        answer["legend"] = {str(i): level for i, level in enumerate(question["criteria"])}
        values = [probabilities[str(i)] for i in range(n)]
        mode = values.index(max(values))
        spread = sum(p * abs(i - mode) for i, p in enumerate(values))
        uniform_spread = sum(abs(i - (n - 1) / 2) for i in range(n)) / n
        confidence = 1 - spread / uniform_spread
    else:
        confidence = (n * max(probabilities.values()) - 1) / (n - 1)
    answer["confidence"] = max(0., min(1., confidence))


def serialize_state(state) -> str:
    if isinstance(state, str):
        return state
    if isinstance(state, dict):
        return "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v}"
                         for k, v in state.items())
    if isinstance(state, list):
        return json.dumps(state, ensure_ascii=False)
    raise TypeError(f"state must be text, an object, or an array, got {type(state)!r}")


def choice_definitions(criteria):
    """Return the ordered definitions when each option has a distinct description."""
    if isinstance(criteria, dict):
        values = list(criteria.values())
        if (all(isinstance(text, str) and text.strip() for text in values)
                and len({text.strip() for text in values}) == len(values)):
            return values
    return None


def labeled_choice_options(criteria):
    return [str(label) if description is None else f"{label}: {description}"
            for label, description in criteria.items()]


def normalize_question(qid: str, q: Dict, *, noul_definitions_in_options: bool = False) -> Dict:
    """→ {id, qtype, instructions, options: [str], noul_labels?}.

    Accepts laya-style questions: `criteria` as dict {label: desc} (choice),
    list of level descriptions (score), or bool (noul).
    """
    q = dict(q)
    tname = q.get("type", "choice")
    if tname not in QTYPES:
        raise ValueError(f"question {qid!r}: unknown type {tname!r}")
    qtype = QTYPES[tname]
    definitions_only = q.get("choice_definitions_only", False)
    if type(definitions_only) is not bool or (definitions_only and qtype != CHOICE):
        raise ValueError(f"question {qid!r}: choice_definitions_only must be a Boolean for a choice question")
    instructions = q.get("instructions") or q.get("question") or ""
    if not isinstance(instructions, str):
        instructions = json.dumps(instructions, ensure_ascii=False)

    if qtype == NOUL:
        labels = q.get("labels") or {}
        flabel = str(labels.get("false", "false"))
        tlabel = str(labels.get("true", "true"))
        defaults = ["no, the statement does not hold", "yes, the statement holds"]
        descriptions = list(defaults)
        criteria = q.get("criteria")
        if criteria is not None and not isinstance(criteria, bool):
            if not isinstance(criteria, dict) or criteria.keys() - {"true", "false"}:
                raise ValueError(f"question {qid!r}: noul criteria needs true/false descriptions")
            for i, side in enumerate(("false", "true")):
                value = criteria.get(side)
                if isinstance(value, str):
                    descriptions[i] = value
                elif isinstance(value, (dict, list)):
                    descriptions[i] = json.dumps(value, ensure_ascii=False)
                elif value is not None:
                    raise ValueError(f"question {qid!r}: invalid {side} description")
            if not noul_definitions_in_options and any(v is not None for v in criteria.values()):
                instructions = instructions or "Does the statement hold for this state? Answer true or false."
                instructions += "\nDecision criteria: " + json.dumps(criteria, ensure_ascii=False)
                descriptions = defaults
        return {"id": qid, "qtype": qtype, "instructions": instructions,
                "options": [f"{flabel}: {descriptions[0]}", f"{tlabel}: {descriptions[1]}"],
                "noul_labels": (flabel, tlabel)}

    criteria = q.get("criteria")
    if qtype == SCORE:
        if not isinstance(criteria, (list, tuple)) or not (2 <= len(criteria) <= MAX_SCORE_LEVELS):
            raise ValueError(f"question {qid!r}: score needs a criteria list of 2..{MAX_SCORE_LEVELS} levels")
        options = [f"level {i}: {c}" for i, c in enumerate(criteria)]
        labels = [str(i) for i in range(len(criteria))]
    else:
        if definitions_only:
            options = choice_definitions(criteria)
            if options is None:
                raise ValueError(f"question {qid!r}: choice_definitions_only requires a distinct description for every identifier")
            labels = [str(k) for k in criteria]
        elif isinstance(criteria, dict):
            labels = [str(k) for k in criteria]
            options = labeled_choice_options(criteria)
        elif isinstance(criteria, (list, tuple)):
            labels = [str(x) for x in criteria]
            options = labels
        else:
            raise ValueError(f"question {qid!r}: choice needs criteria dict or list")
        if len(set(labels)) != len(labels):
            raise ValueError(f"question {qid!r}: duplicate labels are ambiguous")
        if not (2 <= len(options) <= MAX_OPTIONS):
            raise ValueError(f"question {qid!r}: choice needs 2..{MAX_OPTIONS} options, got {len(options)}")
    return {"id": qid, "qtype": qtype, "instructions": instructions, "options": options, "labels": labels}


def normalize_questions(questions: Dict[str, Dict], *, noul_definitions_in_options: bool = False) -> List[Dict]:
    out = []
    for qid, q in questions.items():
        nq = normalize_question(str(qid), q, noul_definitions_in_options=noul_definitions_in_options)
        if q.get("instructions") is None:
            if nq["qtype"] == NOUL:
                nq["instructions"] = nq["instructions"] or "Does the statement hold for this state? Answer true or false."
            elif nq["qtype"] == SCORE:
                nq["instructions"] = nq["instructions"] or "Which level best describes this state?"
            else:
                nq["instructions"] = nq["instructions"] or "Which option best describes this state?"
        out.append(nq)
    return out
