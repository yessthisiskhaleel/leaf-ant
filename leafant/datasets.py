"""Public data mappers: source datasets → leafant/laya-compatible JSONL.

Each mapper yields rows `{state, questions, expected}` with source annotations.
Typed-decisions uses teacher-model distributions; other tasks use their dataset
labels. These mappers do not generate new labels.
Requires the optional `datasets` package: pip install datasets

Mapped suites target laya's own benchmark list plus its documented failures:
  ag_news      4-way topic choice          (laya 0.950 — in its train mix)
  banking77    77-way intent — THE cliff   (laya 0.425, Jev 0.870)
  clinc150     150-way intent              (laya tournament 0.876)
  emotion      6-way emotion — held out    (laya 0.600)
  sst5         5-level ordinal score       (laya 0.372 — weakest primitive)
  xnli         3-way NLI choice            (multilingual; 15 languages)
"""
from __future__ import annotations

from typing import Iterator

AGNEWS_LABELS = ["World", "Sports", "Business", "Sci/Tech"]
EMOTION_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
SST5_LEVELS = ["very negative", "negative", "neutral", "positive", "very positive"]
XNLI_LABELS = ["entailment", "neutral", "contradiction"]


def _sample(ds, limit, seed=42):
    if limit is None:
        return ds
    return ds.shuffle(seed=seed).select(range(min(max(0, int(limit)), len(ds))))


def _banking_csv(split, limit):
    import csv
    import io
    import json
    import urllib.request
    base = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
    with urllib.request.urlopen(base + "categories.json", timeout=60) as response:
        names = json.load(response)
    with urllib.request.urlopen(base + split + ".csv", timeout=60) as response:
        rows = list(csv.DictReader(io.StringIO(response.read().decode("utf-8-sig"))))
    import random
    random.Random(42).shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    for row in rows:
        yield {"state": row["text"], "questions": {"intent": {"type": "choice",
               "instructions": "What does the customer want?", "criteria": {n: None for n in names}}},
               "expected": {"intent": row["category"]}, "task": "banking77", "language": "en"}


def _rows(state_key_text, qid, question, criteria, labels_fn):
    for text, label in state_key_text:
        if text is None or label is None:
            continue
        yield {"state": text,
               "questions": {qid: {"type": "choice", "instructions": question,
                                   "criteria": criteria}},
               "expected": {qid: labels_fn(label)}}


def map_ag_news(split: str = "test", limit: int | None = None) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset("fancyzhx/ag_news", split=split)
    ds = _sample(ds, limit)
    yield from _rows(((r["text"], r["label"]) for r in ds), "topic",
                     "Which section does this article belong to?",
                     {l: None for l in AGNEWS_LABELS}, lambda l: AGNEWS_LABELS[l])


def map_banking77(split: str = "test", limit: int | None = None) -> Iterator[dict]:
    from datasets import load_dataset

    try:
        ds = load_dataset("PolyAI/banking77", split=split)
    except (RuntimeError, ValueError):
        yield from _banking_csv(split, limit)
        return
    ds = _sample(ds, limit)
    names = ds.features["label"].names
    yield from _rows(((r["text"], r["label"]) for r in ds), "intent",
                     "What does the customer want?",
                     {n: None for n in names}, lambda l: names[l])


def map_clinc150(split: str = "validation", limit: int | None = None) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset("clinc/clinc_oos", "plus", split=split)
    label_column = "intent" if "intent" in ds.features else "label"
    names = ds.features[label_column].names
    ds = ds.filter(lambda row: names[row[label_column]] != "oos")
    ds = _sample(ds, limit)
    yield from _rows(((r["text"], r[label_column]) for r in ds),
                     "intent", "What does the user want?",
                     {n: None for n in names if n != "oos"}, lambda l: names[l])


def map_emotion(split: str = "test", limit: int | None = None) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset("dair-ai/emotion", "split", split=split)
    ds = _sample(ds, limit)
    yield from _rows(((r["text"], r["label"]) for r in ds), "emotion",
                     "Which emotion does this text express?",
                     {l: None for l in EMOTION_LABELS}, lambda l: EMOTION_LABELS[l])


def map_sst5(split: str = "validation", limit: int | None = None) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset("SetFit/sst5", split=split)
    ds = _sample(ds, limit)
    rows = []
    for r in ds:
        if r["text"] is None:
            continue
        rows.append({"state": r["text"],
                     "questions": {"sentiment": {"type": "score", "instructions":
                                                 "How positive is this sentence?",
                                                 "criteria": SST5_LEVELS}},
                     "expected": {"sentiment": int(r["label"])}})
    yield from rows


def map_xnli(lang: str = "en", split: str = "test", limit: int | None = None) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset("facebook/xnli", lang, split=split)
    ds = _sample(ds, limit)
    rows = []
    for r in ds:
        rows.append({"state": f"premise: {r['premise']}\nhypothesis: {r['hypothesis']}",
                     "questions": {"nli": {"type": "choice", "instructions":
                                           "Does the hypothesis follow from the premise?",
                                           "criteria": {l: None for l in XNLI_LABELS}}},
                     "expected": {"nli": XNLI_LABELS[r["label"]]},
                     "language": lang})
    yield from rows


MASSIVE_LANGUAGES = ["af", "am", "ar", "az", "bn", "cy", "da", "de", "el", "en", "es", "fa", "fi",
    "fr", "he", "hi", "hu", "hy", "id", "is", "it", "ja", "jv", "ka", "km", "kn", "ko", "lv",
    "ml", "mn", "ms", "my", "nb", "nl", "pl", "pt", "ro", "ru", "sl", "sq", "sv", "sw", "ta",
    "te", "th", "tl", "tr", "ur", "vi", "zh-CN", "zh-TW"]
XNLI_LANGUAGES = ["en", "de", "fr", "es", "ru", "tr", "ar", "hi", "ur", "vi", "th", "el", "bg", "zh", "sw"]


def _massive_mteb(family, lang, split, limit, options=None):
    from datasets import load_dataset
    import random
    ds = load_dataset("mteb/amazon_massive_" + family, lang, split=split)
    labels = sorted(set(ds["label_text"]))
    ds = _sample(ds, limit)
    rng = random.Random(13)
    for row in ds:
        gold = row["label_text"]
        offered = labels
        if options is not None and options < len(labels):
            offered = rng.sample([l for l in labels if l != gold], options - 1) + [gold]
            rng.shuffle(offered)
        yield {"state": {"utterance": row["text"]},
               "questions": {"label": {"type": "choice",
                  "instructions": "What is the user asking for in utterance?" if family == "intent"
                                  else "Which domain does utterance belong to?",
                  "criteria": {n: n.replace("_", " ") for n in offered}}},
               "expected": {"label": gold}, "language": lang, "task": "massive_" + family}


def map_massive(lang="en", split="test", limit=None, options=None):
    yield from _massive_mteb("intent", lang, split, limit, options)


def map_massive_scenario(lang="en", split="test", limit=None, options=None):
    yield from _massive_mteb("scenario", lang, split, limit, options)


def map_boolq(split="validation", limit=None):
    from datasets import load_dataset
    ds = _sample(load_dataset("google/boolq", split=split), limit)
    for row in ds:
        yield {"state": row["passage"],
               "questions": {"answer": {"type": "noul", "instructions": row["question"]}},
               "expected": {"answer": bool(row["answer"])}, "language": "en", "task": "boolq"}


def map_typed_decisions(split="test", limit=None):
    import json
    from datasets import load_dataset
    ds = _sample(load_dataset("LocalLLaMA/typed-decisions", "all", split=split), limit)
    for row in ds:
        questions = json.loads(row["questions"]) if isinstance(row["questions"], str) else row["questions"]
        gold = json.loads(row["gold"]) if isinstance(row["gold"], str) else row["gold"]
        state = row["state"]
        if isinstance(state, str):
            try:
                decoded = json.loads(state)
                if isinstance(decoded, (str, dict)):
                    state = decoded
            except ValueError:
                pass
        expected, soft, gold_scores, gold_labels = {}, {}, {}, {}
        for qid, question in questions.items():
            item = gold[qid]
            gold_labels[qid] = item["label"]
            if question["type"] == "noul":
                expected[qid] = str(item["label"]).lower() == "true"
            elif question["type"] == "score":
                gold_scores[qid] = float(item.get("score", item["label"]))
                expected[qid] = gold_scores[qid]
            else:
                expected[qid] = str(item["label"])
            if item.get("probabilities"):
                soft[qid] = item["probabilities"]
        yield {"state": state, "questions": questions, "expected": expected,
               "gold": soft, "gold_scores": gold_scores, "gold_labels": gold_labels,
               "task": "typed_decisions", "language": "en", "workflow": row["workflow"]}


MAPPERS = {
    "ag_news": map_ag_news, "banking77": map_banking77, "clinc150": map_clinc150,
    "emotion": map_emotion, "sst5": map_sst5, "xnli": map_xnli, "massive": map_massive,
    "massive_scenario": map_massive_scenario, "boolq": map_boolq, "typed_decisions": map_typed_decisions,
}


def build_train_mix(per_train: int = 2000, seed: int = 13,
                    datasets=None, languages=None) -> Iterator[dict]:
    """Public training splits only; every mapped row retains its task and language."""
    import random
    selected = datasets or ["ag_news", "banking77", "clinc150", "emotion", "sst5", "xnli"]
    languages = languages or ["en"]
    rows = []
    for name in selected:
        for language in (languages if name in {"xnli", "massive", "massive_scenario"} else ["en"]):
            args = {"split": "train", "limit": per_train}
            if name in {"xnli", "massive", "massive_scenario"}:
                args["lang"] = language
            for row in MAPPERS[name](**args):
                rows.append({**row, "task": name, "language": row.get("language", language)})
    random.Random(seed).shuffle(rows)
    yield from rows


if __name__ == "__main__":
    import json
    import sys

    name = sys.argv[1] if len(sys.argv) > 1 else "banking77"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    for i, row in enumerate(MAPPERS[name](limit=limit)):
        print(json.dumps(row, ensure_ascii=False)[:220])
        if i >= 4:
            break


# ------------------------------------------------------- manifest + validation

DATASET_MANIFEST = {
    "ag_news": {"source": "huggingface:fancyzhx/ag_news", "license": "shuffled AG News corpus (public research use)",
                "splits": "official train/test", "role": "4-way topic choice",
                "notes": "in laya's published training mix; use only for comparison where noted"},
    "banking77": {"source": "huggingface:PolyAI/banking77", "license": "CC BY-SA 4.0 (per repo card)",
                  "splits": "official train/test", "role": "77-way intent — the high-K probe",
                  "notes": "BLOCKED locally: script-based repo incompatible with datasets>=4; "
                           "conversion endpoints 404 (checked 2026-10-11/12). Retry on the training box."},
    "clinc150": {"source": "huggingface:clinc_oos (plus)", "license": "research use; verify before redistribution",
                 "splits": "official train/validation/test", "role": "150-way intent (oos excluded)"},
    "emotion": {"source": "huggingface:dair-ai/emotion", "license": "research use (Twitter-derived); verify",
                "splits": "official", "role": "6-way emotion — laya-held-out task"},
    "sst5": {"source": "huggingface:SetFit/sst5", "license": "derived from Stanford SST (research)",
             "splits": "official", "role": "5-level ordinal score"},
    "xnli": {"source": "huggingface:xnli (per-language configs)", "license": "CC BY-SA; original NLI corpora",
             "splits": "official", "role": "3-way NLI choice, multilingual per-language eval"},
    "massive": {"source": "huggingface:mteb/amazon_massive_intent", "license": "CC BY 4.0 (dataset card)",
                "splits": "official train/validation/test", "role": "60-way intent, 51 locales"},
    "massive_scenario": {"source": "huggingface:mteb/amazon_massive_scenario", "license": "CC BY 4.0",
                         "splits": "official", "role": "scenario choice, 51 locales"},
    "boolq": {"source": "huggingface:google/boolq", "license": "CC BY-SA 3.0 (dataset card)",
              "splits": "train/validation (labelled evaluation)", "role": "boolean reading comprehension"},
    "typed_decisions": {"source": "huggingface:LocalLLaMA/typed-decisions", "license": "verify dataset card",
                        "splits": "official", "role": "multiple typed decisions per state"},
    "synthetic_support": {"source": "leafant.data generators", "license": "generated, no external content",
                          "splits": "generated with fixed seeds + dedup leak guard",
                          "role": "mechanism validation ONLY — not task competence"},
}


def validate_rows(rows, name="dataset", check_cross_split=None, reject_duplicates=False):
    from .format import normalize_questions, serialize_state, slot_target_from
    seen, duplicates = set(), 0
    for i, row in enumerate(rows):
        state = serialize_state(row.get("state"))
        if not state.strip():
            raise ValueError(f"{name}[{i}]: empty state")
        for qid, q in row.get("questions", {}).items():
            if q.get("type", "choice") == "choice" and isinstance(q.get("criteria"), dict):
                expected = row.get("expected", {}).get(qid)
                if expected is not None and str(expected) not in {str(k) for k in q["criteria"]}:
                    raise ValueError(f"{name}[{i}]: expected label {expected!r} not in criteria")
        questions = normalize_questions(row.get("questions", {}))
        if not questions:
            raise ValueError(f"{name}[{i}]: no questions")
        slot_target_from(row.get("expected", {}), questions, gold_probs=row.get("gold"))
        if state in seen:
            duplicates += 1
        seen.add(state)
    if reject_duplicates and duplicates:
        raise ValueError(f"{name}: {duplicates} duplicate states")
    overlap = 0
    if check_cross_split:
        other = {serialize_state(r["state"]) for group in check_cross_split for r in group}
        overlap = len(seen & other)
        if overlap:
            raise ValueError(f"{name}: {overlap} states overlap a held-out split (leakage)")
    return {"n": len(rows), "duplicates_within": duplicates, "overlap_with_holdout": overlap}


def mapped(name: str, split: str, limit=None, holdout=None, **kwargs) -> list:
    """Run mapper `name` and validate its rows. holdout = list of row lists to
    leak-check against (e.g., the test split when mapping train)."""
    it = MAPPERS[name](split=split, limit=limit, **kwargs)
    rows = [{**r, "task": name, "language": r.get("language", kwargs.get("lang", "en"))} for r in it]
    validate_rows(rows, f"{name}:{split}", check_cross_split=holdout)
    return rows
