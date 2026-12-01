"""Dataset I/O + synthetic task generators.

JSONL format is laya-compatible (one row = {state, questions, expected}), so
the same frozen file trains, evaluates leafant, and evaluates laya/Jev through
the comparison adapters — one byte-identical suite for every system.

The synthetic generators embody the data principle laya's es-phone research
proved (their LLM writes text; labels come from the request kind, never from a
model): text is templated, the label is the *rule that built the row*. Negated
forms are a first-class slice because negation is laya's documented floor
(#377: refusals answered `cancel_account` at p=0.9998).
"""
from __future__ import annotations

import json
import random
from typing import Dict, List, Optional

# ---------------------------------------------------------------- JSONL I/O

def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def row_to_train_item(row: Dict) -> Dict:
    """{state, questions(normalized later), expected, gold?} passthrough with tags."""
    return {"state": row["state"], "questions": row["questions"],
            "expected": row.get("expected", {}), "gold": row.get("gold"),
            "tags": row.get("tags", []), "slice": row.get("slice", "main")}


# ------------------------------------------------------- synthetic vocabulary

DEPTS16: Dict[str, List[str]] = {
    "billing": ["refund", "invoice", "double charge", "overcharged"],
    "technical": ["crash", "bug", "error message", "app freezes"],
    "shipping": ["package", "tracking number", "delivery", "courier"],
    "returns": ["send it back", "exchange the item", "damaged box", "return label"],
    "account": ["password reset", "locked out", "change my email", "two factor"],
    "sales": ["bulk discount", "price quote", "upgrade plan", "purchase order"],
    "security": ["hacked account", "suspicious login", "phishing email", "fraudulent charge"],
    "privacy": ["delete my data", "gdpr request", "privacy policy", "personal information"],
    "subscriptions": ["cancel subscription", "auto renew", "plan renewal", "downgrade my plan"],
    "feedback": ["feature request", "suggestion", "great app", "improve the product"],
    "partnerships": ["reseller", "partner program", "collaboration", "affiliate link"],
    "legal": ["terms of service", "copyright claim", "dmca notice", "legal department"],
    "press": ["press release", "interview request", "media inquiry", "journalist"],
    "careers": ["job opening", "send my resume", "internship", "hiring process"],
    "accessibility": ["screen reader", "font size", "color contrast", "accessibility mode"],
    "community": ["forum post", "discord server", "community event", "moderator"],
}

FILLERS = ["thanks", "hello team", "quick question", "regarding order 41807",
           "please advise", "good morning", "to whom it may concern", "hi there",
           "hope you are well", "following up"]

URGENT = ["production is down", "everyone is locked out", "the site is offline",
          "we are losing data", "security breach", "payments fail for all customers",
          "deadline in one hour", "escalate now", "customers are churning", "complete outage"]
CALM = ["no rush", "when you get a chance", "next quarter is fine", "fyi only",
        "just a thought", "someday", "whenever convenient", "minor thing",
        "low priority", "just curious about"]

SCORE_LEVELS = [
    ["no rush at all", "someday would be fine", "whenever you have a moment"],
    ["minor glitch", "small annoyance", "low priority but noted"],
    ["should be handled this week", "moderately important", "soon please"],
    ["needs attention today", "deadline tomorrow", "several users affected"],
    ["critical", "everything is blocked", "complete outage", "losing money every minute"],
]


def _pseudo_words(rng: random.Random, n: int, syllables=("zeta", "morla", "kiva", "tarn", "vela",
                                                         "oshun", "brama", "quill")) -> List[str]:
    words = []
    for i in range(n):
        words.append(f"{syllables[i % len(syllables)]}{i:02d}")
    return words


def _sentence(rng: random.Random, kws: List[str], fillers: int = 1) -> str:
    parts = [rng.choice(FILLERS)] if fillers else []
    parts.append(f"{kws[0].capitalize()} since yesterday" if rng.random() < 0.3 else kws[0])
    for kw in kws[1:]:
        parts.append(rng.choice(["and also", "plus", "additionally", "and now"]) + " " + kw)
    s = ". ".join(parts)
    return s[0].upper() + s[1:] + ("?" if rng.random() < 0.2 else ".")


# ------------------------------------------------------------- generators

def gen_departments(n: int, rng: random.Random, n_options: int = 16,
                    slice_name: str = "main") -> List[Dict]:
    """choice over departments; label = department with most keyword hits."""
    if n_options <= 16:
        dept_names = list(DEPTS16.keys())[:n_options]
        dept_kws = {d: DEPTS16[d] for d in dept_names}
    else:
        base = list(DEPTS16.keys())
        pseudo = _pseudo_words(rng, n_options - len(base))
        dept_names = base + pseudo
        dept_kws = {d: list(DEPTS16.get(d, [f"{d} issue", f"{d} request", f"{d} portal"])) for d in dept_names}
        for d in pseudo:
            dept_kws[d] = [f"{d} gateway", f"{d} ledger", f"{d} beacon"]
    rows = []
    for _ in range(n):
        truth = rng.choice(dept_names)
        kws = rng.sample(dept_kws[truth], k=min(3, len(dept_kws[truth])))
        distractor = None
        if rng.random() < 0.25:
            other = rng.choice([d for d in dept_names if d != truth])
            distractor = rng.choice(dept_kws[other])
            other2 = other
        body = _sentence(rng, kws)
        if distractor is not None:
            body += f" Also the {distractor} is odd, but that can wait."
        criteria = {d: f"messages about {dept_kws[d][0]}, {dept_kws[d][1]}" for d in dept_names}
        rows.append({
            "state": body,
            "questions": {"department": {"type": "choice", "instructions":
                                         "Which team should handle this message?", "criteria": criteria}},
            "expected": {"department": truth},
            "slice": slice_name, "tags": [f"n_options={n_options}"],
        })
    return rows


_NOUL_FRAMES = ["{marker}", "Just so you know, {marker}.", "From the customer: {marker}",
                "Update: {marker}", "Regarding the incident — {marker}",
                "Hello team, {marker}. Please advise.", "{marker} and we need help",
                "Writing about this: {marker}", "Quick note — {marker}",
                "The situation: {marker}", "Filed by the user: {marker}",
                "Escalation notes: {marker}"]


def gen_noul(n: int, rng: random.Random, negated_frac: float = 0.15,
             slice_name: str = "main") -> List[Dict]:
    """Urgency yes/no. State space = marker x frame x suffix x optional filler
    (~60 markers x 12 frames x 3 suffixes x 2 filler options) so that
    train/test dedup cannot exhaust the test pool."""
    rows = []
    for _ in range(n):
        negated = rng.random() < negated_frac
        urgent = rng.random() < 0.5
        marker = rng.choice(URGENT if urgent else CALM)
        if negated:
            marker = marker.replace(" is ", " is not ", 1) if " is " in marker and rng.random() < 0.4 else "It is not the case that " + marker
            urgent = not urgent
        core = rng.choice(_NOUL_FRAMES).format(marker=marker)
        body = f"{core[0].upper()}{core[1:]}" + rng.choice([".", "!", " right now."])
        if rng.random() < 0.5:
            body = rng.choice(FILLERS) + ". " + body
        rows.append({
            "state": body,
            "questions": {"urgent": {"type": "noul", "instructions":
                                     "Does this need an answer today?"}},
            "expected": {"urgent": bool(urgent)},
            "slice": slice_name, "tags": ["negated"] if negated else [],
        })
    return rows


def gen_score(n: int, rng: random.Random, slice_name: str = "main") -> List[Dict]:
    rows = []
    for _ in range(n):
        lvl = rng.randrange(len(SCORE_LEVELS))
        kws = rng.sample(SCORE_LEVELS[lvl], k=min(2, len(SCORE_LEVELS[lvl])))
        body = _sentence(rng, kws)
        if rng.random() < 0.5:  # widen the state space: extra context sentence
            body += " " + rng.choice(["The ticket was opened this morning.",
                                      "Customer reference " + str(rng.randrange(10000, 99999)) + ".",
                                      "A previous agent already replied once.",
                                      "This comes from the mobile app."])
        rows.append({
            "state": body,
            "questions": {"priority": {"type": "score", "instructions":
                                       "How urgent is this?", "criteria":
                                       ["not urgent", "minor", "normal", "high", "critical"]}},
            "expected": {"priority": lvl},
            "slice": slice_name, "tags": [f"level={lvl}"],
        })
    return rows


def gen_negation_choice(n: int, rng: random.Random, slice_name: str = "negation") -> List[Dict]:
    """`I do NOT want {A}, I want {B}` → B. Laya answers A at p=0.9998 (#377)."""
    rows = []
    dept_names = list(DEPTS16.keys())
    for _ in range(n):
        a, b = rng.sample(dept_names, 2)
        kw_a = rng.choice(DEPTS16[a])
        kw_b = rng.choice(DEPTS16[b])
        body = (f"I do NOT want {kw_a}, please do not transfer me there. "
                f"What I actually need is {kw_b}.")
        criteria = {d: f"messages about {DEPTS16[d][0]}" for d in dept_names}
        rows.append({
            "state": body,
            "questions": {"department": {"type": "choice", "instructions":
                                         "Which team should handle this message?", "criteria": criteria}},
            "expected": {"department": b},
            "slice": slice_name, "tags": ["negation"],
        })
    return rows


def permute_options(row: Dict, rng: random.Random) -> Dict:
    """Same case, options shuffled — the order-flip probe."""
    import copy
    out = copy.deepcopy(row)
    for q in out["questions"].values():
        if q.get("type", "choice") == "choice" and isinstance(q.get("criteria"), dict):
            items = list(q["criteria"].items())
            rng.shuffle(items)
            q["criteria"] = dict(items)
    return out


def dedupe_rows(rows: List[Dict], seen: Optional[set] = None) -> tuple:
    """Drop rows whose exact state text already appeared (leak guard).

    `seen` accumulates states across calls so train/test can share one set.
    Returns (kept_rows, updated_seen). Order is preserved.
    """
    seen = set() if seen is None else seen
    kept = []
    for r in rows:
        key = r["state"]
        if key in seen:
            continue
        seen.add(key)
        kept.append(r)
    return kept, seen


def build_demo_data(seed: int = 7):
    """Full demo corpus: (train_rows, test_rows_by_suite).

    MECHANISM DEMONSTRATION ONLY: labels come from the generator's rules; this
    corpus proves training/calibration/invariance plumbing, not general task
    competence. Exact duplicate states are removed across ALL splits (leak
    guard) — generator templates can collide.
    """
    rng = random.Random(seed)
    train: List[Dict] = []
    train += gen_departments(1400, rng, n_options=16)
    train += gen_departments(700, rng, n_options=64, slice_name="highk")
    train += gen_noul(1200, rng)
    train += gen_score(800, rng)
    train += gen_negation_choice(200, rng, slice_name="main")
    rng.shuffle(train)

    test_choice = gen_departments(350, random.Random(seed + 1), n_options=16)
    test = {
        "choice16": test_choice,
        "highk64": gen_departments(175, random.Random(seed + 2), n_options=64, slice_name="highk"),
        "noul": gen_noul(300, random.Random(seed + 3)),
        "score": gen_score(200, random.Random(seed + 4)),
        "negation": gen_negation_choice(120, random.Random(seed + 5)),
    }
    # leak guard: one shared `seen` set — train first, then every test suite;
    # orderflip twins are derived from surviving choice rows (permutation, not dupes)
    train, seen = dedupe_rows(train)
    for name in list(test):
        test[name], seen = dedupe_rows(test[name], seen)
    test["orderflip"] = [permute_options(r, random.Random(seed * 1000 + 7 + i))
                         for i, r in enumerate(test["choice16"][:120])]
    return train, test


# ------------------------------------------------------- extraction (2F) data

_ITEMS = ["refund", "invoice", "order", "repair", "subscription"]
_FACT = ["The {item} total is {amount}.",
         "Your {item} came to {amount} after tax.",
         "We refunded {amount} for the {item}.",
         "The final {item} amount is {amount}."]
_DISTRACT = ["The order was placed on {day} {month}.",
             "You currently have {n} reward points.",
             "Our support line is open {n} hours a week.",
             "The catalog lists {n} similar products.",
             "Your account was created in {month} {year}.",
             "The delivery fee is ${small}.",
             "We appreciate your patience over the past {n} days."]
_MONTHS = ["January", "February", "March", "April", "May", "June"]
_DAYS = ["Monday", "Tuesday", "Wednesday"]


def gen_extraction(n: int, rng: random.Random, kind: str = "excerpt",
                   slice_name: str = "main") -> List[Dict]:
    """Documents where exactly one sentence carries the asked-for fact.

    Labels come from the generator's rules (which sentence holds the amount /
    which token is the amount) — never from a model. `kind`:
      excerpt -> expected = the fact sentence (verbatim)
      number  -> expected = the amount token (verbatim)
    """
    rows = []
    for _ in range(n):
        item = rng.choice(_ITEMS)
        amount = f"${rng.randrange(20, 900)}.{rng.randrange(0, 100):02d}"
        fact = rng.choice(_FACT).format(item=item, amount=amount)
        n_d = rng.randint(2, 4)
        distract = [rng.choice(_DISTRACT).format(
            day=rng.choice(_DAYS), month=rng.choice(_MONTHS), n=rng.randrange(2, 60),
            year=rng.choice([2023, 2024, 2025]), small=f"{rng.randrange(1, 19)}.99")
            for _ in range(n_d)]
        doc_parts = [fact] + distract
        rng.shuffle(doc_parts)
        doc = "\n".join(doc_parts)
        if kind == "number":
            # guarantee >= 2 numeric candidates: the model must choose between
            # the asked-for amount and a distractor number, never a single slot
            from .extract import numeric_candidates
            num_distract = ["You currently have {n} reward points.",
                            "The catalog lists {n} similar products.",
                            "The delivery fee is ${small}.",
                            "Your account was created in {year}."]
            while len(numeric_candidates(doc)) < 2:
                doc_parts.append(rng.choice(num_distract).format(
                    n=rng.randrange(2, 60), year=rng.choice([2023, 2024, 2025]),
                    small=f"{rng.randrange(1, 19)}.99"))
                doc = "\n".join(doc_parts)
        if kind == "excerpt":
            rows.append({"state": doc,
                         "questions": {"fact": {"type": "choice", "instructions":
                                                f"Which sentence states the {item} amount?",
                                                "criteria": {s: None for s in doc_parts}}},
                         "expected": {"fact": fact},
                         "slice": slice_name, "tags": ["extraction", kind]})
        else:
            rows.append({"state": doc,
                         "questions": {"value": {"type": "choice", "instructions":
                                                 f"Which number is the {item} amount?",
                                                 "criteria": {r: None for (r, _s, _e, _v) in
                                                              __import__("leafant.extract", fromlist=["numeric_candidates"]).numeric_candidates(doc)}}},
                         "expected": {"value": amount},
                         "slice": slice_name, "tags": ["extraction", kind]})
    return rows


# ----------------------------------------------------- coding tasks (2G) data
# Rule-labeled synthetic coding decisions. These train/validate the DECISION
# plumbing (routing, triage, next-action, needs-human) — they are not evidence
# of code understanding. Real coding datasets are documented in datasets.py
# with availability checks, and must be licensed/inspected before use.

_CODE_LANGS = {"python": ["def ", "import ", "self.", "print(", "None"],
               "javascript": ["function ", "const ", "=>", "console.log", "null"],
               "sql": ["SELECT ", "FROM ", "JOIN ", "GROUP BY"],
               "java": ["public class", "System.out", "private ", "new "]}
_BUG_KINDS = {"crash": ["stack trace", "segfault", "exception thrown", "process dies"],
              "performance": ["slow", "times out", "latency", "hangs", "memory leak"],
              "ui": ["button misaligned", "layout broken", "wrong color", "overlapping text"],
              "data": ["wrong value", "incorrect total", "off by one", "null in report"]}
_ERR_KINDS = {"syntax": ["SyntaxError", "unexpected token", "IndentationError", "missing )"],
              "type": ["TypeError", "cannot convert", "undefined is not a function", "NoneType"],
              "network": ["connection refused", "timeout after", "ECONNRESET", "502 bad gateway"],
              "permission": ["permission denied", "403 forbidden", "access denied", "EACCES"]}
_AGENT_ACTIONS = {"run_tests": ["test suite", "pytest", "failing tests", "run the tests"],
                  "edit_file": ["fix the function", "patch the file", "change the implementation",
                                "apply the fix"],
                  "ask_human": ["ambiguous requirement", "unclear spec", "conflicting", "which one do you want"],
                  "search_codebase": ["where is", "find the definition", "unknown symbol", "which module"]}
_NEEDS_HUMAN = {"yes": ["ambiguity", "two conflicting specs", "product decision", "unclear which is right"],
                "no": ["the fix is obvious", "test clearly fails", "stack trace points to the bug",
                       "straightforward typo"]}


def gen_code_tasks(n: int, rng: random.Random, kind: str = "bug_triage",
                   slice_name: str = "main") -> List[Dict]:
    """kind: bug_triage | error_class | next_action | needs_human.

    Disjoint template vocabularies per kind; labels follow the rules above.
    """
    import json as _json
    if kind == "bug_triage":
        table, q, ins = _BUG_KINDS, "category", "What kind of bug is this?"
    elif kind == "error_class":
        table, q, ins = _ERR_KINDS, "error_kind", "What class of error is this?"
    elif kind == "next_action":
        table, q, ins = _AGENT_ACTIONS, "action", "What should the coding agent do next?"
    elif kind == "needs_human":
        table, q, ins = _NEEDS_HUMAN, "needs_human", "Does this need human review?"
    else:
        raise ValueError(f"unknown code task kind {kind!r}")
    rows = []
    for _ in range(n):
        truth = rng.choice(list(table.keys()))
        kws = rng.sample(table[truth], k=min(2, len(table[truth])))
        if kind == "next_action":
            body = f"The user reports: {kws[0]}. Context: {rng.choice(table[truth])}."
        elif kind == "needs_human":
            body = f"{kws[0].capitalize()} — {rng.choice(table[truth])}."
        else:
            body = f"Report: {kws[0]} observed. Details: {kws[1] if len(kws) > 1 else kws[0]}."
        body += f" Case reference {rng.getrandbits(64):016x}."
        if kind == "needs_human":
            questions = {q: {"type": "noul", "instructions": ins}}
            expected = {q: truth == "yes"}
        else:
            questions = {q: {"type": "choice", "instructions": ins,
                             "criteria": {k2: None for k2 in table}}}
            expected = {q: truth}
        rows.append({"state": body, "questions": questions, "expected": expected,
                      "slice": slice_name, "tags": ["coding", kind],
                      "task": kind})
    return rows


_CODE_SNIPPET_HEADERS = {
    "python": ["def process(items):\n    total = 0\n    for it in items:\n        total += it\n    return total"],
    "javascript": ["function process(items) {\n  let total = 0;\n  for (const it of items) { total += it; }\n  return total;\n}"],
}


def gen_code_language(n: int, rng: random.Random, slice_name: str = "main") -> List[Dict]:
    """Language classification from short snippets (rule: the header's language)."""
    rows = []
    for _ in range(n):
        lang = rng.choice(list(_CODE_LANGS.keys()))
        header = rng.choice(_CODE_LANGS[lang])
        snippet = f"{header}\n# snippet {rng.randrange(1000, 9999)}"
        rows.append({"state": snippet,
                     "questions": {"language": {"type": "choice", "instructions":
                                                "Which programming language is this?",
                                                "criteria": {l2: None for l2 in _CODE_LANGS}}},
                     "expected": {"language": lang},
                     "slice": slice_name, "tags": ["coding", "language"],
                     "task": "code_language"})
    return rows
