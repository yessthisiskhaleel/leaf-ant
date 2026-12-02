"""A multi-output decision specialist for explicitly registered full question schemas."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from zipfile import ZipFile

import numpy as np

QUALIFIED_ARTIFACT = "9c273602c52eb0dedc5ed5e0aea49e8a78e10f08b29993ff32cd6c25040328f1"
QUALIFIED_ARTIFACT_BYTES = 4_764_325


# Field paths and nullable types from the 1,016 warm training states. A trailing
# question mark in a field name means it was absent on some training requests.
STATE_SHAPES = {
    "agent_trace_observability": {
        "agent":{"autonomy":"string","model":"string"}, "constraints":["string"], "task":"string",
        "trace_summary":dict.fromkeys(("constraint_violations","duration_s","irreversible_actions","steps","tool_errors"),"number")},
    "customer_service": {
        "account":dict(lifetime_value_usd="number",prior_tickets_90d="number",seats="number",tenure_months="number",tier="string"),
        "orders?":[dict(amount_usd="number",date="string",id="string",status="string")],
        "thread":[dict(role="string",text="string")]},
    "invoice_processing": {
        "delivery":dict(condition="string",date="string?",received_qty="number"),
        "invoice":dict(currency="string",id="string",vendor="string",total_usd="number",
                       lines=[dict(qty="number",sku="string",total_usd="number",unit_usd="number")]),
        "payment":dict(days_until_due="number",discount_expires_in_days="number?",early_payment_discount_pct="number?",
                       status="string",terms="string"),
        "purchase_order":dict(freight_terms="string",id="string?",lines=[dict(qty="number",unit_usd="number")],total_usd="number"),
        "vendor_history":dict(disputes_12m="number",invoices_12m="number",prior_invoice_ids=["string"])},
    "security_incidents": {
        "alert":dict(description="string",evidence="string",rule="string"),
        "context":dict(asset_criticality="string",change_window_active="boolean",source_on_allowlist="boolean"),
        "history":dict.fromkeys(("credential_rotation_days_ago","distinct_countries_30d","logins_30d","prior_alerts_90d"),"number"),
        "principal":dict(mfa_enrolled="boolean",name="string",privileges=["string"],type="string")},
}


def matches_state(state, shape):
    # At most 128 visited JSON values bounds pair generation to 8,128 pairs.
    # Check container lengths before traversal and string size before tokenization.
    nodes, chars = 0, 0

    def matches(value, expected):
        nonlocal nodes, chars
        nodes += 1
        if nodes > 128:
            return False
        if isinstance(expected, dict):
            if type(value) is not dict or len(value) > len(expected):
                return False
            optional = {k[:-1] for k in expected if k.endswith("?")}
            required = {k for k in expected if not k.endswith("?")}
            if not required <= value.keys() <= (required | optional):
                return False
            return all(matches(v,expected[k if k in required else k+"?"]) for k,v in value.items())
        if isinstance(expected, list):
            return type(value) is list and 0 < len(value) <= 128-nodes and all(matches(v,expected[0]) for v in value)
        if value is None:
            return expected.endswith("?")
        expected = expected.removesuffix("?")
        if expected == "boolean":
            return type(value) is bool
        if expected == "number":
            return type(value) in (float,int) and -1e30 <= value <= 1e30
        if type(value) is not str:
            return False
        chars += len(value)
        return chars <= 50_000

    return matches(state,shape)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def schema_id(questions):
    return sha256(canonical(questions).encode()).hexdigest()


def words(state):
    tokens = re.findall(r"(?u)\b\w\w+\b", canonical(state).lower())
    counts = Counter(tokens)
    counts.update(a + " " + b for a, b in zip(tokens, tokens[1:]))
    return counts


def structured(state):
    features = {}
    numbers = []
    strings = defaultdict(set)

    def visit(value, path, field):
        if isinstance(value, dict):
            for k, v in sorted(value.items()):
                visit(v, path + "/" + k, k)
        elif isinstance(value, list):
            features["length:" + path] = len(value)
            for i, v in enumerate(value):
                visit(v, path + f"/{i}", field)
        elif isinstance(value, bool):
            features["bool:" + path] = int(value)
        elif isinstance(value, (int, float)) and math.isfinite(value):
            features["number:" + path] = value
            features["present:" + path] = 1
            numbers.append((path, field, value))
        elif isinstance(value, str):
            value = value.casefold().strip()
            features["characters:" + path] = len(value)
            if len(value) <= 80 and len(value.split()) <= 8:
                features["value:" + path + "=" + value] = 1
                strings[re.sub(r"/\d+(?=/|$)", "/[]", path)].add(value)

    visit(state, "", "")
    for i, (a, af, av) in enumerate(numbers):
        for b, bf, bv in numbers[i+1:]:
            if af == bf or set(af.split("_")) & set(bf.split("_")):
                key = a + "|" + b
                features["compare:" + key] = (av > bv) - (av < bv)
                features["relative:" + key] = (av-bv) / max(1, abs(av), abs(bv))
    for i, (a, av) in enumerate(strings.items()):
        for b, bv in list(strings.items())[i+1:]:
            if av & bv:
                features["shared_value:" + a + "|" + b] = 1
    return features


def normalized_rows(raw, targets):
    result = {}
    pos = 0
    for q, labels in targets.items():
        width = len(labels)
        positive = np.maximum(raw[pos:pos+width], 1e-7)
        result[q] = dict(zip(labels, (positive / positive.sum()).tolist(), strict=True))
        pos += width
    return result


class WorkflowSpecialist:
    def __init__(self, metadata, arrays):
        if metadata.get("format") != "leafant-workflow-specialist/1":
            raise ValueError("Unknown workflow specialist format")
        self.schemas = metadata["schemas"]
        self.arrays = arrays
        self.config = {"model_name":"leafant-workflow-specialist", "backend":"schema_specialist"}
        for key, spec in self.schemas.items():
            if schema_id(spec["questions"]) != key:
                raise ValueError("Incorrect schema fingerprint")
            self._validate(spec)

    def _validate(self, spec):
        if spec["workflow"] not in STATE_SHAPES:
            raise ValueError("Unknown workflow state contract")
        a = self.arrays
        p = spec["prefix"]
        width = sum(map(len, spec["targets"].values()))
        n = len(spec["vocab"])
        shapes = {"prior":(width,), "bias":(width,), "word":(n,width), "idf":(n,)}
        for k, shape in shapes.items():
            if a[p+k].shape != shape or not np.isfinite(a[p+k]).all():
                raise ValueError(f"Invalid {k} weights")
        if set(spec["vocab"].values()) != set(range(n)) or spec["policy"] not in ("prior","word","tree","blend25","blend50","blend75"):
            raise ValueError("Invalid feature vocabulary or serving policy")
        count = len(a[p+"feature"])
        if (a[p+"leaves"].shape != (count,width) or any(a[p+k].shape != (count,) for k in ("left","right","threshold"))
                or not np.isfinite(a[p+"leaves"]).all() or not np.isfinite(a[p+"threshold"]).all()):
            raise ValueError("Invalid tree node arrays")
        feature, left, right = (a[p+k] for k in ("feature","left","right"))
        roots = a[p+"roots"]
        if any(x.dtype.kind not in "iu" for x in (roots,feature,left,right)):
            raise ValueError("Tree index must be an integer")
        branch = feature >= 0
        indices = np.flatnonzero(branch)
        if (not len(roots) or np.any(roots < 0) or np.any(roots >= count) or
                np.any(feature[branch] >= len(spec["columns"])) or np.any(left[branch] <= indices) or
                np.any(right[branch] <= indices) or np.any(left[branch] >= count) or np.any(right[branch] >= count)):
            raise ValueError("Invalid tree index or cycle")

    @classmethod
    def load(cls, path):
        with ZipFile(path) as z:
            if {i.filename for i in z.infolist()} != {"metadata.json","weights.npz"} or len(z.infolist()) != 2:
                raise ValueError("Unexpected specialist members")
            if z.getinfo("metadata.json").file_size > 8*1024**2 or z.getinfo("weights.npz").file_size > 128*1024**2:
                raise ValueError("Oversized specialist artifact")
            raw = z.read("weights.npz")
            metadata = json.loads(z.read("metadata.json"))
            if sha256(raw).hexdigest() != metadata["weights_sha256"]:
                raise ValueError("Weight checksum differs")
            with ZipFile(BytesIO(raw)) as weights:
                members = weights.infolist()
                if (len(members) > 128 or len({i.filename for i in members}) != len(members) or
                        sum(i.file_size for i in members) > 128*1024**2):
                    raise ValueError("Oversized or duplicate specialist weight entries")
            with np.load(BytesIO(raw), allow_pickle=False) as data:
                arrays = {k:data[k] for k in data.files}
        return cls(metadata, arrays)

    @classmethod
    def from_pretrained(cls, repo_id, *, revision=None, local_files_only=False):
        """Load the qualified workflow weights through the Hugging Face cache."""
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=repo_id, filename="workflow-specialist.zip",
                               revision=revision, local_files_only=local_files_only)
        with open(path, "rb") as archive:
            raw = archive.read(QUALIFIED_ARTIFACT_BYTES + 1)
        if len(raw) != QUALIFIED_ARTIFACT_BYTES or sha256(raw).hexdigest() != QUALIFIED_ARTIFACT:
            raise ValueError("The downloaded workflow weights differ from the qualified artifact")
        return cls.load(BytesIO(raw))

    def _match(self, state, questions):
        if not isinstance(questions, dict) or not questions:
            return None
        match = None
        for spec in self.schemas.values():
            expected = spec["questions"]
            if (questions.keys() <= expected.keys() and all(q == expected[k] for k,q in questions.items())
                    and matches_state(state,STATE_SHAPES[spec["workflow"]])):
                if match is not None:
                    return None
                match = spec
        return match

    def supports(self, state, questions):
        """Whether all supplied questions and the state unambiguously match one registered workflow."""
        return self._match(state,questions) is not None

    def distributions(self, state, questions, policies=None):
        spec = self._match(state,questions)
        if spec is None:
            if any(questions == s["questions"] for s in self.schemas.values()):
                raise ValueError("Unsupported workflow state shape or size")
            raise ValueError("Unrecognized or ambiguous workflow request")
        policies = [spec["policy"]] if policies is None else list(policies)
        a, p = self.arrays, spec["prefix"]
        raw = {"prior":a[p+"prior"]}
        if any(k != "prior" and k != "tree" for k in policies):
            word_counts = words(state)
            active = [(spec["vocab"][w],n) for w,n in word_counts.items() if w in spec["vocab"]]
            value = a[p+"bias"].copy()
            if active:
                indices, counts = zip(*active)
                tfidf = (1 + np.log(counts)) * a[p+"idf"][list(indices)]
                value += (tfidf / np.linalg.norm(tfidf)) @ a[p+"word"][list(indices)]
            raw["word"] = value
        if any(k not in ("prior","word") for k in policies):
            features = structured(state)
            values = np.array([features.get(k,0.) for k in spec["columns"]], dtype=np.float32)
            node = a[p+"roots"].copy()
            while True:
                dims = a[p+"feature"][node]
                branch = dims >= 0
                if not branch.any():
                    break
                idx = node[branch]
                node[branch] = np.where(values[dims[branch]] <= a[p+"threshold"][idx], a[p+"left"][idx], a[p+"right"][idx])
            raw["tree"] = a[p+"leaves"][node].mean(0)
        result = {}
        for policy in policies:
            if policy.startswith("blend"):
                ratio = {"blend25":.25, "blend50":.50, "blend75":.75}[policy]
                estimate = ratio*raw["tree"] + (1-ratio)*raw["word"]
            else:
                estimate = raw[policy]
            all_questions = normalized_rows(estimate,spec["targets"])
            result[policy] = {key:all_questions[key] for key in questions}
        return result

    def predict(self, state, questions, min_confidence=None, min_abstain_probability=None):
        """Return all decisions from one shared representation of the workflow state."""
        from .question_schema import add_answer_metadata

        if min_abstain_probability not in (None,1):
            raise ValueError("Workflow specialist has no learned abstention probability")
        if min_confidence is not None and (type(min_confidence) not in (float,int) or not 0 <= min_confidence <= 1):
            raise ValueError("min_confidence must be between zero and one")
        distributions = next(iter(self.distributions(state, questions).values()))
        answers = {}
        for qid in questions:
            p = distributions[qid]
            kind = questions[qid].get("type", "choice")
            best = max(p, key=p.get)
            answer = dict(probabilities=p)
            if kind == "noul":
                answer.update(noul=p["true"], decision=p["true"] >= .5)
            elif kind == "score":
                score = sum(int(k)*v for k,v in p.items())
                answer.update(score=score, level=int(best), rounded_score=round(score), decision=round(score))
            else:
                answer.update(choice=best, decision=best)
            served = str(answer["decision"]).lower() if kind == "noul" else str(answer["decision"])
            answer["answer_confidence"] = p[served]
            add_answer_metadata(answer,questions[qid])
            answer["abstention"] = "passed"
            if min_confidence is not None and p[served] < min_confidence:
                answer.update(decision=None,abstention="abstained")
            answers[qid] = answer
        return {"answers":answers}
