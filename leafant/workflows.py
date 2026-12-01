"""Compose typed Leaf Ant answers into a caller-configured workflow decision."""
from collections.abc import Mapping
import re


def pinned_action_runtime(step, manifests):
    """Read runs.using from a caller-supplied manifest keyed by the step's exact uses string.

    Supply a parsed workflow step and a mapping of owner/repo[/path]@commit
    references to parsed action manifests. A missing pin or declaration yields
    None. The caller is responsible for the provenance of the supplied manifests.
    """
    ref = step.get("uses") if isinstance(step, Mapping) else None
    if not isinstance(ref, str):
        return None
    target, _, commit = ref.rpartition("@")
    segments = target.split("/")
    if (not re.fullmatch(r"[0-9a-fA-F]{40}", commit) or len(segments) < 2
            or not all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in segments[:2])
            or any(part in {"", ".", ".."} for part in segments) or "@" in target):
        return None
    manifest = manifests.get(ref)
    runs = manifest.get("runs") if isinstance(manifest, Mapping) else None
    using = runs.get("using") if isinstance(runs, Mapping) else None
    return using if isinstance(using, str) and using.strip() else None


def route_with_status(predict, selection, status_for, rule):
    """Select a record, look up its status, and map that status to an action.

    predict(question) returns a Choice answer for the same state in both calls.
    status_for(record_id) builds a question about that specific record. The
    caller supplies the status-to-action mapping. Return both answers and the
    action. A declined stage produces no action and ends the workflow.
    """
    record = predict(selection)
    selected = record["decision"]
    if selected is None:
        return record, None, None
    if selected not in selection["criteria"]:
        raise ValueError("Record decision is outside the supplied choices")
    question = status_for(selected)
    if not set(question["criteria"]).issubset(rule):
        raise ValueError("The action rule must cover every requested status")
    status = predict(question)
    value = status["decision"]
    if value is None:
        return record, status, None
    if value not in question["criteria"]:
        raise ValueError("Status decision is outside the requested choices")
    return record, status, rule[value]
