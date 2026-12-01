"""Head-to-head adapter for TypeSafe Jev (HTTP API).

Jev is served over the `/v1/systemone` wire format (the same format laya-serve
implements), so this adapter posts the state and questions from each suite.
TYPESAFE_API_KEY selects the official versioned endpoint. JEVA_URL and
JEVA_API_KEY can select an explicitly configured provider.

Note (fairness): laya's BENCHMARKS.md never ran Jev — every Jev number there is
third-party published. This adapter exists so the head-to-head is actually run.

Usage:
    JEVA_URL=https://... JEVA_API_KEY=... python -m leafant.compare_jev suites/choice16.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from typing import Dict, List

import numpy as np

from .data import read_jsonl
from .evals import metrics_from_predictions


def _post(url: str, payload: Dict, api_key: str | None, timeout: float = 30.0) -> Dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def evaluate_jev(rows: List[Dict]) -> Dict:
    from .compare_laya import _normalize_pred
    official = "https://api.typesafe.ai/v1/systemone"
    url = os.environ.get("JEVA_URL")
    if not url:
        if not os.environ.get("TYPESAFE_API_KEY"):
            raise RuntimeError("set TYPESAFE_API_KEY for TypeSafe or JEVA_URL for another provider")
        url = official
    api_key = os.environ.get("JEVA_API_KEY")
    model = os.environ.get("JEVA_MODEL")
    if url.rstrip("/") == official:
        api_key = api_key or os.environ.get("TYPESAFE_API_KEY")
        model = model or "jev-1.14.0"
    flat, lat, errors = [], [], 0
    for row_index, row in enumerate(rows):
        t0 = time.perf_counter()
        try:
            payload = {"state": row["state"], "questions": row["questions"]}
            if model:
                payload["model"] = model
            res = _post(url, payload, api_key)
            if model and re.fullmatch(r"jev-\d+\.\d+\.\d+", model) and res.get("model", model) != model:
                raise ValueError("Provider returned a different model than requested")
            answers = res.get("answers", res)
            predictions = _normalize_pred({"ok": True, "answers": answers}, row)
        except Exception as exc:
            predictions = _normalize_pred({"ok": False, "answers": {},
                "error": f"{type(exc).__name__}: {exc}"[:250]}, row)
        elapsed = (time.perf_counter() - t0) * 1000.0
        lat.append(elapsed)
        errors += int(any(prediction.get("error") for prediction in predictions))
        for prediction in predictions:
            prediction.update(row_index=row_index, language=row.get("language", "und"), latency_ms=elapsed)
        flat.extend(predictions)
    rep = metrics_from_predictions(flat, "jev")
    rep["errors"] = errors
    rep["requested_model"] = model
    rep["latency_p50_ms"] = round(float(np.percentile(lat, 50)), 1) if lat else None
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = read_jsonl(args.suite)[: args.limit]
    rep = evaluate_jev(rows)
    print(json.dumps(rep, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
