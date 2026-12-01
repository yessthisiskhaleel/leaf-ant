"""Print one CI routing suggestion through a Leaf Ant API. No repository writes."""
import argparse
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import math
import os
from pathlib import Path
import sys
from time import sleep
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leafant.ci_routing import route_ci_failure


class Unavailable(Exception):
    """A routing suggestion could not be obtained from the API."""


def shadow(target, packets, endpoint, key=None, timeout=10, *, include_reference=False):
    url = urlsplit(endpoint)
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password
            or url.fragment or url.query or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("Supply a valid API endpoint and a positive finite timeout")
    if key and url.scheme == "http" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Use HTTPS to transmit the bearer credential outside loopback")

    def predict(state, question):
        payload = json.dumps({"state": state, "questions": {"route": question}}).encode()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        for attempt in range(2):
            connection = HTTPSConnection if url.scheme == "https" else HTTPConnection
            client = connection(url.hostname, url.port, timeout=timeout)
            try:
                client.request("POST", url.path or "/v1/systemone", payload, headers)
                response = client.getresponse()
                if response.status == 429 and attempt == 0:
                    sleep(0.1)
                    continue
                if response.status not in {200, 422}:
                    raise Unavailable(f"http_{response.status}")
                raw = response.read(65537)
                if len(raw) > 65536:
                    raise Unavailable("invalid_response")
                body = json.loads(raw)
                if response.status == 422:
                    detail = body.get("detail") if isinstance(body, dict) else None
                    reason = detail.get("reason") if isinstance(detail, dict) else None
                    if reason == "model declined a decision":
                        return {"decision": None}
                    if reason == "max_tokens_exceeded":
                        raise Unavailable("context_overflow")
                    raise Unavailable("http_422")
                answer = body["answers"]["route"]
                p = answer["probabilities"]
                decision = answer["decision"]
                if (not isinstance(p, dict) or set(p) != set(question["criteria"])
                        or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in p.values())
                        or not math.isclose(sum(p.values()), 1, abs_tol=1e-5)
                        or decision not in p or p[decision] < max(p.values()) - 1e-7):
                    raise Unavailable("invalid_response")
                return answer
            except (OSError, HTTPException) as error:
                raise Unavailable("connection_failure") from error
            except (KeyError, TypeError, ValueError) as error:
                raise Unavailable("invalid_response") from error
            finally:
                client.close()

    try:
        result = route_ci_failure(target, packets, predict, include_reference=include_reference)
    except Unavailable as error:
        result = {"route": "human_review", "reason": str(error), "source": None}
    return {"mode": "shadow", **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON containing target and packets")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/systemone")
    parser.add_argument("--timeout", type=float, default=10, help="Seconds per HTTP attempt")
    parser.add_argument("--include-reference", action="store_true", help="Also show the reader the verified execution reference")
    args = parser.parse_args()
    document = json.loads(args.input.read_bytes())
    print(json.dumps(shadow(document["target"], document["packets"], args.endpoint,
                           os.environ.get("LEAFANT_API_KEY"), args.timeout, include_reference=args.include_reference)))
