"""Exercise a real checkpoint through a local authenticated HTTP server.

This checks loading, response contracts, request limits and a short load sample.
It is not an accuracy benchmark or evidence of arbitrary production capacity.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import secrets
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request


def check_answers(response, questions, allow_declined=False):
    from leafant.format import CHOICE, NOUL, SCORE, normalize_questions
    schemas = {question["id"]: question for question in normalize_questions(questions)}
    answers = response.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise ValueError("HTTP response has missing or unexpected answers")
    for qid, answer in answers.items():
        if not isinstance(answer, dict):
            raise ValueError(f"HTTP response omitted {qid}")
        decision = answer.get("decision")
        declined = decision is None
        if declined and (not allow_declined or answer.get("abstention") != "abstained"):
            raise ValueError(f"HTTP response declined or omitted {qid}")
        probabilities = answer.get("probabilities")
        if not isinstance(probabilities, dict) or not probabilities:
            raise ValueError(f"HTTP response has no {qid} probability distribution")
        if any(not isinstance(value, (int, float)) or isinstance(value, bool) or
               not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities.values()):
            raise ValueError(f"HTTP response has invalid {qid} probabilities")
        if abs(sum(probabilities.values()) - 1) > 1e-5:
            raise ValueError(f"HTTP response has unnormalized {qid} probabilities")
        question = schemas[qid]
        labels = {"false", "true"} if question["qtype"] == NOUL else set(question["labels"])
        if set(probabilities) != labels:
            raise ValueError(f"HTTP response has {qid} probability labels that differ from its schema")
        if question["qtype"] == CHOICE:
            if answer.get("choice") not in labels or (not declined and decision != answer["choice"]) or \
                    max(probabilities.values()) - probabilities.get(answer.get("choice"), 0) > 1e-7:
                raise ValueError(f"HTTP response has an invalid {qid} choice")
        elif question["qtype"] == SCORE:
            score = answer.get("score")
            rounded = answer.get("rounded_score")
            expected_score = sum(int(label) * value for label, value in probabilities.items())
            if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score) or \
                    not 0 <= score <= len(labels) - 1 or not isinstance(rounded, int) or isinstance(rounded, bool) or \
                    not 0 <= rounded < len(labels) or abs(score - expected_score) > 1e-5 or rounded != round(score) or \
                    (not declined and (type(decision) is not int or decision != rounded)):
                raise ValueError(f"HTTP response has an invalid {qid} score")
        else:
            noul = answer.get("noul")
            if not isinstance(noul, (int, float)) or isinstance(noul, bool) or not math.isfinite(noul) or \
                    abs(noul - probabilities["true"]) > 1e-7 or (not declined and (type(decision) is not bool or
                        (abs(noul - .5) > 1e-7 and decision != (noul >= .5)))):
                raise ValueError(f"HTTP response has an invalid {qid} boolean probability or decision")
    return answers


def check_http_prediction(code, response, questions):
    if code == 200:
        return check_answers(response, questions), False
    detail = response.get("detail", {})
    if code == 422 and isinstance(detail, dict) and detail.get("reason") == "model declined a decision":
        answers = check_answers({"answers": detail.get("answers")}, questions, allow_declined=True)
        if not any(answer.get("decision") is None for answer in answers.values()):
            raise ValueError("HTTP response claimed a refusal without a declined answer")
        return answers, True
    raise ValueError(f"Valid prediction request returned unexpected HTTP {code}")


def request(url, body=None, token=None, timeout=60):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8") if body is not None else None
    started = time.perf_counter()
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        response = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        raw = response.read()
        try:
            payload = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            payload = {"non_json_response": True}
        return response.status, payload, (time.perf_counter() - started) * 1000


def peak_memory_mib(pid):
    status = Path(f"/proc/{pid}/status")
    if not status.exists():
        return None
    for line in status.read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    return None


def probe(checkpoint, output, device="cpu", repetitions=30):
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("Use a new report path; do not replace existing release evidence")
    token = secrets.token_urlsafe(24)
    environment = {**os.environ, "LEAFANT_API_KEY": token, "USE_TF": "0", "USE_TORCH": "1",
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "2",
                   "TOKENIZERS_PARALLELISM": "false"}
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    endpoint = base + "/v1/systemone"
    questions = {
        "category": {"type": "choice", "criteria": ["billing", "technical"]},
        "severity": {"type": "score", "criteria": ["low", "medium", "high"]},
        "duplicate": {"type": "noul", "instructions": "Was the customer charged twice?"},
    }
    fixture = {"state": "The customer was charged twice. Please investigate the payment.", "questions": questions}
    report = {"checkpoint": str(checkpoint), "device": device, "model_accuracy_measured": False,
              "scope": "local HTTP contract checks and a short synthetic load sample",
              "authentication_enabled": True, "offline_checkpoint_loading": True,
              "sequential_requests": repetitions, "server_runs": []}
    first = None
    for run_index in range(2):
        log_path = output.with_name(output.stem + f"-server-{run_index + 1}.log")
        with log_path.open("w", encoding="utf-8") as log:
            command = [sys.executable, "-m", "leafant.serve", "--checkpoint", str(checkpoint),
                       "--device", device, "--host", "127.0.0.1", "--port", str(port)]
            process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            started = time.perf_counter()
            try:
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f"Server exited during startup; inspect {log_path.name}")
                    try:
                        code, health, _ = request(base + "/health", timeout=2)
                        if code == 200 and health.get("ready"):
                            break
                    except (OSError, urllib.error.URLError):
                        pass
                    if time.perf_counter() - started > 120:
                        raise RuntimeError("Server did not become ready within 120 seconds")
                    time.sleep(.5)
                if health.get("model") != "leaf-ant-flash" or set(health.get("publisher_urls", [])) != {
                        "https://plutoai.one", "https://plutosi.one"}:
                    raise ValueError("Server loaded the wrong model or publisher metadata")
                run = {"startup_seconds": time.perf_counter() - started, "health": health}
                code, response, _ = request(endpoint, fixture, token)
                answers, declined = check_http_prediction(code, response, questions)
                run["fixture_declined"] = declined
                if first is None:
                    first = answers
                else:
                    drift = max(abs(value - answers[qid]["probabilities"][label])
                                for qid, answer in first.items() for label, value in answer["probabilities"].items())
                    if drift > 1e-5:
                        raise ValueError("Restarted server changed checkpoint probabilities")
                    if any(first[qid].get("decision") != answers[qid].get("decision") for qid in first):
                        raise ValueError("Restarted server changed checkpoint decisions")
                    run["restart_probability_max_drift"] = drift
                if run_index == 0:
                    invalid = [
                        ("missing_auth", fixture, None, 401),
                        ("malformed_json", b"{", token, 400),
                        ("invalid_criteria", {"state": "x", "questions": {"q": {"type": "choice", "criteria": None}}}, token, 422),
                        ("screenshot_input", {"state": {"viewport_screenshot": "unsupported"}, "questions": questions}, token, 422),
                        ("oversized_state", {"state": "x" * 50_001, "questions": questions}, token, 413),
                    ]
                    run["request_rejections"] = {}
                    for name, payload, bearer, expected in invalid:
                        code, _, _ = request(endpoint, payload, bearer)
                        run["request_rejections"][name] = code
                        if code != expected:
                            raise ValueError(f"{name} returned HTTP {code}, expected {expected}")
                    elapsed, accepted, declines = [], 0, 0
                    for index in range(repetitions):
                        body = {**fixture, "state": fixture["state"] if index % 2 == 0 else {
                            "issue": "duplicate charge", "request": "Investigate the payment"}}
                        code, response, latency = request(endpoint, body, token)
                        _, declined = check_http_prediction(code, response, questions)
                        accepted += int(not declined)
                        declines += int(declined)
                        elapsed.append(latency)
                    run.update(http_latency_p50_ms=statistics.median(elapsed), http_latency_max_ms=max(elapsed),
                               accepted_requests=accepted, declined_requests=declines,
                               request_acceptance_rate=accepted / repetitions)
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        burst = list(pool.map(lambda _: request(endpoint, fixture, token), range(8)))
                    statuses = [item[0] for item in burst]
                    if any(code not in {200, 422, 429} for code in statuses) or not any(code != 429 for code in statuses):
                        raise ValueError("Concurrent load returned an unexpected status or no completed prediction")
                    for code, response, _ in burst:
                        if code != 429:
                            check_http_prediction(code, response, questions)
                    run["burst_http_statuses"] = statuses
                run["server_peak_rss_mib"] = peak_memory_mib(process.pid)
                report["server_runs"].append(run)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
    report["http_contract_checks_passed"] = True
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repetitions", type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(probe(args.checkpoint, args.out, args.device, args.repetitions), indent=2))


if __name__ == "__main__":
    main()
