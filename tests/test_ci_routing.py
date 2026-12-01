from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Thread

import pytest

from leafant.ci_routing import ci_question, resolve_ci_evidence, route_ci_failure
from scripts.github_ci_input import github_input
from scripts.shadow_ci_route import shadow


TARGET = {"repo": "example/project", "run_id": "17", "commit": "a" * 40}


def packet(text="Tests failed.", **extra):
    return {**TARGET, "evidence": text, "evidence_sha256": sha256(text.encode()).hexdigest(),
            "evidence_url": "https://ci.example.test/17/log", **extra}


def test_exact_match_keeps_entire_evidence_and_source():
    log = "prefix\n" + "completed check\n" * 10000 + "late failed assertion"
    selected = packet(log, job_id="62", attempt="2")
    records = [packet("provisioning failed", run_id="10"), packet("stale", attempt="1", job_id="62"), selected, selected]
    observed = []
    def predict(state, question):
        observed.append((state, question))
        return {"decision": "component_maintainer"}
    result = route_ci_failure(dict(TARGET, job_id="62", attempt="2"), records, predict)
    assert observed == [(log, ci_question())]
    assert result["route"] == "component_maintainer" and result["source"]["evidence_sha256"] == selected["evidence_sha256"]


def test_reference_only_passes_verified_source_and_allowed_fields():
    selected = packet("current log", extra="excluded field", evidence_url="https://ci.example.test/jobs/17?token=private#secret")
    seen = []
    def predict(state, question):
        seen.append(state)
        return {"decision": "human_review"}
    result = route_ci_failure({**TARGET, "private_note": "hidden"}, [packet("stale log", run_id="16"), selected],
                              predict, include_reference=True)
    state, = seen
    assert state.endswith("\ncurrent log") and "https://ci.example.test/jobs/17" in state and TARGET["commit"] in state
    assert all(value not in state for value in ("stale log", "private", "excluded field", "hidden", "#secret"))
    assert result["route"] == "human_review"


def test_reference_mode_rejects_conflict_before_reading():
    result = route_ci_failure(TARGET, [packet("one"), packet("two")],
                              lambda *_: pytest.fail("unexpected inference"), include_reference=True)
    assert result == {"route":"human_review", "reason":"conflicting_evidence", "source":None}


@pytest.mark.parametrize(("records", "reason"), [
    ([], "missing_evidence"), ([packet(commit="b" * 40)], "missing_evidence"),
    ([packet(evidence_sha256="0" * 64)], "invalid_evidence"),
    ([packet(evidence_url="https://[bad")], "invalid_evidence"),
    ([packet(), packet("other result")], "conflicting_evidence"),
    ([packet(), packet(attempt="1")], "ambiguous_execution"),
])
def test_unresolved_incidents_go_to_review_before_inference(records, reason):
    assert route_ci_failure(TARGET, records, lambda *_: pytest.fail("unexpected inference")) == {
        "route": "human_review", "reason": reason, "source": None}


def test_incomplete_or_wrong_run_is_never_accepted():
    assert resolve_ci_evidence(dict(TARGET, commit="main"), [packet()]) == (None, "invalid_execution")
    assert resolve_ci_evidence(dict(TARGET, attempt="2"), [packet(attempt="1")]) == (None, "missing_evidence")


def test_other_attempt_with_extra_job_metadata_does_not_block_current_attempt():
    target = dict(TARGET, attempt="2")
    current = packet(attempt="2")
    stale = packet(attempt="1", job_id="old")
    for records in ([current, stale], [stale, current]):
        assert resolve_ci_evidence(target, records) == (current, "matched")


@contextmanager
def responses(replies):
    received = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            n = int(self.headers["Content-Length"])
            received.append(json.loads(self.rfile.read(n)))
            code, body = replies[len(received) - 1]
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/systemone", received
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("include_reference", [False, True])
@pytest.mark.parametrize("log", [
    "Process completed with exit code 100.",
    "\n2026-12-01T06:15:28.215Z ##[error]Process completed with exit code 2.\r\n",
    "\x1b[31mThe command \"mvn test\" exited with 1.\x1b[0m\nExit status: 1",
    "Bash exited with code '1'.",
    "Done. Your build exited with 1.",
])
def test_status_only_never_sends_an_http_request(log, include_reference):
    selected = packet(log)
    with responses([]) as (url, requests):
        result = shadow(TARGET, [selected], url, include_reference=include_reference)
    assert requests == []
    assert result == {"mode": "shadow", "route": "human_review", "reason": "exit_status_only",
                      "source": {k: v for k, v in selected.items() if k != "evidence"}}


@pytest.mark.parametrize("log", [
    "Failed assertion in parser_test.py:77\nProcess completed with exit code 1.",
    "Process completed with exit code 1.\nFailed to resolve package host.",
    "Process completed with exit code 1. The runner disk is full.",
    'Expected "Process completed with exit code 1." but the child returned zero.',
])
@pytest.mark.parametrize("include_reference", [False, True])
def test_exit_status_with_diagnostics_sends_intact_evidence(log, include_reference):
    reply = {"answers": {"route": {"decision": "component_maintainer", "probabilities": {
        "component_maintainer": 1., "build_infrastructure": 0., "human_review": 0.}}}}
    with responses([(200, reply)]) as (url, requests):
        result = shadow(TARGET, [packet(log)], url, include_reference=include_reference)
    request, = requests
    if include_reference:
        assert request["state"].endswith("\n" + log)
    else:
        assert request["state"] == log
    assert result["route"] == "component_maintainer" and result["reason"] == "model_route"


def test_conflicting_status_excerpts_take_precedence_over_status_review():
    result = route_ci_failure(TARGET, [packet("Exit code 1"), packet("Disk quota exceeded")],
                              lambda *_: pytest.fail("unexpected inference"))
    assert result == {"route": "human_review", "reason": "conflicting_evidence", "source": None}


def test_retry_then_shadow_suggestion_uses_only_current_log():
    ok = {"answers": {"route": {"decision":"build_infrastructure", "probabilities":{
        "build_infrastructure": 0.8, "human_review": 0.1, "component_maintainer": 0.1}}}}
    with responses([(429, {}), (200, ok)]) as (url, requests):
        result = shadow(TARGET, [packet("old input", run_id="16"), packet("current log")], url)
    assert result["mode"] == "shadow" and result["route"] == "build_infrastructure"
    assert len(requests) == 2 and requests[0] == requests[1] == {"state":"current log","questions":{"route":ci_question()}}


def test_shadow_can_include_the_single_verified_packet_over_http():
    probabilities = {"component_maintainer":0.1, "build_infrastructure":0.2, "human_review":0.7}
    reply = {"answers":{"route":{"decision":"human_review", "probabilities":probabilities}}}
    target = {**TARGET, "attempt":"2"}
    packets = [packet("stale", attempt="1"), packet("verified", attempt="2")]
    with responses([(200, reply)]) as (url, requests):
        result = shadow(target, packets, url, include_reference=True)
    request, = requests
    assert result["route"] == "human_review" and result["source"]["attempt"] == "2"
    assert request["state"].endswith("\nverified") and "stale" not in request["state"]


@pytest.mark.parametrize(("replies", "reason"), [
    ([(429, {}), (429, {})], "http_429"), ([(422, {})], "http_422"),
    ([(422, {"detail":{"reason":"max_tokens_exceeded"}})], "context_overflow"),
    ([(401, {})], "http_401"), ([(200, {"answers":{}})], "invalid_response"),
])
def test_api_failure_returns_review(replies, reason):
    with responses(replies) as (url, requests):
        result = shadow(TARGET, [packet()], url)
    assert len(requests) == len(replies) and result == {
        "mode":"shadow", "route":"human_review", "source":None, "reason":reason}


def test_declined_model_keeps_evidence_reference():
    with responses([(422, {"detail":{"reason":"model declined a decision"}})]) as (url, _):
        result = shadow(TARGET, [packet()], url)
    assert result["route"] == "human_review" and result["reason"] == "model_declined"
    assert result["source"]["evidence_url"] == packet()["evidence_url"]


def test_transport_timeout_returns_review(monkeypatch):
    def timeout(*args, **kwargs):
        raise TimeoutError
    monkeypatch.setattr("scripts.shadow_ci_route.HTTPConnection.request", timeout)
    result = shadow(TARGET, [packet()], "http://127.0.0.1:8000/v1/systemone")
    assert result == {"mode":"shadow", "route":"human_review", "source":None, "reason":"connection_failure"}


def test_github_job_identity_and_retained_evidence():
    job = {"id":67, "url":"https://api.github.com/repos/example/project/actions/jobs/67",
           "head_sha":"a" * 40, "run_id":17, "run_attempt":2, "name":"Unit tests",
           "status":"completed", "conclusion":"failure", "steps":[{"name":"test", "conclusion":"failure"}]}
    payload = github_input("example/project", 67, job)
    source, reason = resolve_ci_evidence(payload["target"], payload["packets"])
    assert reason == "matched" and source["job_id"] == "67" and source["attempt"] == "2"
    assert json.loads(source["evidence"])["steps"] == [{"name":"test", "conclusion":"failure"}]
    for wrong in ({"id":68}, {"status":"in_progress"}, {"conclusion":"success"}, {"run_attempt":None}):
        with pytest.raises(ValueError):
            github_input("example/project", 67, {**job, **wrong})


def test_github_annotation_pages_reach_shadow_with_all_failure_details():
    repo = "example/project"
    job = {"id": 67, "url": "https://api.github.com/repos/example/project/actions/jobs/67",
           "head_sha": "a" * 40, "run_id": 17, "run_attempt": 2, "status": "completed", "conclusion": "failure",
           "check_run_url": "https://api.github.com/repos/example/project/check-runs/670"}
    annotations_url = job["check_run_url"] + "/annotations"
    bare = {"annotation_level": "failure", "message": "Process completed with exit code 1.", "path": ".github"}
    later = {**bare, "title": "Expected output missing", "raw_details": "AssertionError: expected 'ok'",
             "path": "tests/test_greet.py", "start_line": 42}
    batches = {annotations_url + "?per_page=100&page=1": [bare] + [{"annotation_level": "notice"}] * 99,
               annotations_url + "?per_page=100&page=2": [later]}
    payload = github_input(repo, 67, job, fetch_annotations=batches.pop)
    assert not batches
    packet, = payload["packets"]
    assert packet["evidence_url"] == annotations_url
    states = []
    def record(state, _):
        states.append(state)
        return {"decision": "component_maintainer"}
    result = route_ci_failure(**payload, predict=record)
    assert result["route"] == "component_maintainer"
    assert states == ["\n".join([bare["message"], "tests/test_greet.py:42", later["title"],
                                later["message"], later["raw_details"]])]
    for items, reason in (([bare], "exit_status_only"), ([], "missing_evidence")):
        payload = github_input(repo, 67, job, fetch_annotations=lambda _: items)
        with responses([]) as (endpoint, requests):
            result = shadow(**payload, endpoint=endpoint)
        assert not requests and result["reason"] == reason
    with pytest.raises(ValueError, match="check run"):
        github_input(repo, 67, {**job, "check_run_url": "https://example.test/check-runs/67"},
                     fetch_annotations=lambda _: pytest.fail("unexpected request"))
