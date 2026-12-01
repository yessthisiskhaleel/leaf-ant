"""Create a shadow-routing input from the public GitHub Actions job API."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen


def job_url(repo, job_id):
    if (not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
            or any(part in {".", ".."} for part in repo.split("/")) or type(job_id) is not int or job_id < 1):
        raise ValueError("Expected owner/repository and a positive GitHub job ID")
    return f"https://api.github.com/repos/{repo}/actions/jobs/{job_id}"


def read_public(url):
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "leafant-ci-shadow"}
    with urlopen(Request(url, headers=headers), timeout=15) as response:
        if response.geturl().lower() != url.lower():
            raise ValueError("The GitHub API redirected to a different resource")
        data = response.read(1_000_001)
    if len(data) > 1_000_000:
        raise ValueError("GitHub response exceeds the supported size")
    return json.loads(data)


def failure_excerpt(repo, job, fetch):
    check = job.get("check_run_url")
    prefix = f"https://api.github.com/repos/{repo}/check-runs/"
    if not isinstance(check, str) or not re.fullmatch(re.escape(prefix) + r"[1-9][0-9]*", check, re.I | re.ASCII):
        raise ValueError("Job does not identify a check run in the requested repository")
    url = check + "/annotations"
    lines = []
    page = 1
    while True:
        batch = fetch(f"{url}?per_page=100&page={page}")
        if not isinstance(batch, list) or len(batch) > 100:
            raise ValueError("Unexpected response for check annotations")
        for item in batch:
            if item["annotation_level"] != "failure":
                continue
            # A concrete source location or raw detail can explain an otherwise bare exit.
            if item.get("path") and item["path"] != ".github":
                lines.append(f"{item['path']}:{item['start_line']}")
            for key in ("title", "message", "raw_details"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    lines.append(value)
        if len(batch) < 100:
            break
        page += 1
    return url, "\n".join(lines)


def github_input(repo, job_id, job, *, fetch_annotations=None):
    url = job_url(repo, job_id)
    if job.get("id") != job_id or job.get("url", "").lower() != url.lower():
        raise ValueError("The API response does not identify the requested job")
    if job.get("status") != "completed" or job.get("conclusion") not in {"failure", "timed_out"}:
        raise ValueError("Expected a completed job with a failed or timed-out conclusion")
    if not re.fullmatch(r"[a-fA-F0-9]{40}", job.get("head_sha", "")):
        raise ValueError("Job has no full commit SHA")
    if any(type(job.get(k)) is not int or job[k] < 1 for k in ("run_attempt", "run_id")):
        raise ValueError("Job has no valid execution identifier")
    target = dict(repo=repo, commit=job["head_sha"], run_id=str(job["run_id"]),
                  attempt=str(job["run_attempt"]), job_id=str(job_id))
    if fetch_annotations is not None:
        url, evidence = failure_excerpt(repo, job, fetch_annotations)
        if not evidence:
            return dict(target=target, packets=[])
    else:
        summary = dict(evidence_type="GitHub Actions job summary", job=job["name"], conclusion=job["conclusion"],
                       steps=[{"name": s["name"], "conclusion": s.get("conclusion")} for s in job["steps"]])
        evidence = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
    return dict(target=target, packets=[dict(**target, evidence=evidence, evidence_url=url,
                                            evidence_sha256=sha256(evidence.encode()).hexdigest())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="GitHub owner/repository")
    parser.add_argument("job_id", type=int)
    parser.add_argument("--from-file", type=Path, help="Replay a saved response for the same job")
    parser.add_argument("--failure-annotations", action="store_true",
                        help="Fetch failure details from the completed job's public check run")
    args = parser.parse_args()
    url = job_url(args.repo, args.job_id)
    if args.from_file:
        data = args.from_file.read_bytes()
        if len(data) > 1_000_000:
            raise ValueError("Job metadata exceeds the supported size")
        job = json.loads(data)
    else:
        job = read_public(url)
    print(json.dumps(github_input(args.repo, args.job_id, job,
                                 fetch_annotations=read_public if args.failure_annotations else None)))
