<h1 align="center">Leaf Ant</h1>

<p align="center">
  <strong>A System 1 decision model for coding agents and software workflows.</strong><br>
  Choices, scores, and yes/no decisions with probabilities.
</p>

<p align="center">
  <a href="https://pypi.org/project/leafant/"><img alt="Leaf Ant on PyPI" src="https://img.shields.io/pypi/v/leafant?include_prereleases&amp;label=PyPI"></a>
  <a href="LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/license-Apache%202.0-346b4b"></a>
  <a href="https://huggingface.co/plutosione/leaf-ant"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-weights-3d5576"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#project-documentation">Docs</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="https://huggingface.co/spaces/plutosione/leaf-ant-demo">Demo</a> ·
  <a href="https://plutosi.one">PlutoAI</a>
</p>

The 4.76 MB CPU checkpoint handles registered questions for customer support, invoice processing, agent traces, and security alert triage. The SDK also supports a general text reader.

## Installation

Use Python 3.10 or later. Pin the preview version used in these examples.

```sh
python -m pip install "leafant==0.2.0a2"
```

Install the HTTP extra for the self-hosted server.

```sh
python -m pip install "leafant[serve]==0.2.0a2"
```

The base package installs NumPy and the Hugging Face Hub client. The `serve` extra adds the HTTP runtime. The 4.76 MB CPU checkpoint downloads on first use. [CPU workflow setup](docs/WORKFLOW_SERVICE.md)

Developers working from a source checkout can use `python -m pip install .` or `python -m pip install ".[serve]"`. [Development guide](docs/DEVELOPMENT.md)

## Quickstart

Run the published checkpoint against the customer support example. It ranks billing first at 37.5% and returns `None` at the 0.75 confidence floor.

```python
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from leafant import WorkflowSpecialist

repo = "plutosione/leaf-ant"
reader = WorkflowSpecialist.from_pretrained(repo)
body = json.loads(Path(hf_hub_download(repo, "request.json")).read_bytes())
question = {"category": body["questions"]["category"]}
answer = reader.predict(body["state"], question, min_confidence=0.75)["answers"]["category"]
print(answer["decision"], answer["probabilities"])
```

<details>
<summary>General text and JSON reader</summary>

Install `leafant[text]` to use `load_reader()` for questions outside the registered CPU workflows. On first use, it downloads the pinned upstream 4B reader. [Reader and device options](docs/TYPED_API.md#reader-and-device)

```python
from leafant import load_reader

state = {
    "deployment": "checkout",
    "checks": {"unit_tests": "passed", "payment_integration": "failed"},
}
questions = {
    "release_check": {
        "type": "choice",
        "instructions": "Should the release proceed?",
        "criteria": {
            "proceed": "All required checks passed",
            "review": "A required check failed or has no result",
        },
    },
    "failed_check": {"type": "noul", "instructions": "Did any required check fail?"},
    "urgency": {
        "type": "score",
        "instructions": "How soon should someone investigate?",
        "criteria": ["Routine follow-up", "Before rollout", "Blocks rollout"],
    },
}

reader = load_reader()
answers = reader.predict(state, questions)["answers"]
print(answers["release_check"]["decision"], answers["release_check"]["probabilities"])
print(answers["failed_check"]["noul"])
print(answers["urgency"]["score"])
```

</details>

## Self-host the workflow pilot

The **CPU workflow service bundle** includes the fitted weights, schemas, dependency pins, and a sample request. Run one registered question per request during a human-reviewed pilot. [Standalone CPU bundle](https://huggingface.co/plutosione/leaf-ant/resolve/main/deployment/leaf-ant-workflow-service.zip) · [CPU service setup](docs/WORKFLOW_SERVICE.md)

Use Python 3.13 in the extracted directory and [create a local API key](#create-a-local-api-key) before starting the server. Once dependencies are installed, the bundle runs offline.

```sh
python -m pip install -r requirements.txt
python -m leafant.serve --workflow-specialist workflow-specialist.zip --min-confidence 0.75 --max-queued 8 --queue-timeout-ms 1000
```

Check `GET /health` for `workflow_specialist_enabled`. Use `request.json` to build the first request. Keep one question and copy its original key, wording, and criteria from `schemas.json`. For a support pilot, submit consecutive tickets, capture independent human labels, and report both the share Leaf Ant answered and mistakes among those answers. Include declined and unsupported cases in the volume. [Pilot setup and evaluation](docs/WORKFLOW_SERVICE.md#review-a-real-workflow)

From the PyPI install, use `leafant-serve --workflow-specialist hf://plutosione/leaf-ant --min-confidence 0.75`. The loader verifies the published checkpoint checksum. The model repository also includes CPU training scripts for fitting the registered workflows with your own labeled data. [Hub loading and offline use](docs/WORKFLOW_SERVICE.md#load-weights-from-hugging-face) · [Training guide](https://huggingface.co/plutosione/leaf-ant/blob/main/training/README.md)

### Create a local API key

For self-hosting, generate your own key and set it as `LEAFANT_API_KEY` before starting the server. The client sends the same value in its `Authorization: Bearer` header. Generate the key once with Python:

```sh
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Paste the generated value in place of `<your-generated-key>` in the server and client examples. Hugging Face credentials are used separately to download private weights. An unset `LEAFANT_API_KEY` leaves the endpoint unauthenticated.

## Self-host the HTTP server

This example serves the general text reader. The server listens on `127.0.0.1:8000` and is ready when `GET /health` reports `ready: true`. For the published CPU checkpoint, see [Workflow pilot](#self-host-the-workflow-pilot).

```sh
python -m pip install "leafant[text,serve]==0.2.0a2"
export LEAFANT_API_KEY="<your-generated-key>"
leafant-serve
```

In a second terminal, set the same key and send a decision request.

```sh
export LEAFANT_API_KEY="<your-generated-key>"
curl -sS http://127.0.0.1:8000/v1/systemone \
  -H "Authorization: Bearer $LEAFANT_API_KEY" \
  -H "Content-Type: application/json" \
  --data '{"state":"Unit tests passed. The payment integration check failed.","questions":{"release_check":{"type":"choice","instructions":"Should the release proceed?","criteria":{"proceed":"All required checks passed","review":"A required check failed or has no result"}}}}'
```

Read `answers.release_check.decision` for the suggested action and `answers.release_check.probabilities` for the distribution.

<details>
<summary>Windows PowerShell example</summary>

```powershell
python -m pip install "leafant[text,serve]==0.2.0a2"
$env:LEAFANT_API_KEY = "<your-generated-key>"
leafant-serve
```

In a second PowerShell window, set the same key and run the request.

```powershell
$env:LEAFANT_API_KEY = "<your-generated-key>"
$body = @{
    state = "Unit tests passed. The payment integration check failed."
    questions = @{
        failed_check = @{ type = "noul"; instructions = "Did any required check fail?" }
    }
} | ConvertTo-Json -Depth 6
Invoke-RestMethod 'http://127.0.0.1:8000/v1/systemone' -Method Post `
    -ContentType 'application/json' -Headers @{ Authorization = "Bearer $env:LEAFANT_API_KEY" } -Body $body
```

</details>

For a server used by other machines, configure authentication and TLS at your ingress. Keep the server’s loopback default for local use. `--max-queued` caps the queue, and `--queue-timeout-ms` controls how long a request can wait for the inference worker. Busy requests return HTTP 429. [Server options and errors](docs/TYPED_API.md)

### Using an existing System One client

Leaf Ant accepts the shared `state` and typed `questions` on `POST /v1/systemone`. The native reader supplies token-budget fields in `usage`. The CPU specialist serves registered schemas and returns answers without tokenizer usage. Review your client’s handling of `usage` and HTTP 422 declines before changing its base URL. [API reference and compatibility notes](docs/TYPED_API.md#moving-a-system-one-client)

## What a decision looks like

An agent inspecting a failed build can ask who should investigate, whether a required check failed, and how urgent the failure is. The workflow retains control over the next action.

| Question type | Example | Response |
| --- | --- | --- |
| Choice | Who should investigate this failure? | `choice`, a probability per option, and the selected label in `decision` |
| Boolean (`noul`) | Did a required check fail? | `noul` is the probability of yes. `decision` is a Boolean when accepted. |
| Score | How urgent is this case? | `score` is the expected level. The response includes a distribution, a most probable level, and a rounded `decision`. |

Pass text, a JSON object, or an array as `state` and use distinct names in `questions`. Choice criteria can map option IDs to descriptions. For opaque IDs such as `team_17`, set `choice_definitions_only: true` to evaluate the descriptions. Score criteria are an ordered list from the lowest level to the highest. Score levels start at zero. [Question reference](docs/TYPED_API.md#use-the-response)

### Handle a declined decision

The answer’s `decision` is `None` in Python when it falls below the confidence floor. The probabilities are still available for logging. Keep the model’s suggestion separate from the workflow action.

```python
result = reader.predict(state, questions, min_confidence=0.8)
decision = result["answers"]["release_check"]["decision"]
next_step = decision if decision is not None else "review"
```

On HTTP, a confidence decline returns 422 with the answers in `detail.answers`. Context overflow and invalid input also return 422, with a different error body.

| Response | How to handle it |
| --- | --- |
| 200 | Read the typed decision for each question. |
| 401 | Use the server’s bearer key. |
| 413 | Reduce the request size, number of questions, or number of options. |
| 422 with `model declined a decision` | Review the declined question and retain the available answers for inspection. |
| 422 with `max_tokens_exceeded` | Reduce the state or the total question input. |
| 429 | Retry with backoff or send the case to review. |

## CI routing in shadow mode

Use Leaf Ant to suggest `component_maintainer`, `build_infrastructure`, or `human_review` for a failed CI job. Your current workflow keeps assigning the failure. A trusted connector supplies the repository, commit, run, and when available the job and attempt. Evidence packets carry the same execution identity, a source URL, an excerpt, and its SHA-256. The client checks the packet’s execution identity against the requested run and verifies the excerpt’s digest before asking the model.

Try the included fixture from the repository root. An exit code alone returns `human_review` with reason `exit_status_only`. The fixture runs without loading a model.

```sh
python scripts/shadow_ci_route.py examples/ci-exit-status.json
```

To try a public GitHub Actions job, replace the repository and job ID with your case. Start the HTTP server and set the same `LEAFANT_API_KEY` in the client environment.

```sh
python scripts/github_ci_input.py python/cpython 141864770234 --failure-annotations > ci-input.json
python scripts/shadow_ci_route.py ci-input.json
```

The client sends unclear, missing, or declined evidence to review and returns the source reference with its suggestion. For a pilot, compare both routes against the eventual human-confirmed owner, grouping reruns of the same incident. [CI connector guide](docs/CI_ROUTING.md)

## Choose a reader

| Reader | Use it for | Status |
| --- | --- | --- |
| **CPU workflow specialist** | Registered questions for agent traces, customer service, invoices, and security incidents | Self-hostable, human-reviewed pilot |
| **General text reader** | General text and JSON questions, including long logs and documents | Preview in Python and HTTP. Up to 32,000 tokens for state plus one question and 64,000 per request |
| **Optional visual reader** | Typed questions about a referenced PNG or JPEG | Experimental and requires separate model files |

The general text reader answered 286 of 350 English and 273 of 350 German MASSIVE intent questions correctly. Those measurements cover two locales on one task. [Multilingual evidence](docs/BENCHMARKS.md#multilingual-text)

The optional image reader answers typed questions about a referenced image. A separate detector returns the location of a described object. A CPU checklist can score whether a summary contains each fact supplied by the caller. [Image reader](leafant/image_decisions.py) · [Box detector](leafant/box_reader.py) · [Summary checklist](leafant/fact_checklist.py)

### Long logs and documents

The text reader budgets **32,000 tokens for the state and any one question**, and **64,000 across the whole request**. The request budget counts shared state once. When the server returns `max_tokens_exceeded`, check `largest_pair_tokens` and `request_tokens` to see which limit the request hit. The server declines oversized inputs. Accuracy also depends on whether the reader can use the decisive evidence. [Long-context results below](#long-context-accuracy-and-latency)

## Benchmarks

### S1Bench

The text reader scored **72.01%** across 13 tasks, ahead of Laya Vega at **46.81%** and behind archived Jev 1.13 at **76.10%**. Each task has equal weight in the average. In the right panel, each model chose which questions it would answer, with the same answer count within each task. Leaf Ant made **385 errors** and Vega made **929**, each out of **1,941 answers**. [Benchmark protocol](docs/BENCHMARKS.md#s1bench)

![S1Bench aggregate accuracy and error counts at matched coverage.](assets/s1bench.png)

Leaf Ant led Vega on 11 of 13 tasks. Vega led on Civil Comments and SummEval relevance. Jev led Leaf Ant on 10 of 13 tasks.

<details>
<summary>Accuracy on all 13 S1Bench tasks</summary>

![Accuracy by S1Bench task for Leaf Ant, archived Jev 1.13, and Laya Vega.](assets/s1bench-tasks.png)

</details>

### Typed workflow accuracy

The CPU specialist scored **73.90%** across 2,000 archived workflow questions. Archived Jev 1.13 scored **73.80%** and Laya’s typed specialist scored **76.55%**. The paired 95% interval for Leaf Ant’s difference against Jev spans **−2.45 to +2.60 percentage points**. The benchmark scores every question and uses the most probable level for ordinal answers. [Per-workflow comparison and paired intervals](docs/BENCHMARKS.md#typed-workflows)

![Accuracy for Leaf Ant, archived Jev, and Laya across four typed workflows.](assets/workflow-benchmarks.png)

### Pilot accuracy and coverage

At the **0.75** confidence floor, the CPU pilot answered **342 of 2,000 questions (17.1%)** and got **6 of those answers wrong**. The pilot scores the rounded decision returned for each accepted ordinal question. The curve shows how coverage changes at other thresholds. Live qualification still requires representative, independently reviewed cases. [Threshold methodology](docs/BENCHMARKS.md#pilot-accuracy-and-coverage)

![Accuracy among answered questions at each measured CPU pilot confidence threshold.](assets/workflow-pilot-coverage.png)

### Long-context accuracy and latency

In development tests, the text reader answered **18 of 36** long cases correctly and **3 of 5** questions correctly on the full 64,000-token request. It answered both versions correctly in **3 of 18** cases where an edit changed a decisive fact. The table reports whole-request latency. [Long-context protocol](docs/BENCHMARKS.md#long-context)

![Long-context accuracy and HTTP response time by test fixture.](assets/long-context.png)

In a separate cache experiment, reusing the unchanged text of a **31,000-token log** reduced response time after an edit from **16.20 s to 0.60 s**. The reader returned the old status in both modes. [Cache test conditions](docs/BENCHMARKS.md#speed-after-editing-a-long-log)

<details>
<summary>Cache speed at 8,192 and 31,000 tokens</summary>

![Response time after a log edit with and without reuse of unchanged text.](assets/long-context-cache.png)

</details>

## Architecture

### Released CPU checkpoint

Leaf Ant matches the state and questions to a registered workflow. The checkpoint uses a fitted policy for each workflow, selected on validation data. It scores the requested questions from a shared representation of the state.

```mermaid
flowchart LR
    S["Structured state and registered questions"] --> M["Match workflow schema"]
    M --> W["Text features and ridge model"]
    M --> T["Structured features and extra trees"]
    W --> P["Select scores using the fitted workflow policy"]
    T --> P
    P --> D["Typed answers and probabilities"]
    D --> G["Apply confidence floor when configured"]
    G --> R["Return a decision or send for review"]
```

The separate general text reader uses a pinned upstream backbone to score the allowed answer codes for questions over text or JSON. [Reader and device options](docs/TYPED_API.md#reader-and-device)

### Experimental Flash encoder

Flash encodes the state, question, and each answer option with a shared multilingual encoder. The mixer uses full attention for questions with up to 256 options and exchanges information through 16 learned summaries for larger sets. [Flash architecture and validation](docs/FLASH_ARCHITECTURE.md)

```mermaid
flowchart LR
    S[Text or JSON state] --> E[Shared multilingual encoder]
    Q[Question instructions] --> E
    O[Independent option sequences] --> E
    E --> C[Question-conditioned option-to-state attention]
    C --> M[Adaptive option-set mixer]
    M --> D[Choice / Boolean / ordinal probabilities]
    E --> A[Question-conditioned error head]
    D --> A
    D --> G[Calibration and decision gates]
    A --> G
    G --> R[Typed answers or declined decisions]
```

<details>
<summary>Run the source tests or build a package</summary>

From the repository root, install the test dependencies and run the local suite.

```sh
python -m pip install -e ".[cloud,serve]" httpx
python -m pytest -q
```

To build the wheel and source archive, install `build` and `twine` and run the package checks.

```sh
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

</details>

## Project documentation

| I want to | Guide |
| --- | --- |
| Call the API from an app | [Typed requests, example, and response fields](docs/TYPED_API.md) |
| Route CI failures with traceable evidence | [CI routing in shadow mode](docs/CI_ROUTING.md) |
| Self-host the fitted CPU reader | [Workflow service and schemas](docs/WORKFLOW_SERVICE.md) |
| Inspect the data behind the charts | [Benchmarks and run fingerprints](docs/BENCHMARKS.md) |
| Understand how the readers differ | [Architecture](docs/FLASH_ARCHITECTURE.md) · [Reader and model dependencies](docs/TYPED_API.md#reader-and-device) |
| Test, build, and distribute the package | [Development](docs/DEVELOPMENT.md) · [Releasing](docs/RELEASING.md) |
| Contribute a fix or report a vulnerability | [Contributing](CONTRIBUTING.md) · [Security policy](SECURITY.md) |

## License

Leaf Ant’s source code is licensed under Apache 2.0. The fitted CPU workflow release is distributed under Apache 2.0 with its attribution notice. Upstream model weights retain their own terms. [License](LICENSE) · [Notice](NOTICE)
