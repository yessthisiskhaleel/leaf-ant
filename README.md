# Leaf Ant Flash

**A System 1 decision model for coding agents and software workflows.** Send a log, message, or structured record and ask a Choice, Boolean, or Score question. Leaf Ant returns probabilities and a decision your code can use for routing, triage, or review.

Built by **PlutoAI**. [Install](#installation) · [Python quickstart](#quickstart) · [HTTP server](#self-host-the-http-server) · [CPU pilot](#self-host-the-workflow-pilot) · [Benchmarks](#benchmarks) · [Website](https://plutosi.one)

## Installation

Leaf Ant Flash is available on PyPI as an engineering preview. Use Python 3.10 or later in a virtual environment. [PyPI release](https://pypi.org/project/leafant/0.2.0a1/)

```sh
python -m pip install --pre leafant
```

Install the HTTP extra for the self-hosted server.

```sh
python -m pip install --pre "leafant[serve]"
```

The install provides the Python code and runtime dependencies. The default text reader downloads its weights on first use and reuses the local Hugging Face cache. The fitted CPU specialist uses a separate weights archive. [Reader and device options](docs/TYPED_API.md#reader-and-device) · [CPU workflow setup](docs/WORKFLOW_SERVICE.md)

Developers working from a source checkout can use `python -m pip install .` or `python -m pip install ".[serve]"`. [Development guide](docs/DEVELOPMENT.md)

## Quickstart

Ask whether a failed check should send the release to review. The example works from a PyPI install.

```python
from leafant import load_reader

reader = load_reader()
result = reader.predict(
    "Unit tests passed. The payment integration check failed.",
    {
        "release_check": {
            "type": "choice",
            "instructions": "Should the release proceed?",
            "criteria": {
                "proceed": "All required checks passed",
                "review": "A required check failed or has no result",
            },
        }
    },
)
answer = result["answers"]["release_check"]
print(answer["decision"])
print(answer["probabilities"])
```

## Self-host the HTTP server

Install the HTTP extra and set a local API key. The server listens on `127.0.0.1:8000` and serves requests once `GET /health` reports `ready: true`.

```sh
python -m pip install --pre "leafant[serve]"
export LEAFANT_API_KEY="choose-a-local-key"
leafant-serve
```

In a second terminal, set the same key and send a decision request.

```sh
curl -sS http://127.0.0.1:8000/v1/systemone \
  -H "Authorization: Bearer $LEAFANT_API_KEY" \
  -H "Content-Type: application/json" \
  --data '{"state":"Unit tests passed. The payment integration check failed.","questions":{"release_check":{"type":"choice","instructions":"Should the release proceed?","criteria":{"proceed":"All required checks passed","review":"A required check failed or has no result"}}}}'
```

Read `answers.release_check.decision` for the suggested action and `answers.release_check.probabilities` for the scores of both options. [PowerShell and API details](docs/TYPED_API.md)

For a server used by other machines, configure authentication and TLS at your ingress. Keep the server’s loopback default for local use. `--max-queued` caps the queue, and `--queue-timeout-ms` controls how long a request can wait for the inference worker. Busy requests return HTTP 429. [Server options and errors](docs/TYPED_API.md)

Existing System One clients can reuse the `/v1/systemone` path and the basic typed request. Compare response usage fields and decline handling before changing an existing client’s base URL. [Compatibility notes](docs/TYPED_API.md#moving-a-system-one-client)

## What a decision looks like

An agent inspecting a failed build can ask who should investigate, whether a required check failed, and how urgent the failure is. The workflow retains control over the next action.

| Question type | Example | Response |
| --- | --- | --- |
| Choice | Who should investigate this failure? | A named option and a probability for every option |
| Boolean (`noul`) | Did a required check fail? | The probability of yes and a Boolean decision |
| Score | How urgent is this case? | A distribution over ordered levels and a rounded expected score |

Supply the same state once for several questions. A caller can set a confidence floor and send declined answers to review. [CI routing with source references](docs/CI_ROUTING.md)

### Handle a declined decision

The answer’s `decision` is `None` in Python when it falls below the confidence floor. The probabilities are still available for logging. Keep the model’s suggestion separate from the workflow action.

```python
result = reader.predict(request["state"], request["questions"], min_confidence=0.8)
decision = result["answers"]["release_check"]["decision"]
next_step = decision if decision is not None else "review"
```

On HTTP, a confidence decline returns 422 with the answers in `detail.answers`. Context overflow and invalid input also return 422, with a different error body.

| Response | How to handle it |
| --- | --- |
| 200 | Read the typed decision for each question. |
| 401 | Use the server’s bearer key. |
| 422 with `model declined a decision` | Review the declined question and retain the available answers for inspection. |
| 422 with `max_tokens_exceeded` | Reduce the state or the total question input. |
| 429 | Retry with backoff or send the case to review. |

Try a CI fixture from the repository root. With only an exit code as evidence, it returns `human_review` and the reason `exit_status_only`. The fixture runs without loading a model.

```sh
python scripts/shadow_ci_route.py examples/ci-exit-status.json
```

## Choose a reader

| Reader | Use it for | Status |
| --- | --- | --- |
| **CPU workflow specialist** | Registered questions for agent traces, customer service, invoices, and security incidents | Self-hostable, human-reviewed pilot |
| **General text reader** | General text and JSON questions, including long logs and documents | Experimental. Up to 32,000 tokens for state plus one question and 64,000 per request |
| **Optional visual reader** | Typed questions about a referenced PNG or JPEG | Experimental and requires separate model files |

The general text reader answered 286 of 350 English and 273 of 350 German MASSIVE intent questions correctly. Those measurements cover two locales on one task. [Multilingual evidence](docs/BENCHMARKS.md#multilingual-text)

The optional image reader answers typed questions about a referenced image. A separate detector returns the location of a described object. A CPU checklist can score whether a summary contains each fact supplied by the caller. [Image reader](leafant/image_decisions.py) · [Box detector](leafant/box_reader.py) · [Summary checklist](leafant/fact_checklist.py)

## Self-host the workflow pilot

The separately distributed **CPU workflow service bundle** includes the fitted weights, supported schemas, dependency pins, and a sample request. Run it locally to shadow one decision per request while your current workflow handles the actual case. The source checkout includes the API implementation. [CPU service setup](docs/WORKFLOW_SERVICE.md)

After installing the bundle’s pinned requirements, start it in the extracted directory.

```sh
python -m leafant.serve --workflow-specialist workflow-specialist.zip --min-confidence 0.75 --max-queued 8 --queue-timeout-ms 1000
```

The bundle’s `schemas.json` defines the four accepted state shapes and their exact questions. Use the included example to verify service startup. For a support pilot, submit incoming tickets, capture independent human labels, and report both the share Leaf Ant answered and mistakes among those answers. [Pilot setup and evaluation](docs/WORKFLOW_SERVICE.md#review-a-real-workflow)

## Benchmarks

The experimental text reader scored **72.01%** across 13 S1Bench tasks, ahead of Laya Vega at **46.81%** and behind archived Jev 1.13 at **76.10%**. The right panel compares Leaf Ant and Vega at the same number of answers within each task. [Full benchmark guide](docs/BENCHMARKS.md#s1bench)

For the CPU pilot, confidence determines how often Leaf Ant answers. It answered **342 of 2,000 archived workflow questions** at the selected floor and got **6 of those answers wrong**. Live qualification still requires representative, independently reviewed cases. [Accuracy by workflow](docs/BENCHMARKS.md#typed-workflows) · [Pilot threshold curve](docs/BENCHMARKS.md#pilot-accuracy-and-coverage) · [Long-context accuracy and latency](docs/BENCHMARKS.md#long-context)

![Accuracy for Leaf Ant, archived Jev, and Laya across four typed workflows.](assets/workflow-benchmarks.png)

## Project documentation

| I want to | Guide |
| --- | --- |
| Call the API from an app | [Typed requests, example, and response fields](docs/TYPED_API.md) |
| Route CI failures with traceable evidence | [CI routing in shadow mode](docs/CI_ROUTING.md) |
| Self-host the fitted CPU reader | [Workflow service and schemas](docs/WORKFLOW_SERVICE.md) |
| Inspect the data behind the charts | [Benchmarks and run fingerprints](docs/BENCHMARKS.md) |
| Understand how the readers differ | [Architecture](docs/FLASH_ARCHITECTURE.md) · [Reader and model dependencies](docs/TYPED_API.md#reader-and-device) |
| Test, build, and distribute the package | [Development](docs/DEVELOPMENT.md) · [Releasing](docs/RELEASING.md) |
