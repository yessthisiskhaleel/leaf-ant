# Leaf Ant Flash

**A System 1 decision model for agents and software workflows.** Give Leaf Ant text or structured JSON and a question with defined outcomes. It scores the allowed answers directly and returns probabilities you can use to route a request, assess a risk, or decide when to ask for review.

Built by [PlutoAI](https://plutoai.one). [Try it](#a-failed-build-needs-an-owner) · [Capabilities](#what-leaf-ant-can-do) · [API quickstart](#run-a-model-decision) · [Benchmarks](docs/BENCHMARKS.md)

## A failed build needs an owner

A coding agent passes Leaf Ant the failure evidence for a specific repository, commit, and run. The shadow client checks that the evidence belongs to that execution. It can suggest the component maintainer, the build infrastructure team, or human review. The suggestion carries the source reference so the agent or reviewer can trace it to the failed job.

Try a fixture that contains only an exit code. The client has too little information to choose an owner, so it returns `human_review` with reason `exit_status_only`. This example runs without loading a model.

```bash
python scripts/shadow_ci_route.py examples/ci-exit-status.json
```

[CI routing guide](docs/CI_ROUTING.md)

## What Leaf Ant can do

### Return typed decisions

| Question | Example | Answer |
| --- | --- | --- |
| **Choice** | Who should investigate this failed check? | A named option and a probability for every option |
| **Boolean** (`noul`) | Did any required check fail? | The probability of yes and a Boolean decision |
| **Score** | How urgently should someone investigate? | A distribution across ordered levels, its most probable level, and the rounded expected score |

A request can carry several questions over the same text or JSON state. The caller defines what each outcome means and decides what to do with the answer. [Request schema](leafant/question_schema.py)

### Read multilingual text

Use the same typed questions for text in different languages. On the S1Bench MASSIVE intent subsets, the native 4B reader got **286/350 English** and **273/350 German** examples right. Those results cover intent classification in those two languages. [Evaluation scope](docs/BENCHMARKS.md#multilingual-text)

### Read long logs and documents

The native text reader accepts **32,000 tokens** for a state and any one question, and **64,000 tokens** across a request, counting shared state once. A request over budget returns `max_tokens_exceeded`. Optional prefix caching can reuse a previous state on the same worker. General accuracy on long logs and documents is still experimental. [Context limits and measurements](docs/BENCHMARKS.md#serving-evidence) · [Reader configuration](leafant/reader_limits.py)

### Send uncertain cases for review

Set `min_confidence` on the request or the server. A decision below the effective floor is declined. The HTTP endpoint returns 422 with the answer details so your application can send the case to review. The CI shadow client also sends cases to review when the evidence is missing, conflicting, or too thin to assign an owner. [Server](leafant/serve.py) · [CI routing guide](docs/CI_ROUTING.md)

### Run a focused workflow on CPU

The fitted workflow specialist supports four registered schemas covering agent traces, customer service, invoice processing, and security incidents. A caller supplies the corresponding state shape and registered questions. The separate fitted artifact can run on CPU, or it can be configured alongside a general reader for unfamiliar requests. [Workflow schemas](leafant/workflow_specialist.py) · [Pilot measurements](docs/BENCHMARKS.md#serving-evidence)

### Ask questions about an image

The optional visual reader can answer Choice, Boolean, and Score questions about one referenced PNG or JPEG. The separate Box detector locates a described object and returns normalized edges with a confidence score. These features require their own model files and have limited validation. [Visual reader](leafant/image_decisions.py) · [Box detector](leafant/box_reader.py)

### Check a summary against supplied facts

The optional CPU checklist takes a summary and the facts the caller wants it to contain. It returns a probability and a presence decision for each fact. Use it to check whether a handoff retained a known requirement or outcome. Each summary–fact pair can use up to 512 tokens. [Python and CLI implementation](leafant/fact_checklist.py)

## Run a model decision

Install with Python 3.10 or newer. The example loads the pinned Qwen3 4B reader on a CUDA GPU and downloads the model on first use. Set `LEAFANT_API_KEY` in your environment before starting the server.

```bash
python -m pip install -e ".[hf,serve]"
leafant-serve --pretrained-reader Qwen/Qwen3-4B-Instruct-2507 --device cuda
```

In a second terminal, set the same `LEAFANT_API_KEY` and ask three questions about one deployment record.

```python
import json
import os
from urllib.request import Request, urlopen

body = {
    "state": {
        "deployment": "checkout-service release 184",
        "checks": {"unit_tests": "passed", "payment_integration": "failed"},
        "failure": "The checkout total differs from the payment authorization by one cent.",
    },
    "questions": {
        "queue": {
            "type": "choice",
            "instructions": "Who should investigate the failed check?",
            "criteria": {
                "component_maintainer": "The check found a problem in application behavior",
                "build_infrastructure": "The runner, job environment, or shared CI service failed",
                "human_review": "There is too little evidence to choose an owner",
            },
        },
        "failed_check": {
            "type": "noul",
            "instructions": "Did any listed check fail?",
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgently should someone investigate?",
            "criteria": ["Routine follow-up", "Review before rollout", "Blocks rollout"],
        },
    },
}
request = Request(
    "http://127.0.0.1:8000/v1/systemone",
    data=json.dumps(body).encode(),
    headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ["LEAFANT_API_KEY"],
    },
)
with urlopen(request, timeout=120) as response:
    print(json.load(response)["answers"])
```

## How it works

The server accepts explicit questions and dispatches to the configured reader. The native long-context reader evaluates answer codes on a pinned pretrained backbone. The Flash architecture encodes candidate options independently, conditions them on the question and state, and mixes information across the option set before decoding. The CPU specialist uses fitted probability models for four registered workflow schemas.

| Where to start | Source |
| --- | --- |
| HTTP entry point, validation, and request limits | [`leafant/serve.py`](leafant/serve.py) |
| Native text reader and pretrained backbone pins | [`leafant/long_reader.py`](leafant/long_reader.py) · [`leafant/reader_limits.py`](leafant/reader_limits.py) |
| Flash backbone, option mixing, and checkpoint design | [Architecture guide](docs/FLASH_ARCHITECTURE.md) |
| Registered workflow schemas and CPU inference | [`leafant/workflow_specialist.py`](leafant/workflow_specialist.py) |
| Local tests and dependency setup | [Development guide](docs/DEVELOPMENT.md) |

This checkout contains source code and documentation. The CPU pilot requires the separately distributed fitted workflow artifact. When using your own checkpoint, keep its configuration and tokenizer files together with the weights.

## Current status

Leaf Ant is an engineering preview. The four-schema CPU specialist qualified for a human-reviewed pilot. On 2,000 archived decisions, it accepted 342 at a 0.75 confidence floor and made six errors among those accepted. General long-context quality and hosted production performance remain under evaluation. [Measured quality, coverage, and latency](docs/BENCHMARKS.md)

## Attribution

Leaf Ant's typed API, serving code, workflow specialist, and experimental Flash architecture live in this repository. The native 4B reader uses a pretrained Qwen3 checkpoint. The multilingual Flash architecture uses multilingual E5 as its encoder. Their weights and upstream licenses come from the respective model publishers. Jev and Laya appear in benchmark comparisons. [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) · [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small)
