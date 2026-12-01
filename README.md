# Leaf Ant Flash

**A System 1 decision model for agents and software workflows.** Give Leaf Ant text or structured JSON and a question with defined outcomes. It scores the allowed answers directly and returns probabilities you can use to route a request, assess a risk, or decide when to ask for review.

Built by PlutoAI. The current release is an engineering preview. The four-schema CPU specialist has been qualified for a human-reviewed pilot. General 32K decision quality and hosted production performance remain under evaluation. [Benchmarks and release status](docs/BENCHMARKS.md) · [PlutoAI](https://plutoai.one)

## Run a decision

Install with Python 3.10 or newer. The example loads the pinned Qwen3 4B reader on a CUDA GPU and downloads the model on first use. Set `LEAFANT_API_KEY` in your environment before starting the server.

```bash
python -m pip install -e ".[hf,serve]"
leafant-serve --pretrained-reader Qwen/Qwen3-4B-Instruct-2507 --device cuda
```

In a second terminal, send a support item with two typed questions. Set the same `LEAFANT_API_KEY` first.

```python
import json
import os
from urllib.request import Request, urlopen

body = {
    "state": {"message": "I was charged twice. Can you reverse the second payment?"},
    "questions": {
        "queue": {
            "type": "choice",
            "instructions": "Which queue should review this request?",
            "criteria": {
                "billing": "Charges, invoices, or refunds",
                "technical": "Software errors or service outages",
            },
        },
        "duplicate_charge": {
            "type": "noul",
            "instructions": "Does the customer report a duplicate charge?",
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

`choice` returns probabilities over named options. `noul` returns the probability of yes. `score` accepts ordered criteria and returns a distribution over the levels. For Score, the response includes both the most probable level and the rounded expected score used as the decision. Applications can set a confidence floor and handle a declined answer as a request for review.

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

## Attribution

Leaf Ant's typed API, serving code, workflow specialist, and experimental Flash architecture live in this repository. The native 4B reader uses a pretrained Qwen3 checkpoint. The multilingual Flash architecture uses multilingual E5 as its encoder. Their weights and upstream licenses come from the respective model publishers. Jev and Laya appear in benchmark comparisons. [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) · [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small)
