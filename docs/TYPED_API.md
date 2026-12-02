# Typed decision API

A request contains a shared `state` and a `questions` object. The caller defines the possible outcomes for each question. The response includes an `answers` object with matching question IDs.

## Start the reader

From the repository root, install the optional model and HTTP dependencies. Set `LEAFANT_API_KEY` in your environment before starting the server. This example uses the experimental native 4B reader on CUDA and downloads its pinned weights on first use.

```sh
python -m pip install -e ".[hf,serve]"
leafant-serve --pretrained-reader Qwen/Qwen3-4B-Instruct-2507 --device cuda
```

## Ask three questions about one record

In another terminal, set the same `LEAFANT_API_KEY` and run this Python example. Each question reads the same deployment state.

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
        "owner": {
            "type": "choice",
            "instructions": "Who should investigate the failed check?",
            "criteria": {
                "component_maintainer": "The check found a problem in application behavior",
                "build_infrastructure": "The runner or shared CI service failed",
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

## Use the response

- **Choice** returns a label and a distribution over the allowed options. Set `choice_definitions_only` to `true` when the labels are opaque IDs and the reader should evaluate their descriptions. Give each ID a distinct description.
- **Boolean** (`noul`) returns the probability of yes and a Boolean decision when it clears the configured floor.
- **Score** returns a distribution over zero-based ordered levels, the most probable level, and a rounded expected decision.

Set `min_confidence` to decline uncertain answers. If a question falls below the effective floor, the endpoint returns HTTP 422 with the answer details. Treat a declined decision as a request for review. The native reader also returns HTTP 422 with reason `max_tokens_exceeded` when a state and question exceed 32,000 tokens or a request exceeds 64,000 tokens across all its questions. The request total counts shared state once. [Question parser](../leafant/question_schema.py) · [HTTP API](../leafant/serve.py) · [Context measurements](BENCHMARKS.md#long-context)
