# Typed decision API

A request contains a shared `state` and a `questions` object. The caller defines the possible outcomes for each question. The response includes an `answers` object with matching question IDs.

## Start the server

For the general text reader, install `python -m pip install --pre "leafant[text,serve]"`. For the fitted CPU checkpoint, install `leafant[serve]` and pass `--workflow-specialist` when starting the server. [CPU service guide](WORKFLOW_SERVICE.md)

[Generate a local API key](../README.md#create-a-local-api-key) and set the same value in the server and client environments. In Bash or Zsh, run `export LEAFANT_API_KEY="<your-generated-key>"`. In Windows PowerShell, run the following.

```powershell
$env:LEAFANT_API_KEY = "<your-generated-key>"
leafant-serve
```

In another PowerShell window, set the same key. Use the request below or send the [example request file](../examples/decision.json) from a source checkout.

```powershell
$env:LEAFANT_API_KEY = "<your-generated-key>"
$request = @{
    state = "Unit tests passed. The payment integration check failed."
    questions = @{
        release_check = @{
            type = "choice"
            instructions = "Should the release proceed?"
            criteria = @{
                proceed = "All required checks passed"
                review = "A required check failed or has no result"
            }
        }
    }
} | ConvertTo-Json -Depth 6 -Compress
$request | curl.exe -sS http://127.0.0.1:8000/v1/systemone `
  -H "Authorization: Bearer $env:LEAFANT_API_KEY" `
  -H "Content-Type: application/json" `
  --data-binary "@-"
```

### Reader and device

The default server loads the experimental Qwen3-4B-Instruct-2507 text reader from a pinned revision. It downloads the weights on first use and selects CUDA when available or CPU otherwise. The full reader needs substantial memory and is slower on CPU. For a lighter CPU deployment, use the separate workflow specialist bundle and its registered schemas. [CPU service guide](WORKFLOW_SERVICE.md) · [Default upstream weights](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) · [Reader pins and token limits](../leafant/reader_limits.py)

Specify `--device cpu` or `--device cuda` to override device detection. Specify `--pretrained-reader` to pin one of the supported upstream readers by name, or use `--checkpoint` with a fitted Flash checkpoint. Run `leafant-serve --help` for supported flags. The experimental Flash encoder uses [multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small).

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

## Moving a System One client

Leaf Ant serves the same `POST /v1/systemone` path and accepts shared `state` plus typed `questions`. Successful answers expose `choice`, `noul`, or `score`, depending on the question type. If a client requires Jev’s exact schema, check the following differences before switching it.

| Surface | Leaf Ant behavior |
| --- | --- |
| Usage | The native reader reports its own token budget fields. The standalone CPU specialist has no tokenizer usage block. |
| Declines | HTTP 422 with the available answers under `detail.answers`. |
| Configured inputs | The CPU specialist requires an exact registered schema. General text questions use a text reader. |

Integrations that parse Jev-specific usage fields, error codes, or response shape need an adapter and a client-level test before a base URL switch.
