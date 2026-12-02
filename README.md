# Leaf Ant Flash

**A System 1 decision model for coding agents and software workflows.** Send a log, message, or structured record and ask a Choice, Boolean, or Score question. Leaf Ant returns probabilities and a decision your code can use for routing, triage, or review.

Built by **PlutoAI**. [Project website](https://plutoai.one) · [CPU pilot](#self-host-the-workflow-pilot) · [Typed API](#run-a-model-decision) · [Benchmarks](docs/BENCHMARKS.md)

## What a decision looks like

An agent inspecting a failed build can ask who should investigate, whether a required check failed, and how urgent the failure is. The workflow retains control over the next action.

| Question type | Example | Response |
| --- | --- | --- |
| Choice | Who should investigate this failure? | A named option and a probability for every option |
| Boolean (`noul`) | Did a required check fail? | The probability of yes and a Boolean decision |
| Score | How urgent is this case? | A distribution over ordered levels and a rounded expected score |

Supply the same state once for several questions. A caller can set a confidence floor and send declined answers to review. [CI routing with source references](docs/CI_ROUTING.md)

Try a CI fixture from the repository root. With only an exit code as evidence, it returns `human_review` and the reason `exit_status_only`. The fixture runs without loading a model.

```sh
python scripts/shadow_ci_route.py examples/ci-exit-status.json
```

## Choose a reader

| Reader | Use it for | Status |
| --- | --- | --- |
| **CPU workflow specialist** | Registered questions for agent traces, customer service, invoices, and security incidents | Self-hostable, human-reviewed pilot |
| **Native 4B reader** | General text and JSON questions, including long logs and documents | Experimental. Up to 32,000 tokens for state plus one question and 64,000 per request |
| **Optional visual reader** | Typed questions about a referenced PNG or JPEG | Experimental and requires separate model files |

The 4B reader answered 286 of 350 English and 273 of 350 German MASSIVE intent questions correctly. Those measurements cover two locales on one task. [Multilingual evidence](docs/BENCHMARKS.md#multilingual-text)

The optional image reader answers typed questions about a referenced image. A separate detector returns the location of a described object. A CPU checklist can score whether a summary contains each fact supplied by the caller. [Image reader](leafant/image_decisions.py) · [Box detector](leafant/box_reader.py) · [Summary checklist](leafant/fact_checklist.py)

## Self-host the workflow pilot

The separately distributed **CPU workflow service bundle** includes the fitted weights, supported schemas, dependency pins, and a sample request. Run it locally to shadow one decision per request while your current workflow handles the actual case. The source checkout includes the API implementation. [CPU service setup](docs/WORKFLOW_SERVICE.md)

## Run a model decision

Run the experimental 4B reader from the source checkout on a CUDA GPU. It fetches the pinned weights on first use. Set `LEAFANT_API_KEY` in the server and client environments.

```sh
python -m pip install -e ".[hf,serve]"
leafant-serve --pretrained-reader Qwen/Qwen3-4B-Instruct-2507 --device cuda
```

Send typed questions and their shared state to `POST /v1/systemone`. Responses contain an `answers` object keyed by question ID. [Python request example](docs/TYPED_API.md) · [Request schema](leafant/question_schema.py) · [Context and benchmark results](docs/BENCHMARKS.md#long-context)

## Benchmarks

The experimental 4B reader scored **72.01%** across 13 S1Bench tasks, ahead of Laya Vega at **46.81%** and behind archived Jev 1.13 at **76.10%**. The right panel compares Leaf Ant and Vega at the same number of answers within each task. [Full benchmark guide](docs/BENCHMARKS.md#s1bench)

![S1Bench compares three models on the same 3,880 questions and shows Leaf Ant and Laya Vega errors at matched coverage.](assets/s1bench.png)

For the CPU pilot, confidence determines how often Leaf Ant answers. It answered **342 of 2,000 archived workflow questions** at the selected floor and got **6 of those answers wrong**. Live qualification still requires representative, independently reviewed cases. [Accuracy by workflow](docs/BENCHMARKS.md#typed-workflows) · [Pilot threshold curve](docs/BENCHMARKS.md#pilot-accuracy-and-coverage) · [Long-context accuracy and latency](docs/BENCHMARKS.md#long-context)

## Project documentation

[Development and reproduction](docs/DEVELOPMENT.md) · [Architecture](docs/FLASH_ARCHITECTURE.md)

The native reader uses pinned Qwen3 weights. The separate experimental Flash encoder uses multilingual E5. [Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) · [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small)
