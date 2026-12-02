# Self-host the CPU workflow service

The standalone Leaf Ant workflow service serves registered questions for customer service, invoice processing, agent traces, and security incidents. Use it as a human-reviewed pilot. Run one question per request to match the measured operating point.

## Load weights from Hugging Face

With the Leaf Ant package installed, pass the repository that hosts the qualified `workflow-specialist.zip`. The first call downloads the weights. Later calls use the Hugging Face cache. Leaf Ant checks the archive against the verified release checksum before loading it.

```python
from leafant import WorkflowSpecialist

reader = WorkflowSpecialist.from_pretrained("owner/workflow-model")
```

For the HTTP server, install the `serve` extra and set `LEAFANT_API_KEY` before starting it.

```sh
leafant-serve --workflow-specialist hf://owner/workflow-model --min-confidence 0.75
```

`owner/workflow-model` stands for the repository hosting the release. The SDK also accepts `revision` and `local_files_only=True` for an offline load from the existing cache. A Hub-based install uses the Python package runtime. Use the ZIP below for the minimal offline CPU runtime.

## Start from the bundle

Extract the separately distributed `leaf-ant-workflow-service.zip`. Its files include `workflow-specialist.zip`, `requirements.txt`, `schemas.json`, and `request.json`. From the extracted directory, use a Python 3.13 environment.

```sh
python -m pip install -r requirements.txt
```

Set `LEAFANT_API_KEY` in the server and client environments, then start the service. After installation, the bundled CPU runtime can operate offline.

```sh
python -m leafant.serve --workflow-specialist workflow-specialist.zip --min-confidence 0.75 --max-queued 8 --queue-timeout-ms 1000
```

Check `GET /health` on loopback port 8000 and send a registered question to `POST /v1/systemone` with a bearer key. Use the bundle’s `request.json` and keep one of its questions, such as `category`. Copy registered questions from `schemas.json` with their original keys, wording, and criteria. [HTTP request mechanics](TYPED_API.md#ask-three-questions-about-one-record)

## Review a real workflow

Keep the existing system handling the request. Capture representative cases with their original state and question. Record a human decision independently and compare it with the service response. A declined or unsupported case returns HTTP 422. Include those cases when reporting how often Leaf Ant answers.

At the 0.75 confidence floor, Leaf Ant answered 342 of 2,000 archived questions and got six of those answers wrong. Live coverage and errors depend on the workflow and its data. [Pilot results and confidence curve](BENCHMARKS.md#pilot-accuracy-and-coverage)
