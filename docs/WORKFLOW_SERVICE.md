# Self-host the CPU workflow service

The standalone Leaf Ant workflow service serves registered questions for customer service, invoice processing, agent traces, and security incidents. Use it as a human-reviewed pilot. Run one question per request to match the measured operating point.

## Load weights from Hugging Face

Use the published Leaf Ant preview and load the qualified checkpoint. The first call downloads and verifies the weights. Later calls use the Hugging Face cache. [Model card](https://huggingface.co/plutosione/leaf-ant)

```sh
python -m pip install "leafant==0.2.0a2"
```

```python
from leafant import WorkflowSpecialist

reader = WorkflowSpecialist.from_pretrained("plutosione/leaf-ant")
```

For the HTTP server, install the `serve` extra and [create a local API key](../README.md#create-a-local-api-key) before starting it.

```sh
python -m pip install "leafant[serve]==0.2.0a2"
export LEAFANT_API_KEY="<your-generated-key>"
leafant-serve --workflow-specialist hf://plutosione/leaf-ant --min-confidence 0.75
```

The SDK can pin a `revision` and read cached weights with `local_files_only=True`. Load a custom-trained ZIP with `WorkflowSpecialist.load(path)` or pass the path to `leafant-serve --workflow-specialist`. [Train on your own data](https://huggingface.co/plutosione/leaf-ant/blob/main/training/README.md)

## Start from the bundle

Extract the standalone CPU bundle and use Python 3.13. It includes the weights, the server, the schemas, a sample request, and pinned NumPy, FastAPI, and Uvicorn dependencies. [Download CPU bundle](https://huggingface.co/plutosione/leaf-ant/resolve/main/deployment/leaf-ant-workflow-service.zip)

```sh
python -m pip install -r requirements.txt
```

Set the same `LEAFANT_API_KEY` in the server and client environments, then start the service. In PowerShell, use `$env:LEAFANT_API_KEY = "<your-generated-key>"`. After installation, the bundled CPU runtime can operate offline.

```sh
python -m leafant.serve --workflow-specialist workflow-specialist.zip --min-confidence 0.75 --max-queued 8 --queue-timeout-ms 1000
```

Check `GET /health` on loopback port 8000 and send a registered question to `POST /v1/systemone` with a bearer key. Use the bundle’s `request.json` and keep one of its questions, such as `category`. Copy registered questions from `schemas.json` with their original keys, wording, and criteria. [HTTP request mechanics](TYPED_API.md#ask-three-questions-about-one-record)

## Review a real workflow

Keep the existing system handling the request. Capture representative cases with their original state and question. Record a human decision independently and compare it with the service response. A declined or unsupported case returns HTTP 422. Include those cases when reporting how often Leaf Ant answers.

At the 0.75 confidence floor, Leaf Ant answered 342 of 2,000 archived questions and got six of those answers wrong. Live coverage and errors depend on the workflow and its data. [Pilot results and confidence curve](BENCHMARKS.md#pilot-accuracy-and-coverage)
