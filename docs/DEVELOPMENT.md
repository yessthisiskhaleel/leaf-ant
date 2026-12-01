# Development

From the repository root, install the package and test dependencies. The checks below run on CPU and use small local fixtures.

```bash
python -m pip install -e ".[cloud,serve]" httpx
python -m pytest -q
```

The training entry point can show its configuration and compute plan before requesting a GPU.

```bash
python scripts/train_cloud.py --plan-only
```

The archived benchmark data, fitted pilot artifact, and pretrained weights are managed separately from source control. Keep new benchmark work reproducible by recording the model revision, input identity, evaluation rule, hardware, and whether model or threshold selection used the evaluation examples. [Architecture guide](FLASH_ARCHITECTURE.md)
