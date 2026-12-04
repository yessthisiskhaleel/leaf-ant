# Contributing to Leaf Ant

Open a GitHub issue for bugs and feature requests. Include the Leaf Ant and Python versions, the reader or endpoint you used, and what you expected to happen. Report vulnerabilities through the private channels in the security policy. [Issues](https://github.com/yessthisiskhaleel/leaf-ant-flash/issues) · [Security policy](SECURITY.md)

## Run the tests

From the repository root in a Python 3.10+ virtual environment, run:

```sh
python -m pip install -e ".[cloud,serve]" httpx
python -m pytest -q
```

The test suite runs on CPU with local fixtures. [Development guide](docs/DEVELOPMENT.md)

## Open a pull request

Explain the user-facing change and list the checks you ran. When reporting a benchmark result, identify the checkpoint revision, evaluation split, hardware, and scoring method. Use fixtures and logs you can share publicly.

Contributions are distributed under Apache 2.0. [License](LICENSE)
