# Release Leaf Ant

The base package supports the fitted workflow checkpoint. Use the `serve` extra for HTTP or the `text` extra for the general reader. Update `pyproject.toml` and `leafant.__version__` together before a release. [PyPI releases](https://pypi.org/project/leafant/)

## Build and check the distribution

From the repository root, run this in a clean Python environment.

```sh
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

Install the wheel with its `serve` extra in a clean environment. Run `pip check`, import `WorkflowSpecialist`, and run `leafant-serve --help`. Check that neither PyTorch nor Transformers was installed. Run a decision against the qualified weights. Test the general reader separately with `text,serve`.

## Publish to PyPI

The [Package workflow](../.github/workflows/package.yml) runs the CPU test suite and checks the wheel and source distribution. To enable publication, connect the PyPI project to the following Trusted Publisher.

| Field | Value |
| --- | --- |
| Owner | `yessthisiskhaleel` |
| Repository | `leaf-ant-flash` |
| Workflow | `package.yml` |
| Environment | `pypi` |

Push a `v` tag matching the package version, for example `v0.2.0a2`, or run **Package** from `main` with **Publish the checked artifacts to PyPI** selected. The same workflow builds, smoke-tests, and publishes the wheel. From a fresh environment run the indexed install and confirm that it resolves the intended version.

## Distribute the fitted CPU artifact

The Python package includes the reader and server code. Publish `workflow-specialist.zip`, `schemas.json`, and `request.json` at the root of the model repository. Put the standalone CPU ZIP under `deployment/` and the CLI trainer under `training/`. Verify the first download and a repeat load from the cache with `WorkflowSpecialist.from_pretrained("plutosione/leaf-ant")`. [Model repository](https://huggingface.co/plutosione/leaf-ant) · [CPU setup](WORKFLOW_SERVICE.md)

Include `LICENSE` and `NOTICE` with the Apache-2.0 workflow release. The native reader pulls its backbone from the upstream model publisher under that publisher’s terms. [License](../LICENSE) · [Notice](../NOTICE) · [Upstream readers](TYPED_API.md#reader-and-device)

## Claims to verify on the release

- **Self-hosting** uses the CPU bundle’s qualified operating point or the documented text reader.
- **Jev client compatibility** needs a client-level test of usage fields, accepted answers, and error responses. [Protocol differences](TYPED_API.md#moving-a-system-one-client)
- **Production performance** requires independently reviewed live traffic from the intended workflow. The archived benchmark measures a defined test set. [Benchmark scope](BENCHMARKS.md)
