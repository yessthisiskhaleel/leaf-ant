# Release Leaf Ant

The first public preview is **0.2.0a1**. Install it with `python -m pip install --pre leafant` or `python -m pip install --pre "leafant[serve]"` for the HTTP server. Update the package version before uploading a new release. [Current PyPI release](https://pypi.org/project/leafant/0.2.0a1/)

## Build and check the distribution

From the repository root, run this in a clean Python environment.

```sh
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

Install the wheel in a second environment without the checkout on its Python path. Run `python -c "from leafant import load_reader; print(load_reader.__name__)"` and `leafant-serve --help`. Confirm the package versions and tagged source agree. The Python and HTTP quickstarts download the same pinned text reader. Run a first-download decision and a restart from the cached weights on the target host.

## Publish to PyPI

The [Package workflow](../.github/workflows/package.yml) builds and checks the wheel and source distribution. To enable publication, connect the PyPI project to the following Trusted Publisher.

| Field | Value |
| --- | --- |
| Owner | `yessthisiskhaleel` |
| Repository | `leaf-ant-flash` |
| Workflow | `package.yml` |
| Environment | `pypi` |

Run **Package** from `main` with **Publish the checked artifacts to PyPI** selected when the release is ready. The workflow builds and smoke-tests the same artifact it uploads. From a fresh environment run the indexed install and confirm that it resolves the intended version.

## Distribute the fitted CPU artifact

The Python package includes the reader and server code. Upload `workflow-specialist.zip`, `schemas.json`, `request.json`, and the model card to the Hugging Face model repository. Using its repository ID, verify first use with `WorkflowSpecialist.from_pretrained(...)` and a repeat load from the cache. The standalone `leaf-ant-workflow-service.zip` bundles the same weights with a minimal runtime and can be attached for offline self-hosting. [CPU setup](WORKFLOW_SERVICE.md)

Include `LICENSE` and `NOTICE` with the Apache-2.0 workflow release. The native reader pulls its backbone from the upstream model publisher under that publisher’s terms. [License](../LICENSE) · [Notice](../NOTICE) · [Upstream readers](TYPED_API.md#reader-and-device)

## Claims to verify on the release

- **Self-hosting** uses the CPU bundle’s qualified operating point or the documented text reader.
- **Jev client compatibility** needs a client-level test of usage fields, accepted answers, and error responses. [Protocol differences](TYPED_API.md#moving-a-system-one-client)
- **Production performance** requires independently reviewed live traffic from the intended workflow. The archived benchmark measures a defined test set. [Benchmark scope](BENCHMARKS.md)
