# CI routing in shadow mode

Use Leaf Ant to suggest who should investigate a failed CI job while your existing process continues to assign incidents. The three suggested routes are `component_maintainer`, `build_infrastructure`, and `human_review`.

## Replay a failure

From the repository root, run the example with Python 3.10 or newer. It reads a fixture containing a single exit status. The client's evidence check returns `human_review` with reason `exit_status_only` and retains the input's source reference.

```bash
python scripts/shadow_ci_route.py examples/ci-exit-status.json
```

For a public GitHub Actions job, collect the failure annotations. Use a completed failed or timed-out job and its job ID. Run the second command with the [Leaf Ant server](../README.md#self-host-the-http-server) running and the same `LEAFANT_API_KEY` in the client's environment.

```bash
python scripts/github_ci_input.py python/cpython 141864770234 --failure-annotations > ci-input.json
python scripts/shadow_ci_route.py ci-input.json
```

## What the client checks

The input has a `target` and a list of evidence `packets`. The target names the repository, full commit SHA, and run ID. Include job ID and attempt when they are available. A packet has the same execution identity, a source URL, the excerpt, and a SHA-256 digest of its UTF-8 bytes. The connector obtains those fields from the CI provider.

The client checks the execution identity and excerpt digest before asking the model. An ambiguous or missing packet goes to review. A declined model answer, timeout, or malformed response also goes to review. The client returns a suggestion for the caller to log or show to a reviewer.

For a pilot, record the suggestion, your existing route, and the eventual human-confirmed owner. Compare wrong assignments at the same share of automatically routed incidents. Group reruns of the same incident together. [Routing code](../leafant/ci_routing.py) · [Shadow client](../scripts/shadow_ci_route.py) · [Tests](../tests/test_ci_routing.py)
