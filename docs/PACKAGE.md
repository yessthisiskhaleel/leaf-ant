# Leaf Ant Flash

Leaf Ant returns typed decisions for agents and software workflows. Pass a log, message, or JSON record and ask a Choice, Boolean, or Score question. The result includes the available outcomes and their probabilities.

```python
from leafant import load_reader

reader = load_reader()
result = reader.predict(
    "Unit tests passed. The payment integration check failed.",
    {"release": {"type": "choice", "instructions": "Should the release proceed?",
                 "criteria": {"proceed": "All required checks passed",
                              "review": "A required check failed or has no result"}}},
)
print(result["answers"]["release"])
```

The default text reader downloads pinned weights on first use. It selects CUDA when available and otherwise uses CPU. Use the separate CPU workflow bundle for lower-memory inference on its four registered schemas.

Install the HTTP extra to run `leafant-serve`. Use the fitted CPU specialist for human-reviewed pilots on the registered workflows.

Leaf Ant source code is licensed under Apache 2.0. The upstream model weights retain their publisher’s terms. [Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0)

[Documentation and benchmarks](https://github.com/yessthisiskhaleel/leaf-ant-flash) · [PlutoAI](https://plutosi.one)
