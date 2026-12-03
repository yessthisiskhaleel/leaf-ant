# Leaf Ant

Leaf Ant is a System 1 decision model. It returns Choice, Boolean, and Score decisions with probabilities. Load the fitted CPU checkpoint from Hugging Face for registered workflow questions.

```python
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from leafant import WorkflowSpecialist

repo = "plutosione/leaf-ant"
reader = WorkflowSpecialist.from_pretrained(repo)
body = json.loads(Path(hf_hub_download(repo, "request.json")).read_bytes())
question = {"category": body["questions"]["category"]}
print(reader.predict(body["state"], question)["answers"]["category"])
```

The base install uses NumPy and the Hugging Face Hub client to load the 4.76 MB checkpoint for customer support, invoices, agent traces, and security alert triage. Install `leafant[text]` to use `load_reader()` for general text and JSON questions. [Model card and weights](https://huggingface.co/plutosione/leaf-ant)

For HTTP serving, install `leafant[serve]` and start `leafant-serve --workflow-specialist hf://plutosione/leaf-ant`. The general reader’s server uses `leafant[text,serve]`.

Leaf Ant source code is licensed under Apache 2.0. The upstream model weights retain their publisher’s terms. [Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0)

[Documentation and benchmarks](https://github.com/yessthisiskhaleel/leaf-ant-flash) · [Demo](https://huggingface.co/spaces/plutosione/leaf-ant-demo) · [PlutoAI](https://plutosi.one)
