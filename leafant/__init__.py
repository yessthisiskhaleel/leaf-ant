"""Leaf Ant Flash by PlutoAI: non-autoregressive typed decisions.

Flash uses independent option encoding, adaptive set attention, ordinal
probabilities and a question-conditioned error head. Legacy LeafAnt checkpoints
remain supported. The flash/1 architecture requires cloud training and evaluation;
no competitor superiority follows from the architecture alone.
"""
from importlib import import_module

# Import each public entry point on first access. A standalone workflow process
# needs NumPy and the web server but never executes a neural model.
_PUBLIC_MODULES = {
    "load_reader": "long_reader",
    "WorkflowSpecialist": "workflow_specialist",
    "LeafAnt":"agent", "LeafAntModel":"model", "TrainConfig":"train", "finetune":"train",
    "read_jsonl":"data", "write_jsonl":"data", "dedupe_rows":"data", "seed_everything":"util",
    "MultiTaskConfig":"multitask", "finetune_multitask":"multitask",
    "evaluate_suite":"evals", "full_eval":"evals", "order_flip_rate":"evals",
}


def __getattr__(name):
    if name not in _PUBLIC_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        value = getattr(import_module("." + _PUBLIC_MODULES[name], __name__), name)
    except ModuleNotFoundError as error:
        if error.name in {"torch", "transformers", "safetensors", "sentencepiece"}:
            raise ImportError('Install the text extra with pip install "leafant[text]".') from error
        raise
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_PUBLIC_MODULES))


__version__ = "0.2.0a2"
MODEL_NAME = "Leaf Ant Flash"
PUBLISHER = "PlutoAI"
PUBLISHER_URL = "https://plutosi.one"
PUBLISHER_URLS = (PUBLISHER_URL,)

__all__ = ["load_reader", "WorkflowSpecialist", "LeafAnt", "LeafAntModel", "TrainConfig", "finetune", "read_jsonl",
           "write_jsonl", "dedupe_rows", "seed_everything", "MultiTaskConfig",
           "finetune_multitask", "evaluate_suite",
           "full_eval", "order_flip_rate", "__version__"]
