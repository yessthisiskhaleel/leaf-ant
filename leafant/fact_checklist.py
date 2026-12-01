"""Score whether a summary contains each caller-supplied fact."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


MODEL = "cross-encoder/nli-deberta-v3-xsmall"
REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
SCALE = 0.2987775148622308
BIAS = 0.5605131495207296
MAX_TOKENS = 512
MODEL_FILES = {
    "config.json": "8d9f07bf7ba54a6fc3b1962483056f94c39dcf188db4cf61843e1c88f94b2342",
    "model.safetensors": "4e4fc4977f8d29d2a164255c8f69b9d6c158deeb309bb5e70445b94666ccd9e9",
    "tokenizer.json": "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964",
}


def _verify_files(folder):
    for name, expected in MODEL_FILES.items():
        digest = sha256()
        with (folder / name).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{name} does not match {MODEL} at {REVISION}")


def _validate(summary, facts):
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("summary must be a nonempty string")
    if not isinstance(facts, list):
        raise ValueError("facts must be a JSON array of strings")
    for i, fact in enumerate(facts):
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError(f"facts[{i}] must be a nonempty string")


class FactChecklist:
    """Load the pinned reader once and reuse it for multiple checklists."""

    def __init__(self, model_dir=None, *, device="cpu"):
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

        if model_dir is None:
            from huggingface_hub import snapshot_download
            model_dir = snapshot_download(MODEL, revision=REVISION, allow_patterns=list(MODEL_FILES))
        folder = Path(model_dir)
        _verify_files(folder)
        config = DebertaV2Config.from_json_file(str(folder / "config.json"))
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.device = torch.device(device)
        self.model = DebertaV2ForSequenceClassification.from_pretrained(
            None, config=config, state_dict=load_file(str(folder / "model.safetensors")),
        ).to(self.device).eval()

    def check(self, summary: str, facts: list[str]) -> list[dict]:
        """Return aligned probabilities and decisions. Reject any pair over 512 tokens."""
        import torch
        from torch.nn.utils.rnn import pad_sequence

        _validate(summary, facts)
        results = []
        with torch.inference_mode():
            for start in range(0, len(facts), 16):
                batch = facts[start:start + 16]
                pairs = self.tokenizer.encode_batch([(summary, fact) for fact in batch])
                for offset, pair in enumerate(pairs):
                    if len(pair.ids) > MAX_TOKENS:
                        raise ValueError(f"summary with facts[{start + offset}] uses {len(pair.ids)} tokens "
                                         f"including special tokens (limit {MAX_TOKENS})")
                ids = pad_sequence([torch.tensor(p.ids) for p in pairs], batch_first=True).to(self.device)
                mask = pad_sequence([torch.tensor(p.attention_mask) for p in pairs], batch_first=True).to(self.device)
                logits = self.model(input_ids=ids, attention_mask=mask).logits.double()
                odds = logits[:, 1] - torch.logsumexp(logits[:, [0, 2]], dim=1)
                probabilities = (odds * SCALE + BIAS).sigmoid()
                if not torch.isfinite(probabilities).all():
                    raise RuntimeError("Fact reader returned a nonfinite probability")
                for fact, p in zip(batch, probabilities.tolist(), strict=True):
                    results.append({"fact": fact, "probability": p, "present": p >= 0.5})
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Directory containing the pinned model files")
    parser.add_argument("--device", default="cpu", help="Torch device (default cpu)")
    args = parser.parse_args()
    try:
        payload = json.load(sys.stdin.buffer)
        if not isinstance(payload, dict) or set(payload) != {"summary", "facts"}:
            raise ValueError("Expected an object with keys summary and facts")
        _validate(**payload)
        reader = FactChecklist(args.model_dir, device=args.device)
        print(json.dumps({"facts": reader.check(**payload)}, allow_nan=False))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
