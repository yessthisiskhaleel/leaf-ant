"""Deterministic, dependency-free tokenizer for hermetic training.

The demo backbone trains from scratch, so it ships its own tokenizer: Unicode
word hashing with blake2b (stable across processes, unlike Python's built-in
hash). Production checkpoints use `HFTokenizerAdapter` with any HF tokenizer
(mmBERT / XLM-R), which exposes the same interface.
"""
from __future__ import annotations

import hashlib
import re
from typing import Dict, List

_WORD_RE = re.compile(r"[\w']+", re.UNICODE)

PAD, CLS, SEP, UNK = 0, 1, 2, 3
N_SPECIALS = 5


class HashTokenizer:
    """Word-hashing tokenizer, multilingual by construction (`\\w` is Unicode)."""

    def __init__(self, vocab_size: int = 8192):
        self.vocab_size = int(vocab_size)
        if self.vocab_size <= N_SPECIALS:
            raise ValueError("vocab_size must exceed the reserved token count")
        self.specials: Dict[str, int] = {"[PAD]": PAD, "[CLS]": CLS, "[SEP]": SEP, "[UNK]": UNK, "[MASK]": 4}

    def _hash(self, word: str) -> int:
        digest = hashlib.blake2b(word.encode("utf-8"), digest_size=4).digest()
        return N_SPECIALS + (int.from_bytes(digest, "big") % (self.vocab_size - N_SPECIALS))

    def tokenize(self, text: str) -> List[str]:
        return _WORD_RE.findall(text.lower())

    def encode(self, text: str) -> List[int]:
        """Word ids only — no special tokens (callers add CLS/SEP)."""
        return [self._hash(w) for w in self.tokenize(text)]

    def to_dict(self) -> Dict:
        return {"kind": "hash", "vocab_size": self.vocab_size}


class HFTokenizerAdapter:
    """Same interface over a HuggingFace tokenizer (production path)."""

    def __init__(self, tokenizer, max_len: int = 512):
        self.tok = tokenizer
        self.max_len = max_len
        self.vocab_size = tokenizer.get_vocab_size() if hasattr(tokenizer, "get_vocab_size") else len(tokenizer)
        if hasattr(tokenizer, "cls_token_id"):       # transformers tokenizer
            cls = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
            sep = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
            pad = tokenizer.pad_token_id
            unk = tokenizer.unk_token_id
        else:                                        # raw tokenizers.Tokenizer
            cls = next((tokenizer.token_to_id(t) for t in ["[CLS]", "<s>", "<bos>"] if tokenizer.token_to_id(t) is not None), None)
            sep = next((tokenizer.token_to_id(t) for t in ["[SEP]", "</s>", "<eos>"] if tokenizer.token_to_id(t) is not None), None)
            pad = next((tokenizer.token_to_id(t) for t in ["[PAD]", "<pad>"] if tokenizer.token_to_id(t) is not None), None)
            unk = next((tokenizer.token_to_id(t) for t in ["[UNK]", "<unk>"] if tokenizer.token_to_id(t) is not None), None)
        if cls is None or sep is None or pad is None or unk is None:
            raise ValueError("tokenizer must define classification, separator, padding and unknown tokens")
        self.specials = {"cls": cls, "sep": sep, "pad": pad, "[UNK]": unk}

    def tokenize(self, text: str) -> List[str]:
        return self.tok.tokenize(text)

    def encode(self, text: str) -> List[int]:
        if hasattr(self.tok, "cls_token_id"):
            return self.tok.encode(text, add_special_tokens=False)
        return self.tok.encode(text, add_special_tokens=False).ids

    def to_dict(self) -> Dict:
        return {"kind": "hf", "name": getattr(self, "source_name", "") or getattr(self.tok, "name_or_path", "") or "vocab-only"}


def build_tokenizer(spec: Dict):
    """spec: {"kind": "hash", "vocab_size": 8192} | {"kind": "hf", "name": "jhu-clsp/mmBERT-base"}."""
    kind = spec.get("kind", "hash")
    if kind == "hash":
        return HashTokenizer(spec.get("vocab_size", 8192))
    if kind == "tokenizers":
        from tokenizers import Tokenizer
        return HFTokenizerAdapter(Tokenizer.from_file(spec["name"]))
    if kind == "hf":
        from transformers import AutoTokenizer

        hf_name = spec.get("name") or spec.get("name_or_path")
        try:
            return HFTokenizerAdapter(AutoTokenizer.from_pretrained(hf_name))
        except Exception:
            # transformers 5 dropped slow tokenizers; vocab-only repos need the
            # tokenizers library directly (e.g. prajjwal1/bert-tiny ships vocab.txt)
            adapter = HFTokenizerAdapter(_vocab_only_tokenizer(hf_name))
            adapter.source_name = hf_name
            return adapter
    raise ValueError(f"unknown tokenizer kind: {kind!r}")


def _vocab_only_tokenizer(name: str):
    import huggingface_hub
    import tokenizers as tklib

    try:
        vocab_path = huggingface_hub.hf_hub_download(name, "vocab.txt")
        tok = tklib.BertWordPieceTokenizer(vocab_path, lowercase=True)
    except Exception:
        tok = tklib.Tokenizer.from_pretrained(name)
    return tok


def restore_tokenizer(spec: Dict):
    return build_tokenizer(spec)
