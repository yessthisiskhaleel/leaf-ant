"""Hardware-selection regressions; no model training or CUDA execution."""
from unittest.mock import patch

import pytest

from leafant.multitask import resolve_amp
from leafant.util import native_cuda_bf16_supported


def test_t4_emulation_does_not_select_bf16_for_training_or_profiling():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts/benchmark_inference.py"
    spec = importlib.util.spec_from_file_location("native_amp_profile", path)
    profiler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(profiler)
    # A T4 can allocate BF16 tensors while lacking native BF16 arithmetic.
    def support(including_emulation=True):
        return including_emulation
    with patch("torch.cuda.is_bf16_supported", side_effect=support) as capability:
        assert native_cuda_bf16_supported() is False
        assert resolve_amp("auto", "cuda:0") == "fp16"
        assert profiler.inference_precision("auto", "cuda:0") == "fp16"
        with pytest.raises(ValueError, match="native bf16"):
            resolve_amp("bf16", "cuda:0")
        assert all(call.kwargs == {"including_emulation": False} for call in capability.call_args_list)


def test_native_bf16_gpu_keeps_bf16_and_cpu_does_not_query_cuda():
    with patch("torch.cuda.is_bf16_supported", return_value=True):
        assert resolve_amp("auto", "cuda:0") == "bf16"
        assert resolve_amp("bf16", "cuda:0") == "bf16"
    with patch("torch.cuda.is_bf16_supported", side_effect=AssertionError("CPU must not query CUDA")):
        assert resolve_amp("auto", "cpu") == "none"


def test_actual_inference_selects_fp16_on_an_emulating_gpu(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import torch
    import leafant.agent as module
    agent = object.__new__(module.LeafAnt)
    agent.device, agent.config, agent.tokenizer = "cuda:0", {}, None
    stats = dict.fromkeys(["hits", "misses", "reused_in_batch", "encoded_sequences",
                          "invalidations", "resident_bytes", "max_bytes"], 0)
    agent._encoder_cache = SimpleNamespace(enabled=False, stats=lambda: dict(stats))
    agent.model = Mock(return_value={"dprobs": torch.tensor([[.2, .8]]),
                                    "act_logits": torch.tensor([[0., 0.]])})
    agent.model.state_tower = SimpleNamespace(max_len=512)
    monkeypatch.setattr(module, "encode_batch", lambda *args, **kwargs: object())
    with patch("torch.cuda.is_bf16_supported", side_effect=lambda including_emulation=True: including_emulation), \
            patch("torch.autocast") as autocast:
        _, _, probabilities, _ = agent._forward(["example"], [{}])
        assert autocast.call_args.kwargs["dtype"] == torch.float16
        assert probabilities.shape == (1, 2)
