"""Protect GPU benchmark reports from claiming an unused precision."""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest


def profiler():
    path = Path(__file__).resolve().parents[1] / "scripts/benchmark_inference.py"
    spec = importlib.util.spec_from_file_location("inference_profile_checks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gpu_fp32_request_cannot_report_inner_fp16_as_fp32():
    module = profiler()
    with patch.object(module.torch.cuda, "is_bf16_supported", return_value=False):
        with pytest.raises(ValueError, match="would mislabel"):
            module.inference_precision("none", "cuda:0")
        assert module.inference_precision("auto", "cuda:0") == "fp16"


def test_cpu_auto_precision_is_fp32_and_rejects_a_gpu_override():
    module = profiler()
    assert module.inference_precision("auto", "cpu") == "none"
    with pytest.raises(ValueError, match="would mislabel"):
        module.inference_precision("fp16", "cpu")
