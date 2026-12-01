"""Reject incomplete cloud runs before loading or exporting weights."""
import importlib.util
import json
from pathlib import Path

import pytest


def exporter():
    path = Path(__file__).resolve().parents[1] / "scripts/package_checkpoint.py"
    spec = importlib.util.spec_from_file_location("checkpoint_export_checks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_budget_stopped_run_cannot_be_exported_as_finished(tmp_path):
    (tmp_path / "training_summary.json").write_text(json.dumps({"history": {
        "training_complete": False, "steps": 25}, "status": "session budget reached; resume last.ckpt"}))
    output = tmp_path.parent / "incomplete-flash-export.zip"
    with pytest.raises(ValueError, match="completed training schedule"):
        exporter().package_checkpoint(tmp_path, output)
    assert not output.exists()


def test_missing_required_data_cannot_be_exported_as_complete(tmp_path):
    (tmp_path / "training_summary.json").write_text(json.dumps({"history": {
        "training_complete": True, "steps": 25}, "data_manifest": {
        "rows": 100, "datasets": {"ag_news.en": {"train": 100}}, "unavailable": {"clinc150.en": "schema error"}}}))
    output = tmp_path.parent / "missing-data-flash-export.zip"
    with pytest.raises(ValueError, match="complete required training-data mix"):
        exporter().package_checkpoint(tmp_path, output)
    assert not output.exists()
