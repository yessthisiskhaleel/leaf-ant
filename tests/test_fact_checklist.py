import json
from pathlib import Path
import subprocess
import sys

import pytest

from leafant.fact_checklist import _verify_files


def test_rejects_altered_model_config(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="config.json does not match"):
        _verify_files(tmp_path)


@pytest.mark.parametrize(("payload", "message"), [
    ({"summary": "Report."}, "keys summary and facts"),
    ({"summary": "Report.", "facts": "Fact."}, "array of strings"),
    ({"summary": "Report.", "facts": ["Fact.", " "]}, "facts[1]"),
    ({"summary": 4, "facts": []}, "summary must be a nonempty string"),
])
def test_cli_rejects_invalid_inputs_before_loading_weights(tmp_path, payload, message):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "leafant.fact_checklist", "--model-dir", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], input=json.dumps(payload).encode(), capture_output=True,
    )
    assert result.returncode != 0
    assert result.stdout == b""
    assert message in result.stderr.decode()
