"""CLINC source-schema regression; no model training or network access."""
from unittest.mock import patch

import pytest

from leafant.datasets import mapped


@pytest.mark.parametrize("label_column", ["intent", "label"])
def test_clinc_resolves_source_class_names_and_samples_only_in_domain(label_column):
    datasets = pytest.importorskip("datasets")
    names = ["weather", "oos", "balance"]
    source = datasets.Dataset.from_dict(
        {"text": ["What is the weather?", "nonsense", "What is my balance?"], label_column: [0, 1, 2]},
        features=datasets.Features({"text": datasets.Value("string"), label_column: datasets.ClassLabel(names=names)}))
    with patch.object(datasets, "load_dataset", return_value=source) as load:
        rows = mapped("clinc150", "train", limit=2)
    load.assert_called_once_with("clinc/clinc_oos", "plus", split="train")
    assert len(rows) == 2
    assert {row["expected"]["intent"] for row in rows} == {"weather", "balance"}
    assert all(set(row["questions"]["intent"]["criteria"]) == {"weather", "balance"} for row in rows)
    assert all(row["language"] == "en" and row["task"] == "clinc150" for row in rows)
