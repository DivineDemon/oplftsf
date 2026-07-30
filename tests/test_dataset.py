"""
Unit tests for dataset pipeline formatting and loading.
"""

import json
from pathlib import Path
import pytest
from oplftsf.config.schema import DatasetConfig
from oplftsf.finetune.dataset import DatasetPipeline


def test_dataset_format_sample():
    cfg = DatasetConfig(train_file="dummy.jsonl", template_format="chatml")
    pipeline = DatasetPipeline(cfg)

    sample = {"prompt": "Hello", "response": "Hi there!"}
    prompt, response = pipeline.format_sample(sample)

    assert "<|im_start|>user\nHello<|im_end|>" in prompt
    assert "Hi there!<|im_end|>" == response


def test_json_extraction_template():
    cfg = DatasetConfig(
        train_file="dummy.jsonl",
        template_format="json_extraction",
        input_column="document_text",
        output_column="extracted_json"
    )
    pipeline = DatasetPipeline(cfg)

    sample = {
        "document_text": "Invoice #101 Amount $500",
        "extracted_json": {"invoice_id": "101", "amount": 500}
    }
    prompt, response = pipeline.format_sample(sample)

    assert "[DOCUMENT EXTRACTION TASK]" in prompt
    assert '"invoice_id": "101"' in response


def test_load_dataset_jsonl(tmp_path: Path):
    data = [
        {"prompt": "q1", "response": "a1"},
        {"prompt": "q2", "response": "a2"},
    ]
    jsonl_file = tmp_path / "sample.jsonl"
    with open(jsonl_file, "w", encoding="utf-8") as f:
        for d in data:
            f.write(json.dumps(d) + "\n")

    cfg = DatasetConfig(train_file=str(jsonl_file))
    pipeline = DatasetPipeline(cfg)
    records = pipeline.load_dataset(str(jsonl_file))

    assert len(records) == 2
    assert "full_text" in records[0]
