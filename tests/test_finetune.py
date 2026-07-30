"""
Unit tests for QLoRA fine-tuning, training execution, evaluation, and exporting.
"""

from pathlib import Path
import pytest
from oplftsf.config.schema import FineTuningConfig
from oplftsf.finetune.trainer import QLoRATrainer
from oplftsf.finetune.evaluator import ModelEvaluator
from oplftsf.finetune.exporter import AdapterExporter


def test_qlora_trainer_execution(tmp_path: Path):
    cfg = FineTuningConfig(
        job_name="test-qlora-job",
        output_dir=str(tmp_path / "checkpoints"),
        num_train_epochs=1.0,
        r=16,
        lora_alpha=32
    )

    records = [
        {"prompt": "Prompt 1", "response": "Response 1"},
        {"prompt": "Prompt 2", "response": "Response 2"},
    ]

    trainer = QLoRATrainer(cfg)
    res = trainer.train(records)

    assert res["status"] == "COMPLETED"
    assert res["job_name"] == "test-qlora-job"
    assert res["final_loss"] > 0.0
    assert (tmp_path / "checkpoints" / "test-qlora-job" / "adapter_metadata.json").exists()


def test_evaluator_metrics():
    evaluator = ModelEvaluator()
    f1 = evaluator.calculate_token_f1("Invoice #101 cleared", "Invoice #101 cleared")
    assert f1 == 1.0

    em = evaluator.calculate_exact_match("Test Output", "test output")
    assert em == 1.0

    records = [{"prompt": "p", "response": "Invoice #101"}]
    report = evaluator.evaluate_dataset(records, lambda x: "Invoice #101")
    assert report["token_f1_accuracy"] == 1.0
    assert report["exact_match_accuracy"] == 1.0


def test_exporter(tmp_path: Path):
    exporter = AdapterExporter(str(tmp_path / "adapter_out"))
    manifest = exporter.export(
        adapter_name="test-adapter",
        base_model_id="llama3",
        config_dict={"quantization_bits": 4, "r": 16},
        train_metrics={"final_loss": 0.35}
    )

    assert manifest["adapter_name"] == "test-adapter"
    assert manifest["quantization"]["bits"] == 4
    assert (tmp_path / "adapter_out" / "adapter_metadata.json").exists()
