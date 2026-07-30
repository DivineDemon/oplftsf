"""
Unit tests for configuration schema validation and YAML loading/saving.
"""

from pathlib import Path
import pytest
from oplftsf.config.schema import (
    DatasetConfig,
    FineTuningConfig,
    FrameworkConfig,
    ServingConfig,
    load_config_from_yaml,
    save_config_to_yaml,
)


def test_default_config_schema():
    ds_cfg = DatasetConfig(train_file="data/train.jsonl")
    assert ds_cfg.template_format == "chatml"
    assert ds_cfg.input_column == "prompt"

    ft_cfg = FineTuningConfig()
    assert ft_cfg.r == 16
    assert ft_cfg.lora_alpha == 32
    assert ft_cfg.quantization_bits == 4
    assert ft_cfg.quant_type == "nf4"

    srv_cfg = ServingConfig()
    assert srv_cfg.gpu_memory_utilization == 0.90
    assert srv_cfg.max_loras == 8


def test_yaml_load_save(tmp_path: Path):
    cfg = FrameworkConfig(
        dataset=DatasetConfig(train_file="data/train.jsonl"),
        finetune=FineTuningConfig(job_name="test-job", r=32),
        serving=ServingConfig(port=9000)
    )

    yaml_file = tmp_path / "test_config.yaml"
    save_config_to_yaml(cfg, yaml_file)
    assert yaml_file.exists()

    loaded_cfg = load_config_from_yaml(yaml_file)
    assert loaded_cfg.finetune.job_name == "test-job"
    assert loaded_cfg.finetune.r == 32
    assert loaded_cfg.serving.port == 9000
