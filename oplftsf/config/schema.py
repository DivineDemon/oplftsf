"""
Standardized Pydantic schemas and configuration loaders for oplftsf.
"""

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
import yaml
from pydantic import BaseModel, Field, field_validator


class DatasetConfig(BaseModel):
    """Dataset specification for fine-tuning and evaluation."""

    train_file: str = Field(..., description="Path to training dataset (.jsonl or .csv)")
    eval_file: Optional[str] = Field(None, description="Path to evaluation dataset (.jsonl or .csv)")
    template_format: Literal["chatml", "alpaca", "json_extraction"] = Field(
        default="chatml",
        description="Prompt template format for instruction tuning"
    )
    input_column: str = Field(default="prompt", description="Column name for instruction/input text")
    output_column: str = Field(default="response", description="Column name for target response text")
    max_samples: Optional[int] = Field(None, description="Optional cap on sample count for rapid testing")


class FineTuningConfig(BaseModel):
    """QLoRA fine-tuning hyperparameters and pipeline configuration."""

    job_name: str = Field(default="llama3-qlora-job", description="Unique name for the fine-tuning job")
    base_model_id: str = Field(
        default="meta-llama/Meta-Llama-3-8B-Instruct",
        description="HuggingFace model ID or local path to base model"
    )
    output_dir: str = Field(default="./checkpoints", description="Directory to save adapter checkpoints")

    # QLoRA / PEFT Parameters
    r: int = Field(default=16, description="LoRA rank dimension")
    lora_alpha: int = Field(default=32, description="LoRA alpha scaling factor")
    lora_dropout: float = Field(default=0.05, description="LoRA dropout rate")
    target_modules: List[str] = Field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        description="Target attention and MLP module projections to apply LoRA"
    )
    quantization_bits: Literal[4, 8] = Field(default=4, description="Quantization bit depth (4-bit NF4 or 8-bit)")
    quant_type: Literal["nf4", "fp4"] = Field(default="nf4", description="4-bit quantization data type")
    double_quant: bool = Field(default=True, description="Enable nested/double quantization for extra memory savings")

    # Training Hyperparameters
    num_train_epochs: float = Field(default=3.0, description="Total training epochs")
    per_device_train_batch_size: int = Field(default=4, description="Batch size per GPU device")
    gradient_accumulation_steps: int = Field(default=4, description="Gradient accumulation steps")
    learning_rate: float = Field(default=2e-4, description="Initial learning rate")
    lr_scheduler_type: str = Field(default="cosine", description="Learning rate scheduler strategy")
    warmup_ratio: float = Field(default=0.03, description="Warmup steps ratio")
    max_seq_length: int = Field(default=2048, description="Maximum sequence length")
    logging_steps: int = Field(default=10, description="Interval for logging loss")
    save_steps: int = Field(default=100, description="Interval for saving checkpoints")


class ServingConfig(BaseModel):
    """vLLM and dynamic adapter serving configuration."""

    base_model_path: str = Field(
        default="meta-llama/Meta-Llama-3-8B-Instruct",
        description="Path or HF repo for shared base model"
    )
    adapter_dir: str = Field(
        default="./checkpoints",
        description="Directory containing registered LoRA adapters"
    )
    host: str = Field(default="0.0.0.0", description="API server bind host")
    port: int = Field(default=8000, description="API server bind port")

    # vLLM Engine & Memory Optimizations
    gpu_memory_utilization: float = Field(
        default=0.90,
        description="Fraction of GPU memory reserved for model weights and KV cache"
    )
    max_model_len: int = Field(default=4096, description="Maximum context length for serving")
    max_num_seqs: int = Field(default=256, description="Maximum concurrent sequences in vLLM engine")
    max_loras: int = Field(default=8, description="Maximum active LoRA adapters held concurrently in GPU memory")
    max_lora_rank: int = Field(default=32, description="Maximum LoRA rank supported across active adapters")
    adapter_cache_capacity_mb: int = Field(
        default=2048,
        description="LRU memory cache size limit for dynamically swapping LoRA adapters"
    )

    # Concurrency & Scheduling
    enable_dynamic_batching: bool = Field(
        default=True,
        description="Enable queue-depth aware dynamic batching scheduler"
    )
    max_queue_depth: int = Field(
        default=1000,
        description="Maximum request queue depth before backpressure"
    )


class FrameworkConfig(BaseModel):
    """Complete system configuration root."""

    dataset: DatasetConfig
    finetune: FineTuningConfig
    serving: ServingConfig


def load_config_from_yaml(path: str | Path) -> FrameworkConfig:
    """Load and validate FrameworkConfig from a YAML file."""
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Configuration file not found at: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    return FrameworkConfig.model_validate(data)


def save_config_to_yaml(config: FrameworkConfig, path: str | Path) -> None:
    """Save FrameworkConfig to a YAML file."""
    yaml_path = Path(path)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config.model_dump(), f, default_flow_style=False, sort_keys=False)
