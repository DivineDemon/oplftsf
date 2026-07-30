"""
Adapter exporter and manifest generator for fine-tuned LoRA checkpoints.
"""

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict


class AdapterExporter:
    """Exports adapter artifacts and creates adapter_metadata.json manifests."""

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_checksum(self, data: str) -> str:
        """Generates SHA-256 hash for adapter integrity verification."""
        return hashlib.sha256(data.encode("utf-8")).hexdigest()[:16]

    def export(
        self,
        adapter_name: str,
        base_model_id: str,
        config_dict: Dict[str, Any],
        train_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Saves adapter metadata manifest and simulated config files if needed."""
        manifest = {
            "adapter_name": adapter_name,
            "base_model_id": base_model_id,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "format": "peft_lora_v1",
            "quantization": {
                "bits": config_dict.get("quantization_bits", 4),
                "type": config_dict.get("quant_type", "nf4"),
                "double_quant": config_dict.get("double_quant", True),
            },
            "lora_hyperparameters": {
                "r": config_dict.get("r", 16),
                "lora_alpha": config_dict.get("lora_alpha", 32),
                "lora_dropout": config_dict.get("lora_dropout", 0.05),
                "target_modules": config_dict.get("target_modules", []),
            },
            "training_metrics": train_metrics,
            "checksum": self.generate_checksum(f"{adapter_name}:{base_model_id}:{time.time()}"),
        }

        # Save metadata manifest
        manifest_path = self.output_dir / "adapter_metadata.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        # Save simulated adapter_config.json if not present
        adapter_config_path = self.output_dir / "adapter_config.json"
        if not adapter_config_path.exists():
            adapter_config = {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "r": config_dict.get("r", 16),
                "lora_alpha": config_dict.get("lora_alpha", 32),
                "target_modules": config_dict.get("target_modules", []),
                "base_model_name_or_path": base_model_id,
            }
            with open(adapter_config_path, "w", encoding="utf-8") as f:
                json.dump(adapter_config, f, indent=2)

        return manifest
