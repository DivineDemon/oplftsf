"""
Dataset preparation, prompt templating, and validation for QLoRA fine-tuning.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
from oplftsf.config.schema import DatasetConfig


class DatasetPipeline:
    """Handles dataset loading, validation, and template formatting for fine-tuning."""

    def __init__(self, config: DatasetConfig):
        self.config = config

    def format_sample(self, sample: Dict[str, Any]) -> Tuple[str, str]:
        """Formats a single sample into (prompt_text, response_text) according to template_format."""
        inp = sample.get(self.config.input_column, "")
        out = sample.get(self.config.output_column, "")

        if self.config.template_format == "chatml":
            prompt = (
                "<|im_start|>system\nYou are a domain-specific assistant. Process requests accurately.<|im_end|>\n"
                f"<|im_start|>user\n{inp}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            response = f"{out}<|im_end|>"
        elif self.config.template_format == "alpaca":
            prompt = (
                "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{inp}\n\n### Response:\n"
            )
            response = out
        elif self.config.template_format == "json_extraction":
            prompt = (
                "[DOCUMENT EXTRACTION TASK]\n"
                "Extract compliance and key-value fields from the input text into structured JSON format.\n"
                f"Input Document:\n{inp}\n\nExtracted JSON:\n"
            )
            response = out if isinstance(out, str) else json.dumps(out)
        else:
            prompt = str(inp)
            response = str(out)

        return prompt, response

    def load_dataset(self, file_path: str) -> List[Dict[str, str]]:
        """Loads dataset file (JSONL or JSON) and returns formatted prompt-response dictionaries."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file does not exist: {path}")

        raw_samples = []
        if path.suffix in [".jsonl", ".ndjson"]:
            with open(path, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        raw_samples.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        raise ValueError(f"Malformed JSON on line {line_idx + 1} of {path}: {e}")
        elif path.suffix == ".json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    raw_samples = data
                else:
                    raise ValueError(f"JSON dataset at {path} must contain a top-level list of objects.")
        else:
            raise ValueError(f"Unsupported dataset format '{path.suffix}'. Expected .jsonl or .json")

        if self.config.max_samples and self.config.max_samples > 0:
            raw_samples = raw_samples[:self.config.max_samples]

        formatted_records = []
        for idx, sample in enumerate(raw_samples):
            prompt, response = self.format_sample(sample)
            if not prompt or not response:
                continue
            formatted_records.append({
                "prompt": prompt,
                "response": response,
                "full_text": f"{prompt}{response}"
            })

        return formatted_records

    def load_train_eval_split() -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
        """Loads training and evaluation datasets."""
        train_data = self.load_dataset(self.config.train_file)
        eval_data = []
        if self.config.eval_file:
            eval_data = self.load_dataset(self.config.eval_file)
        return train_data, eval_data
