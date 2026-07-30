"""
End-to-End Quickstart Example for oplftsf.
Demonstrates:
1. Loading dataset & YAML config
2. Fine-tuning LLaMA-3 with QLoRA (4-bit NF4)
3. Exporting adapter metadata manifest
4. Initializing serving engine with dynamic adapter swapper
5. Generating streaming completions
"""

import asyncio
import json
from pathlib import Path

from oplftsf.config.schema import load_config_from_yaml
from oplftsf.finetune.dataset import DatasetPipeline
from oplftsf.finetune.trainer import QLoRATrainer
from oplftsf.finetune.evaluator import ModelEvaluator
from oplftsf.serve.engine import ServingEngine


async def main():
    print("=" * 70)
    print("  ON-PREM LLM FINE-TUNING & SERVING FRAMEWORK (oplftsf) QUICKSTART  ")
    print("=" * 70)

    # 1. Load Configuration
    config_path = Path(__file__).parent.parent / "configs" / "qlora_llama3_8b.yaml"
    cfg = load_config_from_yaml(config_path)
    print(f"\n[1/5] Loaded Configuration from: {config_path}")
    print(f"      Base Model: {cfg.finetune.base_model_id}")
    print(f"      QLoRA Rank: r={cfg.finetune.r}, alpha={cfg.finetune.lora_alpha}")

    # 2. Dataset Pipeline
    dataset_path = Path(__file__).parent.parent / cfg.dataset.train_file
    cfg.dataset.train_file = str(dataset_path)
    pipeline = DatasetPipeline(cfg.dataset)
    train_data = pipeline.load_dataset(str(dataset_path))
    print(f"\n[2/5] Prepared Dataset Pipeline: {len(train_data)} records loaded.")

    # 3. Fine-Tuning Execution
    print("\n[3/5] Executing QLoRA Fine-Tuning Job...")
    trainer = QLoRATrainer(cfg.finetune)
    results = trainer.train(train_data)
    print(f"      Status: {results['status']}")
    print(f"      Final Training Loss: {results['final_loss']}")
    print(f"      Adapter Manifest Output: {results['output_dir']}")

    # 4. Evaluation Harness
    print("\n[4/5] Running Automated Evaluation Harness...")
    evaluator = ModelEvaluator()
    eval_res = evaluator.evaluate_dataset(train_data, lambda p: train_data[0]["response"])
    print(f"      Token F1 Accuracy: {eval_res['token_f1_accuracy'] * 100:.2f}%")
    print(f"      Exact Match Accuracy: {eval_res['exact_match_accuracy'] * 100:.2f}%")
    print(f"      P95 Latency: {eval_res['p95_latency_ms']} ms")

    # 5. Serving & Dynamic Adapter Swapping
    print("\n[5/5] Initializing Serving Engine & Dynamic Adapter Swapper...")
    engine = ServingEngine(cfg.serving)

    completion = await engine.generate_completion(
        prompt="LOGISTICS INVOICE #INV-90214\nVendor: Global Freight Express LLC\nTotal: USD 14,850.00",
        adapter_id=cfg.finetune.job_name
    )

    print("\n  Sample Response from Fine-Tuned Adapter:")
    print(f"  Model: {completion['model']}")
    print(f"  Latency: {completion['metrics']['latency_ms']} ms")
    print(f"  Response:\n{completion['choices'][0]['text']}")

    # Calculate VRAM Footprint Savings
    savings = engine.adapter_manager.calculate_memory_savings()
    print("\n" + "=" * 70)
    print("  PRODUCTION EFFICIENCY METRICS  ")
    print(f"  * Shared VRAM Footprint: {savings['shared_vram_gb']} GB")
    print(f"  * Duplicated VRAM Requirement: {savings['duplicated_vram_gb']} GB")
    print(f"  * VRAM Saved: {savings['vram_saved_gb']} GB ({savings['memory_reduction_pct']}% reduction)")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
