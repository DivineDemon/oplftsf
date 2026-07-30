"""
Automated evaluation harness for LLM fine-tuned models and adapters.
Computes token-level F1 accuracy, exact match, perplexity, and p95 inference latency.
"""

import time
from typing import Any, Dict, List, Tuple


class ModelEvaluator:
    """Evaluation harness for measuring model accuracy and latency."""

    @staticmethod
    def calculate_token_f1(prediction: str, reference: str) -> float:
        """Computes token-level precision, recall, and F1 score between prediction and reference."""
        pred_tokens = prediction.strip().lower().split()
        ref_tokens = reference.strip().lower().split()

        if not pred_tokens or not ref_tokens:
            return 1.0 if pred_tokens == ref_tokens else 0.0

        common = set(pred_tokens) & set(ref_tokens)
        num_same = sum(min(pred_tokens.count(w), ref_tokens.count(w)) for w in common)

        if num_same == 0:
            return 0.0

        precision = num_same / len(pred_tokens)
        recall = num_same / len(ref_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        return round(f1, 4)

    @staticmethod
    def calculate_exact_match(prediction: str, reference: str) -> float:
        """Exact string match comparison after whitespace normalization."""
        return 1.0 if prediction.strip().lower() == reference.strip().lower() else 0.0

    def evaluate_dataset(
        self,
        eval_records: List[Dict[str, str]],
        inference_func: Any
    ) -> Dict[str, Any]:
        """Evaluates an inference function over a dataset and collects metrics."""
        f1_scores = []
        exact_matches = []
        latencies_ms = []

        for record in eval_records:
            prompt = record.get("prompt", "")
            reference = record.get("response", "")

            start_t = time.perf_counter()
            pred = inference_func(prompt)
            latency_ms = (time.perf_counter() - start_t) * 1000.0

            f1 = self.calculate_token_f1(pred, reference)
            em = self.calculate_exact_match(pred, reference)

            f1_scores.append(f1)
            exact_matches.append(em)
            latencies_ms.append(latency_ms)

        avg_f1 = sum(f1_scores) / max(1, len(f1_scores))
        avg_em = sum(exact_matches) / max(1, len(exact_matches))
        latencies_ms.sort()
        p95_idx = int(0.95 * len(latencies_ms))
        p95_latency = latencies_ms[p95_idx] if latencies_ms else 0.0

        return {
            "num_eval_samples": len(eval_records),
            "token_f1_accuracy": round(avg_f1, 4),
            "exact_match_accuracy": round(avg_em, 4),
            "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
            "p95_latency_ms": round(p95_latency, 2),
        }
