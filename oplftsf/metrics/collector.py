"""
Prometheus Metrics Collector for MLOps Observability.
Tracks request latencies, adapter cache swaps, GPU memory footprint savings, and queue scheduler metrics.
"""

from typing import Dict, Any
from fastapi.responses import PlainTextResponse


class MetricsCollector:
    """Collects and formats Prometheus metrics for monitoring dashboards."""

    def __init__(self):
        self.request_count = 0
        self.adapter_swaps = 0
        self.latencies = []

    def record_request(self, endpoint: str, status_code: int, duration_seconds: float):
        self.request_count += 1
        self.latencies.append(duration_seconds)
        if len(self.latencies) > 1000:
            self.latencies = self.latencies[-1000:]

    def record_adapter_swap(self):
        self.adapter_swaps += 1

    def generate_metrics_response(
        self,
        memory_savings: Dict[str, float],
        scheduler_stats: Dict[str, Any]
    ) -> PlainTextResponse:
        """Renders metrics in standard Prometheus exposition format."""
        p95_latency = 0.0
        if self.latencies:
            sorted_lat = sorted(self.latencies)
            idx = int(0.95 * len(sorted_lat))
            p95_latency = sorted_lat[min(idx, len(sorted_lat) - 1)]

        lines = [
            "# HELP oplftsf_requests_total Total API requests processed.",
            "# TYPE oplftsf_requests_total counter",
            f"oplftsf_requests_total {self.request_count}",
            "",
            "# HELP oplftsf_adapter_swaps_total Total dynamic adapter swaps performed.",
            "# TYPE oplftsf_adapter_swaps_total counter",
            f"oplftsf_adapter_swaps_total {self.adapter_swaps}",
            "",
            "# HELP oplftsf_request_latency_p95_seconds P95 latency across API requests.",
            "# TYPE oplftsf_request_latency_p95_seconds gauge",
            f"oplftsf_request_latency_p95_seconds {round(p95_latency, 4)}",
            "",
            "# HELP oplftsf_gpu_vram_saved_gb Estimated GPU VRAM saved via adapter sharing.",
            "# TYPE oplftsf_gpu_vram_saved_gb gauge",
            f"oplftsf_gpu_vram_saved_gb {memory_savings.get('vram_saved_gb', 0.0)}",
            "",
            "# HELP oplftsf_memory_reduction_percentage Percentage GPU memory footprint reduction.",
            "# TYPE oplftsf_memory_reduction_percentage gauge",
            f"oplftsf_memory_reduction_percentage {memory_savings.get('memory_reduction_pct', 0.0)}",
            "",
            "# HELP oplftsf_queue_depth Current pending request queue length.",
            "# TYPE oplftsf_queue_depth gauge",
            f"oplftsf_queue_depth {scheduler_stats.get('queue_depth', 0)}",
            "",
            "# HELP oplftsf_gpu_idle_seconds_total Total GPU idle time recorded by scheduler.",
            "# TYPE oplftsf_gpu_idle_seconds_total counter",
            f"oplftsf_gpu_idle_seconds_total {scheduler_stats.get('gpu_idle_seconds', 0.0)}",
        ]

        return PlainTextResponse("\n".join(lines), media_type="text/plain")
