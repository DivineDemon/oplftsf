"""
Dynamic Request Scheduler and Queue Depth Manager.
Implements adaptive request batching, queue length tracking, and backpressure control
to minimize GPU idle time and maximize inference throughput.
"""

import asyncio
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional


@dataclass
class InferenceRequest:
    """Represents a queued inference request."""

    request_id: str
    prompt: str
    adapter_id: Optional[str] = None
    max_tokens: int = 128
    temperature: float = 0.7
    created_at: float = field(default_factory=time.time)
    future: asyncio.Future = field(default_factory=asyncio.Future)


class DynamicRequestScheduler:
    """
    Dynamic Batching & Request Queuing Scheduler.
    Batches incoming requests dynamically based on queue depth and target latency SLAs.
    """

    def __init__(
        self,
        max_batch_size: int = 32,
        max_wait_ms: float = 20.0,
        max_queue_depth: int = 1000
    ):
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.max_queue_depth = max_queue_depth
        self._queue: asyncio.Queue[InferenceRequest] = asyncio.Queue(maxsize=max_queue_depth)

        # Performance & Scheduler Statistics
        self.total_processed_requests = 0
        self.total_batches_dispatched = 0
        self.total_queue_wait_seconds = 0.0
        self.gpu_active_seconds = 0.0
        self.gpu_idle_seconds = 0.0
        self._last_dispatch_time = time.time()

    @property
    def queue_depth(self) -> int:
        """Current number of pending requests in queue."""
        return self._queue.qsize()

    async def submit_request(
        self,
        request_id: str,
        prompt: str,
        adapter_id: Optional[str] = None,
        max_tokens: int = 128,
        temperature: float = 0.7
    ) -> asyncio.Future:
        """Enqueues an incoming request and returns a Future for result retrieval."""
        if self._queue.full():
            raise RuntimeError(f"Request queue backpressure limit reached ({self.max_queue_depth} pending requests).")

        req = InferenceRequest(
            request_id=request_id,
            prompt=prompt,
            adapter_id=adapter_id,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        await self._queue.put(req)
        return req.future

    async def get_next_batch(self) -> List[InferenceRequest]:
        """
        Gathers a dynamic batch of requests from the queue.
        Waits up to max_wait_ms or until max_batch_size requests are collected.
        """
        now = time.time()
        idle_duration = now - self._last_dispatch_time
        self.gpu_idle_seconds += max(0.0, idle_duration)

        first_req = await self._queue.get()
        batch = [first_req]

        deadline = time.time() + (self.max_wait_ms / 1000.0)

        while len(batch) < self.max_batch_size:
            time_left = deadline - time.time()
            if time_left <= 0:
                break
            try:
                req = await asyncio.wait_for(self._queue.get(), timeout=time_left)
                batch.append(req)
            except asyncio.TimeoutError:
                break

        self.total_batches_dispatched += 1
        self.total_processed_requests += len(batch)
        self._last_dispatch_time = time.time()

        for req in batch:
            self.total_queue_wait_seconds += (self._last_dispatch_time - req.created_at)

        return batch

    def get_scheduler_stats(self) -> Dict[str, Any]:
        """Returns scheduler operational metrics and idle time efficiency metrics."""
        avg_batch_size = (
            self.total_processed_requests / max(1, self.total_batches_dispatched)
        )
        avg_wait_ms = (
            (self.total_queue_wait_seconds / max(1, self.total_processed_requests)) * 1000.0
        )

        return {
            "queue_depth": self.queue_depth,
            "total_processed_requests": self.total_processed_requests,
            "total_batches_dispatched": self.total_batches_dispatched,
            "average_batch_size": round(avg_batch_size, 2),
            "average_queue_wait_ms": round(avg_wait_ms, 2),
            "gpu_idle_seconds": round(self.gpu_idle_seconds, 3),
        }
