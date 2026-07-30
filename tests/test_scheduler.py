"""
Unit tests for dynamic batching request scheduler.
"""

import asyncio
import pytest
from oplftsf.serve.scheduler import DynamicRequestScheduler


def test_scheduler_queueing_and_batch_dispatch():
    async def _test():
        scheduler = DynamicRequestScheduler(max_batch_size=3, max_wait_ms=50.0)

        fut1 = await scheduler.submit_request("r1", "prompt 1")
        fut2 = await scheduler.submit_request("r2", "prompt 2")

        assert scheduler.queue_depth == 2

        batch = await scheduler.get_next_batch()

        assert len(batch) == 2
        assert batch[0].request_id == "r1"
        assert batch[1].request_id == "r2"
        assert scheduler.queue_depth == 0

        stats = scheduler.get_scheduler_stats()
        assert stats["total_processed_requests"] == 2
        assert stats["total_batches_dispatched"] == 1

    asyncio.run(_test())


def test_scheduler_backpressure():
    async def _test():
        scheduler = DynamicRequestScheduler(max_queue_depth=1)
        await scheduler.submit_request("r1", "p1")

        with pytest.raises(RuntimeError, match="backpressure limit reached"):
            await scheduler.submit_request("r2", "p2")

    asyncio.run(_test())
