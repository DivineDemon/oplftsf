"""
Unit tests for dynamic LRU LoRA Adapter Manager and memory calculation.
"""

from pathlib import Path
import pytest
from oplftsf.serve.adapter_manager import AdapterManager


def test_adapter_manager_lru_cache(tmp_path: Path):
    mgr = AdapterManager(max_active_adapters=2, adapter_dir=str(tmp_path))

    # Load adapter 1 and 2
    mgr.load_adapter("adapter-1")
    mgr.load_adapter("adapter-2")

    assert mgr.is_loaded("adapter-1")
    assert mgr.is_loaded("adapter-2")
    assert len(mgr.list_active_adapters()) == 2

    # Hit adapter-1 to make adapter-2 LRU
    mgr.load_adapter("adapter-1")
    assert mgr.cache_hits == 1

    # Load adapter 3 (triggers eviction of adapter-2)
    mgr.load_adapter("adapter-3")
    assert mgr.is_loaded("adapter-1")
    assert mgr.is_loaded("adapter-3")
    assert not mgr.is_loaded("adapter-2")
    assert mgr.total_swaps == 1


def test_memory_savings_calculation():
    mgr = AdapterManager(max_active_adapters=4)
    mgr.load_adapter("adapter-a")
    mgr.load_adapter("adapter-b")
    mgr.load_adapter("adapter-c")

    savings = mgr.calculate_memory_savings(base_model_size_gb=16.0)

    # 3 adapters: shared VRAM = 16 + 3*0.128 = 16.384 GB
    # Duplicated = 3 * 16 = 48 GB
    assert savings["num_active_adapters"] == 3.0
    assert savings["duplicated_vram_gb"] == 48.0
    assert savings["vram_saved_gb"] > 30.0
    assert savings["memory_reduction_pct"] > 60.0
