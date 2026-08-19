"""test_memory.py - memory 模块单元测试

覆盖：
1. resolve_max_workers 环境变量覆盖与内存动态限流
2. 内存查询失败时的保守回退
3. estimate_worker_peak_mb 量级估算
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.memory import (
    resolve_max_workers,
    estimate_worker_peak_mb,
)


class TestResolveMaxWorkers:
    """并发数解析：环境变量优先，其次动态内存限流"""

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("DACHUANG_MAX_WORKERS", "2")
        assert resolve_max_workers(cap=8) == 2

    def test_env_override_not_capped_by_cap(self, monkeypatch):
        # 显式环境变量不受 cap 限制（用户明确指定）
        monkeypatch.setenv("DACHUANG_MAX_WORKERS", "16")
        assert resolve_max_workers(cap=4) == 16

    def test_env_invalid_falls_back(self, monkeypatch):
        monkeypatch.setenv("DACHUANG_MAX_WORKERS", "abc")
        monkeypatch.setattr("utils.memory.available_memory_mb", lambda: 999999)
        assert resolve_max_workers(cap=4) == 4

    def test_env_negative_falls_back(self, monkeypatch):
        monkeypatch.setenv("DACHUANG_MAX_WORKERS", "-3")
        monkeypatch.setattr("utils.memory.available_memory_mb", lambda: 999999)
        assert resolve_max_workers(cap=4) == 4

    def test_cap_applied_when_memory_plenty(self, monkeypatch):
        monkeypatch.delenv("DACHUANG_MAX_WORKERS", raising=False)
        monkeypatch.setattr("utils.memory.available_memory_mb", lambda: 64 * 1024)  # 64GB
        assert resolve_max_workers(cap=4) == 4

    def test_low_memory_reduces_workers(self, monkeypatch):
        # budget = 1200*0.75 - 512 = 388MB，不足一个 worker → 回退到 1
        monkeypatch.delenv("DACHUANG_MAX_WORKERS", raising=False)
        monkeypatch.setattr("utils.memory.available_memory_mb", lambda: 1200)
        assert resolve_max_workers(cap=4) == 1

    def test_memory_query_failure_fallback(self, monkeypatch):
        monkeypatch.delenv("DACHUANG_MAX_WORKERS", raising=False)
        monkeypatch.setattr("utils.memory.available_memory_mb", lambda: -1)
        assert resolve_max_workers(cap=4) == 4

    def test_worker_memory_env(self, monkeypatch):
        # 更小的单 worker 估算值允许更高并发（受 cap 限制）
        monkeypatch.delenv("DACHUANG_MAX_WORKERS", raising=False)
        monkeypatch.setenv("DACHUANG_WORKER_MEMORY_MB", "512")
        monkeypatch.setattr("utils.memory.available_memory_mb", lambda: 6000)
        assert resolve_max_workers(cap=4) == 4


class TestEstimateWorkerPeakMb:
    """按数据量估算 worker 峰值内存"""

    def test_default_grid(self):
        est = estimate_worker_peak_mb(n_times=1)
        assert est >= 1

    def test_more_times_more_memory(self):
        a = estimate_worker_peak_mb(n_times=1)
        b = estimate_worker_peak_mb(n_times=10)
        assert b >= a

    def test_never_zero(self):
        assert estimate_worker_peak_mb(n_times=0) >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])