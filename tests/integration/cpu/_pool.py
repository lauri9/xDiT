"""Run CPU workers in persistent ranks with the accelerator pool supervisor.

Results use files, not the supervisor queue. The parent reads them only after
each worker body and the shared distributed-state reset have passed. Tests
that require process exit or first-import state must use the fresh harness.
"""

import os
import pickle
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tests.integration.accelerator._spawn import RankPool
from tests.integration.cpu._processes import run_spawned


class _Results:
    def __init__(self, rank):
        self.rank = rank
        self.values = []
        self.error = None

    def put(self, value, block=True, timeout=None):
        if not isinstance(value, tuple) or len(value) < 2 or value[1] != self.rank:
            self.error = f"invalid result from rank {self.rank}: {value!r}"
            raise ValueError(self.error)
        if value[0] == "error":
            self.error = str(value[2]) if len(value) > 2 else "worker reported an error"
            raise RuntimeError(self.error)
        self.values.append(value)


def _run_worker(rank, world_size, init_method, worker, args, directory):
    import torch

    results = _Results(rank)
    group_norm = torch.nn.GroupNorm
    try:
        worker(rank, world_size, init_method, results, *args)
        if results.error is not None:
            raise RuntimeError(results.error)
        if len(results.values) != 1:
            raise RuntimeError(f"expected one result per rank, rank {rank} sent {len(results.values)}")
        with (Path(directory) / f"rank-{rank}.pickle").open("wb") as output:
            pickle.dump(results.values[0], output, protocol=pickle.HIGHEST_PROTOCOL)
    finally:
        torch.nn.GroupNorm = group_norm
        # Cache keys retain model layers even after the worker body returns.
        cache = sys.modules.get("xfuser.core.cache_manager.cache_manager")
        if cache is not None:
            cache._CACHE_MGR.cache.clear()


class CpuRankPool:
    """Reuse up to eight CPU ranks, the largest world size of the CPU suite.

    Start lazily. Replace all ranks after a worker error, timeout, reset failure,
    or unexpected exit. A larger request replaces the pool with a larger one.
    ``XFUSER_TEST_FRESH_RANKS=1`` and ``fresh_ranks=True`` select fresh workers.
    """

    def __init__(self, size=8):
        if size < 1:
            raise ValueError("pool size must be positive")
        self.size = size
        self._pool = None

    def run(self, worker, init_method, *, world_size, timeout=600, args=(), fresh_ranks=False, output_dir=None):
        if world_size < 1 or timeout <= 0:
            raise ValueError("world_size and timeout must be positive")
        if fresh_ranks or os.environ.get("XFUSER_TEST_FRESH_RANKS") == "1":
            return run_spawned(worker, init_method, world_size=world_size, timeout=timeout, args=args)
        if self._pool is not None and (world_size > self._pool.size or self._pool.exitcodes(range(self._pool.size))):
            self.close(timeout=0)
        try:
            if self._pool is None:
                torch = pytest.importorskip("torch")
                self._pool = RankPool(torch, max(self.size, world_size))
            with TemporaryDirectory(prefix="cpu-ranks-", dir=output_dir) as directory:
                path = Path(directory)
                details = self._pool.run(_run_worker, init_method, world_size, (worker, args, directory), timeout, path)
                if details:
                    pytest.fail("\n".join(details), pytrace=False)
                return [pickle.loads((path / f"rank-{rank}.pickle").read_bytes()) for rank in range(world_size)]
        except BaseException:
            self.close(timeout=0)
            raise

    def close(self, timeout=10):
        if self._pool is not None:
            self._pool.close(timeout)
            self._pool = None
