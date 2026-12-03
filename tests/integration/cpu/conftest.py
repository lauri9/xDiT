"""Shared harness for tests that spawn one process per distributed rank."""

import pytest

from tests.integration.cpu._pool import CpuRankPool


@pytest.fixture(scope="session")
def cpu_rank_pool():
    """Close the persistent CPU ranks when the session ends."""
    pool = CpuRankPool()
    yield pool
    pool.close()


@pytest.fixture
def run_spawned(cpu_rank_pool, tmp_path, request):
    """Return results after worker bodies and rank-state cleanup pass."""

    def run(worker, init_method, **kwargs):
        if request.node.get_closest_marker("accelerator") is not None:
            kwargs["fresh_ranks"] = True
        return cpu_rank_pool.run(worker, init_method, output_dir=tmp_path, **kwargs)

    return run
