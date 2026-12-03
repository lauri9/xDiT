"""Check CPU result delivery, rank reuse, and cleanup with real Gloo ranks."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.integration.cpu._pool import CpuRankPool

pytestmark = [
    pytest.mark.gloo,
    pytest.mark.skipif(
        os.environ.get("XFUSER_TEST_FRESH_RANKS") == "1",
        reason="these tests check persistent ranks",
    ),
]


@pytest.fixture(scope="module")
def cpu_rank_pool():
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("Gloo distributed support is unavailable")
    pool = CpuRankPool(size=2)
    yield pool
    pool.close()


def _collect(rank, world_size, init_method, results, payload=b""):
    import torch
    import torch.distributed as dist

    from xfuser.core.cache_manager.cache_manager import get_cache_manager
    from xfuser.core.distributed import parallel_state, runtime_state

    assert not dist.is_initialized()
    assert not parallel_state.model_parallel_is_initialized()
    assert runtime_state._RUNTIME is None
    assert not get_cache_manager().cache
    assert torch.nn.GroupNorm is not object
    assert "XDIT_CPU_POOL_TEST" not in os.environ
    assert os.environ["RANK"] == str(rank)
    assert os.environ["WORLD_SIZE"] == str(world_size)
    dist.init_process_group("gloo", rank=rank, world_size=world_size, init_method=init_method)
    value = torch.tensor(rank + 1)
    dist.all_reduce(value)
    results.put(("returned", rank, (os.getpid(), value.item(), payload)))
    # Leave this group open. The pool must destroy it before the next body.


def test_reuse_supports_changing_world_sizes_and_large_results(tmp_path, run_spawned):
    pids = {}
    payload = b"x" * (1024 * 1024)
    for index, size in enumerate((2, 1, 2)):
        returned = run_spawned(
            _collect, f"file://{tmp_path / str(index)}", world_size=size, timeout=60, args=(payload,)
        )
        for status, rank, (pid, total, received) in returned:
            assert status == "returned"
            assert total == size * (size + 1) // 2
            assert received == payload
            assert pids.setdefault(rank, pid) == pid


def _leave_state(rank, world_size, init_method, results):
    import torch
    from unittest.mock import patch

    from xfuser.core.cache_manager.cache_manager import get_cache_manager
    from xfuser.core.distributed import parallel_state, runtime_state

    with patch.object(parallel_state, "set_device"):
        parallel_state.init_distributed_environment(
            backend="gloo",
            distributed_init_method=f"file://{Path(init_method) / 'left-open'}",
            local_rank=rank,
            rank=rank,
            world_size=world_size,
        )
    parallel_state.initialize_model_parallel(backend="gloo")

    runtime_state._RUNTIME = SimpleNamespace(test=True)
    get_cache_manager().register_cache_entry(torch.nn.Linear(1, 1), "attn")
    torch.nn.GroupNorm = object
    os.environ["XDIT_CPU_POOL_TEST"] = "1"
    os.chdir(init_method)
    results.put(("returned", rank, os.getpid()))


def test_cpu_state_is_removed_before_the_next_body(tmp_path, run_spawned):
    ((_, _, before),) = run_spawned(_leave_state, str(tmp_path), world_size=1, timeout=60)
    ((_, _, (after, total, _)),) = run_spawned(_collect, f"file://{tmp_path / 'next'}", world_size=1, timeout=60)
    assert before == after
    assert total == 1


def _fail(rank, world_size, init_method, results, mode):
    if mode == "reported":
        try:
            results.put(("error", rank, "caught worker failure"))
        except RuntimeError:
            pass
        results.put(("returned", rank, "error must not become success"))
    elif mode == "cleanup":
        results.put(("returned", rank, "body passed"))
        raise RuntimeError("cleanup failed after the result")
    elif mode == "duplicate":
        results.put(("returned", rank, None))
        results.put(("returned", rank, None))
    elif mode == "reset":
        from xfuser.core.distributed import parallel_state

        def failed_reset():
            raise RuntimeError("CPU reset failed")

        parallel_state.destroy_model_parallel = failed_reset
        results.put(("returned", rank, None))
    elif mode == "timeout":
        import threading

        Path(init_method).touch()
        threading.Event().wait()
    # With mode "missing", the worker returns without a result.


@pytest.mark.parametrize(
    "mode, message",
    [
        ("reported", "caught worker failure"),
        ("cleanup", "cleanup failed after the result"),
        ("missing", "expected one result per rank"),
        ("duplicate", "expected one result per rank"),
        ("reset", "CPU reset failed"),
        ("timeout", "at the timeout"),
    ],
)
def test_failed_calls_do_not_return_results_and_replace_the_pool(tmp_path, run_spawned, mode, message):
    ((_, _, (before, _, _)),) = run_spawned(_collect, f"file://{tmp_path / 'before'}", world_size=1, timeout=60)
    with pytest.raises(pytest.fail.Exception, match=message):
        run_spawned(_fail, str(tmp_path / "started"), world_size=1, timeout=1, args=(mode,))
    if mode == "timeout":
        assert (tmp_path / "started").exists()
    ((_, _, (after, _, _)),) = run_spawned(_collect, f"file://{tmp_path / 'after'}", world_size=1, timeout=60)
    assert before != after


def _identity(rank, world_size, init_method, results):
    results.put(("returned", rank, os.getpid()))


@pytest.mark.parametrize("use_environment", [False, True], ids=["argument", "environment"])
def test_a_call_can_require_fresh_processes(tmp_path, run_spawned, monkeypatch, use_environment):
    if use_environment:
        monkeypatch.setenv("XFUSER_TEST_FRESH_RANKS", "1")
    pids = []
    for index in range(2):
        ((status, rank, pid),) = run_spawned(
            _identity, str(tmp_path), world_size=1, timeout=60, fresh_ranks=not use_environment
        )
        assert (status, rank) == ("returned", 0)
        pids.append(pid)
    assert pids[0] != pids[1]
