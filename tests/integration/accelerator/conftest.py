import os
import shutil
import tempfile
import time
from pathlib import Path

import pytest

import _spawn
from _spawn import close_pool, pool_starts, spawn_accelerator_ranks

_ACCELERATOR_ROOT = Path(__file__).resolve().parent


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    """Give each xdist worker the device lock directory of the session and its index (xdist controller)."""
    config = node.config
    if not hasattr(config, "_xfuser_device_lock_dir"):
        config._xfuser_device_lock_dir = tempfile.mkdtemp(prefix="xfuser-device-locks-")
    node.workerinput["xfuser_device_lock_dir"] = config._xfuser_device_lock_dir


def pytest_configure(config):
    workerinput = getattr(config, "workerinput", None)
    if workerinput is not None and "xfuser_device_lock_dir" in workerinput:
        os.environ[_spawn.DEVICE_LOCK_DIR_ENV] = workerinput["xfuser_device_lock_dir"]
        os.environ[_spawn.WORKER_INDEX_ENV] = workerinput["workerid"].removeprefix("gw")
        os.environ[_spawn.WORKER_COUNT_ENV] = str(workerinput["workercount"])
        # xfuser code in the pytest process gets its device from LOCAL_RANK. Spawned ranks set their own.
        os.environ["LOCAL_RANK"] = str(int(os.environ[_spawn.WORKER_INDEX_ENV]) % _device_count())


def _device_count():
    import torch

    return max(torch.cuda.device_count(), 1)


def pytest_unconfigure(config):
    lock_dir = getattr(config, "_xfuser_device_lock_dir", None)
    if lock_dir is not None:
        shutil.rmtree(lock_dir, ignore_errors=True)


@pytest.fixture(scope="session", autouse=True)
def _home_device():
    """Under xdist, make the home device of the worker current also for module and session fixtures."""
    if _spawn.leasing_enabled():
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_device(_spawn.home_device(torch.cuda.device_count()))


@pytest.fixture(autouse=True)
def _device_lease(request):
    """Under xdist, lease the home device of the worker for a test that uses the device in the pytest process.

    Record the start time, the worker, and the leases of each test in the JUnit properties.
    """
    _spawn.lease_records.clear()
    started = time.time()
    lease = None
    if _spawn.leasing_enabled() and "accelerator_ranks" not in request.fixturenames:
        import torch

        if torch.cuda.is_available():
            lease = _spawn.lease_home_device(torch.cuda.device_count())
            torch.cuda.set_device(lease.__enter__())
    try:
        yield
    finally:
        if lease is not None:
            lease.__exit__(None, None, None)
        properties = request.node.user_properties
        properties.append(("start", f"{started:.3f}"))
        properties.append(("worker", os.environ.get(_spawn.WORKER_INDEX_ENV, "")))
        for devices, waited in _spawn.lease_records:
            properties.append(("lease", f"{','.join(map(str, devices))}:{waited:.3f}"))


@pytest.fixture
def accelerator_ranks(tmp_path):
    """Run a test body on NCCL/RCCL ranks for one multi-GPU test. See ``spawn_accelerator_ranks``."""

    def launch(worker, *, world_size, timeout=600, init_filename="dist-init", args=(), fresh_ranks=False):
        spawn_accelerator_ranks(
            worker,
            tmp_path,
            world_size=world_size,
            timeout=timeout,
            init_filename=init_filename,
            args=args,
            fresh_ranks=fresh_ranks,
        )

    return launch


def pytest_collection_modifyitems(items):
    """Mark device tests in this directory only.

    pytest invokes this hook with the whole session's items. Limiting the marker
    to this tree keeps ``not accelerator`` meaningful when unit tests are collected
    alongside it.
    """
    accelerator = pytest.mark.accelerator
    for item in items:
        path = Path(str(item.path)).resolve()
        if path == _ACCELERATOR_ROOT or _ACCELERATOR_ROOT in path.parents:
            item.add_marker(accelerator)


def pytest_sessionfinish(session):
    """Stop the rank pool. More than 1 start means that a test failed or did not complete."""
    if pool_starts():
        print(f"\nrank pool: started {pool_starts()} time(s)")
    close_pool()
