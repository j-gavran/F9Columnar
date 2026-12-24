from __future__ import annotations

import logging
import os
from collections.abc import Callable
from functools import partial
from pathlib import Path

from torch.utils.data import DataLoader

from f9columnar.utils.helpers import resolve_ddp_context

_CPU_DIR = Path("/sys/devices/system/cpu")

# the numbers of the caches in `_CPU_DIR / cpu*/cache`
_CORE_CACHE, _LAST_LEVEL_CACHE = 0, 3


def _groups_by_cache(cpus: set[int], cache: int) -> list[set[int]]:
    """Group the CPUs that share a cache. They are all in one group when the system does not tell.

    Example
    -------
    A CPU with 4 cores of two threads each, where every two cores share a last-level cache:

    - `_groups_by_cache(cpus, _LAST_LEVEL_CACHE)` is `[{0, 1, 4, 5}, {2, 3, 6, 7}]`
    - `_groups_by_cache(cpus, _CORE_CACHE)` is `[{0, 4}, {1, 5}, {2, 6}, {3, 7}]`, one group per core
    """
    groups: dict[str, set[int]] = {}
    for cpu in sorted(cpus):
        path = _CPU_DIR / f"cpu{cpu}/cache/index{cache}/shared_cpu_list"
        shared_cpus = path.read_text() if path.exists() else ""
        if shared_cpus not in groups:
            groups[shared_cpus] = set()

        groups[shared_cpus].add(cpu)

    return list(groups.values())


def split_cpus(cpus: set[int], num_workers: int) -> tuple[set[int], set[int]] | None:
    """The CPUs of the first last-level cache, for the main thread, and all others, for the workers.

    A CPU with several of these caches, for example an AMD Ryzen or EPYC, has cores with another cache for the workers.
    `None` if the others are fewer cores than workers.
    """
    main = _groups_by_cache(cpus, _LAST_LEVEL_CACHE)[0]
    workers = cpus - main

    num_cores = len(_groups_by_cache(workers, _CORE_CACHE))
    if num_cores < num_workers:
        # without another cache, fewer workers do not help
        if num_cores > 0:
            logging.warning(
                f"{num_workers} dataloader workers can slow down the training."
                f" Use at most {num_cores} in total, summed over all sources."
            )

        return None

    return main, workers


def _init_worker(cpus: set[int], init_fn: Callable[[int], None] | None, worker_id: int) -> None:
    os.sched_setaffinity(0, cpus)
    if init_fn is not None:
        init_fn(worker_id)


def leave_cache_to_main_thread(dataloaders: list[DataLoader]) -> None:
    """Start the workers of the dataloaders on other CPUs than the main thread, see `split_cpus`.

    A training step launches thousands of short GPU kernels from one Python thread. This thread gets much slower when
    other processes fill the last-level cache of its core, which busy workers do.

    The dataloaders are those that run at the same time. DDP processes share the CPUs of a machine, so their workers
    may use all of them.
    """
    num_workers = sum(dataloader.num_workers for dataloader in dataloaders)
    _, world_size = resolve_ddp_context()

    # macOS cannot tell a process where to run
    if num_workers == 0 or world_size > 1 or not hasattr(os, "sched_setaffinity"):
        return None

    cpus = os.sched_getaffinity(0)
    split = split_cpus(cpus, num_workers)
    if split is None:
        return None

    main, workers = split
    for dataloader in dataloaders:
        dataloader.worker_init_fn = partial(_init_worker, workers, dataloader.worker_init_fn)

    # the main thread moves to its CPUs now, it may leave them again, but stays while they are idle
    os.sched_setaffinity(0, main)
    os.sched_setaffinity(0, cpus)
