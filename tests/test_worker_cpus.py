"""The dataloader workers run on CPUs that do not share a last-level cache with the main thread."""

import os
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from f9columnar.pipeline import worker_cpus

# a CPU with two last-level caches: 8 cores of two threads each, core 0 is CPU 0 and CPU 8
FIRST_CACHE, SECOND_CACHE = {0, 1, 2, 3, 8, 9, 10, 11}, {4, 5, 6, 7, 12, 13, 14, 15}
ALL_CPUS = FIRST_CACHE | SECOND_CACHE


@pytest.fixture
def two_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for cpu in ALL_CPUS:
        shared = FIRST_CACHE if cpu in FIRST_CACHE else SECOND_CACHE
        for cache, cpus in ((0, {cpu % 8, cpu % 8 + 8}), (3, shared)):
            path = tmp_path / f"cpu{cpu}" / "cache" / f"index{cache}" / "shared_cpu_list"
            path.parent.mkdir(parents=True)
            path.write_text(",".join(map(str, sorted(cpus))))

    monkeypatch.setattr(worker_cpus, "_CPU_DIR", tmp_path)


@pytest.mark.usefixtures("two_caches")
def test_workers_get_the_other_cache() -> None:
    assert worker_cpus.split_cpus(ALL_CPUS, 4) == (FIRST_CACHE, SECOND_CACHE)
    # a batch system may give the process a part of the CPUs
    assert worker_cpus.split_cpus({2, 3, 4, 5, 12}, 2) == ({2, 3}, {4, 5, 12})


@pytest.mark.usefixtures("two_caches")
@pytest.mark.parametrize(
    ("cpus", "num_workers", "recommended"),
    [(ALL_CPUS, 5, 4), (FIRST_CACHE, 1, None), ({0, 4, 12}, 2, 1)],
    ids=["more_workers_than_cores", "one_cache", "two_threads_of_one_core"],
)
def test_too_few_cores_with_another_cache(
    cpus: set[int], num_workers: int, recommended: int | None, caplog: pytest.LogCaptureFixture
) -> None:
    assert worker_cpus.split_cpus(cpus, num_workers) is None

    if recommended is None:
        assert caplog.text == ""
    else:
        assert f"{num_workers} dataloader workers" in caplog.text
        assert f"at most {recommended} in total" in caplog.text


def test_unknown_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker_cpus, "_CPU_DIR", tmp_path)
    assert worker_cpus.split_cpus(ALL_CPUS, 1) is None


class _AffinityDataset(Dataset):
    """Every item is the first CPU that its worker may use, the number of these CPUs and the seed of the worker."""

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> torch.Tensor:
        cpus = os.sched_getaffinity(0)
        return torch.tensor([min(cpus), len(cpus), torch.initial_seed()])


def _seed_worker(worker_id: int) -> None:
    torch.manual_seed(100 + worker_id)


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="the system cannot tell a process where to run")
def test_only_the_workers_are_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    before = os.sched_getaffinity(0)
    main, workers = {min(before)}, {max(before)}
    monkeypatch.setattr(worker_cpus, "split_cpus", lambda cpus, num_workers: (main, workers))

    dataloader = DataLoader(_AffinityDataset(), batch_size=None, num_workers=2, worker_init_fn=_seed_worker)
    worker_cpus.leave_cache_to_main_thread([dataloader])

    items = [item.tolist() for item in dataloader]
    # the init function of the dataloader still runs
    assert items == [[max(before), 1, 100 + index % 2] for index in range(4)]
    assert os.sched_getaffinity(0) == before
