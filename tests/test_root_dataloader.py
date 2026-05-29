import os
import re

import awkward as ak
import pytest
from f9columnar.ak_collate_fn import CollateConfig
from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.processors_collection import ProcessorsCollection, decorate_branches
from f9columnar.root_dataloader import (
    PartitionedRootConfig,
    PartitionedRootLoaderIterator,
    RootLoaderIterator,
    UprootIteratorsDfMaker,
    get_root_dataloader,
)
from f9columnar.run import ColumnarEventLoop

from tests.conftest import FileDataset, test_data_dir


def _filter_pt_branches(name: str) -> bool:
    return name in ["el_pt", "mu_pt", "jet_pt"]


@pytest.mark.parametrize("step_size", [2**10, 2**12])
@pytest.mark.parametrize("num_workers", [0, 1, -1])
def test_get_root_dataloader(step_size: int, num_workers: int, simple_ntuples: FileDataset) -> None:
    cpu = os.cpu_count()
    if num_workers == -1 and (cpu is not None and cpu <= 1):
        pytest.skip("Requires more than 1 CPU core.")

    result = get_root_dataloader(
        simple_ntuples.name,
        files=simple_ntuples.files,
        key=simple_ntuples.key,
        step_size=step_size,
        num_workers=num_workers,
        processors=None,
        filter_name=_filter_pt_branches,
    )
    assert result is not None
    dl, total, _ = result

    assert total == simple_ntuples.total_events

    total_dl = 0
    for batch in dl:
        arrays, _ = batch
        total_dl += len(arrays)

    assert total == total_dl


@decorate_branches("el_pt", "mu_pt", "jet_pt")
class DummyPtProcessor(Processor):
    el_pt: ak.Array
    mu_pt: ak.Array
    jet_pt: ak.Array

    def __init__(self, total_events: int | None = None) -> None:
        super().__init__(name="ptDummyProcessor")
        self.total_events = total_events
        self.count_events = 0

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        assert len(set(arrays.fields) - {self.el_pt, self.mu_pt, self.jet_pt}) == 0

        self.count_events += len(arrays)

        return {"arrays": arrays}

    def finalize(self) -> None:
        if self.total_events is not None:
            assert self.count_events == self.total_events


@pytest.mark.parametrize("step_size", [2**10, 2**12])
@pytest.mark.parametrize("num_workers", [1, -1])
def test_root_dataloader_pipeline(step_size: int, num_workers: int, simple_ntuples: FileDataset) -> None:
    cpu = os.cpu_count()
    if num_workers == -1 and (cpu is not None and cpu <= 1):
        pytest.skip("Requires more than 1 CPU core.")

    analysis_collection = ProcessorsCollection("analysisCollection")

    analysis_collection += DummyPtProcessor(simple_ntuples.total_events // 2 if num_workers == 1 else None)

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output"),
    )
    analysis_graph.chain()

    analysis_graph.draw(file_path="tests/data/graph.pdf")

    data_only, mc_only = False, False

    data_files, mc_files = [], []
    for i, f in enumerate(simple_ntuples.files):
        if i % 2 == 0:
            data_files.append(f)
        else:
            mc_files.append(f)

    data_datasets = [RootPhysicsDataset(name=simple_ntuples.name + "_data", root_files=data_files, is_data=True)]
    mc_datasets = [RootPhysicsDataset(name=simple_ntuples.name + "_mc", root_files=mc_files, is_data=False)]

    dataloader_config = {
        "step_size": step_size,
        "key": simple_ntuples.key,
        "num_workers": num_workers,
        "filter_name": analysis_collection.get_branch_name_filter(),
    }

    for root_dataset in data_datasets:
        root_dataset.setup_dataloader(**dataloader_config)
        root_dataset.init_dataloader(processors=analysis_graph)

    for root_dataset in mc_datasets:
        root_dataset.setup_dataloader(**dataloader_config)
        root_dataset.init_dataloader(processors=analysis_graph)

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets,
        data_datasets=data_datasets,
        postprocessors_graph=None,
        fit_postprocessors=False,
        cut_flow=False,
        save_path=test_data_dir,
    )
    event_loop.run(data_only=data_only, mc_only=mc_only)


def _split_files_for_partitions(files: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    partitions = {
        "small": [r"part[01]\."],
        "big": [r"part[2-9]\."],
    }
    return sorted(files), partitions


def _make_partitioned_worker_df(simple_ntuples: FileDataset, partitions: dict[str, list[str]], step_size: int = 2**12):
    ordered_files, _ = _split_files_for_partitions(simple_ntuples.files)
    df_maker = UprootIteratorsDfMaker(
        name=simple_ntuples.name,
        files=ordered_files,
        key=simple_ntuples.key,
        step_size=step_size,
        num_workers=1,
        step_size_split=True,
        partitions=partitions,
    )
    return df_maker.make()


def test_partitions_column_and_filtering(simple_ntuples: FileDataset) -> None:
    ordered_files, partitions = _split_files_for_partitions(simple_ntuples.files)

    df_maker = UprootIteratorsDfMaker(
        name=simple_ntuples.name,
        files=ordered_files,
        key=simple_ntuples.key,
        step_size=2**12,
        num_workers=1,
        step_size_split=True,
        partitions=partitions,
    )
    worker_df = df_maker.make()

    assert "partition" in worker_df.columns
    assert set(worker_df["partition"].unique()) == {"small", "big"}

    for partition_name, patterns in partitions.items():
        partition_files = worker_df[worker_df["partition"] == partition_name]["file"].unique()
        for f in partition_files:
            basename = os.path.basename(f.rsplit(":", 1)[0])
            assert any(re.search(p, basename) for p in patterns)


def test_partitions_returns_none_when_all_filtered(simple_ntuples: FileDataset) -> None:
    dl_return = get_root_dataloader(
        simple_ntuples.name,
        files=simple_ntuples.files,
        key=simple_ntuples.key,
        step_size=2**12,
        num_workers=1,
        filter_name=_filter_pt_branches,
        partitioned_config=PartitionedRootConfig(partitions={"no_match": [r"THIS_WONT_MATCH_ANYTHING"]}),
        collate_config=CollateConfig(modalities={"events": ["run_number"]}),
    )

    assert dl_return is None


def test_partitioned_iterator_min_size(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    partition_row_counts = worker_df["partition"].value_counts().to_dict()
    min_rows = min(partition_row_counts.values())

    it = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="min_size",
            shuffle_partitions=False,
        ),
        filter_name=_filter_pt_branches,
    )

    batches_yielded = 0
    for arrays, reports in it:
        batches_yielded += 1
        assert isinstance(reports, dict)
        assert set(reports.keys()) == set(partitions.keys())

    assert batches_yielded == min_rows


def test_partitioned_iterator_max_size(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    partition_row_counts = worker_df["partition"].value_counts().to_dict()
    max_rows = max(partition_row_counts.values())
    min_rows = min(partition_row_counts.values())

    it = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
        ),
        filter_name=_filter_pt_branches,
    )

    batch_partition_counts: list[int] = []
    for _, reports in it:
        batch_partition_counts.append(len(reports))

    assert len(batch_partition_counts) == max_rows
    assert max(batch_partition_counts) == len(partitions)
    assert min(batch_partition_counts) >= 1
    assert sum(batch_partition_counts) == sum(partition_row_counts.values())
    assert min_rows < max_rows


def test_partitioned_iterator_max_size_cycle(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    partition_row_counts = worker_df["partition"].value_counts().to_dict()
    max_rows = max(partition_row_counts.values())

    it = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="max_size_cycle",
            shuffle_partitions=False,
        ),
        filter_name=_filter_pt_branches,
    )

    batches_yielded = 0
    for _, reports in it:
        batches_yielded += 1
        assert isinstance(reports, dict)
        assert set(reports.keys()) == set(partitions.keys())

    assert batches_yielded == max_rows


def test_partitioned_iterator_event_counts_min_size(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    per_partition_events = worker_df.groupby("partition")["step_size"].apply(list).to_dict()
    min_rows = min(len(v) for v in per_partition_events.values())
    expected_total = sum(sum(events[:min_rows]) for events in per_partition_events.values())

    it = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="min_size",
            shuffle_partitions=False,
        ),
        filter_name=_filter_pt_branches,
    )

    total_events = sum(len(arrays) for arrays, _ in it)
    assert total_events == expected_total


def test_partitioned_iterator_event_counts_max_size(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    expected_total = int(worker_df["step_size"].sum())

    it = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
        ),
        filter_name=_filter_pt_branches,
    )

    total_events = sum(len(arrays) for arrays, _ in it)
    assert total_events == expected_total


def test_partitioned_iterator_event_counts_max_size_cycle(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    per_partition_events = worker_df.groupby("partition")["step_size"].apply(list).to_dict()
    max_rows = max(len(v) for v in per_partition_events.values())
    expected_total = 0
    for events in per_partition_events.values():
        n = len(events)
        for k in range(max_rows):
            expected_total += events[k % n]

    it = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="max_size_cycle",
            shuffle_partitions=False,
        ),
        filter_name=_filter_pt_branches,
    )

    total_events = sum(len(arrays) for arrays, _ in it)
    assert total_events == expected_total


def test_partitioned_iterator_concatenates_arrays(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions, step_size=2**10)

    it = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="min_size",
            shuffle_partitions=False,
        ),
        filter_name=_filter_pt_branches,
    )

    arrays, reports = next(it)

    assert isinstance(reports, dict)
    assert set(reports.keys()) == set(partitions.keys())
    assert len(arrays) == sum(r["stop"] - r["start"] for r in reports.values())


def test_partitioned_iterator_reshuffles_rows_across_epochs(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    observed_first_row_files: set[tuple[str, ...]] = set()
    for _ in range(10):
        it = PartitionedRootLoaderIterator(
            name=simple_ntuples.name,
            iterators_df=worker_df,
            partitioned_config=PartitionedRootConfig(
                partitions=partitions,
                partition_mode="min_size",
                shuffle_partitions=True,
            ),
            filter_name=_filter_pt_branches,
        )
        _, reports = next(it)
        observed_first_row_files.add(tuple(reports[p]["file"] for p in sorted(reports)))  # type: ignore[call-overload, index, type-var]

    assert len(observed_first_row_files) > 1


def test_partitioned_iterator_partition_batch_size(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    partition_batch_size = 1000
    expected_total = int(worker_df["step_size"].sum())

    it = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
            partition_batch_size=partition_batch_size,
        ),
        filter_name=_filter_pt_branches,
    )

    total_events = 0
    batch_sizes: list[int] = []
    for arrays, _ in it:
        batch_sizes.append(len(arrays))
        total_events += len(arrays)

    assert total_events == expected_total
    assert all(b == partition_batch_size for b in batch_sizes[:-1])
    assert batch_sizes[-1] <= partition_batch_size


def test_partitioned_iterator_shuffle_batch_partitions(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    it_no_shuffle = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="min_size",
            shuffle_partitions=False,
            partition_batch_size=2048,
            shuffle_batch_partitions=False,
        ),
        filter_name=_filter_pt_branches,
    )
    arrays_no_shuffle, _ = next(it_no_shuffle)

    collisions = 0
    trials = 5
    for _ in range(trials):
        it_shuffle = PartitionedRootLoaderIterator(
            name=simple_ntuples.name,
            iterators_df=worker_df,
            partitioned_config=PartitionedRootConfig(
                partitions=partitions,
                partition_mode="min_size",
                shuffle_partitions=False,
                partition_batch_size=2048,
                shuffle_batch_partitions=True,
            ),
            filter_name=_filter_pt_branches,
        )
        arrays_shuffle, _ = next(it_shuffle)

        no_shuffle_first_pts = ak.to_numpy(ak.fill_none(ak.firsts(arrays_no_shuffle["jet_pt"]), 0.0))
        shuffle_first_pts = ak.to_numpy(ak.fill_none(ak.firsts(arrays_shuffle["jet_pt"]), 0.0))

        if no_shuffle_first_pts.shape == shuffle_first_pts.shape and (no_shuffle_first_pts == shuffle_first_pts).all():
            collisions += 1

    assert collisions < trials


def test_partitioned_iterator_partition_drop_last_batch(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    partition_batch_size = 3000
    total_events = int(worker_df["step_size"].sum())
    expected_full_batches = total_events // partition_batch_size

    it_keep = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
            partition_batch_size=partition_batch_size,
            partition_drop_last_batch=False,
        ),
        filter_name=_filter_pt_branches,
    )
    keep_batch_sizes = [len(arrays) for arrays, _ in it_keep]

    it_drop = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
            partition_batch_size=partition_batch_size,
            partition_drop_last_batch=True,
        ),
        filter_name=_filter_pt_branches,
    )
    drop_batch_sizes = [len(arrays) for arrays, _ in it_drop]

    assert total_events % partition_batch_size != 0
    assert len(drop_batch_sizes) == expected_full_batches
    assert all(b == partition_batch_size for b in drop_batch_sizes)
    assert len(keep_batch_sizes) == expected_full_batches + 1
    assert keep_batch_sizes[-1] < partition_batch_size


def test_partitioned_iterator_partition_batch_size_reports(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    it = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="min_size",
            shuffle_partitions=False,
            partition_batch_size=512,
        ),
        filter_name=_filter_pt_branches,
    )

    _, reports = next(it)
    assert isinstance(reports, dict)
    assert set(reports.keys()) == set(partitions.keys())


def test_partitioned_iterator_no_shuffle_keeps_order(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    it = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="max_size_cycle",
            shuffle_partitions=False,
        ),
        filter_name=_filter_pt_branches,
    )

    orders: list[tuple[str, ...]] = []
    for _ in range(3):
        _, reports = next(it)
        orders.append(tuple(reports.keys()))  # type: ignore[union-attr]

    assert len(set(orders)) == 1


# ---------------------------------------------------------------------------
# Regression tests for bug-hunt fixes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_step_size", [0, -1])
def test_get_root_dataloader_rejects_non_positive_step_size(simple_ntuples: FileDataset, bad_step_size: int) -> None:
    # step_size<=0 previously slipped through and produced an empty dataset (negative)
    # or a range() crash (zero) inside the worker. It must fail loudly up front.
    with pytest.raises(ValueError, match="step_size must be a positive integer"):
        get_root_dataloader(
            simple_ntuples.name,
            files=simple_ntuples.files,
            key=simple_ntuples.key,
            step_size=bad_step_size,
            num_workers=0,
            filter_name=_filter_pt_branches,
        )


def test_resolve_partitions_empty_files_does_not_crash() -> None:
    # int partitions + empty files used to raise an opaque np.array_split ValueError.
    assert PartitionedRootConfig(partitions=3).resolve_partitions([]) == {}
    assert PartitionedRootConfig(partitions=None).resolve_partitions([]) == {}


def test_get_root_dataloader_does_not_mutate_dataloader_kwargs(simple_ntuples: FileDataset) -> None:
    dataloader_kwargs = {"persistent_workers": True, "prefetch_factor": 2}
    original = dict(dataloader_kwargs)

    result = get_root_dataloader(
        simple_ntuples.name,
        files=simple_ntuples.files,
        key=simple_ntuples.key,
        step_size=2**12,
        num_workers=1,
        filter_name=_filter_pt_branches,
        dataloader_kwargs=dataloader_kwargs,
    )
    assert result is not None

    # the function must not inject worker_init_fn / pop keys on the caller's dict
    assert dataloader_kwargs == original


def test_root_iterator_raises_stop_iteration_after_exhaustion(simple_ntuples: FileDataset) -> None:
    df_maker = UprootIteratorsDfMaker(
        name=simple_ntuples.name,
        files=simple_ntuples.files,
        key=simple_ntuples.key,
        step_size=2**12,
        num_workers=1,
    )
    worker_df = df_maker.make()
    worker_df = worker_df[worker_df["worker_id"] == 0].reset_index(drop=True)

    it = RootLoaderIterator(simple_ntuples.name, worker_df, filter_name=_filter_pt_branches)

    consumed = list(it)
    assert len(consumed) > 0

    # an exhausted iterator must keep raising StopIteration (not IndexError)
    for _ in range(3):
        with pytest.raises(StopIteration):
            next(it)


def test_partitioned_shuffle_is_deterministic_with_seed(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    def _first_files(seed: int) -> tuple[str, ...]:
        it = PartitionedRootLoaderIterator(
            name=simple_ntuples.name,
            iterators_df=worker_df,
            partitioned_config=PartitionedRootConfig(
                partitions=partitions,
                partition_mode="min_size",
                shuffle_partitions=True,
            ),
            filter_name=_filter_pt_branches,
            shuffle_seed=seed,
        )
        _, reports = next(it)
        return tuple(reports[p]["file"] for p in sorted(reports))  # type: ignore[call-overload, index, type-var]

    # same seed -> identical order (reproducible per (rank, worker, epoch))
    assert _first_files(123) == _first_files(123)

    # the seed actually drives the order: different seeds produce >1 distinct order
    distinct = {_first_files(seed) for seed in range(8)}
    assert len(distinct) > 1


def test_max_size_cycle_yields_all_events_of_chunk_longest_partition(simple_ntuples: FileDataset) -> None:
    # step_size_split=False makes a single df row span several uproot chunks. The
    # max_size_cycle controlling partition must be the one with the most CHUNKS and
    # must yield every one of its events exactly once (no row-count truncation).
    ordered_files, partitions = _split_files_for_partitions(simple_ntuples.files)

    df_maker = UprootIteratorsDfMaker(
        name=simple_ntuples.name,
        files=ordered_files,
        key=simple_ntuples.key,
        step_size=2000,
        num_workers=1,
        step_size_split=False,
        partitions=partitions,
    )
    worker_df = df_maker.make()

    # rows-per-partition differs from chunks-per-partition here (multi-chunk rows)
    events_by_p = (worker_df["stop"] - worker_df["start"]).groupby(worker_df["partition"]).sum()
    chunks_by_p = {
        p: int(sum((g["stop"] - g["start"] + g["step_size"] - 1) // g["step_size"]))
        for p, g in worker_df.groupby("partition")
    }
    longest = max(chunks_by_p, key=lambda p: chunks_by_p[p])

    it = PartitionedRootLoaderIterator(
        name=simple_ntuples.name,
        iterators_df=worker_df,
        partitioned_config=PartitionedRootConfig(
            partitions=partitions,
            partition_mode="max_size_cycle",
            shuffle_partitions=False,
        ),
        filter_name=_filter_pt_branches,
    )

    for _ in it:
        pass

    # the chunk-longest partition does exactly one full pass: all its events, once
    assert it._yielded_events[longest] == int(events_by_p[longest])
