from typing import Any

import os
import re
from unittest.mock import patch

import awkward as ak
import pandas as pd
import pytest
from f9columnar.analysis.dataset_builder import RootPhysicsDataset, selection_entry_ranges
from f9columnar.analysis.processors_collection import ProcessorsCollection, decorate_branches
from f9columnar.analysis.run import ColumnarEventLoop
from f9columnar.ml.collate import CollateConfig
from f9columnar.pipeline.dataloader import (
    ChunkIterableDataset,
    ChunkLoaderIterator,
    PartitionedChunkLoaderIterator,
    PartitionedConfig,
    get_chunk_dataloader,
    prepare_file_entries,
)
from f9columnar.pipeline.planner import ChunkPlanner, DivideStrategy, EqualPartitionChunks
from f9columnar.pipeline.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.pipeline.readers import RootChunkReader

from tests.conftest import FileDataset, test_data_dir


def _strategy(step_size_split: bool, equalize_partition_chunks: bool) -> DivideStrategy:
    """The `divide_strategy` the loader picks for these two switches."""
    if equalize_partition_chunks:
        return "equal_partition_chunks"

    return "step_size" if step_size_split else "contiguous"


def _make_plan(
    name: str,
    files: list[str],
    key: str,
    step_size: int,
    num_workers: int,
    step_size_split: bool = False,
    partitions: dict[str, list[str]] | None = None,
    equalize_partition_chunks: bool = False,
) -> pd.DataFrame:
    """The plan `get_chunk_dataloader` builds: count the entries, split them, name the tree."""
    entries = prepare_file_entries(RootChunkReader(key=key), list(files), 1, partitions=partitions)
    return _plan_from_entries(
        entries.entry_ranges_dct,
        key,
        step_size,
        num_workers,
        step_size_split=step_size_split,
        partition_dct=entries.partition_dct,
        partitions=partitions,
        equalize_partition_chunks=equalize_partition_chunks,
    )


def _plan_from_entries(
    entry_ranges: dict[str, tuple[int, int]],
    key: str,
    step_size: int,
    num_workers: int,
    step_size_split: bool = False,
    partition_dct: dict[str, str] | None = None,
    partitions: dict[str, list[str]] | None = None,
    equalize_partition_chunks: bool = False,
    rank: int | None = None,
    world_size: int | None = None,
) -> pd.DataFrame:
    """The same plan from entry counts alone, so tests need no ROOT files on disk."""
    plan = ChunkPlanner(
        "test",
        entry_ranges,
        step_size,
        num_workers,
        divide_strategy=_strategy(step_size_split, equalize_partition_chunks),
        partition_dct=partition_dct or {},
        partitions=partitions,
        rank=rank,
        world_size=world_size,
    ).make()
    plan["file"] = [f"{file_name}:{key}" for file_name in plan["file"]]
    return plan


def _filter_pt_branches(name: str) -> bool:
    return name in ["el_pt", "mu_pt", "jet_pt"]


@pytest.mark.parametrize("step_size", [2**10, 2**12])
@pytest.mark.parametrize("num_workers", [0, 1, -1])
def test_get_root_dataloader(step_size: int, num_workers: int, simple_ntuples: FileDataset) -> None:
    cpu = os.cpu_count()
    if num_workers == -1 and (cpu is not None and cpu <= 1):
        pytest.skip("Requires more than 1 CPU core.")

    result = get_chunk_dataloader(
        simple_ntuples.name,
        simple_ntuples.files,
        RootChunkReader(key=simple_ntuples.key, filter_name=_filter_pt_branches),
        step_size=step_size,
        num_workers=num_workers,
        processors=None,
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

    dataloader_config: dict[str, Any] = {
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
    return _make_plan(
        simple_ntuples.name,
        ordered_files,
        simple_ntuples.key,
        step_size,
        num_workers=1,
        step_size_split=True,
        partitions=partitions,
    )


def test_partitions_column_and_filtering(simple_ntuples: FileDataset) -> None:
    ordered_files, partitions = _split_files_for_partitions(simple_ntuples.files)

    worker_df = _make_plan(
        simple_ntuples.name,
        ordered_files,
        simple_ntuples.key,
        2**12,
        num_workers=1,
        step_size_split=True,
        partitions=partitions,
    )

    assert "partition" in worker_df.columns
    assert set(worker_df["partition"].unique()) == {"small", "big"}

    for partition_name, patterns in partitions.items():
        partition_files = worker_df[worker_df["partition"] == partition_name]["file"].unique()
        for f in partition_files:
            basename = os.path.basename(f.rsplit(":", 1)[0])
            assert any(re.search(p, basename) for p in patterns)


def test_partitions_returns_none_when_all_filtered(simple_ntuples: FileDataset) -> None:
    dl_return = get_chunk_dataloader(
        simple_ntuples.name,
        simple_ntuples.files,
        RootChunkReader(key=simple_ntuples.key, filter_name=_filter_pt_branches),
        step_size=2**12,
        num_workers=1,
        partitioned_config=PartitionedConfig(partitions={"no_match": [r"THIS_WONT_MATCH_ANYTHING"]}),
        collate_config=CollateConfig(modalities={"events": ["run_number"]}),
    )

    assert dl_return is None


def test_partitioned_iterator_min_size(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    partition_row_counts = worker_df["partition"].value_counts().to_dict()
    min_rows = min(partition_row_counts.values())

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="min_size",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
    )

    batches_yielded = 0
    for arrays, reports in it:
        batches_yielded += 1
        assert isinstance(reports, dict)
        assert set(reports.keys()) == set(partitions.keys())

    assert batches_yielded == min_rows


def test_partitioned_iterator_refuses_mismatched_fields(simple_ntuples: FileDataset) -> None:
    """A branch only some partitions carry (e.g. an MC-only branch meeting data) must raise:
    concatenating the round would otherwise silently build a slow awkward UnionArray."""
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    original_next = ChunkLoaderIterator.__next__

    def next_with_extra_field(self: ChunkLoaderIterator) -> tuple[ak.Array, dict]:
        result = original_next(self)
        assert isinstance(result, tuple)  # processors=None, so the sub-iterator yields tuples

        arrays, reports = result
        if self.iterators_df.iloc[0]["partition"] == "big":
            arrays["mc_only_branch"] = ak.zeros_like(arrays["el_pt"])
        return arrays, reports

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="min_size",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
    )

    with (
        patch.object(ChunkLoaderIterator, "__next__", next_with_extra_field),
        pytest.raises(RuntimeError, match=r"differ by the field\(s\) \['mc_only_branch'\]"),
    ):
        next(it)


def test_partitioned_iterator_max_size(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    partition_row_counts = worker_df["partition"].value_counts().to_dict()
    max_rows = max(partition_row_counts.values())
    min_rows = min(partition_row_counts.values())

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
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

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size_cycle",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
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

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="min_size",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
    )

    total_events = sum(len(arrays) for arrays, _ in it)
    assert total_events == expected_total


def test_partitioned_iterator_event_counts_max_size(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    expected_total = int(worker_df["step_size"].sum())

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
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

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size_cycle",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
    )

    total_events = sum(len(arrays) for arrays, _ in it)
    assert total_events == expected_total


def test_partitioned_iterator_concatenates_arrays(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions, step_size=2**10)

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="min_size",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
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
        it = PartitionedChunkLoaderIterator(
            simple_ntuples.name,
            worker_df,
            PartitionedConfig(
                partitions=partitions,
                partition_mode="min_size",
                shuffle_partitions=True,
            ),
            RootChunkReader(filter_name=_filter_pt_branches),
        )
        _, reports = next(it)
        observed_first_row_files.add(tuple(reports[p]["file"] for p in sorted(reports)))  # type: ignore[call-overload, index, type-var]

    assert len(observed_first_row_files) > 1


def test_partitioned_iterator_partition_batch_size(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    partition_batch_size = 1000
    expected_total = int(worker_df["step_size"].sum())

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
            partition_batch_size=partition_batch_size,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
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

    it_no_shuffle = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="min_size",
            shuffle_partitions=False,
            partition_batch_size=2048,
            shuffle_batch_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
    )
    arrays_no_shuffle, _ = next(it_no_shuffle)

    collisions = 0
    trials = 5
    for _ in range(trials):
        it_shuffle = PartitionedChunkLoaderIterator(
            simple_ntuples.name,
            worker_df,
            PartitionedConfig(
                partitions=partitions,
                partition_mode="min_size",
                shuffle_partitions=False,
                partition_batch_size=2048,
                shuffle_batch_partitions=True,
            ),
            RootChunkReader(filter_name=_filter_pt_branches),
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

    it_keep = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
            partition_batch_size=partition_batch_size,
            partition_drop_last_batch=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
    )
    keep_batch_sizes = [len(arrays) for arrays, _ in it_keep]

    it_drop = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
            partition_batch_size=partition_batch_size,
            partition_drop_last_batch=True,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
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

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="min_size",
            shuffle_partitions=False,
            partition_batch_size=512,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
    )

    _, reports = next(it)
    assert isinstance(reports, dict)
    assert set(reports.keys()) == set(partitions.keys())


def test_partitioned_iterator_no_shuffle_keeps_order(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_partitioned_worker_df(simple_ntuples, partitions)

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size_cycle",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
    )

    orders: list[tuple[str, ...]] = []
    for _ in range(3):
        _, reports = next(it)
        orders.append(tuple(reports.keys()))  # type: ignore[union-attr]

    assert len(set(orders)) == 1


# ---------------------------------------------------------------------------
# Regression tests for bug-hunt fixes
# ---------------------------------------------------------------------------


def test_setup_dataloader_splits_loader_and_torch_arguments(simple_ntuples: FileDataset) -> None:
    dataset = RootPhysicsDataset(name=simple_ntuples.name, root_files=simple_ntuples.files, is_data=False)
    dataset.setup_dataloader(step_size=8, key="physics", step_size_split=True, prefetch_factor=4)

    config = dataset.dataloader_config
    assert config.step_size == 8
    assert config.key == "physics"
    assert config.step_size_split is True
    assert config.num_workers == 0  # the default of this dataset, single threaded
    assert config.dataloader_kwargs == {"prefetch_factor": 4}


def test_setup_dataloader_refuses_unknown_arguments(simple_ntuples: FileDataset) -> None:
    dataset = RootPhysicsDataset(name=simple_ntuples.name, root_files=simple_ntuples.files, is_data=False)

    # a spelling error of a loader option lands in the torch arguments, where nothing takes it
    with pytest.raises(ValueError, match="Unknown argument"):
        dataset.setup_dataloader(step_size=8, key="physics", step_size_splt=True)

    with pytest.raises(ValueError, match="Unknown argument"):
        dataset.setup_dataloader(step_size=8, key="physics", prefetch_factr=4)

    # a missing option that the dataset needs is a TypeError, the signature names every option
    with pytest.raises(TypeError):
        dataset.setup_dataloader(step_size=8)  # type: ignore[call-arg]


def test_init_dataloader_can_run_twice(simple_ntuples: FileDataset) -> None:
    dataset = RootPhysicsDataset(name=simple_ntuples.name, root_files=simple_ntuples.files, is_data=False)
    dataset.setup_dataloader(step_size=2**12, key=simple_ntuples.key, num_workers=0)

    first = dataset.init_dataloader().num_entries
    second = dataset.init_dataloader().num_entries

    assert first == second == simple_ntuples.total_events


def test_selection_entry_ranges_reads_the_split_columns() -> None:
    without = pd.DataFrame({"root_file": ["a.root", "b.root"]})
    assert selection_entry_ranges(without) is None

    with_ranges = pd.DataFrame({"root_file": ["a.root", "b.root"], "start": [0, 10], "stop": [10, 20]})
    assert selection_entry_ranges(with_ranges) == {"a.root": (0, 10), "b.root": (10, 20)}


def test_root_dataset_reads_only_the_given_entry_ranges(simple_ntuples: FileDataset) -> None:
    dataset = RootPhysicsDataset(name=simple_ntuples.name, root_files=simple_ntuples.files, is_data=False)
    ranges = {file_name: (0, 10) for file_name in simple_ntuples.files}
    dataset.setup_dataloader(step_size=2**12, key=simple_ntuples.key, num_workers=0, file_entry_ranges=ranges)
    dataset.init_dataloader()

    assert dataset.num_entries == 10 * len(simple_ntuples.files)


@pytest.mark.parametrize("bad_step_size", [0, -1])
def test_get_root_dataloader_rejects_non_positive_step_size(simple_ntuples: FileDataset, bad_step_size: int) -> None:
    # step_size<=0 previously slipped through and produced an empty dataset (negative)
    # or a range() crash (zero) inside the worker. It must fail loudly up front.
    with pytest.raises(ValueError, match="step_size must be a positive integer"):
        get_chunk_dataloader(
            simple_ntuples.name,
            simple_ntuples.files,
            RootChunkReader(key=simple_ntuples.key, filter_name=_filter_pt_branches),
            step_size=bad_step_size,
            num_workers=0,
        )


def test_resolve_partitions_empty_files_does_not_crash() -> None:
    # int partitions + empty files used to raise an opaque np.array_split ValueError.
    assert PartitionedConfig(partitions=3).resolve_partitions([]) == {}
    assert PartitionedConfig(partitions=None).resolve_partitions([]) == {}


def test_get_root_dataloader_does_not_mutate_dataloader_kwargs(simple_ntuples: FileDataset) -> None:
    dataloader_kwargs = {"persistent_workers": True, "prefetch_factor": 2}
    original = dict(dataloader_kwargs)

    result = get_chunk_dataloader(
        simple_ntuples.name,
        simple_ntuples.files,
        RootChunkReader(key=simple_ntuples.key, filter_name=_filter_pt_branches),
        step_size=2**12,
        num_workers=1,
        dataloader_kwargs=dataloader_kwargs,
    )
    assert result is not None

    # the function must not inject worker_init_fn / pop keys on the caller's dict
    assert dataloader_kwargs == original


def test_root_iterator_raises_stop_iteration_after_exhaustion(simple_ntuples: FileDataset) -> None:
    worker_df = _make_plan(simple_ntuples.name, simple_ntuples.files, simple_ntuples.key, 2**12, num_workers=1)
    worker_df = worker_df[worker_df["worker_id"] == 0].reset_index(drop=True)

    it = ChunkLoaderIterator(simple_ntuples.name, worker_df, RootChunkReader(filter_name=_filter_pt_branches))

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
        it = PartitionedChunkLoaderIterator(
            simple_ntuples.name,
            worker_df,
            PartitionedConfig(
                partitions=partitions,
                partition_mode="min_size",
                shuffle_partitions=True,
            ),
            RootChunkReader(filter_name=_filter_pt_branches),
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

    worker_df = _make_plan(
        simple_ntuples.name,
        ordered_files,
        simple_ntuples.key,
        2000,
        num_workers=1,
        step_size_split=False,
        partitions=partitions,
    )

    # rows-per-partition differs from chunks-per-partition here (multi-chunk rows)
    events_by_p = (worker_df["stop"] - worker_df["start"]).groupby(worker_df["partition"]).sum()
    chunks_by_p = {
        p: int(sum((g["stop"] - g["start"] + g["step_size"] - 1) // g["step_size"]))
        for p, g in worker_df.groupby("partition")
    }
    longest = max(chunks_by_p, key=lambda p: chunks_by_p[p])

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size_cycle",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
    )

    for _ in it:
        pass

    # the chunk-longest partition does exactly one full pass: all its events, once
    assert it._yielded_events[longest] == int(events_by_p[longest])


# ---------------------------------------------------------------------------
# equalize_partition_chunks: exact-equal chunk counts -> max_size has no
# imbalanced tail. Fix for the per-epoch grad spike caused by max_size skipping
# partitions that exhaust a chunk early (ceil-rounding + uneven worker split).
# ---------------------------------------------------------------------------

DfMaker = ChunkPlanner


def _build_equalize_spec(
    partition_events_map: dict[str, list[int]],
) -> tuple[list[tuple[str, int]], dict[str, str], dict[str, list[str]]]:
    """From {partition: [events_per_file, ...]} build (file_sizes, partition_dct, partitions)
    with basenames that the partition regexes match exactly."""
    file_sizes: list[tuple[str, int]] = []
    partition_dct: dict[str, str] = {}
    partitions: dict[str, list[str]] = {}
    for pname, sizes in partition_events_map.items():
        patterns: list[str] = []
        for i, n in enumerate(sizes):
            fname = f"/tmp/{pname}__{i}.root"
            file_sizes.append((fname, n))
            partition_dct[fname] = pname
            patterns.append(rf"^{pname}__{i}\.root$")
        partitions[pname] = patterns
    return file_sizes, partition_dct, partitions


def _equalize_df(
    file_sizes: list[tuple[str, int]],
    partition_dct: dict[str, str],
    partitions: dict[str, list[str]],
    step_size: int,
    num_workers: int,
    rank: int = 0,
    world_size: int = 1,
) -> pd.DataFrame:
    return _plan_from_entries(
        {file_name: (0, size) for file_name, size in file_sizes},
        "tree",
        step_size,
        num_workers,
        step_size_split=True,
        partition_dct=partition_dct,
        partitions=partitions,
        equalize_partition_chunks=True,
        rank=rank,
        world_size=world_size,
    )


def _assert_no_tail(df: pd.DataFrame, num_workers: int, all_partitions: set[str]) -> None:
    """The no-tail invariant: within EVERY (non-empty) worker slice, all partitions are
    present with the SAME chunk count. max_size then never skips -> no imbalanced tail."""
    for w in range(num_workers):
        wdf = df[df["worker_id"] == w]
        if len(wdf) == 0:
            continue
        counts = wdf.groupby("partition").size().to_dict()
        assert set(counts) == all_partitions, f"worker {w}: missing partitions, got {counts}"
        assert len(set(counts.values())) == 1, f"worker {w}: unequal partition chunk counts {counts}"


def _assert_full_coverage(df: pd.DataFrame, file_sizes: list[tuple[str, int]]) -> None:
    """Every event of every file is read exactly once (no loss, no duplication)."""
    covered: set[tuple[str, int]] = set()
    for _, r in df.iterrows():
        f = str(r["file"]).rsplit(":", 1)[0]
        for e in range(int(r["start"]), int(r["stop"])):
            key = (f, e)
            assert key not in covered, f"duplicate coverage of {key}"
            covered.add(key)
    assert len(covered) == sum(n for _, n in file_sizes)


# ---- pure allocator unit tests --------------------------------------------


@pytest.mark.parametrize(
    "file_events,target",
    [
        ([100], 1),
        ([100], 5),
        ([100], 100),
        ([10, 20, 30], 3),
        ([10, 20, 30], 10),
        ([10, 20, 30], 60),
        ([1, 1, 1, 1], 4),
        ([5, 5], 7),
        ([1000, 10, 10], 8),
        ([10000] * 8, 8),
        ([10000] * 8, 39),
        ([20000, 20000], 8),
        ([3, 7, 1000], 3),
        ([3, 7, 1000], 1010),
    ],
)
def test_distribute_chunk_counts_invariants(file_events: list[int], target: int) -> None:
    counts = EqualPartitionChunks._distribute_chunk_counts(file_events, target)
    assert len(counts) == len(file_events)
    assert sum(counts) == target
    assert all(1 <= c <= e for c, e in zip(counts, file_events))


@pytest.mark.parametrize(
    "start,stop,count",
    [(0, 100, 1), (0, 100, 7), (0, 100, 100), (5, 17, 4), (0, 10, 3), (100, 200, 6), (0, 1, 1)],
)
def test_split_range_invariants(start: int, stop: int, count: int) -> None:
    chunks = EqualPartitionChunks._split_range(start, stop, count)
    assert len(chunks) == count
    assert chunks[0][0] == start
    assert chunks[-1][1] == stop
    for i in range(1, len(chunks)):
        assert chunks[i][0] == chunks[i - 1][1]  # contiguous
    sizes = [b - a for a, b in chunks]
    assert all(s >= 1 for s in sizes)  # non-empty
    assert max(sizes) - min(sizes) <= 1  # near-equal


def test_equalize_raises_when_partition_has_more_files_than_smallest_events() -> None:
    # smallest partition has 5 events but another spans 20 files -> needs >=20 chunks,
    # which the 5-event partition cannot match. Must fail loudly, not silently truncate.
    file_sizes, partition_dct, partitions = _build_equalize_spec({"small": [5], "big": [10] * 20})
    with pytest.raises(ValueError, match="Cannot divide the smallest partition"):
        _equalize_df(file_sizes, partition_dct, partitions, step_size=50, num_workers=1)


# ---- df-construction invariants across many layouts & worker counts --------

_EQ_SPECS = [
    {"data": [4200], "mc1": [1400], "mc2": [1600], "mc3": [2000]},  # single-file, unequal (nnsf-like)
    {"small": [10000, 10000], "big": [10000] * 8},  # multi-file, target driven by file count
    {"a": [1000], "b": [1000], "c": [1000]},  # equal single-file
    {"a": [333], "b": [777], "c": [1000, 500]},  # uneven multi-file
    {"solo": [12345]},  # single partition
    {"x": [512, 512, 512], "y": [1500]},  # multi vs single file, similar totals
]


@pytest.mark.parametrize("num_workers", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("spec", _EQ_SPECS)
def test_equalize_equal_counts_coverage_and_ratio(spec: dict[str, list[int]], num_workers: int) -> None:
    file_sizes, partition_dct, partitions = _build_equalize_spec(spec)
    step_size = 512
    df = _equalize_df(file_sizes, partition_dct, partitions, step_size=step_size, num_workers=num_workers)

    # (1) every partition has EXACTLY the same number of chunks == the expected target
    #     (floored at min_events//step_size, max_files and num_workers, then rounded up to whole
    #     rounds of workers so no worker takes more chunks, and no DDP rank more events, than another)
    min_events = min(sum(sizes) for sizes in spec.values())
    max_files = max(len(sizes) for sizes in spec.values())
    floor_target = max(max(1, min_events // step_size), max_files, num_workers)
    expected_target = -(-floor_target // num_workers) * num_workers
    counts_total = df.groupby("partition").size()
    assert set(counts_total.index) == set(spec)
    assert counts_total.nunique() == 1, f"unequal total chunk counts: {counts_total.to_dict()}"
    assert int(counts_total.iloc[0]) == expected_target

    # (2) no imbalanced tail: within every worker, all partitions have equal counts
    _assert_no_tail(df, num_workers, set(spec))

    # every worker takes the same number of chunks of every partition
    per_worker = df.groupby(["worker_id", "partition"]).size()
    assert per_worker.nunique() == 1, f"chunks are not spread evenly: {per_worker.to_dict()}"

    # (3) all events read exactly once
    _assert_full_coverage(df, file_sizes)

    # (4) per-partition total events unchanged -> natural class proportions preserved
    per_p = df.groupby("partition")["step_size"].sum().to_dict()
    for p, sizes in spec.items():
        assert per_p[p] == sum(sizes)


@pytest.mark.parametrize("world_size", [2, 3])
def test_equalize_ddp_shards_equal_per_worker_and_cover(world_size: int) -> None:
    spec = {"data": [4200], "mc1": [1400], "mc2": [1600], "mc3": [2000], "mc4": [1800]}
    file_sizes, partition_dct, partitions = _build_equalize_spec(spec)
    num_workers = 2  # local workers per rank

    shard_dfs = [
        _equalize_df(
            file_sizes, partition_dct, partitions, step_size=128, num_workers=num_workers, rank=r, world_size=world_size
        )
        for r in range(world_size)
    ]

    # union of ranks covers everything exactly once (disjoint + complete)
    covered: set[tuple[str, int]] = set()
    for df in shard_dfs:
        for _, r in df.iterrows():
            f = str(r["file"]).rsplit(":", 1)[0]
            for e in range(int(r["start"]), int(r["stop"])):
                assert (f, e) not in covered, "ranks overlap"
                covered.add((f, e))
    assert len(covered) == sum(n for _, n in file_sizes)

    # within each rank's local workers, all partitions still have equal counts (no per-rank tail)
    for df in shard_dfs:
        assert df["worker_id"].max() < num_workers  # remapped to local range
        _assert_no_tail(df, num_workers, set(spec))


# ---- real-file ITERATION: max_size produces NO imbalanced round ------------


def _make_equalized_worker_df(
    simple_ntuples: FileDataset, partitions: dict[str, list[str]], step_size: int, num_workers: int = 1
):
    ordered_files, _ = _split_files_for_partitions(simple_ntuples.files)
    return _make_plan(
        simple_ntuples.name,
        ordered_files,
        simple_ntuples.key,
        step_size,
        num_workers=num_workers,
        step_size_split=True,
        partitions=partitions,
        equalize_partition_chunks=True,
    )


def test_equalize_max_size_every_round_has_all_partitions(simple_ntuples: FileDataset) -> None:
    # THE tail fix: with equalize+max_size every concat round contains EVERY partition
    # for the whole epoch (contrast test_partitioned_iterator_max_size, where counts vary).
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_equalized_worker_df(simple_ntuples, partitions, step_size=2**12)

    # equalize => every partition has the same chunk count in the (single-worker) df
    counts = worker_df.groupby("partition").size()
    assert counts.nunique() == 1

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
    )

    round_partition_counts = [len(reports) for _, reports in it]
    assert len(round_partition_counts) > 0
    assert set(round_partition_counts) == {len(partitions)}  # NO round is missing a partition


def test_equalize_max_size_no_tail_per_worker(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_equalized_worker_df(simple_ntuples, partitions, step_size=2**12, num_workers=3)

    for w in sorted(worker_df["worker_id"].unique()):
        wdf = worker_df[worker_df["worker_id"] == w].reset_index(drop=True)
        it = PartitionedChunkLoaderIterator(
            simple_ntuples.name,
            wdf,
            PartitionedConfig(
                partitions=partitions,
                partition_mode="max_size",
                shuffle_partitions=False,
            ),
            RootChunkReader(filter_name=_filter_pt_branches),
        )
        round_counts = [len(reports) for _, reports in it]
        assert set(round_counts) == {len(partitions)}, f"worker {w} has an imbalanced round"


def test_equalize_max_size_yields_each_event_once(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_equalized_worker_df(simple_ntuples, partitions, step_size=2**12)
    expected_total = int(worker_df["step_size"].sum())

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
    )

    total_events = sum(len(arrays) for arrays, _ in it)
    assert total_events == expected_total == simple_ntuples.total_events


def test_equalize_round_event_proportions_are_stable(simple_ntuples: FileDataset) -> None:
    # every round's per-partition event fraction stays ~the natural proportion for the whole
    # epoch (this is what keeps the density-ratio classifier's batch data:MC ratio constant).
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_equalized_worker_df(simple_ntuples, partitions, step_size=2**12)

    per_p_total = worker_df.groupby("partition")["step_size"].sum()
    natural = {p: per_p_total[p] / per_p_total.sum() for p in per_p_total.index}

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
    )

    for _, reports in it:
        events = {p: reports[p]["stop"] - reports[p]["start"] for p in reports}
        total = sum(events.values())
        for p in events:
            assert abs(events[p] / total - natural[p]) < 0.05


def test_equalize_max_size_with_batches_no_tail(simple_ntuples: FileDataset) -> None:
    # end-to-end with partition_batch_size + shuffle_batch_partitions (the nnsf setup):
    # all events read once, every full batch is partition_batch_size, drop-last only trims
    # a partial final batch. No imbalanced tail can arise because every round is complete.
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_equalized_worker_df(simple_ntuples, partitions, step_size=2**12)
    expected_total = int(worker_df["step_size"].sum())
    partition_batch_size = 2048

    it = PartitionedChunkLoaderIterator(
        simple_ntuples.name,
        worker_df,
        PartitionedConfig(
            partitions=partitions,
            partition_mode="max_size",
            shuffle_partitions=True,
            partition_batch_size=partition_batch_size,
            shuffle_batch_partitions=True,
            partition_drop_last_batch=False,
        ),
        RootChunkReader(filter_name=_filter_pt_branches),
        shuffle_seed=7,
    )

    batch_sizes = [len(arrays) for arrays, _ in it]
    assert sum(batch_sizes) == expected_total
    assert all(b == partition_batch_size for b in batch_sizes[:-1])
    assert batch_sizes[-1] <= partition_batch_size


# ---- hardening: allocator guards, no-op guard, missing class, custom ranges ----


def test_distribute_chunk_counts_raises_when_target_below_file_count() -> None:
    # target < num files: an empty greedy loop would silently return sum != target -> must raise
    with pytest.raises(RuntimeError, match="Chunk distribution can not be done"):
        EqualPartitionChunks._distribute_chunk_counts([10, 20, 30], 2)


def test_distribute_chunk_counts_raises_when_target_exceeds_total_events() -> None:
    with pytest.raises(RuntimeError, match="Chunk distribution can not be done"):
        EqualPartitionChunks._distribute_chunk_counts([2, 3], 10)


@pytest.mark.parametrize("start,stop,count", [(0, 3, 5), (0, 10, 0), (5, 5, 1), (0, 10, -1)])
def test_split_range_raises_on_bad_count(start: int, stop: int, count: int) -> None:
    # count > events would yield empty chunks; count < 1 is nonsense -> both must raise
    with pytest.raises(RuntimeError, match="Cannot divide"):
        EqualPartitionChunks._split_range(start, stop, count)


def test_equalize_needs_partitions() -> None:
    # `equal_partition_chunks` divides the partitions, so it cannot run without them. The old
    # invalid pair (equalize with a contiguous division) cannot be written any more: one argument
    # picks the division.
    fs, pdct, parts = _build_equalize_spec({"a": [1000], "b": [1000]})
    with pytest.raises(ValueError, match="needs `partitions`"):
        _plan_from_entries(
            {file_name: (0, size) for file_name, size in fs},
            "tree",
            100,
            1,
            step_size_split=False,
            partition_dct=pdct,
            partitions=None,
            equalize_partition_chunks=True,
        )


def test_equalize_respects_custom_entry_ranges() -> None:
    # nonzero-start sub-ranges (file_entry_ranges): chunks must stay inside each file's
    # requested [start,stop) and cover exactly it, using the range width (not file totals).
    entry_ranges = {"/tmp/a__0.root": (100, 600), "/tmp/b__0.root": (200, 900)}  # widths 500, 700
    partition_dct = {"/tmp/a__0.root": "a", "/tmp/b__0.root": "b"}
    partitions = {"a": [r"^a__0\.root$"], "b": [r"^b__0\.root$"]}

    df = _plan_from_entries(
        entry_ranges,
        "tree",
        100,
        2,
        step_size_split=True,
        partition_dct=partition_dct,
        partitions=partitions,
        equalize_partition_chunks=True,
    )

    for _, r in df.iterrows():
        f = str(r["file"]).rsplit(":", 1)[0]
        lo, hi = entry_ranges[f]
        assert lo <= int(r["start"]) < int(r["stop"]) <= hi  # within the requested sub-range
    per_p = df.groupby("partition")["step_size"].sum().to_dict()
    assert per_p["a"] == 500 and per_p["b"] == 700  # widths, not file totals
    assert df.groupby("partition").size().nunique() == 1  # equal chunk counts
    _assert_full_coverage(df, [(f, hi - lo) for f, (lo, hi) in entry_ranges.items()])


def test_equalize_num_workers_floor_leaves_no_idle_worker() -> None:
    # when the natural target would be < num_workers, the floor raises it so every worker gets
    # >= 1 chunk of every partition (no idle worker; under DDP no starved rank).
    fs, pdct, parts = _build_equalize_spec({"a": [1000], "b": [1000]})
    num_workers = 4
    df = _equalize_df(fs, pdct, parts, step_size=2000, num_workers=num_workers)  # base target would be 1
    assert set(df["worker_id"].unique()) == set(range(num_workers))
    assert int(df.groupby("partition").size().iloc[0]) >= num_workers
    _assert_no_tail(df, num_workers, {"a", "b"})


# ---- contrast: equalize FIXES a tail the non-equalize path actually has --------


def test_equalize_fixes_tail_that_non_equalize_path_has(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    ordered_files, _ = _split_files_for_partitions(simple_ntuples.files)

    def round_partition_counts(equalize: bool) -> list[int]:
        df = _make_plan(
            simple_ntuples.name,
            ordered_files,
            simple_ntuples.key,
            2**12,
            num_workers=1,
            step_size_split=True,
            partitions=partitions,
            equalize_partition_chunks=equalize,
        )
        it = PartitionedChunkLoaderIterator(
            simple_ntuples.name,
            df,
            PartitionedConfig(partitions=partitions, partition_mode="max_size", shuffle_partitions=False),
            RootChunkReader(filter_name=_filter_pt_branches),
        )
        return [len(reports) for _, reports in it]

    off = round_partition_counts(False)
    on = round_partition_counts(True)
    assert min(off) < len(partitions)  # baseline genuinely HAS an imbalanced tail
    assert set(on) == {len(partitions)}  # equalize removes it entirely


# ---- integration: real per-worker filter + per-epoch reshuffle (no multiprocessing) ----


def test_equalize_root_iterable_dataset_two_epochs_no_tail(simple_ntuples: FileDataset) -> None:
    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    worker_df = _make_equalized_worker_df(simple_ntuples, partitions, step_size=2**12, num_workers=1)
    cfg = PartitionedConfig(partitions=partitions, partition_mode="max_size", shuffle_partitions=True)
    ds = ChunkIterableDataset(
        simple_ntuples.name,
        worker_df,
        RootChunkReader(filter_name=_filter_pt_branches),
        partitioned_config=cfg,
        base_seed=0,
    )
    # worker_info is None here -> worker_id 0; _resolve_epoch advances each __iter__ (reshuffle)
    for epoch in range(2):
        it = iter(ds)
        round_counts, total = [], 0
        for arrays, reports in it:
            round_counts.append(len(reports))
            total += len(arrays)
        assert set(round_counts) == {len(partitions)}, f"epoch {epoch}: imbalanced round"
        assert total == simple_ntuples.total_events


def test_equalize_root_iterable_dataset_per_worker_no_tail(simple_ntuples: FileDataset) -> None:
    from unittest.mock import MagicMock

    _, partitions = _split_files_for_partitions(simple_ntuples.files)
    num_workers = 3
    worker_df = _make_equalized_worker_df(simple_ntuples, partitions, step_size=2**12, num_workers=num_workers)
    cfg = PartitionedConfig(partitions=partitions, partition_mode="max_size", shuffle_partitions=True)
    ds = ChunkIterableDataset(
        simple_ntuples.name,
        worker_df,
        RootChunkReader(filter_name=_filter_pt_branches),
        partitioned_config=cfg,
        base_seed=0,
    )

    total = 0
    for wid in range(num_workers):
        info = MagicMock()
        info.id = wid
        with patch("torch.utils.data.get_worker_info", return_value=info):
            it = iter(ds)
            round_counts = []
            for arrays, reports in it:
                round_counts.append(len(reports))
                total += len(arrays)
        # each worker's slice is internally balanced -> every round has all partitions
        assert set(round_counts) == {len(partitions)}, f"worker {wid}: imbalanced round"
    assert total == simple_ntuples.total_events  # union of workers == all events, once


def _sources_config_with_partition_shuffle(shuffle_in_eval: bool) -> dict:
    """Smallest sources config the combined data module accepts, with the row shuffle on."""
    return {
        "sources": [
            {
                "name": "probe",
                "id": 0,
                "data": {"reader": "root", "paths": ["nowhere/*.root"], "key": "tree"},
                "partitioned": {
                    "partitions": None,
                    "partition_mode": "max_size",
                    "shuffle_partitions": True,
                    "shuffle_batch_partitions": True,
                    "shuffle_batch_partitions_in_eval": shuffle_in_eval,
                },
                "processors": {"start_graph": {"chain": ["StageSplitProcessor"], "StageSplitProcessor": {}}},
            }
        ],
    }


@pytest.mark.parametrize("shuffle_in_eval", [False, True])
def test_stage_config_keeps_the_row_shuffle_in_eval_only_when_asked(shuffle_in_eval: bool) -> None:
    """`shuffle_batch_partitions_in_eval` decides whether val batches still mix partitions.

    Without it a val batch holds one partition at a time, which is wrong for a loss comparing
    classes that live in different files. The chunk-order shuffle is off for val either way.

    The `StageSplitProcessor` in the config resolves through the built-in registry, so no
    `extra_processors` are needed.
    """
    from f9columnar.ml.lightning_data_module import LightningCombinedSourcesDataModule

    dm = LightningCombinedSourcesDataModule(
        name="probe",
        config=_sources_config_with_partition_shuffle(shuffle_in_eval),
    )

    train = dm._stage_raw_config("train")["sources"][0]["partitioned"]
    assert train["shuffle_partitions"] is True
    assert train["shuffle_batch_partitions"] is True

    for stage in ("val", "test"):
        evaluated = dm._stage_raw_config(stage)["sources"][0]["partitioned"]
        assert evaluated["shuffle_partitions"] is False
        assert evaluated["shuffle_batch_partitions"] is shuffle_in_eval


def test_stage_config_drops_the_last_batch_in_train_only() -> None:
    """`drop_last` and `partition_drop_last_batch` stay on for train and go off for val and test.

    The data block is shared by all stages, and val and test evaluate every event exactly once: a
    dropped last batch would leave out the same events at every validation.
    """
    from f9columnar.ml.lightning_data_module import LightningCombinedSourcesDataModule

    config = _sources_config_with_partition_shuffle(shuffle_in_eval=False)
    config["sources"][0]["data"]["drop_last"] = True
    config["sources"][0]["partitioned"]["partition_drop_last_batch"] = True
    dm = LightningCombinedSourcesDataModule(name="probe", config=config)

    train = dm._stage_raw_config("train")["sources"][0]
    assert train["data"]["drop_last"] is True
    assert train["partitioned"]["partition_drop_last_batch"] is True

    for stage in ("val", "test"):
        evaluated = dm._stage_raw_config(stage)["sources"][0]
        assert evaluated["data"]["drop_last"] is False
        assert evaluated["partitioned"]["partition_drop_last_batch"] is False
