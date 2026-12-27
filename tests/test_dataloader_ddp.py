import glob
import os
import socket
import time
from contextlib import contextmanager
from typing import Any, Iterator, cast
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
import torch.distributed as dist
import torch.multiprocessing as torch_mp
from torch.utils.data import DataLoader
from f9columnar.ml.collate import CollateConfig
from f9columnar.analysis.dataset_builder import RootPhysicsDataset
from f9columnar.pipeline.pile_writer import PileWriterProcessor
from f9columnar.ml.ddp_combined_loader import DDPEqualizedCombinedLoader
from f9columnar.pipeline.processors import CheckpointProcessor, ProcessorsGraph
from f9columnar.pipeline.dataloader import (
    ChunkIterableDataset,
    ChunkLoaderIterator,
    PartitionedChunkLoaderIterator,
    PartitionedConfig,
    get_chunk_dataloader,
    merge_pile_modalities,
    pile_varlen,
    prepare_file_entries,
    resolve_pile_files,
)
from f9columnar.pipeline.planner import ChunkPlanner, DivideStrategy
from f9columnar.pipeline.readers import PileChunkReader, RootChunkReader, get_chunk_reader
from f9columnar.analysis.run import ColumnarEventLoop
from f9columnar.utils.helpers import (
    _local_world_size,
    resolve_ddp_context,
    resolve_num_workers,
)

from tests.conftest import FileDataset, test_data_dir

# ---------------------------------------------------------------------------
# Helpers


def _pile_dataloader(
    name: str,
    files: str | list[str],
    collate_config: CollateConfig,
    **kwargs: Any,
) -> tuple[DataLoader, int]:
    """Build a pile loader the way training does: the reader from the collate config, then the loader."""
    pile_files = resolve_pile_files(files)
    pad_values = collate_config.pad_values

    reader = get_chunk_reader(
        PileChunkReader.name,
        modalities=merge_pile_modalities(collate_config.modalities, collate_config.modalities_metadata),
        varlen=pile_varlen(pile_files),
        pad_values=pad_values if isinstance(pad_values, dict) else None,
    )

    result = get_chunk_dataloader(
        name,
        pile_files,
        reader,
        kwargs.pop("step_size", None),
        kwargs.pop("num_workers", 0),
        collate_config=collate_config,
        **kwargs,
    )

    if result is None:
        raise RuntimeError(f"Dataset {name!r}: no piles with entries found!")

    dataloader, total_num_entries, _ = result

    return dataloader, total_num_entries


# ---------------------------------------------------------------------------


@contextmanager
def _ddp_env(rank: int, world_size: int) -> Iterator[None]:
    """Set F9_DDP_RANK/F9_DDP_WORLD_SIZE for the duration of the block.

    Subprocess DataLoader workers inherit these env vars under fork, so
    `resolve_ddp_context()` returns the right values there too.
    """
    prev_rank = os.environ.get("F9_DDP_RANK")
    prev_ws = os.environ.get("F9_DDP_WORLD_SIZE")
    os.environ["F9_DDP_RANK"] = str(rank)
    os.environ["F9_DDP_WORLD_SIZE"] = str(world_size)
    try:
        yield
    finally:
        for key, prev in (("F9_DDP_RANK", prev_rank), ("F9_DDP_WORLD_SIZE", prev_ws)):
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


def _filter_pt(name: str) -> bool:
    return name in ("el_pt", "mu_pt", "jet_pt")


def _row_entries(df: pd.DataFrame) -> int:
    return int((df["stop"] - df["start"]).sum())


def _covered_entries(df: pd.DataFrame) -> set[tuple[str, int]]:
    """Return {(file_basename, entry_idx)} - the set of (file, entry) pairs
    this DF will read."""
    covered: set[tuple[str, int]] = set()
    for _, row in df.iterrows():
        # ROOT 'file' is 'path:tree'; HDF5 is 'path:pile_tag'.
        file_key = str(row["file"]).rsplit(":", 1)[0]
        for entry in range(int(row["start"]), int(row["stop"])):
            covered.add((file_key, entry))
    return covered


# ---------------------------------------------------------------------------
# A. resolve_ddp_context()
# ---------------------------------------------------------------------------


class TestResolveDdpContext:
    def test_default_is_single_rank(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("F9_DDP_RANK", raising=False)
        monkeypatch.delenv("F9_DDP_WORLD_SIZE", raising=False)
        assert resolve_ddp_context() == (0, 1)

    def test_env_var_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("F9_DDP_RANK", "3")
        monkeypatch.setenv("F9_DDP_WORLD_SIZE", "4")
        assert resolve_ddp_context() == (3, 4)

    def test_partial_env_falls_back_to_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("F9_DDP_RANK", "1")
        monkeypatch.delenv("F9_DDP_WORLD_SIZE", raising=False)
        assert resolve_ddp_context() == (0, 1)

    def test_explicit_args_win_over_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("F9_DDP_RANK", "3")
        monkeypatch.setenv("F9_DDP_WORLD_SIZE", "4")
        assert resolve_ddp_context(rank=7, world_size=8) == (7, 8)


# ---------------------------------------------------------------------------
# B. ROOT plan sharding (synthetic file metadata, no ROOT files on disk)
# ---------------------------------------------------------------------------


@pytest.fixture
def root_file_sizes() -> list[tuple[str, int]]:
    return [
        ("/tmp/file0.root", 100),
        ("/tmp/file1.root", 200),
        ("/tmp/file2.root", 150),
        ("/tmp/file3.root", 300),
        ("/tmp/file4.root", 250),
        ("/tmp/file5.root", 180),
    ]


def _strategy(step_size_split: bool, equalize_partition_chunks: bool) -> DivideStrategy:
    """The `divide_strategy` the loader picks for these two switches."""
    if equalize_partition_chunks:
        return "equal_partition_chunks"

    return "step_size" if step_size_split else "contiguous"


def _make_root_df(
    file_sizes: list[tuple[str, int]],
    *,
    rank: int,
    world_size: int,
    step_size: int = 50,
    num_workers: int = 2,
    step_size_split: bool = False,
    partition_dct: dict[str, str] | None = None,
    partitions: dict[str, list[str]] | None = None,
    equalize_partition_chunks: bool = False,
) -> pd.DataFrame:
    """The plan `get_chunk_dataloader` builds for one rank, from entry counts alone."""
    plan = ChunkPlanner(
        "test",
        {file_name: (0, size) for file_name, size in file_sizes},
        step_size,
        num_workers,
        divide_strategy=_strategy(step_size_split, equalize_partition_chunks),
        partition_dct=partition_dct or {},
        partitions=partitions,
        rank=rank,
        world_size=world_size,
    ).make()
    plan["file"] = [f"{file_name}:tree" for file_name in plan["file"]]
    return plan


class TestRootSharding:
    """Properties of the ROOT plan under DDP."""

    @pytest.mark.parametrize("step_size_split", [False, True])
    @pytest.mark.parametrize("world_size", [2, 3, 4])
    def test_per_rank_shards_are_disjoint_and_cover_global(
        self,
        root_file_sizes: list[tuple[str, int]],
        step_size_split: bool,
        world_size: int,
    ) -> None:
        """For every rank decomposition, the union of per-rank shards must equal
        the world_size=1 baseline and the per-rank shards must not overlap."""
        df1 = _make_root_df(root_file_sizes, rank=0, world_size=1, step_size_split=step_size_split)
        shard_dfs = [
            _make_root_df(root_file_sizes, rank=r, world_size=world_size, step_size_split=step_size_split)
            for r in range(world_size)
        ]

        baseline = _covered_entries(df1)
        assert len(baseline) == sum(n for _, n in root_file_sizes)

        # Disjoint
        seen: set[tuple[str, int]] = set()
        for r, df in enumerate(shard_dfs):
            local = _covered_entries(df)
            overlap = local & seen
            assert not overlap, f"rank {r}/{world_size}: overlap with prior ranks: {len(overlap)} entries"
            seen |= local

        # Full coverage
        missing = baseline - seen
        extra = seen - baseline
        assert not missing and not extra, f"coverage mismatch: missing={len(missing)} extra={len(extra)}"

    @pytest.mark.parametrize("step_size_split", [False, True])
    def test_worker_id_remapped_to_local_range(
        self,
        root_file_sizes: list[tuple[str, int]],
        step_size_split: bool,
    ) -> None:
        num_workers = 3
        for rank in range(4):
            df = _make_root_df(
                root_file_sizes,
                rank=rank,
                world_size=4,
                step_size_split=step_size_split,
                num_workers=num_workers,
            )
            if len(df) > 0:
                assert df["worker_id"].min() >= 0
                assert df["worker_id"].max() < num_workers, (
                    f"rank {rank}: worker_id not remapped: max={df['worker_id'].max()} >= {num_workers}"
                )

    def test_partitioned_two_rank_coverage(self) -> None:
        """Two-rank shard with explicit partition labels: every rank should see
        every partition (the round-robin DF assignment naturally interleaves)."""
        file_sizes = [(f"/tmp/p{i}.root", 100) for i in range(8)]
        partition_dct = {f: ("A" if i < 4 else "B") for i, (f, _) in enumerate(file_sizes)}
        partitions = {
            "A": [f"^p{i}\\.root$" for i in range(4)],
            "B": [f"^p{i}\\.root$" for i in range(4, 8)],
        }

        def plan(rank: int, world_size: int) -> pd.DataFrame:
            return _make_root_df(
                file_sizes,
                rank=rank,
                world_size=world_size,
                step_size=20,
                num_workers=2,
                step_size_split=True,
                partition_dct=partition_dct,
                partitions=partitions,
            )

        df1, df2a, df2b = plan(0, 1), plan(0, 2), plan(1, 2)

        # Both ranks see both partitions
        assert set(df2a["partition"].dropna().unique()) == {"A", "B"}
        assert set(df2b["partition"].dropna().unique()) == {"A", "B"}

        # Disjoint and complete
        baseline = _covered_entries(df1)
        assert _covered_entries(df2a) | _covered_entries(df2b) == baseline
        assert not (_covered_entries(df2a) & _covered_entries(df2b))

    def test_equalize_num_workers_floor_prevents_rank_starvation(self) -> None:
        """The equalize target is floored at num_workers (= local * world_size), so every DDP
        rank gets >=1 chunk of every partition instead of a low rank hoarding all chunks and
        starving a high rank (a silent DDP hang). A config that used to starve now builds
        symmetrically on all ranks; a genuinely infeasible one (a partition with fewer events
        than num_workers) fails COLLECTIVELY with the same clear ValueError on every rank."""
        # (A) tiny partition (10 events) that previously yielded a single chunk -> now split
        #     into num_workers(=2) chunks, so BOTH ranks see BOTH partitions (no starvation).
        file_sizes = [("/tmp/big.root", 1000), ("/tmp/tiny.root", 10)]
        partition_dct = {"/tmp/big.root": "big", "/tmp/tiny.root": "tiny"}
        partitions = {"big": [r"^big\.root$"], "tiny": [r"^tiny\.root$"]}

        for rank in (0, 1):
            df = _make_root_df(
                file_sizes,
                rank=rank,
                world_size=2,
                step_size=50,
                num_workers=1,
                step_size_split=True,
                partition_dct=partition_dct,
                partitions=partitions,
                equalize_partition_chunks=True,
            )
            assert set(df["partition"].dropna().unique()) == {"big", "tiny"}, (
                f"rank {rank} missing a partition: {sorted(df['partition'].dropna().unique())}"
            )

        # (B) a partition with fewer events (1) than num_workers (2) cannot be split into
        #     num_workers non-empty chunks -> a rank-independent ValueError on EVERY rank.
        file_sizes_b = [("/tmp/big.root", 1000), ("/tmp/one.root", 1)]
        partition_dct_b = {"/tmp/big.root": "big", "/tmp/one.root": "one"}
        partitions_b = {"big": [r"^big\.root$"], "one": [r"^one\.root$"]}

        for rank in (0, 1):
            with pytest.raises(ValueError, match="Cannot divide the smallest partition"):
                _make_root_df(
                    file_sizes_b,
                    rank=rank,
                    world_size=2,
                    step_size=50,
                    num_workers=1,
                    step_size_split=True,
                    partition_dct=partition_dct_b,
                    partitions=partitions_b,
                    equalize_partition_chunks=True,
                )

    def test_missing_partition_guard_fires_without_equalize(self) -> None:
        """step_size_split=False clusters whole partitions onto separate workers, so a worker can
        get a strict subset of the classes. The guard must fire for every rank alike, before the
        DDP cut, so no rank keeps running while another dies."""
        file_sizes = [(f"/tmp/a{i}.root", 100) for i in range(4)] + [(f"/tmp/b{i}.root", 100) for i in range(4)]
        partition_dct = {f: ("A" if "/a" in f else "B") for f, _ in file_sizes}
        partitions = {"A": [r"^a\d\.root$"], "B": [r"^b\d\.root$"]}

        raised = []
        for rank in (0, 1):
            with pytest.raises(ValueError, match="reads no") as exc_info:
                _make_root_df(
                    file_sizes,
                    rank=rank,
                    world_size=2,
                    step_size=50,
                    num_workers=1,
                    step_size_split=False,
                    partition_dct=partition_dct,
                    partitions=partitions,
                )
            raised.append(str(exc_info.value))

        # the same plan is checked on every rank, so every rank reports the same worker
        assert len(set(raised)) == 1

    def test_empty_partitioned_dataset_returns_none_under_ddp(self, simple_ntuples: FileDataset) -> None:
        """An empty dataset (no file matches any partition) must return None under
        DDP, like the single-process path, instead of raising the zero-batch
        'shard too small' RuntimeError."""
        with _ddp_env(rank=0, world_size=2):
            result = get_chunk_dataloader(
                simple_ntuples.name,
                simple_ntuples.files,
                RootChunkReader(key=simple_ntuples.key, filter_name=_filter_pt),
                step_size=2**12,
                num_workers=0,
                partitioned_config=PartitionedConfig(partitions={"no_match": [r"THIS_WONT_MATCH_ANYTHING"]}),
                collate_config=CollateConfig(modalities={"events": ["run_number"]}),
            )

        assert result is None


# ---------------------------------------------------------------------------
# C. HDF5 pile plan sharding (synthetic pile metadata)
# ---------------------------------------------------------------------------


@pytest.fixture
def hdf5_pile_metadata() -> dict[str, dict]:
    return {f"/tmp/file{i}.h5:p{i}": {"shape": (size,)} for i, size in enumerate([100, 200, 150, 300, 250, 180])}


def _make_hdf5_df(
    metadata: dict[str, dict],
    *,
    rank: int,
    world_size: int,
    step_size: int | None = 50,
    num_workers: int = 2,
) -> pd.DataFrame:
    """The plan the pile loader builds for one rank, from pile entry counts alone."""
    entry_ranges = {file_name: (0, meta["shape"][0]) for file_name, meta in metadata.items()}
    total = sum(stop - start for start, stop in entry_ranges.values())

    return ChunkPlanner(
        "test",
        entry_ranges,
        step_size if step_size is not None else total,
        num_workers,
        rank=rank,
        world_size=world_size,
    ).make()


class TestHdf5Sharding:
    @pytest.mark.parametrize("world_size", [2, 3, 4])
    def test_per_rank_shards_are_disjoint_and_cover_global(
        self,
        hdf5_pile_metadata: dict[str, dict],
        world_size: int,
    ) -> None:
        df1 = _make_hdf5_df(hdf5_pile_metadata, rank=0, world_size=1)
        shard_dfs = [_make_hdf5_df(hdf5_pile_metadata, rank=r, world_size=world_size) for r in range(world_size)]

        baseline = _covered_entries(df1)
        assert len(baseline) == sum(m["shape"][0] for m in hdf5_pile_metadata.values())

        seen: set[tuple[str, int]] = set()
        for r, df in enumerate(shard_dfs):
            local = _covered_entries(df)
            assert not (local & seen), f"rank {r}: overlap with prior ranks"
            seen |= local

        assert seen == baseline

    def test_worker_id_remapped_to_local_range(self, hdf5_pile_metadata: dict[str, dict]) -> None:
        num_workers = 3
        for rank in range(4):
            df = _make_hdf5_df(
                hdf5_pile_metadata,
                rank=rank,
                world_size=4,
                num_workers=num_workers,
            )
            if len(df) > 0:
                assert df["worker_id"].min() >= 0
                assert df["worker_id"].max() < num_workers

    def test_per_rank_entry_totals_match_global(self, hdf5_pile_metadata: dict[str, dict]) -> None:
        global_total = sum(m["shape"][0] for m in hdf5_pile_metadata.values())
        for world_size in (2, 3, 4):
            shards = [_make_hdf5_df(hdf5_pile_metadata, rank=r, world_size=world_size) for r in range(world_size)]
            assert sum(_row_entries(s) for s in shards) == global_total


# ---------------------------------------------------------------------------
# D. ChunkIterableDataset shuffle seed mixes rank
# ---------------------------------------------------------------------------


def _empty_pile_dataset() -> ChunkIterableDataset:
    """A pile dataset over an empty plan, for the epoch and seed logic."""
    empty_plan = pd.DataFrame({"worker_id": [], "file": [], "start": [], "stop": [], "step_size": [], "partition": []})
    return ChunkIterableDataset("t", empty_plan, PileChunkReader({}, False), base_seed=42)


class TestShuffleSeedMixesRank:
    def _make_root_dataset(self) -> ChunkIterableDataset:
        empty_df = pd.DataFrame(
            {
                "worker_id": [],
                "file": [],
                "start": [],
                "stop": [],
                "step_size": [],
                "partition": [],
            }
        )
        return ChunkIterableDataset("t", empty_df, RootChunkReader(), base_seed=42)

    def _make_hdf5_dataset(self) -> ChunkIterableDataset:
        # Build with mocked-out file scan
        return _empty_pile_dataset()

    def test_root_shuffle_seed_differs_by_rank(self, monkeypatch: pytest.MonkeyPatch) -> None:
        ds = self._make_root_dataset()
        seeds: set[int] = set()
        for rank in range(4):
            monkeypatch.setenv("F9_DDP_RANK", str(rank))
            monkeypatch.setenv("F9_DDP_WORLD_SIZE", "4")
            seeds.add(ds._shuffle_seed(worker_id=0, epoch=0))
        assert len(seeds) == 4, f"shuffle seeds did not differ across ranks: {seeds}"

    def test_hdf5_shuffle_seed_differs_by_rank(self, monkeypatch: pytest.MonkeyPatch) -> None:
        ds = self._make_hdf5_dataset()
        seeds: set[int] = set()
        for rank in range(4):
            monkeypatch.setenv("F9_DDP_RANK", str(rank))
            monkeypatch.setenv("F9_DDP_WORLD_SIZE", "4")
            seeds.add(ds._shuffle_seed(worker_id=0, epoch=0))
        assert len(seeds) == 4


# ---------------------------------------------------------------------------
# E. pile dataset set_epoch and seeded shuffle
# ---------------------------------------------------------------------------


class TestHdf5ShuffleAndEpoch:
    @pytest.fixture
    def hdf5_dataset(self) -> ChunkIterableDataset:
        return _empty_pile_dataset()

    def test_set_epoch_method_exists(self, hdf5_dataset: ChunkIterableDataset) -> None:
        assert callable(getattr(hdf5_dataset, "set_epoch", None))

    def test_set_epoch_is_used_by_shuffle_seed(self, hdf5_dataset: ChunkIterableDataset) -> None:
        hdf5_dataset.set_epoch(0)
        seed_a = hdf5_dataset._shuffle_seed(worker_id=0, epoch=hdf5_dataset._resolve_epoch())
        hdf5_dataset.set_epoch(5)
        seed_b = hdf5_dataset._shuffle_seed(worker_id=0, epoch=hdf5_dataset._resolve_epoch())
        assert seed_a != seed_b

    def test_resolve_epoch_falls_back_to_counter(self, hdf5_dataset: ChunkIterableDataset) -> None:
        # No external epoch pinned - counter must advance
        e0 = hdf5_dataset._resolve_epoch()
        e1 = hdf5_dataset._resolve_epoch()
        assert e0 == 0 and e1 == 1


# ---------------------------------------------------------------------------
# F. End-to-end via get_root_dataloader (real ROOT fixture files)
# ---------------------------------------------------------------------------


def _iterate_root_dataloader(
    simple_ntuples: FileDataset,
    rank: int,
    world_size: int,
    step_size: int = 2**12,
    num_workers: int = 0,
    step_size_split: bool = False,
) -> tuple[int, int, pd.DataFrame]:
    """Build and exhaust a `get_chunk_dataloader` under the given DDP context."""
    with _ddp_env(rank, world_size):
        result = get_chunk_dataloader(
            simple_ntuples.name,
            simple_ntuples.files,
            RootChunkReader(key=simple_ntuples.key, filter_name=_filter_pt),
            step_size=step_size,
            num_workers=num_workers,
            processors=None,
            step_size_split=step_size_split,
        )
        assert result is not None
        dl, total, df = result

        seen = 0
        for arrays, _ in dl:
            seen += len(arrays)

    return seen, total, df


class TestEndToEndRoot:
    """End-to-end DDP simulation through `get_chunk_dataloader` with real fixtures."""

    def test_world_size_1_consumes_all_events(self, simple_ntuples: FileDataset) -> None:
        seen, total, _ = _iterate_root_dataloader(simple_ntuples, rank=0, world_size=1)
        assert total == simple_ntuples.total_events
        assert seen == total

    @pytest.mark.parametrize("step_size_split", [False, True])
    def test_nonpartitioned_under_ddp_raises(self, simple_ntuples: FileDataset, step_size_split: bool) -> None:
        """Non-partitioned ROOT under DDP has no runtime equalizer, so it must fail
        loudly (`partitioned_config` required) instead of deadlocking."""
        with _ddp_env(rank=0, world_size=2):
            with pytest.raises(RuntimeError, match="DDP needs a `partitioned` block"):
                get_chunk_dataloader(
                    simple_ntuples.name,
                    simple_ntuples.files,
                    RootChunkReader(key=simple_ntuples.key, filter_name=_filter_pt),
                    step_size=2**12,
                    num_workers=0,
                    step_size_split=step_size_split,
                )


# ---------------------------------------------------------------------------
# G. End-to-end pile loading (real HDF5 fixture files)
# ---------------------------------------------------------------------------


def _iterate_hdf5_dataloader(
    hdf5_files: list[str],
    rank: int,
    world_size: int,
    *,
    num_workers: int = 0,
    batch_size: int = 128,
    step_size: int = 512,
) -> tuple[int, int, pd.DataFrame]:
    """Build and exhaust a the pile loader under the given DDP context."""
    with _ddp_env(rank, world_size):
        dl, total = _pile_dataloader(
            name="t",
            files=hdf5_files,
            collate_config=CollateConfig(modalities={"events": ["run_number"]}, combine_varlen_objects=False),
            num_workers=num_workers,
            batch_size=batch_size,
            step_size=step_size,
        )
        assert dl is not None

        df = cast(ChunkIterableDataset, dl.dataset).worker_iterators_df

        seen = 0
        for out, _ in dl:
            ev_cols, _, _ = out["events"]
            seen += int(ev_cols["run_number"].shape[0])

    return seen, total, df


def _write_padded_hdf5(simple_ntuples: FileDataset, output_dir: str) -> list[str]:
    """Write `simple_ntuples` ROOT files into padded HDF5 piles and return the
    resulting paths. Mirrors the pipeline used in `test_hdf5.py` but lives here
    so this test module is self-contained.
    """
    os.makedirs(output_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(output_dir, "*.hdf5")):
        os.remove(stale)

    writer = PileWriterProcessor(
        output_files_path=output_dir,
        flat_column_names=["run_number", "generator_weight"],
        jagged_column_names={"el": ["el_pt", "el_eta", "el_phi"]},
        n_piles=2,
        pile_assignment="deque",
        full_metadata=True,
        varlen=False,
        default_chunk_shape=16384,
        max_lengths={"el": 10},
        pad_values=-1.0,
    )

    graph = ProcessorsGraph()
    graph.add(CheckpointProcessor("input"), writer, CheckpointProcessor("output"))
    graph.chain()

    mc = [RootPhysicsDataset(name=simple_ntuples.name, root_files=simple_ntuples.files, is_data=False)]
    mc[0].setup_dataloader(step_size=16384, key=simple_ntuples.key, num_workers=0).init_dataloader(graph)

    ColumnarEventLoop(
        mc_datasets=mc,
        data_datasets=None,
        postprocessors_graph=None,
        fit_postprocessors=False,
        cut_flow=False,
    ).run(mc_only=True)

    files = sorted(glob.glob(os.path.join(output_dir, "*.hdf5")))
    assert files, "writer produced no HDF5 files"
    return files


@pytest.fixture
def ddp_padded_hdf5_files(simple_ntuples: FileDataset) -> list[str]:
    return _write_padded_hdf5(simple_ntuples, os.path.join(test_data_dir, "hdf5_padded_output"))


class TestEndToEndHdf5:
    """End-to-end DDP simulation through the pile loader with real fixtures."""

    def test_world_size_1_consumes_all_events(self, ddp_padded_hdf5_files: list[str]) -> None:
        seen, total, _ = _iterate_hdf5_dataloader(ddp_padded_hdf5_files, rank=0, world_size=1)
        assert seen == total > 0

    def test_two_ranks_cover_total_without_overlap(self, ddp_padded_hdf5_files: list[str]) -> None:
        seen_a, total_a, df_a = _iterate_hdf5_dataloader(ddp_padded_hdf5_files, rank=0, world_size=2)
        seen_b, total_b, df_b = _iterate_hdf5_dataloader(ddp_padded_hdf5_files, rank=1, world_size=2)

        assert total_a == total_b > 0
        assert seen_a + seen_b == total_a

        cov_a = _covered_entries(df_a)
        cov_b = _covered_entries(df_b)
        assert not (cov_a & cov_b)
        # Local entry totals must add up to the global
        assert len(cov_a) + len(cov_b) == total_a


# ---------------------------------------------------------------------------
# H. Precomputed DDP batch-count equalization (build-time, no real dist needed)
# ---------------------------------------------------------------------------

_HDF5_COLLATE = CollateConfig(modalities={"events": ["run_number"]}, combine_varlen_objects=False)


class TestResolveNumWorkers:
    def test_minus_one_divides_by_local_world_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
        monkeypatch.setattr("f9columnar.utils.helpers.os.cpu_count", lambda: 32)
        # world_size==1 -> no collective, just the division
        assert resolve_num_workers(-1, world_size=1) == 8

    def test_minus_one_floor_at_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "64")
        monkeypatch.setattr("f9columnar.utils.helpers.os.cpu_count", lambda: 8)
        assert resolve_num_workers(-1, world_size=1) == 1

    def test_local_world_size_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for key in ("LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE", "SLURM_GPUS_ON_NODE"):
            monkeypatch.delenv(key, raising=False)
        assert _local_world_size() == 1

    def test_concrete_passthrough(self) -> None:
        assert resolve_num_workers(3, world_size=1) == 3
        assert resolve_num_workers(0, world_size=1) == 0
        assert resolve_num_workers(None, world_size=1) == 0


class TestImbalancedSamplerForbiddenUnderDdp:
    def test_raises_under_ddp(self, ddp_padded_hdf5_files: list[str]) -> None:
        with _ddp_env(0, 2):
            with pytest.raises(RuntimeError, match="imbalanced_sampler is not supported under DDP"):
                _pile_dataloader(
                    name="t",
                    files=ddp_padded_hdf5_files,
                    collate_config=_HDF5_COLLATE,
                    num_workers=0,
                    batch_size=128,
                    imbalanced_sampler=Mock(),
                )

    def test_allowed_world_size_1(self, ddp_padded_hdf5_files: list[str]) -> None:
        with _ddp_env(0, 1):
            # building (not iterating) must not raise for a single process
            dl, _ = _pile_dataloader(
                name="t",
                files=ddp_padded_hdf5_files,
                collate_config=_HDF5_COLLATE,
                num_workers=0,
                batch_size=128,
                imbalanced_sampler=Mock(),
            )
        assert dl is not None


# ---------------------------------------------------------------------------
# I. Real multi-process gloo collectives (no-deadlock regression)
# ---------------------------------------------------------------------------


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return int(port)


def _spawn_with_timeout(fn, args: tuple, nprocs: int, timeout: float = 120.0) -> None:
    """Spawn `nprocs` processes and fail (rather than hang) if they do not finish.

    A pre-fix dataloader would deadlock on the gradient all-reduce / collective;
    here the timeout converts that hang into a test failure.
    """
    ctx = torch_mp.spawn(fn, args=args, nprocs=nprocs, join=False)
    deadline = time.monotonic() + timeout
    while True:
        if ctx.join(timeout=2.0):
            return
        if time.monotonic() > deadline:
            for p in ctx.processes:
                if p.is_alive():
                    p.terminate()
            pytest.fail(f"gloo workers did not finish within {timeout}s (possible DDP deadlock)")


def _gloo_combined_loader_worker(
    rank: int, world_size: int, port: int, lengths: list[int], equalize_ranks: bool, ret: dict
) -> None:
    """Each rank builds a DDPEqualizedCombinedLoader over a single source of a
    rank-specific length, then iterates to exhaustion. With `equalize_ranks` every rank
    yields the global minimum, without it every rank yields all of its own batches.
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        loader = DDPEqualizedCombinedLoader(
            {"a": list(range(lengths[rank]))}, mode="max_size", equalize_ranks=equalize_ranks
        )
        # two epochs: the per-epoch __iter__ refresh and statelessness must both hold
        ret[rank] = [sum(1 for _ in loader) for _ in range(2)]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed not available")
class TestDDPEqualizedCombinedLoader:
    def test_no_op_when_not_distributed(self) -> None:
        """No process group -> _ddp_active False -> behaves exactly like CombinedLoader."""
        loader = DDPEqualizedCombinedLoader({"a": [0, 1, 2]}, mode="max_size")
        assert sum(1 for _ in loader) == 3
        assert loader._ddp_active is False

    def test_agrees_on_a_batch_during_the_step_before_it(self) -> None:
        reductions: list[Mock] = []

        def all_reduce(*args: Any, **kwargs: Any) -> Mock:
            reductions.append(Mock())
            return reductions[-1]

        module = "f9columnar.ml.ddp_combined_loader"
        with (
            patch(f"{module}.resolve_ddp_context", return_value=(0, 2)),
            patch(f"{module}.dist.is_initialized", return_value=True),
            patch(f"{module}.dist.get_backend", return_value="gloo"),
            patch(f"{module}.dist.all_reduce", all_reduce),
        ):
            loader = iter(DDPEqualizedCombinedLoader({"a": [0, 1]}, mode="max_size"))
            next(loader)
            assert [r.wait.called for r in reductions] == [True, False]

            next(loader)
            assert [r.wait.called for r in reductions] == [True, True, False]
            with pytest.raises(StopIteration):
                next(loader)

    def test_truncates_to_global_min_no_deadlock(self) -> None:
        manager = torch_mp.Manager()
        ret = manager.dict()
        # rank 0 has one more batch than rank 1 - the exact 1387-vs-1386 shape, shrunk.
        _spawn_with_timeout(_gloo_combined_loader_worker, (2, _free_port(), [5, 3], True, ret), nprocs=2, timeout=60.0)
        # both ranks yield the global minimum (3), both epochs, with no deadlock
        assert ret[0] == ret[1] == [3, 3], f"ranks disagreed / not truncated to min: {dict(ret)}"

    def test_unequalized_ranks_yield_every_batch(self) -> None:
        manager = torch_mp.Manager()
        ret = manager.dict()
        # validation and test run no collective per step, so a rank stopped early would only drop events
        _spawn_with_timeout(_gloo_combined_loader_worker, (2, _free_port(), [5, 3], False, ret), nprocs=2, timeout=60.0)
        assert ret[0] == [5, 5] and ret[1] == [3, 3], f"a rank dropped batches: {dict(ret)}"


# ---------------------------------------------------------------------------
# J. File-handle leak fixes (early stop / partial iteration / DDP cap)
# ---------------------------------------------------------------------------


def _open_data_fds(paths: list[str]) -> int:
    """Count this process's open file descriptors pointing at `paths` (Linux)."""
    targets = {os.path.realpath(p) for p in paths}
    fd_dir = f"/proc/{os.getpid()}/fd"
    n = 0
    for fd in os.listdir(fd_dir):
        try:
            tgt = os.path.realpath(os.path.join(fd_dir, fd))
        except OSError:
            continue
        if tgt in targets:
            n += 1
    return n


def _real_root_plan(
    dataset: FileDataset,
    step_size: int,
    num_workers: int = 1,
    step_size_split: bool = False,
    partitions: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """The plan `get_chunk_dataloader` builds for real ROOT files."""
    files = sorted(dataset.files)
    entries = prepare_file_entries(RootChunkReader(key=dataset.key), files, 1, partitions=partitions)
    plan = ChunkPlanner(
        dataset.name,
        entries.entry_ranges_dct,
        step_size,
        num_workers,
        divide_strategy="step_size" if step_size_split else "contiguous",
        partition_dct=entries.partition_dct,
        partitions=partitions,
    ).make()
    plan["file"] = [f"{file_name}:{dataset.key}" for file_name in plan["file"]]
    return plan


class TestHandleLeaks:
    def test_root_explicit_close_is_idempotent(self, simple_ntuples: FileDataset) -> None:
        df = _real_root_plan(simple_ntuples, step_size=2**10)
        it = ChunkLoaderIterator(simple_ntuples.name, df, RootChunkReader(filter_name=_filter_pt, cache_factor=0.0))
        next(it)
        it.close()
        it.close()  # second call must not raise
        assert cast(RootChunkReader, it.reader).tree is None

    def test_partitioned_close_closes_all_sub_iterators(self, simple_ntuples: FileDataset) -> None:
        partitions = {"small": [r"part[01]\."], "big": [r"part[2-9]\."]}
        df = _real_root_plan(simple_ntuples, step_size=2**10, step_size_split=True, partitions=partitions)
        cfg = PartitionedConfig(partitions=partitions, partition_mode="max_size", shuffle_partitions=False)
        it = PartitionedChunkLoaderIterator(simple_ntuples.name, df, cfg, RootChunkReader(filter_name=_filter_pt))
        next(it)  # opens one tree per partition
        sub_iterators = [cast(ChunkLoaderIterator, sub) for sub in it._sub_iterators.values()]
        trees = [cast(RootChunkReader, sub.reader) for sub in sub_iterators]
        assert any(reader.tree is not None for reader in trees)
        it.close()
        assert all(reader.tree is None for reader in trees)

    @pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc fd introspection")
    def test_hdf5_no_fd_leak_on_partial_iteration(self, ddp_padded_hdf5_files: list[str]) -> None:
        import gc

        base = _open_data_fds(ddp_padded_hdf5_files)
        with _ddp_env(0, 1):
            dl, _ = _pile_dataloader(
                name="t",
                files=ddp_padded_hdf5_files,
                collate_config=_HDF5_COLLATE,
                num_workers=0,
                batch_size=128,
                step_size=512,
            )
            it = iter(dl)
            next(it)
            assert _open_data_fds(ddp_padded_hdf5_files) > base  # open mid-iteration
            del it
        gc.collect()
        assert _open_data_fds(ddp_padded_hdf5_files) == base  # released after abandoning the iterator


# ---------------------------------------------------------------------------
# K. set_epoch reaches persistent workers (shared-memory epoch)
# ---------------------------------------------------------------------------


def _empty_root_dataset() -> ChunkIterableDataset:
    empty_df = pd.DataFrame({"worker_id": [], "file": [], "start": [], "stop": [], "step_size": [], "partition": []})
    return ChunkIterableDataset("t", empty_df, RootChunkReader(), base_seed=42)


def _epoch_probe_child(ds, forked_evt, updated_evt, ret) -> None:
    # Simulates a persistent DataLoader worker: forked once (at epoch 0), reused.
    forked_evt.set()
    updated_evt.wait(timeout=30)
    ret.value = int(ds._resolve_epoch())


@pytest.mark.skipif("fork" not in torch_mp.get_all_start_methods(), reason="needs fork start method")
class TestSetEpochReachesPersistentWorkers:
    def _run(self, ds) -> int:
        assert ds._epoch_shared.is_shared()  # epoch lives in shared memory
        ctx = torch_mp.get_context("fork")
        forked, updated, ret = ctx.Event(), ctx.Event(), ctx.Value("l", -1)

        ds.set_epoch(0)  # dataset is at epoch 0 when the worker forks
        proc = ctx.Process(target=_epoch_probe_child, args=(ds, forked, updated, ret))
        proc.start()
        try:
            assert forked.wait(timeout=30), "child never forked"
            ds.set_epoch(7)  # parent advances the epoch AFTER the worker was forked
            updated.set()
            proc.join(timeout=30)
        finally:
            if proc.is_alive():
                proc.terminate()
        assert proc.exitcode == 0
        return int(ret.value)

    def test_root(self) -> None:
        # Without the shared-memory epoch this returns 0 (stale); the fix returns 7.
        assert self._run(_empty_root_dataset()) == 7

    def test_hdf5(self) -> None:
        assert self._run(_empty_pile_dataset()) == 7
