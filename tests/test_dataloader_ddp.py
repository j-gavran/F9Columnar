import glob
import os
from contextlib import contextmanager
from typing import Iterator
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from f9columnar.ak_collate_fn import CollateConfig
from f9columnar.dataset_builder import RootPhysicsDataset
from f9columnar.hdf5_dataloader import (
    Hdf5IterableDataset,
    Hdf5IteratorDfMaker,
    get_hdf5_dataloader,
)
from f9columnar.hdf5_writer import Hdf5WriterProcessor
from f9columnar.processors import CheckpointProcessor, ProcessorsGraph
from f9columnar.root_dataloader import (
    PartitionedRootConfig,
    RootFiles,
    RootIterableDataset,
    UprootIteratorsDfMaker,
    get_root_dataloader,
)
from f9columnar.run import ColumnarEventLoop
from f9columnar.utils.helpers import resolve_ddp_context

from tests.conftest import FileDataset, test_data_dir

# ---------------------------------------------------------------------------
# Helpers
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
# B. UprootIteratorsDfMaker sharding (synthetic file metadata stub)
# ---------------------------------------------------------------------------


def _stub_root_files(file_sizes: list[tuple[str, int]]) -> RootFiles:
    """Build a RootFiles object that looks like `_prepare_root_files` returned it."""
    file_names = [f for f, _ in file_sizes]
    rf = RootFiles(file_names=file_names, key="tree")
    rf.num_entries_dct = dict(file_sizes)
    rf.entry_ranges_dct = {f: (0, n) for f, n in file_sizes}
    rf.partition_dct = {}
    rf.total_num_entries = sum(n for _, n in file_sizes)
    rf.total_file_size = 0.0
    return rf


def _patch_prepare(file_sizes: list[tuple[str, int]], partition_dct: dict[str, str] | None = None):
    """Return a context manager that stubs `UprootIteratorsDfMaker._prepare_root_files`."""
    total = sum(n for _, n in file_sizes)

    def stub(self: UprootIteratorsDfMaker) -> RootFiles:
        rf = _stub_root_files(file_sizes)
        if partition_dct is not None:
            rf.partition_dct = dict(partition_dct)
        # Mirror the side-effects performed by the real method.
        self.total_num_entries = total
        self.entry_ranges_dct = rf.entry_ranges_dct
        self.all_num_entries_dct = rf.num_entries_dct
        self.partition_dct = rf.partition_dct
        return rf

    return patch.object(UprootIteratorsDfMaker, "_prepare_root_files", stub)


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


def _make_root_maker(
    file_sizes: list[tuple[str, int]],
    *,
    rank: int,
    world_size: int,
    step_size: int = 50,
    num_workers: int = 2,
    step_size_split: bool = False,
    partitions: dict[str, list[str]] | None = None,
    equalize_partition_chunks: bool = False,
) -> UprootIteratorsDfMaker:
    return UprootIteratorsDfMaker(
        "test",
        [f for f, _ in file_sizes],
        "tree",
        step_size=step_size,
        num_workers=num_workers,
        step_size_split=step_size_split,
        partitions=partitions,
        equalize_partition_chunks=equalize_partition_chunks,
        rank=rank,
        world_size=world_size,
    )


class TestRootSharding:
    """Properties of `UprootIteratorsDfMaker.make()` under DDP."""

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
        with _patch_prepare(root_file_sizes):
            df1 = _make_root_maker(root_file_sizes, rank=0, world_size=1, step_size_split=step_size_split).make()
            shard_dfs = [
                _make_root_maker(root_file_sizes, rank=r, world_size=world_size, step_size_split=step_size_split).make()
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
        with _patch_prepare(root_file_sizes):
            for rank in range(4):
                df = _make_root_maker(
                    root_file_sizes,
                    rank=rank,
                    world_size=4,
                    step_size_split=step_size_split,
                    num_workers=num_workers,
                ).make()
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

        with _patch_prepare(file_sizes, partition_dct=partition_dct):
            df1 = _make_root_maker(
                file_sizes,
                rank=0,
                world_size=1,
                step_size=20,
                num_workers=2,
                step_size_split=True,
                partitions=partitions,
            ).make()
            df2a = _make_root_maker(
                file_sizes,
                rank=0,
                world_size=2,
                step_size=20,
                num_workers=2,
                step_size_split=True,
                partitions=partitions,
            ).make()
            df2b = _make_root_maker(
                file_sizes,
                rank=1,
                world_size=2,
                step_size=20,
                num_workers=2,
                step_size_split=True,
                partitions=partitions,
            ).make()

        # Both ranks see both partitions
        assert set(df2a["partition"].dropna().unique()) == {"A", "B"}
        assert set(df2b["partition"].dropna().unique()) == {"A", "B"}

        # Disjoint and complete
        baseline = _covered_entries(df1)
        assert _covered_entries(df2a) | _covered_entries(df2b) == baseline
        assert not (_covered_entries(df2a) & _covered_entries(df2b))

    def test_equalize_partition_empty_guard_raises(self) -> None:
        """A partition smaller than step_size produces 1 chunk total - under
        world_size=2 one rank gets it, the other gets zero of that partition.
        The guard must fire."""
        file_sizes = [("/tmp/big.root", 1000), ("/tmp/tiny.root", 10)]
        partition_dct = {"/tmp/big.root": "big", "/tmp/tiny.root": "tiny"}
        partitions = {"big": [r"^big\.root$"], "tiny": [r"^tiny\.root$"]}

        with _patch_prepare(file_sizes, partition_dct=partition_dct):
            failed = []
            for rank in (0, 1):
                try:
                    _make_root_maker(
                        file_sizes,
                        rank=rank,
                        world_size=2,
                        step_size=50,
                        num_workers=1,
                        step_size_split=True,
                        partitions=partitions,
                        equalize_partition_chunks=True,
                    ).make()
                except RuntimeError as e:
                    failed.append((rank, str(e)))

        # At least one rank must raise (the one that lost the tiny partition's only chunk
        # gets a different empty set than the one that lost big - both scenarios are
        # acceptable, but the guard must catch at least one).
        assert failed, "guard did not fire on any rank"
        for rank, msg in failed:
            assert "equalize_partition_chunks=True" in msg
            assert f"Rank {rank}/2" in msg
            assert "zero chunks for partition" in msg


# ---------------------------------------------------------------------------
# C. Hdf5IteratorDfMaker sharding (synthetic pile metadata)
# ---------------------------------------------------------------------------


@pytest.fixture
def hdf5_pile_metadata() -> dict[str, dict]:
    return {f"/tmp/file{i}.h5:p{i}": {"shape": (size,)} for i, size in enumerate([100, 200, 150, 300, 250, 180])}


def _make_hdf5_maker(
    metadata: dict[str, dict],
    *,
    rank: int,
    world_size: int,
    step_size: int | None = 50,
    num_workers: int = 2,
) -> Hdf5IteratorDfMaker:
    """Build a maker and stub out `_log_info` so it doesn't try to stat
    nonexistent synthetic files."""
    total = sum(m["shape"][0] for m in metadata.values())
    maker = Hdf5IteratorDfMaker(
        "test",
        metadata,
        step_size,
        num_workers,
        (total,),
        rank=rank,
        world_size=world_size,
    )
    # Patch on the instance to avoid disk lookups in `_log_info`.
    maker._log_info = lambda: None  # type: ignore[method-assign]
    return maker


class TestHdf5Sharding:
    @pytest.mark.parametrize("world_size", [2, 3, 4])
    def test_per_rank_shards_are_disjoint_and_cover_global(
        self,
        hdf5_pile_metadata: dict[str, dict],
        world_size: int,
    ) -> None:
        df1 = _make_hdf5_maker(hdf5_pile_metadata, rank=0, world_size=1).make()
        shard_dfs = [
            _make_hdf5_maker(hdf5_pile_metadata, rank=r, world_size=world_size).make() for r in range(world_size)
        ]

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
            df = _make_hdf5_maker(
                hdf5_pile_metadata,
                rank=rank,
                world_size=4,
                num_workers=num_workers,
            ).make()
            if len(df) > 0:
                assert df["worker_id"].min() >= 0
                assert df["worker_id"].max() < num_workers

    def test_per_rank_entry_totals_match_global(self, hdf5_pile_metadata: dict[str, dict]) -> None:
        global_total = sum(m["shape"][0] for m in hdf5_pile_metadata.values())
        for world_size in (2, 3, 4):
            shards = [
                _make_hdf5_maker(hdf5_pile_metadata, rank=r, world_size=world_size).make() for r in range(world_size)
            ]
            assert sum(_row_entries(s) for s in shards) == global_total


# ---------------------------------------------------------------------------
# D. RootIterableDataset shuffle seed mixes rank
# ---------------------------------------------------------------------------


class TestShuffleSeedMixesRank:
    def _make_root_dataset(self) -> RootIterableDataset:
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
        return RootIterableDataset("t", empty_df, base_seed=42)

    def _make_hdf5_dataset(self) -> Hdf5IterableDataset:
        # Build with mocked-out file scan
        with (
            patch.object(Hdf5IterableDataset, "_setup_piles", lambda self: {}),
            patch.object(Hdf5IterableDataset, "_get_total_shape", lambda self: (0,)),
            patch.object(
                Hdf5IterableDataset,
                "_get_df_iterators",
                lambda self: pd.DataFrame(
                    {
                        "worker_id": [],
                        "file": [],
                        "start": [],
                        "stop": [],
                        "step_size": [],
                    }
                ),
            ),
            patch("f9columnar.hdf5_dataloader.get_hdf5_metadata", lambda f: {"varlen": False}),
        ):
            return Hdf5IterableDataset(
                "t",
                files=["/tmp/x.h5"],
                modalities={},
                step_size=10,
                num_workers=1,
                base_seed=42,
            )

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
# E. Hdf5IterableDataset.set_epoch and seeded shuffle
# ---------------------------------------------------------------------------


class TestHdf5ShuffleAndEpoch:
    @pytest.fixture
    def hdf5_dataset(self) -> Hdf5IterableDataset:
        with (
            patch.object(Hdf5IterableDataset, "_setup_piles", lambda self: {}),
            patch.object(Hdf5IterableDataset, "_get_total_shape", lambda self: (0,)),
            patch.object(
                Hdf5IterableDataset,
                "_get_df_iterators",
                lambda self: pd.DataFrame(
                    {
                        "worker_id": [],
                        "file": [],
                        "start": [],
                        "stop": [],
                        "step_size": [],
                    }
                ),
            ),
            patch("f9columnar.hdf5_dataloader.get_hdf5_metadata", lambda f: {"varlen": False}),
        ):
            return Hdf5IterableDataset(
                "t",
                files=["/tmp/x.h5"],
                modalities={},
                step_size=10,
                num_workers=1,
                base_seed=42,
            )

    def test_set_epoch_method_exists(self, hdf5_dataset: Hdf5IterableDataset) -> None:
        assert callable(getattr(hdf5_dataset, "set_epoch", None))

    def test_set_epoch_is_used_by_shuffle_seed(self, hdf5_dataset: Hdf5IterableDataset) -> None:
        hdf5_dataset.set_epoch(0)
        seed_a = hdf5_dataset._shuffle_seed(worker_id=0, epoch=hdf5_dataset._resolve_epoch())
        hdf5_dataset.set_epoch(5)
        seed_b = hdf5_dataset._shuffle_seed(worker_id=0, epoch=hdf5_dataset._resolve_epoch())
        assert seed_a != seed_b

    def test_resolve_epoch_falls_back_to_counter(self, hdf5_dataset: Hdf5IterableDataset) -> None:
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
    """Build and exhaust a `get_root_dataloader` under the given DDP context."""
    with _ddp_env(rank, world_size):
        result = get_root_dataloader(
            simple_ntuples.name,
            files=simple_ntuples.files,
            key=simple_ntuples.key,
            step_size=step_size,
            num_workers=num_workers,
            processors=None,
            filter_name=_filter_pt,
            step_size_split=step_size_split,
        )
        assert result is not None
        dl, total, df = result

        seen = 0
        for arrays, _ in dl:
            seen += len(arrays)

    return seen, total, df


class TestEndToEndRoot:
    """End-to-end DDP simulation through `get_root_dataloader` with real fixtures."""

    def test_world_size_1_consumes_all_events(self, simple_ntuples: FileDataset) -> None:
        seen, total, _ = _iterate_root_dataloader(simple_ntuples, rank=0, world_size=1)
        assert total == simple_ntuples.total_events
        assert seen == total

    @pytest.mark.parametrize("step_size_split", [False, True])
    def test_two_ranks_cover_total_without_overlap(
        self,
        simple_ntuples: FileDataset,
        step_size_split: bool,
    ) -> None:
        seen_a, total_a, df_a = _iterate_root_dataloader(
            simple_ntuples,
            rank=0,
            world_size=2,
            step_size_split=step_size_split,
        )
        seen_b, total_b, df_b = _iterate_root_dataloader(
            simple_ntuples,
            rank=1,
            world_size=2,
            step_size_split=step_size_split,
        )

        assert total_a == total_b == simple_ntuples.total_events

        # Combined per-rank reads equal the global event count
        assert seen_a + seen_b == simple_ntuples.total_events

        # DataFrames cover disjoint entries
        cov_a = _covered_entries(df_a)
        cov_b = _covered_entries(df_b)
        assert not (cov_a & cov_b)


# ---------------------------------------------------------------------------
# G. End-to-end via get_hdf5_dataloader (real HDF5 fixture files)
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
    """Build and exhaust a `get_hdf5_dataloader` under the given DDP context."""
    with _ddp_env(rank, world_size):
        dl, total = get_hdf5_dataloader(
            name="t",
            files=hdf5_files,
            collate_config=CollateConfig(modalities={"events": ["run_number"]}, combine_varlen_objects=False),
            num_workers=num_workers,
            batch_size=batch_size,
            step_size=step_size,
        )
        assert dl is not None

        df = dl.dataset.worker_iterators_df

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

    writer = Hdf5WriterProcessor(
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
    """End-to-end DDP simulation through `get_hdf5_dataloader` with real fixtures."""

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
