import glob
import os
from pathlib import Path
from typing import Any

import awkward as ak
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from f9columnar.pipeline.dataloader import (
    ChunkLoaderIterator,
    PartitionedConfig,
    get_chunk_dataloader,
    prepare_file_entries,
)
from f9columnar.pipeline.planner import ChunkPlanner, DivideStrategy
from f9columnar.pipeline.readers import ChunkReader, ParquetChunkReader, Hdf5ChunkReader, get_chunk_reader
from f9columnar.analysis.dataset_builder import ReaderPhysicsDataset
from f9columnar.analysis.histograms import HistogramProcessor
from f9columnar.pipeline.pile_writer import PileWriterProcessor
from f9columnar.pipeline.processors import CheckpointProcessor, ProcessorsGraph
from f9columnar.analysis.run import ColumnarEventLoop

FILE_SIZES = [("/tmp/file0.root", 100), ("/tmp/file1.root", 200), ("/tmp/file2.root", 150), ("/tmp/file3.root", 300)]


@pytest.mark.parametrize("step_size_split", [False, True])
def test_plan_covers_every_entry_once(step_size_split: bool) -> None:
    strategy: DivideStrategy = "step_size" if step_size_split else "contiguous"
    plan = ChunkPlanner("t", {f: (0, n) for f, n in FILE_SIZES}, 64, 3, divide_strategy=strategy).make()

    covered = 0
    for file_name, size in FILE_SIZES:
        rows = plan[plan["file"] == file_name].sort_values("start")
        assert rows["start"].tolist()[0] == 0
        assert rows["stop"].tolist()[-1] == size
        assert (rows["start"].tolist()[1:] == rows["stop"].tolist()[:-1]) or len(rows) == 1
        covered += int((rows["stop"] - rows["start"]).sum())

    assert covered == sum(n for _, n in FILE_SIZES)


def test_file_split_deals_whole_files_round_robin() -> None:
    plan = ChunkPlanner("t", {f: (0, n) for f, n in FILE_SIZES}, 64, 3, divide_strategy="whole_file").make()

    assert plan["worker_id"].tolist() == [0, 1, 2, 0]
    assert plan["start"].tolist() == [0, 0, 0, 0]
    assert plan["stop"].tolist() == [100, 200, 150, 300]
    assert plan["step_size"].tolist() == [64, 64, 64, 64]


def test_divide_strategy_is_checked() -> None:
    with pytest.raises(ValueError, match="Invalid divide_strategy"):
        ChunkPlanner("t", {"a": (0, 10)}, 4, 1, divide_strategy="by_the_moon")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="needs `partitions`"):
        ChunkPlanner("t", {"a": (0, 10)}, 4, 1, divide_strategy="equal_partition_chunks")


N_EVENTS = 50
PT = np.zeros((N_EVENTS, 4), dtype="f4")
for event in range(N_EVENTS):
    PT[event, : event % 4] = np.arange(1, event % 4 + 1)
LABEL = np.arange(N_EVENTS, dtype="i4") % 2
INDEX = np.arange(N_EVENTS, dtype="i8")


def _expected_pt() -> list[list[float]]:
    out = []
    for event in range(N_EVENTS):
        out.append(PT[event, : event % 4].tolist())
    return out


@pytest.fixture
def parquet_files(tmp_path: Path) -> list[str]:
    paths = []
    for part, rows in enumerate((slice(0, 30), slice(30, 50))):
        path = tmp_path / f"events_{part}.parquet"
        table = pa.table(
            {
                "part_pt": pa.array(_expected_pt()[rows], pa.list_(pa.float32())),
                "label": pa.array(LABEL[rows].tolist(), pa.int32()),
                "index": pa.array(INDEX[rows].tolist(), pa.int64()),
            }
        )
        pq.write_table(table, path, row_group_size=8)
        paths.append(str(path))

    return paths


@pytest.fixture
def raw_hdf5_files(tmp_path: Path) -> list[str]:
    paths = []
    for part, rows in enumerate((slice(0, 30), slice(30, 50))):
        path = tmp_path / f"events_{part}.h5"
        with h5py.File(path, "w") as handle:
            handle["clus_pt"] = PT[rows]
            handle["labels"] = LABEL[rows]
            handle["index"] = INDEX[rows]
        paths.append(str(path))

    return paths


RAW_LAYOUT = {
    "flat": {"labels": "label", "index": "index"},
    "jagged": {"clus": {"datasets": {"clus_pt": "part_pt"}, "mask": {"kind": "nonzero", "column": "clus_pt"}}},
}


def _readers(parquet_files: list[str], raw_hdf5_files: list[str]) -> list[tuple[str, list[str], ChunkReader]]:
    return [
        ("parquet", parquet_files, ParquetChunkReader()),
        ("hdf5", raw_hdf5_files, Hdf5ChunkReader(RAW_LAYOUT)),
    ]


def test_prepare_file_entries_counts_and_skips(parquet_files: list[str], tmp_path: Path) -> None:
    entries = prepare_file_entries(ParquetChunkReader(), parquet_files, 2)
    assert entries.entry_ranges_dct == {parquet_files[0]: (0, 30), parquet_files[1]: (0, 20)}
    assert entries.total_num_entries == 50

    ranged = prepare_file_entries(
        ParquetChunkReader(), parquet_files, 1, file_entry_ranges={parquet_files[0]: (5, 999)}
    )
    assert ranged.entry_ranges_dct[parquet_files[0]] == (5, 30)

    with pytest.raises(RuntimeError, match="does not exist"):
        prepare_file_entries(ParquetChunkReader(), [str(tmp_path / "missing.parquet")], 1)


def test_chunk_iterator_reports_every_chunk(parquet_files: list[str]) -> None:
    plan = pd.DataFrame(
        {"worker_id": [0, 0], "file": parquet_files, "start": [0, 0], "stop": [30, 20], "step_size": [8, 8]}
    )
    iterator = ChunkLoaderIterator(
        "t", plan, ParquetChunkReader(), files_desc_dct={"events_0.parquet": {"is_data": False}}
    )

    seen = []
    for result in iterator:
        assert isinstance(result, tuple)
        arrays, reports = result
        assert set(reports) >= {"name", "worker_id", "file_path", "file", "start", "stop"}
        assert reports["stop"] - reports["start"] == len(arrays)
        seen.extend(arrays["index"].tolist())

    assert seen == INDEX.tolist()

    # the file is closed after exhaustion
    with pytest.raises(RuntimeError, match="Open a file"):
        iterator.reader.read(0, 1)


@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.parametrize("step_size_split", [False, True])
def test_chunk_dataloader_reads_every_event_once(
    parquet_files: list[str], raw_hdf5_files: list[str], num_workers: int, step_size_split: bool
) -> None:
    for name, files, reader in _readers(parquet_files, raw_hdf5_files):
        result = get_chunk_dataloader(name, files, reader, 7, num_workers, step_size_split=step_size_split)
        assert result is not None
        dataloader, total, plan = result
        assert total == N_EVENTS

        seen = []
        for arrays, reports in dataloader:
            assert int(reports["worker_id"]) in plan["worker_id"].tolist()
            seen.extend(arrays["index"].tolist())

        assert sorted(seen) == INDEX.tolist()


def test_equalized_partitions_are_refused_for_whole_file_readers(parquet_files: list[str]) -> None:
    config = PartitionedConfig(
        partitions={"a": ["events_0"], "b": ["events_1"]}, partition_mode="max_size", equalize_partition_chunks=True
    )

    with pytest.raises(ValueError, match="reads whole files"):
        get_chunk_dataloader(
            "t", parquet_files, ParquetChunkReader(), 7, 2, step_size_split=True, partitioned_config=config
        )


def test_chunk_dataloader_returns_none_without_entries(tmp_path: Path) -> None:
    path = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"a": pa.array([], pa.int32())}), path)

    assert get_chunk_dataloader("t", [str(path)], ParquetChunkReader(), 4, 0) is None


def test_whole_file_reader_gets_files_not_windows(parquet_files: list[str]) -> None:
    result = get_chunk_dataloader("t", parquet_files, ParquetChunkReader(), 7, 2, step_size_split=True)
    assert result is not None
    _, _, plan = result
    assert len(plan) == 2
    assert plan["worker_id"].tolist() == [0, 1]


@pytest.mark.parametrize("num_workers", [0, 2])
def test_reader_dataset_writes_piles_through_the_event_loop(
    parquet_files: list[str], raw_hdf5_files: list[str], tmp_path: Path, num_workers: int
) -> None:
    totals = {}
    for name, files, reader in _readers(parquet_files, raw_hdf5_files):
        output = tmp_path / f"piles_{name}_{num_workers}"
        writer = PileWriterProcessor(
            output_files_path=str(output),
            flat_column_names=["label", "index"],
            jagged_column_names={"clus": ["part_pt"]},
            n_piles=2,
            pile_assignment="deque",
            varlen=True,
            max_workers=max(num_workers, 1),
            default_chunk_shape=8,
        )
        graph = ProcessorsGraph()
        graph.add(CheckpointProcessor("input"), writer, CheckpointProcessor("output"))
        graph.chain()

        dataset = ReaderPhysicsDataset(name, files, is_data=False, reader=reader)
        dataset.setup_dataloader(step_size=7, num_workers=num_workers, step_size_split=True)
        dataset.init_dataloader(processors=graph)

        ColumnarEventLoop(mc_datasets=[dataset], postprocessors_graph=None).run(mc_only=True)

        indices, pts = [], []
        for pile in sorted(glob.glob(os.path.join(output, "p*.hdf5"))):
            with h5py.File(pile) as handle:
                indices.extend(handle["events"]["index"][:].tolist())
                culens = handle["clus_culens"][:]
                packed = handle["clus"]["part_pt"][:]
                pts.extend(ak.unflatten(packed, np.diff(culens)).tolist())

        order = np.argsort(indices)
        assert sorted(indices) == INDEX.tolist()
        assert [pts[i] for i in order] == _expected_pt()
        totals[name] = len(indices)

    assert totals == {"parquet": N_EVENTS, "hdf5": N_EVENTS}


def test_get_chunk_reader_builds_a_working_reader(raw_hdf5_files: list[str]) -> None:
    reader = get_chunk_reader("hdf5", fields=["label"], layout=RAW_LAYOUT)
    assert reader.num_entries(raw_hdf5_files[1]) == 20


class IndexHistogram(HistogramProcessor):
    """Count the events by their `index`."""

    def __init__(self) -> None:
        super().__init__(prefix="index")
        # one bin per index, centred on it
        self.make_hist1d("index", nbins=N_EVENTS, lower=-0.5, upper=N_EVENTS - 0.5)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        self.fill_hist1d("index", ak.to_numpy(arrays["index"]))
        return {"arrays": arrays}


@pytest.mark.parametrize("num_workers", [0, 2])
def test_payloads_at_end_sends_the_payloads_once_after_the_last_chunk(
    raw_hdf5_files: list[str], num_workers: int
) -> None:
    graph = ProcessorsGraph(payloads_at_end=True)
    graph.add(CheckpointProcessor("input"), IndexHistogram())
    graph.chain()

    dataset = ReaderPhysicsDataset("t", raw_hdf5_files, is_data=False, reader=Hdf5ChunkReader(RAW_LAYOUT))
    dataset.setup_dataloader(step_size=7, num_workers=num_workers)
    dataset.init_dataloader(processors=graph)
    assert dataset.dataloader is not None

    n_events = 0
    counts = np.zeros(N_EVENTS)
    finished: list[int] = []
    for leaf_results in dataset.dataloader:
        metadata: dict[str, Any] = leaf_results["metadata"]
        worker = int(metadata["worker_id"])
        assert worker not in finished

        n_events += metadata["n_events"].get("input", 0)

        # the chunks send no payloads, the last item of a worker sends them all and counts no events
        if metadata["save_payloads"]:
            assert metadata["n_events"] == {}
            for payload in metadata["save_payloads"].values():
                counts += payload["hists"]["nominal"]["index"].values()

            finished.append(worker)

    assert sorted(finished) == list(range(max(num_workers, 1)))
    assert n_events == N_EVENTS
    assert counts.tolist() == [1.0] * N_EVENTS


def test_a_resumable_dataset_refuses_payloads_at_end(raw_hdf5_files: list[str]) -> None:
    graph = ProcessorsGraph(payloads_at_end=True)
    graph.add(CheckpointProcessor("input"))

    with pytest.raises(ValueError, match="resumable"):
        get_chunk_dataloader("t", raw_hdf5_files, Hdf5ChunkReader(RAW_LAYOUT), 7, 0, processors=graph, resumable=True)
