"""Training loaders over every file reader, not just ROOT and HDF5 piles."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from f9columnar.ml.sources import CombinedSourcesBuilder

N_EVENTS = 400
EVENT_NUMBER = np.arange(N_EVENTS, dtype=np.int64)
LABEL = (EVENT_NUMBER % 2).astype(np.int64)
JET_PT = [[1.0 + i, 2.0 + i][: 1 + i % 2] for i in range(N_EVENTS)]


@pytest.fixture
def parquet_source_files(tmp_path: Path) -> list[str]:
    paths = []
    for part, rows in enumerate((slice(0, 250), slice(250, N_EVENTS))):
        table = pa.table(
            {
                "eventNumber": pa.array(EVENT_NUMBER[rows].tolist(), pa.int64()),
                "y": pa.array(LABEL[rows].tolist(), pa.int64()),
                "jet_pt": pa.array(JET_PT[rows], pa.list_(pa.float32())),
            }
        )
        path = tmp_path / f"events_{part}.parquet"
        pq.write_table(table, path, row_group_size=64)
        paths.append(str(path))

    return paths


@pytest.fixture
def npz_source_files(tmp_path: Path) -> list[str]:
    paths = []
    for part, rows in enumerate((slice(0, 250), slice(250, N_EVENTS))):
        padded = np.zeros((len(EVENT_NUMBER[rows]), 2), dtype=np.float32)
        for row, values in enumerate(JET_PT[rows]):
            padded[row, : len(values)] = values

        path = tmp_path / f"events_{part}.npz"
        # (events, objects, columns), the shape the positional layout maps
        np.savez(path, eventNumber=EVENT_NUMBER[rows], y=LABEL[rows], X=padded[:, :, None])
        paths.append(str(path))

    return paths


NPZ_LAYOUT = {
    "flat": {"eventNumber": "eventNumber", "y": "y"},
    "jagged": {"jets": {"dataset": "X", "columns": ["jet_pt"], "mask": {"kind": "nonzero", "column": "jet_pt"}}},
}


def _source(reader: str, paths: list[str], **data: Any) -> dict[str, Any]:
    return {
        "sources": [
            {
                "name": f"{reader}_source",
                "id": 0,
                "data": {
                    "reader": reader,
                    "paths": paths,
                    "step_size": 64,
                    "num_workers": 0,
                    "shuffle": True,
                    **data,
                },
                "collate": {
                    "modalities": {"events": ["eventNumber", "y"], "jets": ["jet_pt"]},
                    "layout": "varlen",
                },
                "sampling": {"batch_size": 32},
            }
        ],
        "mixing": {"weight_strategy": "user_specified", "combined_mode": "max_size_cycle"},
    }


def _drain(config: dict[str, Any], source_name: str) -> tuple[int, list[int], list[int]]:
    """Iterate the combined loader and return the batch count, the events and the objects per batch."""
    loader = CombinedSourcesBuilder(config).build()

    n_batches, seen, objects = 0, [], []
    for batch in loader:
        modalities = batch[0][source_name][0]
        seen.extend(modalities["events"][0]["eventNumber"].tolist())
        objects.append(int(modalities["jets"][0]["jet_pt"].shape[0]))
        n_batches += 1

    return n_batches, seen, objects


def test_parquet_source_trains(parquet_source_files: list[str]) -> None:
    n_batches, seen, objects = _drain(_source("parquet", parquet_source_files), "parquet_source")

    assert n_batches == math.ceil(N_EVENTS / 32)  # the last batch is partial, drop_last is off
    assert sorted(seen) == EVENT_NUMBER.tolist()  # every event exactly once
    assert seen != sorted(seen)  # data.shuffle reordered them
    assert all(count > 0 for count in objects)


def test_npz_source_trains(npz_source_files: list[str]) -> None:
    n_batches, seen, _ = _drain(_source("npz", npz_source_files, layout=NPZ_LAYOUT), "npz_source")

    assert n_batches == math.ceil(N_EVENTS / 32)
    assert sorted(seen) == EVENT_NUMBER.tolist()


def test_partitioned_parquet_source_trains(parquet_source_files: list[str]) -> None:
    config = _source("parquet", parquet_source_files)
    config["sources"][0]["partitioned"] = {
        "partitions": {"a": [r"events_0"], "b": [r"events_1"]},
        "partition_mode": "max_size_cycle",
    }

    n_batches, seen, _ = _drain(config, "parquet_source")

    # the partitions are cycled, so every batch mixes both files
    assert n_batches > 0
    assert set(seen) <= set(EVENT_NUMBER.tolist())
