import logging
import pickle
from pathlib import Path

import awkward as ak
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import uproot

from f9columnar.pipeline.readers import (
    HdfStoreChunkReader,
    MaskRule,
    NpzChunkReader,
    ParquetChunkReader,
    PileChunkReader,
    Hdf5ChunkReader,
    ReaderLayout,
    RootChunkReader,
    get_chunk_reader,
    to_jagged,
    to_native,
)

# four events: per-object pt values, zero padded to three slots
PT = np.array([[5.0, 3.0, 0.0], [1.0, 0.0, 0.0], [7.0, 6.0, 2.0], [0.0, 0.0, 0.0]], dtype="f4")
ETA = np.array([[0.5, 0.3, 0.0], [0.1, 0.0, 0.0], [0.7, 0.6, 0.2], [0.0, 0.0, 0.0]], dtype="f4")
LABEL = np.array([1, 0, 1, 0], dtype="i4")
COUNTS = [2, 1, 3, 0]


def _jagged(values: np.ndarray) -> list[list[float]]:
    out = []
    for row, count in zip(values, COUNTS):
        out.append(row[:count].tolist())
    return out


def _assert_jagged_close(actual: ak.Array, expected: list[list[float]]) -> None:
    assert len(actual) == len(expected)
    for actual_row, expected_row in zip(actual.tolist(), expected):
        assert actual_row == pytest.approx(expected_row)


def test_to_native_converts_big_endian() -> None:
    array = np.array([1.0, 2.0], dtype=">f4")
    assert to_native(array).dtype.byteorder in ("=", "<", "|")
    assert ak.Array({"a": to_native(array)})["a"].tolist() == [1.0, 2.0]


def test_to_jagged_keeps_masked_slots() -> None:
    jagged = to_jagged(PT, PT != 0)
    assert jagged.tolist() == _jagged(PT)
    assert str(jagged.type) == "4 * var * float32"


def test_min_value_mask_drops_low_and_empty_slots() -> None:
    column = np.array([[5.0, 0.2, 1.0], [np.nan, 3.0, 0.0]])
    mask = MaskRule("min_value", "pt", min_value=1.0).apply(column)
    assert mask.tolist() == [[True, False, True], [False, True, False]]


def test_layout_rejects_ambiguous_shapes() -> None:
    with pytest.raises(ValueError, match="exactly one of"):
        ReaderLayout({"flat": {"x": {"prefix": "a_", "columns": ["b"]}}})

    with pytest.raises(ValueError, match="mask"):
        ReaderLayout({"jagged": {"m": {"datasets": {"x": "x"}}}})

    with pytest.raises(ValueError, match="not in `columns`"):
        ReaderLayout({"jagged": {"m": {"dataset": "x", "columns": ["a"], "mask": {"kind": "nonzero", "column": "b"}}}})

    with pytest.raises(ValueError, match="at least one"):
        ReaderLayout({})


@pytest.fixture
def parquet_file(tmp_path: Path) -> str:
    path = tmp_path / "events.parquet"
    table = pa.table(
        {
            "part_pt": pa.array(_jagged(PT), pa.list_(pa.float32())),
            "part_flag": pa.array([[True, False], [True], [False, False, True], []], pa.list_(pa.bool_())),
            "label": pa.array(LABEL.tolist(), pa.int32()),
        }
    )
    pq.write_table(table, path, row_group_size=3)
    return str(path)


def test_parquet_reader_counts_and_slices(parquet_file: str) -> None:
    reader = ParquetChunkReader(fields=["part_pt", "label"])

    assert reader.num_entries(parquet_file) == 4

    reader.open(parquet_file)
    arrays = reader.read(1, 3)
    assert arrays.fields == ["part_pt", "label"]
    assert arrays["part_pt"].tolist() == _jagged(PT)[1:3]
    assert arrays["label"].tolist() == [0, 1]
    assert "?" not in str(arrays["part_pt"].type)
    reader.close()


def test_parquet_reader_takes_large_list_columns(tmp_path: Path) -> None:
    """`ak.to_parquet` writes large_list where pyarrow writes list, both are jagged columns."""
    path = tmp_path / "awkward.parquet"
    ak.to_parquet(ak.Array({"label": LABEL.tolist(), "part_pt": _jagged(PT)}), path)

    reader = ParquetChunkReader(fields=["label", "part_pt"])
    reader.open(str(path))
    arrays = reader.read(1, 4)
    reader.close()

    assert arrays["part_pt"].tolist() == _jagged(PT)[1:4]
    assert arrays["label"].tolist() == LABEL[1:4].tolist()


def test_parquet_reader_skips_fields_the_file_does_not_have(
    parquet_file: str, caplog: pytest.LogCaptureFixture
) -> None:
    reader = ParquetChunkReader(fields=["label", "computed_later"])

    with caplog.at_level(logging.INFO):
        reader.open(parquet_file)

    assert reader.read(0, 4).fields == ["label"]
    assert "computed_later" in caplog.text
    reader.close()


def test_parquet_reader_iterates_windows_inside_the_range(parquet_file: str) -> None:
    reader = ParquetChunkReader()
    reader.open(parquet_file)

    chunks = list(reader.iter_chunks(1, 4, 2))
    assert [(start, stop) for _, start, stop in chunks] == [(1, 2), (2, 4)]
    assert ak.concatenate([arrays for arrays, _, _ in chunks])["part_pt"].tolist() == _jagged(PT)[1:]
    assert str(chunks[1][0]["part_flag"].type) == "2 * var * bool"
    reader.close()


@pytest.fixture
def raw_hdf5_file(tmp_path: Path) -> str:
    path = tmp_path / "raw.h5"
    tracks = np.zeros((4, 3), dtype=[("pt", "f4"), ("valid", "?")])
    tracks["pt"] = PT
    tracks["valid"] = PT != 0

    with h5py.File(path, "w") as handle:
        handle["clus_pt"] = PT.astype(">f4")
        handle["clus_eta"] = ETA
        handle["labels"] = LABEL
        handle["jets"] = np.array([(1.0, 10), (2.0, 20), (3.0, 30), (4.0, 40)], dtype=[("pt", "f4"), ("n", "i4")])
        handle["tracks"] = tracks
        handle["pf"] = np.stack([PT, ETA], axis=-1)

    return str(path)


RAW_LAYOUT = {
    "flat": {"labels": "y", "jets": {"prefix": "jet_", "fields": ["pt"]}},
    "jagged": {
        "clus": {
            "datasets": {"clus_pt": "clus_pt", "clus_eta": "clus_eta"},
            "mask": {"kind": "nonzero", "column": "clus_pt"},
        },
        "trk": {"dataset": "tracks", "prefix": "trk_", "mask": {"kind": "field", "column": "valid"}},
        "pf": {"dataset": "pf", "columns": ["pf_pt", "pf_eta"], "mask": {"kind": "nonzero", "column": "pf_pt"}},
    },
}


def test_raw_hdf5_reader_maps_every_layout_shape(raw_hdf5_file: str) -> None:
    reader = Hdf5ChunkReader(RAW_LAYOUT)

    assert reader.num_entries(raw_hdf5_file) == 4

    reader.open(raw_hdf5_file)
    arrays = reader.read(0, 4)
    assert set(arrays.fields) == {"y", "jet_pt", "clus_pt", "clus_eta", "trk_pt", "pf_pt", "pf_eta"}
    assert arrays["y"].tolist() == LABEL.tolist()
    assert arrays["jet_pt"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert arrays["clus_pt"].tolist() == _jagged(PT)
    _assert_jagged_close(arrays["clus_eta"], _jagged(ETA))
    assert arrays["trk_pt"].tolist() == _jagged(PT)
    _assert_jagged_close(arrays["pf_eta"], _jagged(ETA))
    assert str(arrays["clus_pt"].type) == "4 * var * float32"
    reader.close()


def test_datasets_mask_accepts_the_field_name(raw_hdf5_file: str) -> None:
    layout = {
        "jagged": {
            "clus": {"datasets": {"clus_pt": "pt", "clus_eta": "eta"}, "mask": {"kind": "nonzero", "column": "pt"}}
        }
    }
    reader = Hdf5ChunkReader(layout)
    reader.open(raw_hdf5_file)
    assert reader.read(0, 4)["pt"].tolist() == _jagged(PT)
    reader.close()

    with pytest.raises(ValueError, match="neither a dataset nor a field"):
        ReaderLayout(
            {"jagged": {"clus": {"datasets": {"clus_pt": "pt"}, "mask": {"kind": "nonzero", "column": "nope"}}}}
        )


def test_raw_hdf5_reader_reads_only_wanted_fields(raw_hdf5_file: str) -> None:
    reader = Hdf5ChunkReader(RAW_LAYOUT, fields=["y", "clus_eta"])
    reader.open(raw_hdf5_file)
    arrays = reader.read(2, 4)
    assert arrays.fields == ["y", "clus_eta"]
    _assert_jagged_close(arrays["clus_eta"], _jagged(ETA)[2:])
    reader.close()


def test_raw_hdf5_reader_rejects_datasets_of_different_length(raw_hdf5_file: str) -> None:
    with h5py.File(raw_hdf5_file, "a") as handle:
        handle["eventwise"] = np.zeros(2, dtype="f4")

    reader = Hdf5ChunkReader({"flat": {"labels": "y", "eventwise": "e"}})
    with pytest.raises(ValueError, match="differ in length"):
        reader.num_entries(raw_hdf5_file)


def test_requested_field_outside_the_layout_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    jagged: dict = RAW_LAYOUT["jagged"]  # type: ignore[assignment]
    layout = {"flat": {"labels": "y"}, "jagged": {"clus": jagged["clus"]}}

    with caplog.at_level(logging.WARNING):
        Hdf5ChunkReader(layout, fields=["y", "clus_pt", "typo_field"])

    assert "typo_field" in caplog.text

    # a layout that names its fields only once a file is open cannot know, so it stays quiet
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        Hdf5ChunkReader({"jagged": {"trk": jagged["trk"]}}, fields=["trk_pt"])

    assert caplog.text == ""


def test_reader_pickles_without_open_handles(raw_hdf5_file: str) -> None:
    reader = Hdf5ChunkReader(RAW_LAYOUT)
    reader.open(raw_hdf5_file)

    copied = pickle.loads(pickle.dumps(reader))
    assert copied._file is None

    copied.open(raw_hdf5_file)
    assert copied.read(0, 1)["y"].tolist() == [1]
    reader.close()
    copied.close()


@pytest.fixture
def hdfstore_file(tmp_path: Path) -> str:
    path = tmp_path / "store.h5"
    columns = {"label": LABEL}
    for slot in range(3):
        columns[f"E_{slot}"] = PT[:, slot]
        columns[f"PX_{slot}"] = ETA[:, slot]

    pd.DataFrame(columns).to_hdf(path, key="table", format="table")
    return str(path)


def test_hdfstore_reader_builds_jagged_fields_from_wide_columns(hdfstore_file: str) -> None:
    layout = {
        "flat": {"label": "y"},
        "jagged": {"part": {"regex": r"^(E|PX)_(\d+)$", "prefix": "part_", "mask": {"kind": "nonzero", "column": "E"}}},
    }
    reader = HdfStoreChunkReader("table", layout)

    assert reader.num_entries(hdfstore_file) == 4

    reader.open(hdfstore_file)
    arrays = reader.read(0, 3)
    assert set(arrays.fields) == {"y", "part_E", "part_PX"}
    assert arrays["part_E"].tolist() == _jagged(PT)[:3]
    _assert_jagged_close(arrays["part_PX"], _jagged(ETA)[:3])
    reader.close()


def test_hdfstore_reader_rejects_fixed_format(tmp_path: Path) -> None:
    path = tmp_path / "fixed.h5"
    pd.DataFrame({"a": [1, 2]}).to_hdf(path, key="table", format="fixed")

    reader = HdfStoreChunkReader("table", {"flat": {"a": "a"}})
    with pytest.raises(ValueError, match="format='table'"):
        reader.num_entries(str(path))


@pytest.fixture
def npz_file(tmp_path: Path) -> str:
    path = tmp_path / "jets.npz"
    np.savez(path, X=np.stack([PT, ETA], axis=-1), y=LABEL)
    return str(path)


def test_npz_reader_counts_from_the_header_and_slices(npz_file: str) -> None:
    layout = {
        "flat": {"y": "y"},
        "jagged": {"part": {"dataset": "X", "columns": ["pt", "eta"], "mask": {"kind": "nonzero", "column": "pt"}}},
    }
    reader = NpzChunkReader(layout)

    assert reader.num_entries(npz_file) == 4

    reader.open(npz_file)
    arrays = reader.read(1, 4)
    assert arrays["y"].tolist() == [0, 1, 0]
    assert arrays["pt"].tolist() == _jagged(PT)[1:]
    reader.close()


@pytest.fixture
def root_file(tmp_path: Path) -> str:
    path = tmp_path / "events.root"
    with uproot.recreate(path) as handle:
        handle["tree"] = {"part_pt": ak.Array(_jagged(PT)), "label": LABEL}

    return str(path)


def test_root_reader_iterates_with_uproot(root_file: str) -> None:
    reader = RootChunkReader(key="tree", fields=["part_pt"])

    assert reader.num_entries(root_file) == 4
    assert reader.num_entries(root_file + ":tree") == 4
    assert reader.file_path(root_file + ":tree") == root_file

    reader.open(root_file)
    chunks = list(reader.iter_chunks(0, 4, 3))
    assert [(start, stop) for _, start, stop in chunks] == [(0, 3), (3, 4)]
    assert chunks[0][0].fields == ["part_pt"]
    assert ak.concatenate([arrays for arrays, _, _ in chunks])["part_pt"].tolist() == _jagged(PT)
    assert reader.tree is not None
    reader.close()
    assert reader.tree is None


def test_root_reader_clips_a_window_that_ends_mid_step(tmp_path: Path) -> None:
    """uproot 5.7 hands back a full step even when `entry_stop` cuts the last one short."""
    path = tmp_path / "many.root"
    with uproot.recreate(path) as handle:
        handle["tree"] = {"index": np.arange(199, dtype="i8")}

    reader = RootChunkReader(key="tree", fields=["index"])
    reader.open(str(path))

    chunks = list(reader.iter_chunks(0, 65, 7))
    reader.close()

    # a chunk never holds more rows than the window it reports, and never reaches past `stop`
    for arrays, start, stop in chunks:
        assert len(arrays) == stop - start

    read = [index for arrays, _, _ in chunks for index in arrays["index"].tolist()]
    assert read == list(range(65))


@pytest.mark.skipif(not Path("/proc/self/io").exists(), reason="only Linux counts the bytes that a process reads")
def test_root_reader_reads_little_more_than_its_branches(tmp_path: Path) -> None:
    """The buffer of a read can be larger than a basket, then one branch costs a large part of the file."""
    path = tmp_path / "wide.root"
    branches = [f"x{i}" for i in range(20)]
    with uproot.recreate(path, compression=None) as handle:
        handle.mktree("tree", dict.fromkeys(branches, "f8"))
        for _ in range(10):
            handle["tree"].extend(dict.fromkeys(branches, np.arange(5000.0)))

    def bytes_read() -> int:
        return int(Path("/proc/self/io").read_text().split()[1])

    reader = RootChunkReader(key="tree", fields=["x3"])
    reader.open(str(path))

    before = bytes_read()
    rows = sum(len(arrays) for arrays, _, _ in reader.iter_chunks(0, 50_000, 50_000))
    after = bytes_read()
    reader.close()

    assert rows == 50_000
    # the branch has 10 baskets of 40 kB
    assert after - before < 2 * 10 * 40_000


def test_root_reader_skips_a_missing_key(root_file: str) -> None:
    assert RootChunkReader(key="nope").num_entries(root_file) is None


def test_root_reader_refuses_two_branch_selectors() -> None:
    with pytest.raises(ValueError, match="not with both"):
        RootChunkReader(key="tree", fields=["part_pt"], filter_name=lambda branch: True)


def test_get_chunk_reader_checks_key_and_layout() -> None:
    with pytest.raises(ValueError, match="Unknown reader"):
        get_chunk_reader("csv")

    with pytest.raises(ValueError, match="needs `key`"):
        get_chunk_reader("hdfstore", layout={"flat": {"a": "a"}})

    with pytest.raises(ValueError, match="does not use `key`"):
        get_chunk_reader("parquet", key="tree")

    with pytest.raises(ValueError, match="needs a `layout`"):
        get_chunk_reader("npz")

    with pytest.raises(ValueError, match="takes no `layout`"):
        get_chunk_reader("root", key="tree", layout={"flat": {"a": "a"}})

    assert isinstance(get_chunk_reader("parquet", fields=["a"]), ParquetChunkReader)


def test_get_chunk_reader_builds_the_pile_reader() -> None:
    reader = get_chunk_reader("piles", modalities={"el": ["el_pt"]}, varlen=True, pad_values={"el": 0.0})
    assert isinstance(reader, PileChunkReader)
    assert reader.modalities == {"el": ["el_pt"]}
    assert reader.varlen is True
    assert reader.pad_values == {"el": 0.0}

    with pytest.raises(ValueError, match="needs `modalities` and `varlen`"):
        get_chunk_reader("piles", modalities={"el": ["el_pt"]})

    with pytest.raises(ValueError, match="takes no `fields` or `layout`"):
        get_chunk_reader("piles", fields=["el_pt"], modalities={"el": ["el_pt"]}, varlen=False)

    with pytest.raises(ValueError, match="takes no `fields` or `layout`"):
        get_chunk_reader("piles", layout={"flat": {"a": "a"}}, modalities={"el": ["el_pt"]}, varlen=False)

    with pytest.raises(ValueError, match="does not use `key`"):
        get_chunk_reader("piles", key="events", modalities={"el": ["el_pt"]}, varlen=False)

    with pytest.raises(ValueError, match="takes no \\['modalities'\\] argument"):
        get_chunk_reader("parquet", modalities={"el": ["el_pt"]})

    with pytest.raises(TypeError):
        get_chunk_reader("piles", modalities={"el": ["el_pt"]}, varlen=False, pad_value=0.0)  # type: ignore[call-arg]
