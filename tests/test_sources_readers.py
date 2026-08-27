from typing import get_args

import pytest

from f9columnar.ml.sources import Reader, SourcesConfigBuilder, filter_chain_by_reader

LAYOUT = {"flat": {"labels": "y"}}


def _source(reader: str, **data: object) -> dict:
    return {"name": "src", "id": 0, "data": {"reader": reader, "paths": ["/tmp/nothing.*"], **data}}


def test_every_reader_name_is_accepted() -> None:
    for reader in get_args(Reader):
        assert SourcesConfigBuilder.build_source_data({"reader": reader, "paths": ["/tmp/nothing.*"]}).reader == reader


def test_unknown_reader_lists_the_known_ones() -> None:
    with pytest.raises(ValueError, match="expected one of"):
        SourcesConfigBuilder.build_source_data({"reader": "csv", "paths": ["/tmp/nothing.*"]})


def test_layout_is_kept_out_of_the_dataloader_kwargs() -> None:
    data = SourcesConfigBuilder.build_source_data({"reader": "npz", "paths": ["/tmp/nothing.*"], "layout": LAYOUT})
    assert data.layout == LAYOUT
    assert "layout" not in data.extra_dataloader_kwargs


def test_key_and_layout_are_checked_per_reader() -> None:
    with pytest.raises(ValueError, match="data.key"):
        SourcesConfigBuilder.build_source(_source("hdfstore", layout=LAYOUT))

    with pytest.raises(ValueError, match="does not use 'data.key'"):
        SourcesConfigBuilder.build_source(_source("parquet", key="tree"))

    with pytest.raises(ValueError, match="needs a 'data.layout'"):
        SourcesConfigBuilder.build_source(_source("npz"))

    with pytest.raises(ValueError, match="remove 'data.layout'"):
        SourcesConfigBuilder.build_source(_source("parquet", layout=LAYOUT))

    assert SourcesConfigBuilder.build_source(_source("hdfstore", key="table", layout=LAYOUT)).data.reader == "hdfstore"
    assert SourcesConfigBuilder.build_source(_source("hdf5", layout=LAYOUT)).data.layout == LAYOUT


CHAIN = {
    "start_graph": {
        "chain": ["CheckpointProcessor", "RootOnly", "PilesOnly", "ParquetOnly", "Everywhere"],
        "root_processors": ["RootOnly"],
        "piles_processors": ["PilesOnly"],
        "parquet_processors": ["ParquetOnly"],
    }
}


@pytest.mark.parametrize(
    ("reader", "expected"),
    [
        ("root", ["CheckpointProcessor", "RootOnly", "Everywhere"]),
        ("piles", ["CheckpointProcessor", "PilesOnly", "Everywhere"]),
        ("parquet", ["CheckpointProcessor", "ParquetOnly", "Everywhere"]),
        ("npz", ["CheckpointProcessor", "Everywhere"]),
    ],
)
def test_reader_gating_keeps_the_entries_of_that_reader(reader: str, expected: list[str]) -> None:
    filtered = filter_chain_by_reader(CHAIN, reader)  # type: ignore[arg-type]
    assert filtered["start_graph"]["chain"] == expected
    assert "root_processors" not in filtered["start_graph"]
    assert "parquet_processors" not in filtered["start_graph"]


def test_reader_gating_allows_one_entry_for_several_readers() -> None:
    config = {"g": {"chain": ["A", "B"], "root_processors": ["A"], "piles_processors": ["A"]}}
    assert filter_chain_by_reader(config, "root")["g"]["chain"] == ["A", "B"]
    assert filter_chain_by_reader(config, "piles")["g"]["chain"] == ["A", "B"]
    assert filter_chain_by_reader(config, "npz")["g"]["chain"] == ["B"]


def test_reader_gating_rejects_entries_outside_the_chain_or_gated_to_everyone() -> None:
    with pytest.raises(ValueError, match="not in `chain`"):
        filter_chain_by_reader({"g": {"chain": ["A"], "npz_processors": ["B"]}}, "npz")

    everyone = {f"{reader}_processors": ["A"] for reader in get_args(Reader)}
    with pytest.raises(ValueError, match="gated to every reader"):
        filter_chain_by_reader({"g": {"chain": ["A"], **everyone}}, "root")

    with pytest.raises(ValueError, match="Unknown reader"):
        filter_chain_by_reader({"g": {"chain": ["A"]}}, "csv")  # type: ignore[arg-type]
