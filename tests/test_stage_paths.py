"""Splitting the stages by path: one glob list per stage, for any reader."""

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from f9columnar.ml.ddp_combined_loader import DDPEqualizedCombinedLoader
from f9columnar.ml.lightning_data_module import LightningCombinedSourcesDataModule
from f9columnar.ml.sources import SourcesConfigBuilder

STAGE_SIZES = {"train": 96, "val": 32, "test": 16}


@pytest.fixture
def split_files(tmp_path: Path) -> dict[str, list[str]]:
    """One directory per stage, and the same events again as one directory with stage prefixes."""
    out: dict[str, list[str]] = {}
    index = 0

    flat = tmp_path / "flat"
    flat.mkdir()

    for stage, size in STAGE_SIZES.items():
        directory = tmp_path / stage
        directory.mkdir()

        table = pa.table({"index": pa.array(list(range(index, index + size)), pa.int64())})
        index += size

        pq.write_table(table, directory / "events.parquet", row_group_size=8)
        pq.write_table(table, flat / f"{stage}_events.parquet", row_group_size=8)

        out[stage] = [str(directory / "*.parquet")]

    out["flat"] = [str(flat / "*.parquet")]
    return out


def _config(stage_paths: dict[str, list[str]]) -> dict[str, Any]:
    return {
        "sources": [
            {
                "name": "src",
                "id": 0,
                "data": {
                    "reader": "parquet",
                    "stage_paths": stage_paths,
                    "step_size": 8,
                    "num_workers": 0,
                },
                "collate": {"modalities": {"events": ["index"]}, "layout": "varlen"},
                "sampling": {"batch_size": 8},
                # no StageSplitProcessor: the paths are the split
                "processors": {
                    "start_graph": {"chain": ["CheckpointProcessor"], "CheckpointProcessor": {"name": "input"}}
                },
            }
        ],
        "mixing": {"weight_strategy": "user_specified", "combined_mode": "max_size"},
    }


def _events(loader: Any) -> list[int]:
    seen: list[int] = []
    for batch in loader:
        seen.extend(batch[0]["src"][0]["events"][0]["index"].tolist())

    return seen


def test_one_directory_per_stage(split_files: dict[str, list[str]]) -> None:
    stage_paths = {stage: split_files[stage] for stage in STAGE_SIZES}
    dm = LightningCombinedSourcesDataModule("t", _config(stage_paths))

    train, val, test = _events(dm.train_dataloader()), _events(dm.val_dataloader()), _events(dm.test_dataloader())

    assert [len(train), len(val), len(test)] == list(STAGE_SIZES.values())
    assert not set(train) & set(val) and not set(train) & set(test) and not set(val) & set(test)
    assert sorted(train + val + test) == list(range(sum(STAGE_SIZES.values())))


def test_a_parsed_sources_config_works_like_the_raw_dict(split_files: dict[str, list[str]]) -> None:
    raw = _config({stage: split_files[stage] for stage in STAGE_SIZES})
    parsed = SourcesConfigBuilder.from_config(raw).build()

    # the round trip through the raw form gives the same config back
    assert SourcesConfigBuilder.from_config(SourcesConfigBuilder.to_raw_config(parsed)).build() == parsed

    dm_raw = LightningCombinedSourcesDataModule("t", raw)
    dm_parsed = LightningCombinedSourcesDataModule("t", parsed)

    assert sorted(_events(dm_parsed.train_dataloader())) == sorted(_events(dm_raw.train_dataloader()))
    assert sorted(_events(dm_parsed.val_dataloader())) == sorted(_events(dm_raw.val_dataloader()))


def test_a_prefix_in_one_directory(split_files: dict[str, list[str]]) -> None:
    flat = split_files["flat"][0].rsplit("/", 1)[0]
    stage_paths = {stage: [f"{flat}/{stage}_*.parquet"] for stage in STAGE_SIZES}

    dm = LightningCombinedSourcesDataModule("t", _config(stage_paths))

    assert len(_events(dm.train_dataloader())) == STAGE_SIZES["train"]
    assert len(_events(dm.val_dataloader())) == STAGE_SIZES["val"]


def test_only_the_train_loader_equalizes_the_ranks(split_files: dict[str, list[str]]) -> None:
    dm = LightningCombinedSourcesDataModule("t", _config({stage: split_files[stage] for stage in STAGE_SIZES}))

    loaders = {"train": dm.train_dataloader(), "val": dm.val_dataloader(), "test": dm.test_dataloader()}

    # under DDP a val or test rank stopped at the shortest rank would drop its remaining events
    for stage, loader in loaders.items():
        assert isinstance(loader, DDPEqualizedCombinedLoader)
        assert loader.equalize_ranks is (stage == "train")


def test_stage_paths_replaces_paths(split_files: dict[str, list[str]]) -> None:
    config = _config({stage: split_files[stage] for stage in STAGE_SIZES})
    config["sources"][0]["data"]["paths"] = split_files["flat"]

    with pytest.raises(ValueError, match="either 'paths' or 'stage_paths'"):
        SourcesConfigBuilder.from_config(config).build()

    del config["sources"][0]["data"]["paths"]
    del config["sources"][0]["data"]["stage_paths"]

    with pytest.raises(ValueError, match="either 'paths' or 'stage_paths'"):
        SourcesConfigBuilder.from_config(config).build()


def test_stage_paths_and_stage_split_piles_are_exclusive(split_files: dict[str, list[str]]) -> None:
    config = _config({stage: split_files[stage] for stage in STAGE_SIZES})
    config["sources"][0]["data"]["stage_split_piles"] = {"train": [0], "val": [1]}

    with pytest.raises(ValueError, match="they both split the stages"):
        SourcesConfigBuilder.from_config(config).build()


def test_a_missing_stage_says_which_ones_exist(split_files: dict[str, list[str]]) -> None:
    sources = SourcesConfigBuilder.from_config(
        _config({"train": split_files["train"], "val": split_files["val"]})
    ).build()
    source = sources.sources[0]

    source.data.stage = "test"
    with pytest.raises(ValueError, match="no 'test' entry"):
        source.data.paths_for_stage()

    source.data.stage = None
    with pytest.raises(ValueError, match="needs 'data.stage'"):
        source.data.paths_for_stage()


def test_paths_alone_ignores_the_stage(split_files: dict[str, list[str]]) -> None:
    config = _config({stage: split_files[stage] for stage in STAGE_SIZES})
    config["sources"][0]["data"] = {
        "reader": "parquet",
        "paths": split_files["flat"],
        "step_size": 8,
        "num_workers": 0,
    }
    source = SourcesConfigBuilder.from_config(config).build().sources[0]
    source.data.stage = "val"

    assert source.data.paths_for_stage() == source.data.paths
