"""Building a `SourcesConfig` and a combined loader from code, not from YAML."""

import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from f9columnar.ml.collate import CollateConfig
from f9columnar.ml.sources import (
    CombinedSourcesBuilder,
    MixingConfig,
    SourceData,
    SourcesConfigBuilder,
    SourceSampling,
)

N_EVENTS = 400
EVENT_NUMBER = np.arange(N_EVENTS, dtype=np.int64)
LABEL = (EVENT_NUMBER % 2).astype(np.int64)
JET_PT = [[1.0 + i, 2.0 + i][: 1 + i % 2] for i in range(N_EVENTS)]

DATA = {"reader": "root", "paths": ["/tmp/nothing.*"], "key": "physics", "step_size": 64}
COLLATE = {"modalities": {"events": ["eventNumber", "y"]}}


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


def test_add_source_matches_the_yaml_parse() -> None:
    yaml_config = {
        "sources": [
            {"name": "src", "id": 0, "data": dict(DATA), "collate": dict(COLLATE), "sampling": {"batch_size": 32}}
        ],
        "mixing": {"combined_mode": "max_size_cycle"},
    }

    built = (
        SourcesConfigBuilder()
        .add_source("src", data=dict(DATA), collate=dict(COLLATE), sampling={"batch_size": 32})
        .set_mixing(combined_mode="max_size_cycle")
        .build()
    )

    assert built == SourcesConfigBuilder.from_config(yaml_config).build()


def test_add_source_takes_the_dataclasses_as_they_are() -> None:
    data = SourceData(reader="root", paths=["/tmp/nothing.*"], key="physics", step_size=64)
    collate = CollateConfig(modalities={"events": ["eventNumber", "y"]})
    sampling = SourceSampling(batch_size=32)

    config = SourcesConfigBuilder().add_source("src", data=data, collate=collate, sampling=sampling).build()

    source = config.sources[0]
    assert source.data is data
    assert source.collate_config is collate
    assert source.sampling is sampling
    assert config.mixing == MixingConfig()


def test_source_ids_are_auto_assigned_past_the_pinned_ones() -> None:
    builder = (
        SourcesConfigBuilder()
        .add_source("a", data=dict(DATA))
        .add_source("b", data=dict(DATA), source_id=5)
        .add_source("c", data=dict(DATA))
    )

    assert [s.source_id for s in builder.build().sources] == [0, 5, 6]


def test_duplicate_source_names_are_rejected() -> None:
    builder = SourcesConfigBuilder().add_source("src", data=dict(DATA))

    with pytest.raises(ValueError, match="Duplicate source name"):
        builder.add_source("src", data=dict(DATA))


def test_code_built_sources_are_validated_like_the_yaml_ones() -> None:
    with pytest.raises(ValueError, match="data.key"):
        SourcesConfigBuilder().add_source("src", data={"reader": "root", "paths": ["/tmp/nothing.*"]})

    # a hand-made SourceData gets the same cross-field checks
    with pytest.raises(ValueError, match="data.key"):
        SourcesConfigBuilder().add_source("src", data=SourceData(reader="root", paths=["/tmp/nothing.*"]))

    with pytest.raises(ValueError, match="unsupported reader"):
        SourcesConfigBuilder().add_source("src", data=SourceData(reader="csv", paths=["/tmp/nothing.*"]))  # type: ignore[arg-type]


def test_mixing_is_validated_whichever_way_it_is_given() -> None:
    builder = SourcesConfigBuilder().add_source("src", data=dict(DATA))

    with pytest.raises(ValueError, match="proportional_to_size"):
        builder.set_mixing(weight_strategy="proportional_to_size", combined_mode="min_size", total_batch_size=64)

    with pytest.raises(ValueError, match="Invalid combined_mode"):
        builder.set_mixing(MixingConfig(combined_mode="sometimes"))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Invalid mixing weight_strategy"):
        builder.set_mixing({"weight_strategy": "coin_flip"})


def test_an_empty_builder_does_not_build() -> None:
    with pytest.raises(ValueError, match="non-empty 'sources' list"):
        SourcesConfigBuilder().build()


def test_incremental_combined_builder_trains(parquet_source_files: list[str]) -> None:
    loader = (
        CombinedSourcesBuilder()
        .add_source(
            "parquet_source",
            data={"reader": "parquet", "paths": parquet_source_files, "step_size": 64},
            collate={"modalities": {"events": ["eventNumber", "y"], "jets": ["jet_pt"]}, "layout": "varlen"},
            sampling={"batch_size": 32},
        )
        .set_mixing(combined_mode="max_size_cycle")
        .build()
    )

    n_batches, seen = 0, []
    for batch in loader:
        modalities = batch[0]["parquet_source"][0]
        seen.extend(modalities["events"][0]["eventNumber"].tolist())
        n_batches += 1

    assert n_batches == math.ceil(N_EVENTS / 32)
    assert sorted(seen) == EVENT_NUMBER.tolist()  # every event exactly once


def _proportional_builder(files: list[str], total_batch_size: int, drop_last: bool) -> CombinedSourcesBuilder:
    builder = CombinedSourcesBuilder()
    for name, path in zip(("long", "short"), files, strict=True):  # 250 and 150 events
        data = {"reader": "parquet", "paths": [path], "step_size": 64, "drop_last": drop_last}
        builder.add_source(name, data=data, collate={"modalities": {"events": ["eventNumber"]}, "layout": "varlen"})

    return builder.set_mixing(
        weight_strategy="proportional_to_size", combined_mode="max_size", total_batch_size=total_batch_size
    )


@pytest.mark.parametrize("drop_last", [True, False])
def test_no_training_batch_misses_a_proportional_source(
    parquet_source_files: list[str], drop_last: bool, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    # the parts of a batch are 4.375 and 2.625 events, so `short` ends after 75 steps of 2 events and `long` after 63
    loader = _proportional_builder(parquet_source_files, total_batch_size=7, drop_last=drop_last).build()

    seen: dict[str, list[list[int]]] = {"long": [], "short": []}
    for batch, _, _ in loader:
        for name, source_batch in batch.items():
            seen[name].append([] if source_batch is None else source_batch[0]["events"][0]["eventNumber"].tolist())

    if drop_last:
        assert [len(events) for events in seen["long"]] == [4] * 62
        assert [len(events) for events in seen["short"]] == [2] * 62
        assert "short: size=150, batch_size=2 (28.6%), an epoch reads 82.7% of it" in caplog.text
    else:
        assert len(seen["short"]) == 75
        assert sorted(sum(seen["long"] + seen["short"], [])) == EVENT_NUMBER.tolist()  # every event exactly once


def test_a_proportional_source_without_an_event_per_batch_is_refused(parquet_source_files: list[str]) -> None:
    with pytest.raises(ValueError, match="'short' has less than one event per batch"):
        _proportional_builder(parquet_source_files, total_batch_size=2, drop_last=True).build()

    _proportional_builder(parquet_source_files, total_batch_size=2, drop_last=False).build()


def test_a_finalized_or_config_built_builder_rejects_new_sources() -> None:
    incremental = CombinedSourcesBuilder().add_source("src", data=dict(DATA), collate=dict(COLLATE))
    _ = incremental.config  # finalize

    with pytest.raises(RuntimeError, match="already finalized"):
        incremental.add_source("other", data=dict(DATA))

    from_config = CombinedSourcesBuilder(
        {"sources": [{"name": "src", "id": 0, "data": dict(DATA), "collate": dict(COLLATE)}]}
    )
    with pytest.raises(RuntimeError, match="constructed from a config"):
        from_config.add_source("other", data=dict(DATA))
    with pytest.raises(RuntimeError, match="constructed from a config"):
        from_config.set_mixing(combined_mode="max_size")
