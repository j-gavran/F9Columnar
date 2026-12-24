"""The unified batch mode: sub-batches of the sources merged into one batch."""

from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from f9columnar.ml.sources import CombinedSourcesBuilder, SourcesConfigBuilder, StaticCombinedSourcesBuilder
from f9columnar.ml.unified_batch import ModalityTuple, merge_source_batches
from f9columnar.utils.array_utils import unpack_to_ak

N_A, N_B = 96, 64  # events of source a and b, source b is smaller and exhausts first


def _write_parquet(path: Path, event_numbers: np.ndarray) -> str:
    jet_pt = [[1.0 + n, 2.0 + n][: 1 + n % 2] for n in event_numbers]
    table = pa.table(
        {
            "eventNumber": pa.array(event_numbers.tolist(), pa.int64()),
            "y": pa.array((event_numbers % 2).tolist(), pa.int64()),
            "jet_pt": pa.array(jet_pt, pa.list_(pa.float32())),
        }
    )
    pq.write_table(table, path, row_group_size=32)
    return str(path)


@pytest.fixture
def source_files(tmp_path: Path) -> dict[str, str]:
    return {
        "a": _write_parquet(tmp_path / "a.parquet", np.arange(N_A, dtype=np.int64)),
        "b": _write_parquet(tmp_path / "b.parquet", np.arange(1000, 1000 + N_B, dtype=np.int64)),
    }


def _config(source_files: dict[str, str], **mixing: Any) -> Any:
    builder = SourcesConfigBuilder()
    for name, path in source_files.items():
        builder.add_source(
            name,
            data={"reader": "parquet", "paths": [path], "step_size": 32},
            collate={
                "modalities": {"events": ["eventNumber", "y"], "jets": ["jet_pt"]},
                "layout": "varlen",
            },
            sampling={"batch_size": 32},
        )

    mixing = {"weight_strategy": "user_specified", "combined_mode": "max_size", "batch_mode": "unified"} | mixing
    return builder.set_mixing(mixing).build()


def _drain(loader: Any) -> tuple[list[Any], list[int]]:
    batches, event_numbers = [], []
    for batch in loader:
        modalities, _ = batch[0]
        batches.append(modalities)
        event_numbers.extend(modalities["events"][0]["eventNumber"].tolist())

    return batches, event_numbers


def test_unified_batch_concatenates_the_sources(source_files: dict[str, str]) -> None:
    loader = CombinedSourcesBuilder(_config(source_files)).build()
    batches, seen = _drain(loader)

    # one full epoch covers every event of both sources exactly once
    assert sorted(seen) == list(range(N_A)) + list(range(1000, 1000 + N_B))

    first = batches[0]
    events = first["events"][0]
    source_id = first["events"][2]["source_id"]

    # both sources give their batch size, the source id tells them apart
    assert events["eventNumber"].shape[0] == 32 + 32
    assert source_id.dtype == torch.int64
    assert source_id.tolist() == [0] * 32 + [1] * 32

    # the varlen offsets and the packed tensor merge consistently
    jets_columns, jets_layout, _ = first["jets"]
    cu = jets_layout["cu_seqlens"]
    assert cu.shape[0] == 64 + 1
    assert int(cu[-1]) == int(jets_columns["jet_pt"].shape[0])

    # every event keeps its own jets: event n has n % 2 + 1 jets, the first with pT 1 + n
    jet_pt = unpack_to_ak(cu, jets_columns["jet_pt"])[0]
    numbers = events["eventNumber"].tolist()
    assert ak.num(jet_pt, axis=1).tolist() == [n % 2 + 1 for n in numbers]
    assert [jets[0] for jets in jet_pt.to_list()] == [1.0 + n for n in numbers]


def test_unified_batch_from_an_exhausted_source(source_files: dict[str, str]) -> None:
    loader = CombinedSourcesBuilder(_config(source_files)).build()
    batches, _ = _drain(loader)

    # source b (64 events) exhausts after two batches, the tail comes from source a alone
    tail = batches[-1]
    assert tail["events"][2]["source_id"].tolist() == [0] * 32


def test_combined_metadata_is_recomputed_for_the_merge(source_files: dict[str, str]) -> None:
    loader = CombinedSourcesBuilder(_config(source_files)).build()
    batches, _ = _drain(loader)

    modalities = batches[0]
    combined = modalities["metadata"][1]

    assert combined["combined_modality_names"] == ["jets"]

    jets_columns, jets_layout, _ = modalities["jets"]
    cu = jets_layout["cu_seqlens"]

    # one varlen modality: the combined stream is the packed stream itself
    assert torch.equal(combined["combined_cu_seqlens"], cu)
    assert combined["combined_max_seqlen"] == int((cu[1:] - cu[:-1]).max())
    lengths = cu[1:] - cu[:-1]
    assert combined["combined_num_pairs"] == int((lengths * (lengths + 1) // 2).sum())
    assert torch.equal(
        jets_columns["jet_pt"][combined["combined_perm"]],
        jets_columns["jet_pt"],
    )
    assert combined["combined_modality_ids"].tolist() == [0] * int(cu[-1])


def test_unified_shuffle_keeps_the_events_aligned(source_files: dict[str, str]) -> None:
    torch.manual_seed(1234)

    loader = CombinedSourcesBuilder(_config(source_files, unified_shuffle=True)).build()
    batches, seen = _drain(loader)

    # the same events, in a new order
    assert sorted(seen) == list(range(N_A)) + list(range(1000, 1000 + N_B))
    assert seen != sorted(seen)

    first = batches[0]
    events = first["events"][0]
    source_id = first["events"][2]["source_id"]
    numbers = events["eventNumber"].tolist()

    # the sources are mixed inside the batch, and the id follows its event
    assert sorted(set(source_id.tolist())) == [0, 1]
    assert source_id.tolist() != sorted(source_id.tolist())
    assert [0 if n < 1000 else 1 for n in numbers] == source_id.tolist()

    # the jagged fields follow their event through the shuffle
    jets_columns, jets_layout, _ = first["jets"]
    jet_pt = unpack_to_ak(jets_layout["cu_seqlens"], jets_columns["jet_pt"])[0]
    assert ak.num(jet_pt, axis=1).tolist() == [n % 2 + 1 for n in numbers]
    assert [jets[0] for jets in jet_pt.to_list()] == [1.0 + n for n in numbers]


def test_unified_needs_the_same_collate_everywhere(source_files: dict[str, str]) -> None:
    config = _config(source_files)
    config.sources[1].collate_config.modalities = {"events": ["eventNumber", "y"]}

    with pytest.raises(ValueError, match="cannot merge source"):
        CombinedSourcesBuilder(config).build()


def test_unified_refuses_filler_rows(source_files: dict[str, str]) -> None:
    config = _config(source_files)
    config.sources[1].collate_config.fill = True

    with pytest.raises(ValueError, match="filler rows"):
        CombinedSourcesBuilder(config).build()

    # a fit reads every row, so it never gets them
    collate_config = StaticCombinedSourcesBuilder(config, stage=None).config.sources[1].collate_config
    assert collate_config is not None
    assert not collate_config.fill


def test_batch_mode_and_shuffle_are_validated() -> None:
    with pytest.raises(ValueError, match="Invalid batch_mode"):
        SourcesConfigBuilder.build_mixing({"batch_mode": "mixed_up"})

    with pytest.raises(ValueError, match="unified_shuffle"):
        SourcesConfigBuilder.build_mixing({"batch_mode": "sub_batch", "unified_shuffle": True})


def test_constructor_batch_mode_overrides_the_config(source_files: dict[str, str]) -> None:
    config = _config(source_files, batch_mode="sub_batch")

    loader = CombinedSourcesBuilder(config, batch_mode="unified").build()
    batches, _ = _drain(loader)
    assert "source_id" in batches[0]["events"][2]


def test_merge_offsets_and_padded_layout() -> None:
    varlen_a: ModalityTuple = (
        {"pt": torch.tensor([1.0, 2.0, 3.0])},
        {"cu_seqlens": torch.tensor([0, 2, 3], dtype=torch.int32), "max_seqlen": 2},
        {},
    )
    varlen_b: ModalityTuple = (
        {"pt": torch.tensor([4.0, 5.0, 6.0])},
        {"cu_seqlens": torch.tensor([0, 0, 3], dtype=torch.int32), "max_seqlen": 3},
        {},
    )
    padded_a: ModalityTuple = (
        {"x": torch.ones(2, 2)},
        {"valid": torch.ones(2, 2, dtype=torch.bool)},
        {},
    )
    padded_b: ModalityTuple = (
        {"x": torch.full((2, 3), 2.0)},
        {"valid": torch.ones(2, 3, dtype=torch.bool)},
        {},
    )

    merged, reports = merge_source_batches(
        {
            "a": ({"jets": varlen_a, "hits": padded_a}, {"name": "a"}),
            "b": ({"jets": varlen_b, "hits": padded_b}, {"name": "b"}),
        },
        {"a": 0, "b": 7},
    )

    jets_columns, jets_layout, _ = merged["jets"]
    jets_cu_seqlens = jets_layout["cu_seqlens"]
    assert isinstance(jets_cu_seqlens, torch.Tensor)
    assert jets_cu_seqlens.tolist() == [0, 2, 3, 3, 6]
    assert jets_layout["max_seqlen"] == 3
    assert jets_columns["pt"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    # the narrower padded source gets zero slots with a False valid mask
    hits_columns, hits_layout, _ = merged["hits"]
    assert hits_columns["x"].shape == (4, 3)
    assert hits_columns["x"][0].tolist() == [1.0, 1.0, 0.0]
    hits_valid = hits_layout["valid"]
    assert isinstance(hits_valid, torch.Tensor)
    assert hits_valid[0].tolist() == [True, True, False]
    assert hits_valid[2].tolist() == [True, True, True]

    # no `events` modality declared: the merge adds one for the source id
    assert merged["events"][2]["source_id"].tolist() == [0, 0, 7, 7]
    assert reports == {"a": {"name": "a"}, "b": {"name": "b"}}


def test_merge_rejects_a_mixed_metadata_slot() -> None:
    """A source with metadata fields and a source without them cannot merge silently."""
    with_metadata: ModalityTuple = (
        {"pt": torch.tensor([1.0, 2.0])},
        {"cu_seqlens": torch.tensor([0, 2], dtype=torch.int32), "max_seqlen": 2},
        {"flag": torch.tensor([1])},
    )
    without_metadata: ModalityTuple = (
        {"pt": torch.tensor([3.0])},
        {"cu_seqlens": torch.tensor([0, 1], dtype=torch.int32), "max_seqlen": 1},
        {},
    )

    # the empty slot first must raise the same way as the empty slot second
    for subs in ({"a": without_metadata, "b": with_metadata}, {"a": with_metadata, "b": without_metadata}):
        with pytest.raises(RuntimeError, match="field names differ"):
            merge_source_batches(
                {name: ({"jets": sub}, {}) for name, sub in subs.items()},
                {"a": 0, "b": 1},
            )
