"""The batches of dataloader workers: one buffer for all tensors, and the filler sizes that all workers share."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from f9columnar.ml.collate import CollateConfig
from f9columnar.ml.lightning_data_module import LightningCombinedSourcesDataModule
from f9columnar.pipeline.dataloader import get_chunk_dataloader
from f9columnar.pipeline.readers import ParquetChunkReader
from f9columnar.pipeline.worker_batch import PackedBatch, WorkerBatch, _map_leaves, pack_tensors, unpack_tensors

N_EVENTS, BATCH_SIZE, N_WORKERS = 480, 40, 2


def _assert_same(got: Any, expected: Any) -> None:
    """The same structure, types and values."""
    assert type(got) is type(expected)

    if isinstance(expected, torch.Tensor):
        assert got.dtype == expected.dtype
        assert got.shape == expected.shape
        assert torch.equal(got, expected)
    elif isinstance(expected, dict):
        assert list(got) == list(expected)
        for key in expected:
            _assert_same(got[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(got) == len(expected)
        for got_item, expected_item in zip(got, expected):
            _assert_same(got_item, expected_item)
    else:
        assert got == expected


@pytest.mark.parametrize(
    "dtype",
    [torch.bool, torch.uint8, torch.int32, torch.int64, torch.bfloat16, torch.float32, torch.complex128],
    ids=str,
)
def test_every_tensor_comes_back(dtype: torch.dtype) -> None:
    values = torch.arange(12).to(dtype)
    batch = (
        {
            "events": ({"flat": values, "one": values[3], "none": values[:0]}, {"max_seqlen": 3}, {}),
            "part": [values.view(3, 4), values.view(3, 4).T, values[::5]],
        },
        {"name": "t", "files": ["a", "b"], "start": None},
    )

    places, buffer = pack_tensors(batch)
    assert buffer.dtype == torch.uint8
    _map_leaves(places, lambda leaf: pytest.fail("a tensor is left") if isinstance(leaf, torch.Tensor) else leaf)

    got = unpack_tensors(places, buffer)
    _assert_same(got, batch)

    # a tensor that somebody keeps must not keep the buffer
    assert got[0]["events"][0]["flat"].untyped_storage().nbytes() == values.nbytes


def test_other_tensors_travel_on_their_own() -> None:
    sparse = torch.eye(3).to_sparse()
    nested = torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])

    places, buffer = pack_tensors({"sparse": sparse, "nested": nested})
    assert places["sparse"] is sparse
    assert places["nested"] is nested
    assert buffer.numel() == 0


def test_the_pickle_gives_the_packed_batch() -> None:
    batch = {"x": torch.arange(3)}
    function, arguments = WorkerBatch(batch).__reduce__()
    packed = function(*arguments)
    assert isinstance(packed, PackedBatch)
    _assert_same(packed.unpack(), batch)


def test_pinning_copies_the_buffer_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def pin(tensor: torch.Tensor) -> torch.Tensor:
        calls.append(tensor)
        return tensor.clone()

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)

    batch = {"events": [torch.arange(3), torch.ones(4)], "jets": (torch.zeros(2, 3), 5)}
    pinned = PackedBatch(*pack_tensors(batch)).pin_memory()
    got = pinned.unpack()

    _assert_same(got, batch)
    assert len(calls) == 1

    # with a storage of its own, a tensor would lose its memory to the next batch while it still moves to the GPU
    tensors = [*got["events"], got["jets"][0]]
    assert {t.untyped_storage().data_ptr() for t in tensors} == {pinned.buffer.untyped_storage().data_ptr()}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_batch_moves_to_the_gpu_in_one_piece() -> None:
    batch = {"events": [torch.arange(3), torch.ones(4), torch.empty(0)], "jets": (torch.zeros(2, 3), 5)}
    pinned = PackedBatch(*pack_tensors(batch)).pin_memory()

    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    got = pinned.unpack(torch.device("cuda"))
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == before + 1

    # `torch.compile` must not see that the tensors share their memory
    for tensor in (*got["events"], got["jets"][0]):
        assert tensor.storage_offset() == 0 and not tensor._is_view()
        assert tensor.untyped_storage().nbytes() == tensor.nbytes

    # the tensors keep the memory
    del pinned
    torch.full((1024,), 7, dtype=torch.uint8, device="cuda")
    _assert_same(_map_leaves(got, lambda leaf: leaf.cpu() if isinstance(leaf, torch.Tensor) else leaf), batch)


@pytest.fixture
def files(tmp_path: Path) -> list[str]:
    """Two files, an event has 0 to 4 jets and the `index` column numbers the events."""
    paths = []
    for part, start in enumerate(range(0, N_EVENTS, N_EVENTS // N_WORKERS)):
        index = list(range(start, start + N_EVENTS // N_WORKERS))
        table = pa.table(
            {
                "index": pa.array(index, pa.int64()),
                "jet_pt": pa.array([[1.0 + i] * (i * 7 % 5) for i in index], pa.list_(pa.float32())),
                "jet_btag": pa.array([[i % 2] * (i * 7 % 5) for i in index], pa.list_(pa.int32())),
            }
        )
        path = tmp_path / f"events_{part}.parquet"
        pq.write_table(table, path)
        paths.append(str(path))

    return paths


def _loader(files: list[str], num_workers: int, fill: bool) -> Any:
    collate = CollateConfig(modalities={"events": ["index"], "jets": ["jet_pt", "jet_btag"]}, fill=fill)
    result = get_chunk_dataloader(
        "t",
        files,
        ParquetChunkReader(),
        120,
        num_workers,
        collate_config=collate,
        shuffle_batch=True,
        batch_size=BATCH_SIZE,
        base_seed=7,
    )
    assert result is not None
    return result[0]


def _by_first_event(loader: Any) -> dict[int, Any]:
    batches = {}
    for modalities, _ in loader:
        batches[int(modalities["events"][0]["index"][0])] = modalities

    return batches


def test_workers_send_the_batch_of_the_collate(files: list[str]) -> None:
    loader = _loader(files, N_WORKERS, fill=False)
    batches = _by_first_event(loader)
    assert len(batches) == N_EVENTS // BATCH_SIZE

    seen = []
    for modalities in batches.values():
        jets, layout, _ = modalities["jets"]
        events = modalities["events"][0]["index"]
        seen.extend(events.tolist())

        counts = events * 7 % 5
        assert layout["cu_seqlens"].tolist() == [0, *counts.cumsum(0).tolist()]
        assert torch.equal(jets["jet_pt"], (1.0 + events).repeat_interleave(counts).float())
        assert not jets["jet_pt"].is_shared()

    assert sorted(seen) == list(range(N_EVENTS))


def test_workers_share_the_filler_sizes(files: list[str]) -> None:
    plain = _by_first_event(_loader(files, N_WORKERS, fill=False))
    loader = _loader(files, N_WORKERS, fill=True)

    # the workers of the second pass are new processes, and start with the sizes of the first pass
    _by_first_event(loader)

    sizes = set()
    for first, modalities in _by_first_event(loader).items():
        jets, layout, _ = modalities["jets"]
        combined = modalities["metadata"][1]
        sizes.add((jets["jet_pt"].shape[0], combined["combined_max_seqlen"], combined["combined_num_pairs"]))

        n_jets = int(layout["cu_seqlens"][-1])
        assert torch.equal(jets["jet_pt"][:n_jets], plain[first]["jets"][0]["jet_pt"])

    assert len(sizes) == 1


@pytest.mark.parametrize(("root_device", "expected"), [("cuda", torch.device("cuda")), ("cpu", None)])
def test_the_loaders_of_a_gpu_trainer_move_the_batches(
    files: list[str], root_device: str, expected: torch.device | None
) -> None:
    source = {
        "name": "t",
        "id": 0,
        "data": {
            "reader": "parquet",
            "stage_paths": {"train": files[:1], "val": files[1:]},
            "step_size": 120,
            "num_workers": 1,
        },
        "collate": {"modalities": {"events": ["index"]}, "layout": "varlen"},
        "sampling": {"batch_size": BATCH_SIZE},
        "processors": {"start_graph": {"chain": ["CheckpointProcessor"], "CheckpointProcessor": {"name": "input"}}},
    }
    config = {"sources": [source], "mixing": {"weight_strategy": "user_specified", "combined_mode": "min_size"}}
    dm = LightningCombinedSourcesDataModule("t", config, seed=0)

    strategy = SimpleNamespace(root_device=torch.device(root_device))
    dm.trainer = SimpleNamespace(current_epoch=0, strategy=strategy)  # type: ignore[assignment]
    dm.train_dataloader()
    dm.val_dataloader()

    for stage in ("train", "val"):
        assert dm.builder(stage).dataloaders["t"].device == expected  # type: ignore[arg-type, attr-defined]
