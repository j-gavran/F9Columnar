"""Resuming a training epoch from the worker positions in a checkpoint."""

from collections import Counter
from pathlib import Path
from typing import Any

import lightning as L
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint

from f9columnar.ml.callbacks import DataModuleEpochHooks
from f9columnar.ml.lightning_data_module import LightningCombinedSourcesDataModule
from f9columnar.pipeline.dataloader import (
    ChunkIterableDataset,
    PartitionedConfig,
    ResumableDataLoader,
    get_chunk_dataloader,
)
from f9columnar.pipeline.readers import ParquetChunkReader

FILE_ROWS = [range(0, 180), range(180, 300), range(300, 340)]


@pytest.fixture
def parquet_files(tmp_path: Path) -> list[str]:
    """Three files, the `index` column numbers the events."""
    paths = []
    for part, rows in enumerate(FILE_ROWS):
        path = tmp_path / f"events_{part}.parquet"
        pq.write_table(pa.table({"index": pa.array(list(rows), pa.int64())}), path)
        paths.append(str(path))

    return paths


def _indices(item: Any) -> list[int]:
    return item[0]["index"].tolist()


def _dataset(files: list[str], num_workers: int, **kwargs: Any) -> ChunkIterableDataset:
    result = get_chunk_dataloader("t", files, ParquetChunkReader(), 32, num_workers, **kwargs)
    assert result is not None

    dataset = result[0].dataset
    assert isinstance(dataset, ChunkIterableDataset)

    # every iterator of a test reads the same epoch
    dataset.set_epoch(0)
    return dataset


@pytest.mark.parametrize(
    ("batch_size", "drop_last"),
    [(None, False), (20, False), (45, False), (45, True)],
    ids=["chunks", "20", "45", "45-drop"],
)
@pytest.mark.parametrize("shuffle", [False, True], ids=["ordered", "shuffled"])
def test_iterator_continues_after_every_item(
    parquet_files: list[str], batch_size: int | None, drop_last: bool, shuffle: bool
) -> None:
    dataset = _dataset(
        parquet_files[:2],
        0,
        shuffle_chunks=shuffle,
        shuffle_batch=shuffle,
        batch_size=batch_size,
        drop_last=drop_last,
        base_seed=7,
    )

    full = []
    for item in iter(dataset):
        full.append(_indices(item))

    for n_items in range(1, len(full) + 1):
        first = iter(dataset)
        for _ in range(n_items):
            next(first)

        second = iter(dataset)
        second.resume(first.position)  # type: ignore[attr-defined]

        rest = []
        for item in second:
            rest.append(_indices(item))

        assert rest == full[n_items:], f"resumed after {n_items} items"


def test_partitioned_iterator_continues_after_every_item(parquet_files: list[str]) -> None:
    plan = pd.DataFrame(
        {
            "worker_id": [0, 0],
            "file": parquet_files[:2],
            "start": [0, 0],
            "stop": [180, 120],
            "step_size": [32, 32],
            "partition": ["first", "second"],
        }
    )
    config = PartitionedConfig(
        partitions={"first": ["events_0"], "second": ["events_1"]},
        partition_mode="max_size_cycle",
        shuffle_partitions=True,
        partition_batch_size=40,
        shuffle_batch_partitions=True,
    )
    dataset = ChunkIterableDataset("t", plan, ParquetChunkReader(), partitioned_config=config, base_seed=7)
    dataset.set_epoch(0)

    full = []
    for item in iter(dataset):
        full.append(_indices(item))

    for n_items in range(1, len(full) + 1):
        first = iter(dataset)
        for _ in range(n_items):
            next(first)

        second = iter(dataset)
        second.resume(first.position)  # type: ignore[attr-defined]

        rest = []
        for item in second:
            rest.append(_indices(item))

        assert rest == full[n_items:], f"resumed after {n_items} items"


def _resumable_loader(files: list[str]) -> ResumableDataLoader:
    result = get_chunk_dataloader(
        "t",
        files,
        ParquetChunkReader(),
        32,
        2,
        shuffle_chunks=True,
        shuffle_batch=True,
        batch_size=20,
        base_seed=7,
        resumable=True,
        dataloader_kwargs={"persistent_workers": True},
    )
    assert result is not None

    loader = result[0]
    assert isinstance(loader, ResumableDataLoader)

    loader.dataset.set_epoch(0)
    return loader


def test_loader_continues_after_the_trained_items(parquet_files: list[str]) -> None:
    files = parquet_files[:2]
    count = [0]

    first = _resumable_loader(files)
    first.trained_items = lambda: count[0]
    iterator = iter(first)

    trained = []
    for _ in range(5):
        trained.extend(_indices(next(iterator)))
        count[0] += 1

    # the trainer fetched one more batch before it saved the checkpoint, it never trained on it
    next(iterator)
    state = first.positions()

    second = _resumable_loader(files)
    second.trained_items = lambda: 0
    second.resume(state)

    for item in second:
        trained.extend(_indices(item))

    assert sorted(trained) == list(range(300))


def test_resume_refuses_another_plan(parquet_files: list[str]) -> None:
    one_worker = get_chunk_dataloader("t", parquet_files[:2], ParquetChunkReader(), 32, 0, resumable=True)
    two_workers = get_chunk_dataloader("t", parquet_files[:2], ParquetChunkReader(), 32, 2, resumable=True)
    assert one_worker is not None and two_workers is not None

    loader, other = one_worker[0], two_workers[0]
    assert isinstance(loader, ResumableDataLoader) and isinstance(other, ResumableDataLoader)

    loader.dataset.set_epoch(0)
    loader.trained_items = lambda: 1
    iterator = iter(loader)
    next(iterator)

    with pytest.raises(RuntimeError, match="plan or the batching"):
        other.resume(loader.positions())


def test_a_resumable_shuffle_needs_a_base_seed(parquet_files: list[str]) -> None:
    with pytest.raises(ValueError, match="needs a base_seed"):
        get_chunk_dataloader("t", parquet_files[:2], ParquetChunkReader(), 32, 0, shuffle_chunks=True, resumable=True)


# ---------------------------------------------------------------------------
# A chain of training runs: each run stops before the end of the epoch
# ---------------------------------------------------------------------------


def _source(name: str, source_id: int, files: list[str], val_file: str) -> dict[str, Any]:
    return {
        "name": name,
        "id": source_id,
        "data": {
            "reader": "parquet",
            "stage_paths": {"train": files, "val": [val_file]},
            "step_size": 32,
            "num_workers": 2,
            "persistent_workers": True,
            "shuffle": True,
        },
        "collate": {"modalities": {"events": ["index"]}, "layout": "varlen"},
        "sampling": {"batch_size": 20},
        "processors": {"start_graph": {"chain": ["CheckpointProcessor"], "CheckpointProcessor": {"name": "input"}}},
    }


def _config(parquet_files: list[str], combined_mode: str) -> dict[str, Any]:
    if combined_mode == "min_size":
        sources = [_source("all", 0, parquet_files[:2], parquet_files[2])]
    else:
        # two sources of different size, so that one of them ends first
        sources = [
            _source("long", 0, parquet_files[:1], parquet_files[2]),
            _source("short", 1, parquet_files[1:2], parquet_files[2]),
        ]

    if combined_mode == "proportional":
        # an epoch ends with the first source that ends, the other one has batches left
        for source in sources:
            source["data"]["drop_last"] = True

        mixing = {"weight_strategy": "proportional_to_size", "combined_mode": "max_size", "total_batch_size": 25}
        return {"sources": sources, "mixing": mixing}

    return {"sources": sources, "mixing": {"weight_strategy": "user_specified", "combined_mode": combined_mode}}


class _Killed(Exception):
    """The walltime of a run is over."""


class _Kill(L.Callback):
    def __init__(self, after: int | None) -> None:
        self.after = after
        self.steps = 0

    def on_train_batch_end(self, trainer: L.Trainer, pl_module: L.LightningModule, *args: Any) -> None:
        self.steps += 1
        if self.steps == self.after:
            raise _Killed


class _Recorder(L.LightningModule):
    """Record the events of each training step."""

    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Linear(1, 1)
        self.trained: list[tuple[int, int, str, list[int]]] = []

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        loss = torch.zeros(())
        for name, source_batch in batch.items():
            if source_batch is None:
                continue

            index = source_batch[0]["events"][0]["index"]
            self.trained.append((self.global_step, self.current_epoch, name, index.tolist()))
            loss = loss + self.net(index.float().view(-1, 1)).mean() * 0.0

        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.0)


class _WithValidation(_Recorder):
    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        return None


class _KillAfterValidation(L.Callback):
    """Save `last.ckpt` at the end of the first validation, the last batch of the epoch is trained by then."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        trainer.save_checkpoint(self.path)
        raise _Killed


def _fit(
    model: L.LightningModule, config: dict[str, Any], ckpt_dir: Path, callbacks: list[L.Callback], max_epochs: int
) -> bool:
    """Fit `model`, resume from `last.ckpt` if it exists. `False` if a callback stopped the run."""
    trainer = L.Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        devices=1,
        default_root_dir=ckpt_dir,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        use_distributed_sampler=False,
        callbacks=[DataModuleEpochHooks(), *callbacks],
    )

    last = ckpt_dir / "last.ckpt"
    dm = LightningCombinedSourcesDataModule("t", config, seed=0)

    try:
        trainer.fit(model, dm, ckpt_path=str(last) if last.exists() else None, weights_only=False)
    except _Killed:
        return False

    return True


def _chain(
    config: dict[str, Any], ckpt_dir: Path, kill_after: int, every_n_steps: int, max_epochs: int
) -> tuple[list[Any], list[int]]:
    """Run until a run reaches `max_epochs`. Give the training steps that the chain kept, and where each run resumed."""
    kept: list[Any] = []
    resumed: list[int] = []

    for _ in range(30):
        model = _Recorder()
        checkpoint = ModelCheckpoint(dirpath=ckpt_dir, save_top_k=0, save_last=True, every_n_train_steps=every_n_steps)
        finished = _fit(model, config, ckpt_dir, [_Kill(kill_after), checkpoint], max_epochs)

        if kept and model.trained:
            resumed.append(model.trained[0][0])

            # the steps after the last checkpoint of the previous run are lost
            lost = []
            for record in kept:
                if record[0] >= resumed[-1]:
                    lost.append(record)

            assert lost, "a run lost no steps, the test would prove nothing"
            for record in lost:
                kept.remove(record)

        kept.extend(model.trained)

        if finished:
            return kept, resumed

    raise AssertionError("the chain did not finish in 30 runs")


def _events_per_epoch(trained: list[Any]) -> dict[tuple[int, str], Counter[int]]:
    events: dict[tuple[int, str], Counter[int]] = {}
    for _, epoch, name, indices in trained:
        events.setdefault((epoch, name), Counter()).update(indices)

    return events


def _reference(config: dict[str, Any], ckpt_dir: Path, max_epochs: int, model: _Recorder | None = None) -> list[Any]:
    """The training steps of one run without a stop."""
    model = _Recorder() if model is None else model
    assert _fit(model, config, ckpt_dir, [], max_epochs)
    return model.trained


@pytest.mark.parametrize("combined_mode", ["min_size", "max_size", "max_size_cycle", "proportional"])
def test_a_chain_of_short_runs_trains_like_one_run(
    parquet_files: list[str], tmp_path: Path, combined_mode: str
) -> None:
    config = _config(parquet_files, combined_mode)

    kept, _ = _chain(config, tmp_path / "chain", kill_after=5, every_n_steps=2, max_epochs=2)

    assert _events_per_epoch(kept) == _events_per_epoch(_reference(config, tmp_path / "reference", 2))


def test_a_checkpoint_of_the_last_batch_continues_with_the_next_epoch(parquet_files: list[str], tmp_path: Path) -> None:
    config = _config(parquet_files, "min_size")

    # an epoch has 15 steps, a checkpoint every 5 steps saves the last batch of each epoch
    kept, resumed = _chain(config, tmp_path / "chain", kill_after=7, every_n_steps=5, max_epochs=3)
    assert 15 in resumed

    assert _events_per_epoch(kept) == _events_per_epoch(_reference(config, tmp_path / "reference", 3))


def test_a_checkpoint_of_the_epoch_validation_continues_with_the_next_epoch(
    parquet_files: list[str], tmp_path: Path
) -> None:
    config = _config(parquet_files, "min_size")
    ckpt_dir = tmp_path / "chain"

    first = _WithValidation()
    assert not _fit(first, config, ckpt_dir, [_KillAfterValidation(ckpt_dir / "last.ckpt")], 2)

    second = _WithValidation()
    assert _fit(second, config, ckpt_dir, [], 2)

    reference = _reference(config, tmp_path / "reference", 2, _WithValidation())
    assert _events_per_epoch(first.trained + second.trained) == _events_per_epoch(reference)
