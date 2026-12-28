from __future__ import annotations

import copy
import io
import logging
from pathlib import Path
from typing import Any, Literal

import lightning as L
import torch
import torch.distributed as dist
from lightning.pytorch.utilities.combined_loader import CombinedLoader
from rich.console import Console
from rich.panel import Panel

from f9columnar.ml.sources import (
    CombinedSourcesBuilder,
    SourcesConfig,
    SourcesConfigBuilder,
    patch_stage_split_processor,
)
from f9columnar.pipeline.dataloader import ResumableDataLoader, UnpackingDataLoader
from f9columnar.pipeline.processors import Processor
from f9columnar.pipeline.worker_cpus import leave_cache_to_main_thread
from f9columnar.utils.helpers import resolve_ddp_context

Stage = Literal["train", "val", "test"]
StageSourcesConfig = SourcesConfig | dict[str, Any] | str | Path


class LightningCombinedSourcesDataModule(L.LightningDataModule):
    def __init__(
        self,
        name: str,
        config: StageSourcesConfig,
        extra_processors: list[type[Processor]] | None = None,
        seed: int | None = None,
    ) -> None:
        """Build one `CombinedSourcesBuilder` loader for each stage of the config.

        The train loaders are resumable. A checkpoint keeps their positions in the epoch, and a run
        that resumes from it continues the epoch after the last trained batch.

        Parameters
        ----------
        name : str
            The name of the data module, for logging.
        config : StageSourcesConfig
            One of: a parsed `SourcesConfig`, a YAML file path, a plain `dict`, or an
            OmegaConf `DictConfig`.
        extra_processors : list[type[Processor]], optional
            User-defined `Processor` classes of the `processors` blocks.
        seed : int, optional
            The seed of the shuffles of the train loaders. `None` takes the torch seed of this
            process. A checkpoint keeps it, so a resumed run shuffles the same way.
        """
        super().__init__()

        self.dl_name = name

        if isinstance(config, SourcesConfig):
            self._raw_config = SourcesConfigBuilder.to_raw_config(config)
        else:
            self._raw_config = SourcesConfigBuilder.to_plain_dict(config)

        self.extra_processors = list(extra_processors) if extra_processors else []

        self.seed = int(torch.initial_seed()) if seed is None else int(seed)

        self._builders: dict[Stage, CombinedSourcesBuilder] = {}

        # the train loader positions of a checkpoint, `load_state_dict` sets them
        self._resume_state: dict[str, Any] | None = None

    def _stage_raw_config(self, stage: Stage) -> dict[str, Any]:
        """Deep-copy the raw config and patch per-source state for `stage`."""
        raw = copy.deepcopy(self._raw_config)

        for source in raw.get("sources", []):
            data = source.get("data")
            splits_by_path = isinstance(data, dict) and (
                data.get("stage_paths") is not None or data.get("stage_split_piles") is not None
            )

            processors_block = source.get("processors", None)
            if processors_block is None:
                if not splits_by_path:
                    raise ValueError("`StageSplitProcessor` is required for stage splitting!")
            else:
                patch_stage_split_processor(
                    processors_block,
                    stage,
                    source.get("name", "unknown"),
                    extra_processors=self.extra_processors,
                    # a source that splits by path or by pile index needs no StageSplitProcessor
                    required=not splits_by_path,
                    splits_by_path=splits_by_path,
                )

            if stage != "train":
                if isinstance(data, dict) and data.get("shuffle"):
                    logging.info(f"Disabling shuffle for stage '{stage}'.")
                    data["shuffle"] = False

                if isinstance(data, dict) and data.get("drop_last"):
                    logging.info(f"Disabling drop_last for stage '{stage}' (every event evaluated exactly once).")
                    data["drop_last"] = False

                partitioned = source.get("partitioned")
                if isinstance(partitioned, dict):
                    if partitioned.get("shuffle_partitions"):
                        logging.info(f"Disabling partition shuffle for stage '{stage}'.")

                    partitioned["shuffle_partitions"] = False

                    if partitioned.get("shuffle_batch_partitions"):
                        if partitioned.get("shuffle_batch_partitions_in_eval"):
                            logging.info(f"Keeping the cross-partition row shuffle for stage '{stage}'.")
                        else:
                            logging.info(f"Disabling the cross-partition row shuffle for stage '{stage}'.")
                            partitioned["shuffle_batch_partitions"] = False

                    if partitioned.get("partition_mode") != "max_size":
                        logging.info(
                            f"Forcing partition_mode='max_size' for stage '{stage}' "
                            f"(every event evaluated exactly once)."
                        )
                        partitioned["partition_mode"] = "max_size"

                    if partitioned.get("partition_drop_last_batch"):
                        logging.info(f"Disabling partition_drop_last_batch for stage '{stage}'.")
                        partitioned["partition_drop_last_batch"] = False

                collate = source.get("collate")
                if isinstance(collate, dict) and collate.get("augmentations") is not None:
                    logging.info(
                        f"Disabling `collate.augmentations` for stage '{stage}' "
                        f"(val/test must be deterministic and augmentation-free)."
                    )
                    collate["augmentations"] = None

                if source.get("imbalanced_sampler") is not None:
                    logging.info(
                        f"Disabling `imbalanced_sampler` for stage '{stage}' "
                        f"(val/test must reflect the natural class prior, not a re-balanced one)."
                    )
                    source["imbalanced_sampler"] = None

        if stage != "train":
            mixing = raw.get("mixing")
            if isinstance(mixing, dict) and mixing.get("combined_mode") != "max_size":
                logging.info(
                    f"Forcing mixing.combined_mode='max_size' for stage '{stage}' (all sources fully covered)."
                )
                mixing["combined_mode"] = "max_size"

            if isinstance(mixing, dict) and mixing.get("unified_shuffle"):
                logging.info(f"Disabling mixing.unified_shuffle for stage '{stage}' (val/test are deterministic).")
                mixing["unified_shuffle"] = False

            # optional per-source val/test batch override
            if isinstance(mixing, dict):
                val_bs = mixing.get("validation_batch_size")
                if val_bs is not None:
                    val_bs = int(val_bs)
                    for src in raw.get("sources", []):
                        sampling = src.setdefault("sampling", {})
                        sampling["batch_size"] = val_bs

                    if mixing.get("weight_strategy") != "user_specified":
                        logging.info(
                            f"Stage '{stage}': forcing mixing.weight_strategy='user_specified' "
                            f"(validation_batch_size={val_bs} per source)."
                        )
                        mixing["weight_strategy"] = "user_specified"
                    else:
                        logging.info(f"Stage '{stage}': applying validation_batch_size={val_bs} per source.")

        return raw

    def _trained_batches(self) -> int:
        """The batches that training used since it started, a fetched batch that waits is not part of it."""
        if self.trainer is None:
            raise RuntimeError("The data module counts the trained batches only while a trainer fits it.")

        return int(self.trainer.fit_loop.epoch_loop.batch_progress.total.processed)  # type: ignore[attr-defined]

    @staticmethod
    def _upcoming_fit_epoch(trainer: L.Trainer) -> int:
        """Index of the fit epoch about to run, valid at dataloader-build time."""
        fit_loop = getattr(trainer, "fit_loop", None)
        if fit_loop is None:
            return int(trainer.current_epoch)

        epoch = int(fit_loop.epoch_progress.current.processed)

        # a checkpoint saved at the end of the last batch of an epoch: the resumed run closes that
        # epoch and trains the next one on the loader built now
        epochs = fit_loop.epoch_progress.total
        batches = fit_loop.epoch_loop.batch_progress
        in_epoch = epochs.started == epochs.ready and epochs.processed == epochs.started - 1
        if in_epoch and batches.is_last_batch and batches.total.completed == batches.total.processed - 1:
            epoch += 1

        return epoch

    def _prepare_train_loaders(self, epoch: int) -> None:
        """Count the trained batches for the train loaders, and continue the epoch of the checkpoint if it is `epoch`."""
        positions = None
        if self._resume_state is not None:
            ranks = self._resume_state["ranks"]
            self._resume_state = None

            rank, world_size = resolve_ddp_context()
            if len(ranks) != world_size:
                raise RuntimeError(f"The checkpoint has positions of {len(ranks)} rank(s), this run has {world_size}.")

            positions = ranks[rank]

        for name, dl in self._builders["train"].dataloaders.items():
            if not isinstance(dl, ResumableDataLoader):
                continue

            dl.trained_items = self._trained_batches

            if positions is None:
                continue

            if name not in positions:
                raise RuntimeError(f"Source {name!r} has no train positions in the checkpoint.")

            # a checkpoint at the end of an epoch has no positions in the epoch that starts now
            if positions[name]["epoch"] == epoch:
                dl.resume(positions[name])

        return None

    def _build_dataloader(self, stage: Stage) -> CombinedLoader:
        raw = self._stage_raw_config(stage)

        names = [source.get("name", "unknown") for source in raw.get("sources", [])]
        line = f"Creating {stage} dataloader for {self.dl_name!r} dataset from {len(names)} source(s): {names}."

        buffer = io.StringIO()
        Console(file=buffer, width=120, no_color=True).print(Panel.fit(line, border_style="blue"))
        logging.info(buffer.getvalue().strip())

        builder = CombinedSourcesBuilder(
            raw,
            extra_processors=self.extra_processors,
            seed=self.seed,
            resumable=stage == "train",
            # only training all-reduces every step, val and test ranks read all of their events
            equalize_ranks=stage == "train",
        )

        # the stage of a source that splits by path or by pile index, `paths_for_stage` reads it
        for source in builder.sources:
            if source.data.stage_paths is not None or source.data.stage_split_piles is not None:
                source.data.stage = stage

        loader = builder.build()
        self._builders[stage] = builder
        leave_cache_to_main_thread(list(builder.dataloaders.values()))

        trainer = getattr(self, "trainer", None)
        if trainer is not None:
            epoch = self._upcoming_fit_epoch(trainer)
            self._set_epoch_on_stage(stage, epoch)

            if stage == "train":
                self._prepare_train_loaders(epoch)

            # Lightning would move every tensor of a batch on its own, the loaders move the batch in one piece
            device = trainer.strategy.root_device
            if device.type == "cuda":
                for dl in builder.dataloaders.values():
                    if isinstance(dl, (ResumableDataLoader, UnpackingDataLoader)):
                        dl.device = device

        return loader

    def state_dict(self) -> dict[str, Any]:
        """The seed, and the positions of the train loaders after the batches that training used.

        Lightning calls this hook when it saves a checkpoint. Under DDP every rank gives its own
        positions, so every rank must save the checkpoint at the same time.
        """
        state: dict[str, Any] = {"seed": self.seed}

        builder = self._builders.get("train")
        if builder is None:
            return state

        positions: dict[str, Any] = {}
        for name, dl in builder.dataloaders.items():
            if isinstance(dl, ResumableDataLoader) and dl.trained_items is not None:
                positions[name] = dl.positions()

        # train loaders that no trainer fitted have no positions to keep
        if not positions:
            return state

        _, world_size = resolve_ddp_context()
        ranks: list[Any] = [positions]
        if world_size > 1 and dist.is_available() and dist.is_initialized():
            ranks = [None] * world_size
            dist.all_gather_object(ranks, positions)

        state["ranks"] = ranks

        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Take the seed and the train positions of a checkpoint, the train loaders use them when they are built."""
        self.seed = int(state_dict["seed"])

        if "ranks" in state_dict:
            self._resume_state = state_dict

    def builder(self, stage: Stage) -> CombinedSourcesBuilder:
        """Return the :class:`CombinedSourcesBuilder` instance built for `stage`."""
        if stage not in self._builders:
            raise RuntimeError(f"Stage {stage!r} dataloader has not been built yet (call {stage}_dataloader() first).")
        return self._builders[stage]

    def _set_epoch_on_stage(self, stage: Stage, epoch: int) -> None:
        builder = self._builders.get(stage)
        if builder is None:
            return None

        for dl in builder.dataloaders.values():
            dataset = getattr(dl, "dataset", None)
            set_epoch = getattr(dataset, "set_epoch", None)
            if callable(set_epoch):
                set_epoch(epoch)

        return None

    def train_dataloader(self) -> CombinedLoader:
        return self._build_dataloader("train")

    def val_dataloader(self) -> CombinedLoader:
        return self._build_dataloader("val")

    def test_dataloader(self) -> CombinedLoader:
        return self._build_dataloader("test")

    # Lightning does not dispatch epoch hooks to DataModules (only to callbacks and the
    # LightningModule), so these two hooks are only reached when forwarded by
    # `f9columnar.ml.callbacks.DataModuleEpochHooks` attached to the Trainer
    def on_train_epoch_start(self) -> None:
        trainer = getattr(self, "trainer", None)
        if trainer is not None:
            self._set_epoch_on_stage("train", int(trainer.current_epoch))

    def on_validation_epoch_start(self) -> None:
        trainer = getattr(self, "trainer", None)
        if trainer is not None:
            self._set_epoch_on_stage("val", int(trainer.current_epoch))
