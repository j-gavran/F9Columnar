from __future__ import annotations

import copy
import logging
from abc import abstractmethod
from pathlib import Path
from typing import Any, Callable, Literal

import lightning as L
from lightning.pytorch.utilities.combined_loader import CombinedLoader
from torch.utils.data import DataLoader

from f9columnar.ak_collate_fn import CollateConfig
from f9columnar.hdf5_dataloader import Hdf5ProcessorsType, get_hdf5_dataloader
from f9columnar.ml.sources import (
    CombinedSourcesBuilder,
    SourcesConfig,
    _to_plain_dict,
    patch_stage_split_processor,
)
from f9columnar.processors import Processor
from f9columnar.root_dataloader import PartitionedRootConfig, RootProcessorsType, get_root_dataloader
from f9columnar.utils.helpers import resolve_ddp_context

Stage = Literal["train", "val", "test"]
StageSourcesConfig = SourcesConfig | dict[str, Any] | str | Path


class BaseLightningDataModule(L.LightningDataModule):
    def __init__(
        self,
        name: str,
        shuffle: bool = False,
        dataloader_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.dl_name = name
        self.shuffle = shuffle
        self.dl_kwargs = dataloader_kwargs

    def _stage_dataloader_kwargs(self, stage: Stage) -> dict[str, Any]:
        if self.dl_kwargs is None:
            return {}

        out = dict(self.dl_kwargs)
        prefixes = ("train_", "val_", "test_")

        for key in list(out.keys()):
            for prefix in prefixes:
                if key.startswith(prefix):
                    out.pop(key)
                    break

        for key, val in self.dl_kwargs.items():
            if key.startswith(f"{stage}_"):
                out[key.removeprefix(f"{stage}_")] = val

        return out

    def _stage_shuffle(self, stage: Stage) -> bool:
        if stage != "train":
            if self.shuffle:
                logging.info(f"Disabling shuffling for stage '{stage}'.")
            return False
        return self.shuffle

    def _reject_ddp(self) -> None:
        _, world_size = resolve_ddp_context()
        if world_size > 1:
            raise RuntimeError(
                f"{type(self).__name__}({self.dl_name!r}): single-source datamodules are not supported under DDP!"
            )

    @abstractmethod
    def _build_dataloader(self, stage: Stage) -> DataLoader:
        pass

    def train_dataloader(self) -> DataLoader:
        logging.info("[green]Creating dataloader for stage: train.[/green]")
        return self._build_dataloader("train")

    def val_dataloader(self) -> DataLoader:
        logging.info("[green]Creating dataloader for stage: val.[/green]")
        return self._build_dataloader("val")

    def test_dataloader(self) -> DataLoader:
        logging.info("[green]Creating dataloader for stage: test.[/green]")
        return self._build_dataloader("test")


class LightningRootDataModule(BaseLightningDataModule):
    def __init__(
        self,
        name: str,
        files: list[str],
        key: str,
        step_size: int,
        stage_processors: dict[Stage, RootProcessorsType],
        partitioned_config: PartitionedRootConfig,
        num_workers: int = 1,
        shuffle: bool = False,
        collate_config: CollateConfig | None = None,
        filter_name: Callable[[str], bool] | None = None,
        root_files_desc_dct: dict[str, dict[str, Any]] | None = None,
        file_entry_ranges: dict[str, tuple[int, int]] | None = None,
        step_size_split: bool = False,
        dataloader_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(name=name, shuffle=shuffle, dataloader_kwargs=dataloader_kwargs)

        for stage in ("train", "val", "test"):
            if stage not in stage_processors:
                raise ValueError(f"stage_processors missing required stage {stage!r}!")

        if len(files) == 0:
            raise RuntimeError("No files provided to LightningRootDataModule!")

        self.files = files
        self.key = key
        self.step_size = step_size
        self.stage_processors = stage_processors
        self.partitioned_config = partitioned_config
        self.num_workers = num_workers
        self.collate_config = collate_config
        self.filter_name = filter_name
        self.root_files_desc_dct = root_files_desc_dct
        self.file_entry_ranges = file_entry_ranges
        self.step_size_split = step_size_split

    def _stage_partitioned_config(self, stage: Stage) -> PartitionedRootConfig:
        if stage == "train":
            return self.partitioned_config

        cfg = self.partitioned_config
        return PartitionedRootConfig(
            partitions=cfg.partitions,
            partition_mode="max_size",
            shuffle_partitions=False,
            partition_batch_size=cfg.partition_batch_size,
            # off unless asked for, so evaluation batches hold one partition at a time
            shuffle_batch_partitions=cfg.shuffle_batch_partitions and cfg.shuffle_batch_partitions_in_eval,
            shuffle_batch_partitions_in_eval=cfg.shuffle_batch_partitions_in_eval,
            partition_drop_last_batch=False,
        )

    def _build_dataloader(self, stage: Stage) -> DataLoader:
        self._reject_ddp()
        dl_kwargs = self._stage_dataloader_kwargs(stage)

        result = get_root_dataloader(
            name=f"{stage} - {self.dl_name}",
            files=self.files,
            key=self.key,
            step_size=self.step_size,
            num_workers=self.num_workers,
            processors=self.stage_processors[stage],
            filter_name=self.filter_name,
            root_files_desc_dct=self.root_files_desc_dct,
            file_entry_ranges=self.file_entry_ranges,
            step_size_split=self.step_size_split,
            partitioned_config=self._stage_partitioned_config(stage),
            collate_config=self.collate_config,
            cache_factor=0.0,
            dataloader_kwargs=dl_kwargs,
        )

        if result is None:
            raise RuntimeError(f"get_root_dataloader returned None for stage '{stage}'!")

        dl, _, _ = result
        return dl


class LightningHdf5DataModule(BaseLightningDataModule):
    def __init__(
        self,
        name: str,
        files: str | list[str],
        collate_config: CollateConfig,
        stage_split_piles: dict[str, list[int] | int],
        step_size: int | None = None,
        num_workers: int = 0,
        shuffle: bool = False,
        shuffle_files: bool = False,
        shuffle_batch: bool = False,
        batch_size: int | None = None,
        drop_last: bool = False,
        processors: Hdf5ProcessorsType | None = None,
        dataloader_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(name=name, shuffle=shuffle, dataloader_kwargs=dataloader_kwargs)

        self.files = files
        self.collate_config = collate_config
        self.stage_split_piles = stage_split_piles
        self.step_size = step_size
        self.num_workers = num_workers
        self.shuffle_files = shuffle_files
        self.shuffle_batch = shuffle_batch
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.processors = processors

    def _build_dataloader(self, stage: Stage) -> DataLoader:
        self._reject_ddp()
        is_train = stage == "train"

        if not is_train and (self.shuffle_files or self.shuffle_batch):
            logging.info(f"Disabling shuffle_files/shuffle_batch for stage '{stage}'.")

        dl_kwargs = self._stage_dataloader_kwargs(stage)
        stage_batch_size = dl_kwargs.pop("batch_size", self.batch_size)

        dl, _ = get_hdf5_dataloader(
            name=f"{stage} - {self.dl_name}",
            files=self.files,
            collate_config=self.collate_config,
            step_size=self.step_size,
            num_workers=self.num_workers,
            stage_split_piles=self.stage_split_piles,
            stage=stage,
            processors=self.processors,
            shuffle_files=self.shuffle_files if is_train else False,
            shuffle_batch=self.shuffle_batch if is_train else False,
            batch_size=stage_batch_size,
            drop_last=self.drop_last,
            dataloader_kwargs=dl_kwargs,
        )
        return dl


class LightningCombinedSourcesDataModule(BaseLightningDataModule):
    """Lightning DataModule backed by :class:`CombinedSourcesBuilder`.

    Each ROOT source MUST reference a `StageSplitProcessor` in its
    `processors` block, otherwise the corresponding `_dataloader()` call
    raises (the data module would otherwise leak the same events into all
    stages).
    """

    def __init__(
        self,
        name: str,
        config: StageSourcesConfig,
        extra_processors: list[type[Processor]] | None = None,
    ) -> None:
        super().__init__(name=name, shuffle=False, dataloader_kwargs=None)

        self._raw_config = _to_plain_dict(config)
        self.extra_processors = list(extra_processors) if extra_processors else []

        self._builders: dict[Stage, CombinedSourcesBuilder] = {}

    def _stage_raw_config(self, stage: Stage) -> dict[str, Any]:
        """Deep-copy the raw config and patch per-source state for `stage`."""
        raw = copy.deepcopy(self._raw_config)

        for source in raw.get("sources", []):
            processors_block = source.get("processors", None)
            if processors_block is None:
                raise RuntimeError(
                    f"LightningCombinedSourcesDataModule: source {source.get('name')!r} has no "
                    f"`processors` block — a `StageSplitProcessor` is required for stage splitting!"
                )
            patch_stage_split_processor(
                processors_block, stage, source.get("name", "unknown"), extra_processors=self.extra_processors
            )

            if stage != "train":
                data = source.get("data")
                if isinstance(data, dict) and data.get("shuffle"):
                    logging.info(f"Disabling shuffle for stage '{stage}'.")
                    data["shuffle"] = False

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

    def _build_dataloader(self, stage: Stage) -> CombinedLoader:  # type: ignore[override]
        raw = self._stage_raw_config(stage)
        builder = CombinedSourcesBuilder(raw, extra_processors=self.extra_processors)
        loader = builder.build()
        self._builders[stage] = builder

        trainer = getattr(self, "trainer", None)
        if trainer is not None:
            self._set_epoch_on_stage(stage, self._upcoming_fit_epoch(trainer))

        return loader

    @staticmethod
    def _upcoming_fit_epoch(trainer: L.Trainer) -> int:
        """Index of the fit epoch about to run, valid at dataloader-build time."""
        fit_loop = getattr(trainer, "fit_loop", None)
        if fit_loop is not None:
            return int(fit_loop.epoch_progress.current.processed)
        return int(trainer.current_epoch)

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

    # Lightning does NOT dispatch epoch hooks to DataModules (only to callbacks and the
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
