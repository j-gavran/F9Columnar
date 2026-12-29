from __future__ import annotations

import copy
import glob
import logging
import zlib
from abc import ABC
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Self, get_args

import numpy as np
import yaml
from lightning.pytorch.utilities.combined_loader import CombinedLoader
from torch.utils.data import DataLoader

from f9columnar.analysis.analysis_builder import AnalysisBuilder
from f9columnar.ml.collate import CollateConfig
from f9columnar.ml.ddp_combined_loader import DDPEqualizedCombinedLoader
from f9columnar.ml.imbalanced_sampler import ImbalancedSampler
from f9columnar.ml.stage_split import StageSplitProcessor
from f9columnar.ml.unified_batch import UnifiedCombinedLoader
from f9columnar.pipeline.dataloader import (
    PartitionedConfig,
    get_chunk_dataloader,
    merge_pile_modalities,
    pile_varlen,
    resolve_pile_files,
)
from f9columnar.pipeline.processors import Processor, ProcessorsGraph
from f9columnar.pipeline.readers import ChunkReader, get_chunk_reader
from f9columnar.utils.helpers import resolve_ddp_context

_DATALOADER_KEYS = {"prefetch_factor", "multiprocessing_context", "pin_memory", "persistent_workers", "timeout"}

Reader = Literal["piles", "root", "parquet", "hdf5", "hdfstore", "npz"]
MixingStrategy = Literal["min_size", "max_size_cycle", "max_size"]
WeightStrategy = Literal["user_specified", "uniform", "proportional_to_weight", "proportional_to_size"]
Stage = Literal["train", "val", "test"]
BatchMode = Literal["sub_batch", "unified"]


def _resolve_class_for_yaml_key(yaml_key: str, registry: dict[str, type[Processor]]) -> str | None:
    """Find the class name behind a YAML key against `registry`."""
    if yaml_key in registry:
        return yaml_key

    parts = yaml_key.split("_")
    for i in range(1, len(parts)):
        candidate = "_".join(parts[i:])
        if candidate in registry:
            return candidate

    return None


def patch_stage_split_processor(
    processors_block: dict[str, Any],
    stage: Stage,
    source_name: str,
    extra_processors: list[type[Processor]] | None = None,
    required: bool = True,
    splits_by_path: bool = False,
) -> int:
    """Override `stage` on every `StageSplitProcessor` referenced anywhere in `processors_block`."""
    registry: dict[str, type[Processor]] = {StageSplitProcessor.__name__: StageSplitProcessor}
    for cls in extra_processors or []:
        registry[cls.__name__] = cls

    found = 0

    for subgraph in processors_block.values():
        if not isinstance(subgraph, dict):
            continue

        chain = subgraph.get("chain")
        if not isinstance(chain, list):
            continue

        for yaml_key in chain:
            resolved = _resolve_class_for_yaml_key(yaml_key, registry)
            if resolved != "StageSplitProcessor":
                continue

            kwargs = subgraph.get(yaml_key)
            if not isinstance(kwargs, dict):
                kwargs = {}
                subgraph[yaml_key] = kwargs

            kwargs["stage"] = stage
            found += 1

    if found == 0:
        if required:
            raise RuntimeError(f"source {source_name!r} processors graph has no `StageSplitProcessor` entry ")

        if splits_by_path:
            # the files of the stage are the split, nothing leaks
            return found

        logging.warning("Offline fit will see all events (train+val+test). Add a `StageSplitProcessor`.")

    return found


def filter_chain_by_reader(processors_config: dict[str, Any], reader: Reader) -> dict[str, Any]:
    """Strip reader-gated entries from each subgraph chain.

    Each subgraph may declare a sibling key `<reader>_processors` next to `chain` for every
    reader name, for example `root_processors` or `hdf5_processors`. An entry listed under one
    or more of these keys runs only for those readers, an entry listed under none runs for every
    reader. The sibling keys are consumed (popped) so the downstream `AnalysisBuilder` never
    sees them.
    """
    readers = get_args(Reader)
    if reader not in readers:
        raise ValueError(f"Unknown reader {reader!r}; expected one of {readers}.")

    cfg = copy.deepcopy(processors_config)

    for subgraph_name, subgraph in cfg.items():
        if not isinstance(subgraph, dict):
            continue

        # entry -> the readers it is gated to
        gated: dict[str, set[str]] = {}
        for name in readers:
            for entry in list(subgraph.pop(f"{name}_processors", None) or []):
                gated.setdefault(entry, set()).add(name)

        chain = subgraph.get("chain")
        if not isinstance(chain, list):
            continue

        for entry, names in gated.items():
            if entry not in chain:
                raise ValueError(
                    f"Subgraph {subgraph_name!r}: {sorted(names)} list {entry!r}, which is not in `chain`."
                )

            if names == set(readers):
                raise ValueError(f"Subgraph {subgraph_name!r}: {entry!r} is gated to every reader, drop the gating.")

        kept = []
        for entry in chain:
            if entry not in gated or reader in gated[entry]:
                kept.append(entry)

        subgraph["chain"] = kept

    return cfg


@dataclass
class SourceData:
    reader: Reader
    paths: list[str]
    key: str | None = None  # TTree name (root) or store key (hdfstore)
    layout: dict[str, Any] | None = None  # dataset -> field mapping of the hdf5, hdfstore and npz readers
    shuffle: bool = False
    drop_last: bool = False
    num_workers: int = 0
    prefetch_factor: int | None = None
    step_size: int | None = None
    # the files of every stage, for a dataset whose splits live in their own directories or file names
    stage_paths: dict[str, list[str]] | None = None
    # piles reader only: the piles of every stage, or how many piles each stage gets
    stage_split_piles: dict[str, list[int] | int] | None = None
    # the stage being built, filled in by `LightningCombinedSourcesDataModule`
    stage: str | None = None
    extra_dataloader_kwargs: dict[str, Any] = field(default_factory=dict)

    def paths_for_stage(self) -> list[str]:
        """The files to read: the files of `stage` when the source splits by path, `paths` otherwise."""
        if self.stage_paths is None:
            return self.paths

        if self.stage is None:
            raise ValueError("A source with 'data.stage_paths' needs 'data.stage' to know which files to read.")

        if self.stage not in self.stage_paths:
            raise ValueError(f"'data.stage_paths' has no {self.stage!r} entry, it declares {sorted(self.stage_paths)}.")

        return self.stage_paths[self.stage]


@dataclass
class SourceSampling:
    weight: float = 1.0
    batch_size: int | None = None


@dataclass
class FeatureScalingConfig:
    """Per-source feature-scaling parameters used by `MultiSourceDatasetScaler`."""

    numer_scaler_type: str | None = None
    categ_scaler_type: str | None = None
    save_path: str | None = None
    n_max: int | float | None = None
    quantile_bins: int | None = None
    quantile_clip: tuple[float, float] = (0.0, 1.0)
    scaler_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ImbalancedSamplerConfig:
    """Per-source imbalanced-sampler config, for sources that do not partition."""

    sampler_name: str
    sampler_kwargs: dict[str, Any] = field(default_factory=dict)
    random_state: int | None = None
    class_labels: dict[str, int] | None = None
    label_field: str = "y"


@dataclass
class SourceConfig:
    """One source of a `SourcesConfig`, with its data, sampling, collate, partitioned and processors blocks."""

    name: str
    source_id: int
    data: SourceData
    sampling: SourceSampling = field(default_factory=SourceSampling)
    collate_config: CollateConfig | None = None
    partitioned_config: PartitionedConfig | None = None
    processors_config: dict[str, Any] | None = None  # AnalysisBuilder YAML block
    feature_scaling: FeatureScalingConfig | None = None  # per-source scaler config
    imbalanced_sampler_config: ImbalancedSamplerConfig | None = None


@dataclass
class MixingConfig:
    """How the sources mix into one batch, for `CombinedLoader`."""

    combined_mode: MixingStrategy = "min_size"
    total_batch_size: int | None = None
    weight_strategy: WeightStrategy = "user_specified"
    # `sub_batch` keeps one sub-batch per source, `unified` concatenates them into one batch
    batch_mode: BatchMode = "sub_batch"
    # `unified` only: give the merged events a random order, not one block per source
    unified_shuffle: bool = False


@dataclass
class SourcesConfig:
    """The sources config, with a list of sources and how they mix into one batch."""

    sources: list[SourceConfig]
    mixing: MixingConfig = field(default_factory=MixingConfig)


class SourcesConfigBuilder:
    """Build a `SourcesConfig` from YAML blocks, from code, or a mix of the two.

    A `SourcesConfig` tells the dataloader builders what to read (`sources`) and how the
    sources share a batch (`mixing`).

    Example
    -------
    ```python
    config = (
        SourcesConfigBuilder()
        .add_source(
            "sig",
            data={"reader": "root", "paths": ["/data/sig*.root"], "key": "physics", "step_size": 8192},
            collate={"modalities": {"events": ["w", "y"]}},
            sampling={"batch_size": 512},
        )
        .add_source("bkg", data=SourceData(...), collate=CollateConfig(...))
        .set_mixing(combined_mode="max_size_cycle")
        .build()
    )
    ```

    Methods
    -------
    from_config(config)
        Loaded from a whole config: a YAML path, a plain dict, or an OmegaConf `DictConfig`.
        Documents the YAML schema. Call `.build()` on it.
    add_source(name, data, ...)
        Add one source, each block as its dataclass or its raw dict. Chainable.
    add_source_config(source)
        Add a prebuilt `SourceConfig`. Chainable.
    set_mixing(mixing, ...)
        Set how the sources mix into one batch. Chainable.
    build()
        The validated `SourcesConfig` of everything added so far.
    build_source(raw)
        One raw `sources` entry into a validated `SourceConfig`.
    build_mixing(raw)
        A raw `mixing` block into a validated `MixingConfig`.
    build_source_data(raw)
        A raw `data` block into a `SourceData`, globs expanded.
    build_collate_config(raw)
        A raw `collate` block into a `CollateConfig`.
    build_partitioned_config(raw)
        A raw `partitioned` block into a `PartitionedConfig`.
    build_sampling(raw)
        A raw `sampling` block into a `SourceSampling`.
    build_feature_scaling(raw)
        A raw `feature_scaling` block into a `FeatureScalingConfig`.
    build_imbalanced_sampler(raw)
        A raw `imbalanced_sampler` block into an `ImbalancedSamplerConfig`.
    validate_source(source)
        The cross-field checks of one source, for hand-made dataclasses.
    validate_mixing(mixing)
        The checks of the mixing block, for hand-made dataclasses.
    to_plain_dict(config)
        A YAML path, dict, or OmegaConf `DictConfig` as a plain dict.
    """

    def __init__(self) -> None:
        self._sources: list[SourceConfig] = []
        self._mixing: MixingConfig | None = None

    @staticmethod
    def to_plain_dict(config: Any) -> dict[str, Any]:
        """YAML path / plain dict / OmegaConf DictConfig (Hydra) to a plain dict."""
        if isinstance(config, (str, Path)):
            with open(config) as f:
                return yaml.safe_load(f)

        try:
            from omegaconf import DictConfig, OmegaConf

            if isinstance(config, DictConfig):
                return OmegaConf.to_container(config, resolve=True)  # type: ignore[return-value]
        except ImportError:
            pass

        if hasattr(config, "items"):
            return dict(config)

        raise TypeError(f"Unsupported config type {type(config).__name__}! Expected dict, path, or DictConfig.")

    @staticmethod
    def _resolve_paths(paths: list[str] | str) -> list[str]:
        """Expand wildcard globs in `paths` and validate non-empty result."""
        if isinstance(paths, str):
            paths = [paths]

        resolved: list[str] = []
        for p in paths:
            matches = sorted(glob.glob(p))
            if matches:
                resolved.extend(matches)
            else:
                resolved.append(p)

        if len(resolved) == 0:
            raise RuntimeError("Source 'paths' resolved to an empty list!")

        return resolved

    @staticmethod
    def _check_stage_paths_overlap(stage_paths: dict[str, list[str]]) -> None:
        """No file may belong to two stages, the stages would leak into each other."""
        seen: dict[str, str] = {}
        for stage, stage_files in stage_paths.items():
            for file_name in stage_files:
                if file_name in seen:
                    raise ValueError("Source 'data.stage_paths' has overlapping files across stages.")

                seen[file_name] = stage

    # per-block builders, one raw YAML block in, its dataclass out

    @classmethod
    def build_source_data(cls, raw: dict[str, Any] | None, reader_default: Reader | None = None) -> SourceData:
        if raw is None:
            raise ValueError("Source 'data' block is required.")

        raw = dict(raw)

        readers = get_args(Reader)

        reader = raw.pop("reader", reader_default)
        if reader is None:
            raise ValueError(f"Source 'data' block must specify 'reader' (one of {readers}).")

        if reader not in readers:
            raise ValueError(f"Unsupported reader {reader!r}; expected one of {readers}.")

        raw_stage_paths = raw.pop("stage_paths", None)
        paths = raw.pop("paths", None)

        if (paths is None) == (raw_stage_paths is None):
            raise ValueError("Source 'data' block must specify either 'paths' or 'stage_paths', not both.")

        stage_paths = None
        if raw_stage_paths is not None:
            stage_paths = {
                str(stage): cls._resolve_paths(stage_files) for stage, stage_files in raw_stage_paths.items()
            }
            cls._check_stage_paths_overlap(stage_paths)
            # the files of the first stage stand in for `paths`, which the offline fitters read
            paths = list(next(iter(stage_paths.values())))

        extra: dict[str, Any] = {}
        for k in list(raw.keys()):
            if k in _DATALOADER_KEYS:
                extra[k] = raw.pop(k)

        return SourceData(
            reader=reader,
            paths=cls._resolve_paths(paths),
            key=raw.pop("key", None),
            layout=raw.pop("layout", None),
            shuffle=bool(raw.pop("shuffle", False)),
            drop_last=bool(raw.pop("drop_last", False)),
            num_workers=int(raw.pop("num_workers", 0)),
            prefetch_factor=raw.pop("prefetch_factor", None),
            step_size=raw.pop("step_size", None),
            stage_paths=stage_paths,
            stage_split_piles=raw.pop("stage_split_piles", None),
            extra_dataloader_kwargs=extra | raw,
        )

    @staticmethod
    def build_collate_config(raw: dict[str, Any] | None) -> CollateConfig | None:
        if raw is None:
            return None

        return CollateConfig(
            modalities=raw["modalities"],
            sort_by_variable=raw.get("sort_by_variable"),
            modalities_metadata=raw.get("modalities_metadata"),
            layout=raw.get("layout", "varlen"),
            max_lengths=raw.get("max_lengths"),
            pad_values=raw.get("pad_values", 0.0),
            combine_varlen_objects=raw.get("combine_varlen_objects", True),
            fill=bool(raw.get("fill", False)),
            augmentations=raw.get("augmentations"),
            augmentation_strength=float(raw.get("augmentation_strength", 1.0)),
        )

    @staticmethod
    def build_partitioned_config(raw: dict[str, Any] | None) -> PartitionedConfig | None:
        if raw is None:
            return None

        return PartitionedConfig(
            partitions=raw["partitions"],
            partition_mode=raw.get("partition_mode", "max_size_cycle"),
            shuffle_partitions=raw.get("shuffle_partitions", True),
            partition_batch_size=raw.get("partition_batch_size"),
            shuffle_batch_partitions=raw.get("shuffle_batch_partitions", False),
            shuffle_batch_partitions_in_eval=raw.get("shuffle_batch_partitions_in_eval", False),
            partition_drop_last_batch=raw.get("partition_drop_last_batch", False),
            equalize_partition_chunks=raw.get("equalize_partition_chunks", False),
        )

    @staticmethod
    def build_sampling(raw: dict[str, Any] | None) -> SourceSampling:
        if raw is None:
            return SourceSampling()

        return SourceSampling(
            weight=float(raw.get("weight", 1.0)),
            batch_size=raw.get("batch_size", None),
        )

    @staticmethod
    def build_feature_scaling(raw: dict[str, Any] | None) -> FeatureScalingConfig | None:
        if raw is None:
            return None

        qc_raw = raw.get("quantile_clip", (0.0, 1.0))
        if isinstance(qc_raw, (list, tuple)) and len(qc_raw) == 2:
            quantile_clip = (float(qc_raw[0]), float(qc_raw[1]))
        else:
            raise ValueError(f"feature_scaling.quantile_clip must be a 2-tuple/list (lo, hi), got {qc_raw!r}.")

        if not (0.0 <= quantile_clip[0] < quantile_clip[1] <= 1.0):
            raise ValueError(f"feature_scaling.quantile_clip={quantile_clip}: must satisfy 0 <= lo < hi <= 1.")

        return FeatureScalingConfig(
            numer_scaler_type=raw.get("numer_scaler_type", None),
            categ_scaler_type=raw.get("categ_scaler_type", None),
            save_path=raw.get("save_path", None),
            n_max=raw.get("n_max", None),
            quantile_bins=raw.get("quantile_bins", None),
            quantile_clip=quantile_clip,
            scaler_params=dict(raw.get("scaler_params") or {}),
        )

    @staticmethod
    def build_imbalanced_sampler(raw: dict[str, Any] | None) -> ImbalancedSamplerConfig | None:
        if raw is None:
            return None

        if "sampler_name" not in raw:
            raise ValueError("`imbalanced_sampler` block must specify 'sampler_name'.")

        return ImbalancedSamplerConfig(
            sampler_name=raw["sampler_name"],
            sampler_kwargs=dict(raw.get("sampler_kwargs") or {}),
            random_state=raw.get("random_state", None),
            class_labels=raw.get("class_labels", None),
            label_field=raw.get("label_field", "y"),
        )

    @classmethod
    def build_source(cls, raw: dict[str, Any]) -> SourceConfig:
        """One source YAML block into a validated `SourceConfig`."""
        raw = dict(raw)

        name = raw.pop("name")
        source_id = int(raw.pop("id"))

        data = cls.build_source_data(dict(raw.pop("data")))
        sampling = cls.build_sampling(raw.pop("sampling", None))
        collate_config = cls.build_collate_config(raw.pop("collate", None))
        partitioned_config = cls.build_partitioned_config(raw.pop("partitioned", None))

        processors_config = raw.pop("processors", None)
        feature_scaling = cls.build_feature_scaling(raw.pop("feature_scaling", None))
        imbalanced_sampler_config = cls.build_imbalanced_sampler(raw.pop("imbalanced_sampler", None))

        source = SourceConfig(
            name=name,
            source_id=source_id,
            data=data,
            sampling=sampling,
            collate_config=collate_config,
            partitioned_config=partitioned_config,
            processors_config=processors_config,
            feature_scaling=feature_scaling,
            imbalanced_sampler_config=imbalanced_sampler_config,
        )
        cls.validate_source(source)

        return source

    @classmethod
    def build_mixing(cls, raw: dict[str, Any] | None) -> MixingConfig:
        if raw is None:
            return MixingConfig()

        mixing = MixingConfig(
            combined_mode=raw.get("combined_mode", "min_size"),
            total_batch_size=raw.get("total_batch_size"),
            weight_strategy=raw.get("weight_strategy", "user_specified"),
            batch_mode=raw.get("batch_mode", "sub_batch"),
            unified_shuffle=bool(raw.get("unified_shuffle", False)),
        )
        cls.validate_mixing(mixing)

        return mixing

    # validation, the same for YAML-parsed and code-built configs

    @classmethod
    def validate_source(cls, source: SourceConfig) -> None:
        """Cross-field checks of one source."""
        name = source.name
        data = source.data

        readers = get_args(Reader)
        if data.reader not in readers:
            raise ValueError(f"Source {name!r}: unsupported reader {data.reader!r}; expected one of {readers}.")

        if data.reader in ("root", "hdfstore") and data.key is None:
            raise ValueError(
                f"Source {name!r}: {data.reader} sources must specify 'data.key' (TTree name or store key)."
            )

        if data.reader in ("parquet", "npz") and data.key is not None:
            raise ValueError(f"Source {name!r}: the {data.reader} reader does not use 'data.key', remove it.")

        if data.reader in ("hdf5", "hdfstore", "npz") and data.layout is None:
            raise ValueError(f"Source {name!r}: the {data.reader} reader needs a 'data.layout' block.")

        if data.reader in ("root", "piles", "parquet") and data.layout is not None:
            raise ValueError(
                f"Source {name!r}: the {data.reader} reader reads its columns as they are, remove 'data.layout'."
            )

        if data.stage_paths is not None and data.stage_split_piles is not None:
            raise ValueError(
                f"Source {name!r}: give either 'data.stage_paths' or 'data.stage_split_piles', they both split the stages."
            )

        if data.stage_split_piles is not None and data.reader != "piles":
            raise ValueError(
                f"Source {name!r}: 'data.stage_split_piles' splits the stages by pile index and only works for "
                "the piles reader. Split the other readers with a `StageSplitProcessor`."
            )

        if data.stage_paths is not None:
            cls._check_stage_paths_overlap(data.stage_paths)

        if data.reader == "piles" and source.partitioned_config is not None:
            logging.warning(
                f"Source {name!r}: 'partitioned' block ignored, the events of an HDF5 pile are already mixed."
            )

        if (
            data.reader != "piles"
            and source.partitioned_config is not None
            and source.imbalanced_sampler_config is not None
        ):
            logging.warning(
                f"Source {name!r}: 'imbalanced_sampler' block ignored, a partitioned source balances "
                "its classes with `partition_mode`."
            )

        if data.shuffle and source.partitioned_config is not None:
            logging.warning(
                f"Source {name!r}: 'data.shuffle' ignored, a partitioned source shuffles with "
                "`shuffle_partitions` and `shuffle_batch_partitions`."
            )

    @staticmethod
    def validate_mixing(mixing: MixingConfig) -> None:
        valid_modes = get_args(MixingStrategy)
        if mixing.combined_mode not in valid_modes:
            raise ValueError(f"Invalid combined_mode {mixing.combined_mode!r}! Expected one of {valid_modes}.")

        valid_weight_strategies = get_args(WeightStrategy)
        if mixing.weight_strategy not in valid_weight_strategies:
            raise ValueError(
                f"Invalid mixing weight_strategy {mixing.weight_strategy!r}! Expected one of {valid_weight_strategies}."
            )

        if mixing.weight_strategy == "proportional_to_size" and mixing.combined_mode != "max_size":
            raise ValueError(
                f"weight_strategy='proportional_to_size' needs combined_mode='max_size', got {mixing.combined_mode!r}."
            )

        valid_batch_modes = get_args(BatchMode)
        if mixing.batch_mode not in valid_batch_modes:
            raise ValueError(f"Invalid batch_mode {mixing.batch_mode!r}! Expected one of {valid_batch_modes}.")

        if mixing.unified_shuffle and mixing.batch_mode != "unified":
            raise ValueError("`unified_shuffle` shuffles the merged batch and needs batch_mode='unified'.")

    # step-by-step building from code

    def _next_source_id(self) -> int:
        """The next free id: one past the largest id so far, `0` for the first source."""
        if not self._sources:
            return 0

        largest_id = max(source.source_id for source in self._sources)
        return largest_id + 1

    @staticmethod
    def _as_block(block: Any, block_cls: type, build: Callable[[dict[str, Any] | None], Any]) -> Any:
        """The block as its dataclass: passed through as it is, or built from its raw dict (`None` included)."""
        return block if isinstance(block, block_cls) else build(block)

    def _append_source(self, source: SourceConfig) -> None:
        if any(s.name == source.name for s in self._sources):
            raise ValueError(f"Duplicate source name {source.name!r}.")

        self._sources.append(source)

    def add_source_config(self, source: SourceConfig) -> SourcesConfigBuilder:
        """Add a prebuilt `SourceConfig`, with the same validation the YAML path runs."""
        self.validate_source(source)
        self._append_source(source)
        return self

    def add_source(
        self,
        name: str,
        data: SourceData | dict[str, Any],
        *,
        source_id: int | None = None,
        sampling: SourceSampling | dict[str, Any] | None = None,
        collate: CollateConfig | dict[str, Any] | None = None,
        partitioned: PartitionedConfig | dict[str, Any] | None = None,
        processors: dict[str, Any] | None = None,
        feature_scaling: FeatureScalingConfig | dict[str, Any] | None = None,
        imbalanced_sampler: ImbalancedSamplerConfig | dict[str, Any] | None = None,
    ) -> SourcesConfigBuilder:
        """Add one source, each block given as its dataclass or as its raw YAML dict."""
        if source_id is None:
            source_id = self._next_source_id()
            logging.info(f"Source {name!r}: auto-assigned source_id={source_id}.")

        source = SourceConfig(
            name=name,
            source_id=int(source_id),
            data=self._as_block(
                data,
                SourceData,
                self.build_source_data,
            ),
            sampling=self._as_block(
                sampling,
                SourceSampling,
                self.build_sampling,
            ),
            collate_config=self._as_block(
                collate,
                CollateConfig,
                self.build_collate_config,
            ),
            partitioned_config=self._as_block(
                partitioned,
                PartitionedConfig,
                self.build_partitioned_config,
            ),
            processors_config=processors,
            feature_scaling=self._as_block(
                feature_scaling,
                FeatureScalingConfig,
                self.build_feature_scaling,
            ),
            imbalanced_sampler_config=self._as_block(
                imbalanced_sampler,
                ImbalancedSamplerConfig,
                self.build_imbalanced_sampler,
            ),
        )

        return self.add_source_config(source)

    def set_mixing(
        self,
        mixing: MixingConfig | dict[str, Any] | None = None,
        *,
        combined_mode: MixingStrategy = "min_size",
        total_batch_size: int | None = None,
        weight_strategy: WeightStrategy = "user_specified",
        batch_mode: BatchMode = "sub_batch",
        unified_shuffle: bool = False,
    ) -> SourcesConfigBuilder:
        """Set how the sources mix into one batch, as a `MixingConfig`, its raw dict, or the keywords."""
        if mixing is None:
            mixing = MixingConfig(
                combined_mode=combined_mode,
                total_batch_size=total_batch_size,
                weight_strategy=weight_strategy,
                batch_mode=batch_mode,
                unified_shuffle=unified_shuffle,
            )
        elif not isinstance(mixing, MixingConfig):
            mixing = self.build_mixing(dict(mixing))

        self.validate_mixing(mixing)
        self._mixing = mixing
        return self

    def build(self) -> SourcesConfig:
        """The `SourcesConfig` of the added sources, with the default mixing when `set_mixing` was not called."""
        if not self._sources:
            raise ValueError("Sources config must contain a non-empty 'sources' list!")

        mixing = self._mixing if self._mixing is not None else MixingConfig()
        self.validate_mixing(mixing)

        return SourcesConfig(sources=list(self._sources), mixing=mixing)

    @classmethod
    def from_config(cls, config: dict[str, Any] | str | Path | Any) -> SourcesConfigBuilder:
        """A builder preloaded from a YAML path, plain dict, or OmegaConf `DictConfig`

        Call `.build()` on it for the `SourcesConfig`.

        The config has two blocks at the top level: `sources`, a list that is necessary, and `mixing`,
        which tells how the loader puts the sources into one batch:

        ```yaml
        defaults: &source_defaults       # YAML anchors keep the options of the sources together
          step_size: 8192
          num_workers: -1

        sources:
          - name: <name>                 # the name of the source, no two sources share a name
            id: <id>                     # the number of the source, which `SourceIdProcessor` writes

            data:                        # what to read and how to read it
              <<: *source_defaults       # the anchor above, if you use one
              reader: piles              # `piles`, `root`, `parquet`, `hdf5`, `hdfstore` or `npz`
              paths: ["/data/piles/p*"]  # the files, as glob patterns. Give this or `stage_paths`
              stage_paths:               # or the files of each stage, if directories divide them
                train: ["/data/train/*.root"]
                val: ["/data/val/*.root"]
              stage_split_piles:         # piles reader only: the piles of each stage, or how many
                train: [0, 1, 2]         #   piles each stage gets, as `{train: 800, val: 100}`
                val: [3]
              key: physics               # the TTree (`root`) or the store key (`hdfstore`)
              layout: {...}              # `hdf5`, `hdfstore` and `npz` only, see `ReaderLayout`
              step_size: 8192            # the entries in one read step, necessary except for piles
              num_workers: 0             # the dataloader workers, `0` reads here, `-1` uses all cores
              shuffle: false             # read the chunks and the events of a batch in a random order
              drop_last: false           # drop the last batch of each worker if it has fewer events, train only.
                                         #   With `proportional_to_size` also the last batches that miss a source
              prefetch_factor: 2         # these five go to the torch `DataLoader` as they are,
              pin_memory: false          #   `prefetch_factor` works only with workers
              persistent_workers: false
              multiprocessing_context: forkserver
              timeout: 0

            collate:                     # how to make a torch batch, necessary, see `CollateConfig`
              modalities:                # the fields to read of each dataset, necessary
                events: [w, y]
                part: [part_pt, part_eta]
              modalities_metadata:       # more fields, which go to the metadata of the batch
                events: [event_index]
              sort_by_variable:          # sort the objects of a modality by one of its fields
                part: part_pt
              layout: varlen             # `varlen` or `padding`
              max_lengths: {part: 128}   # the objects to keep of an event, a number for each modality
                                         #   or one for all of them
              pad_values: 0.0            # `padding` only, the same
              combine_varlen_objects: true  # put every jagged modality in one packed tensor
              fill: false                # `varlen` only: add filler rows after the last event, so that all
                                         #   batches have the same sizes, for the CUDA graphs of a model
              augmentations:             # the augmentations of the training batches, per modality
                part: {rotate: {}}
              augmentation_strength: 1.0

            sampling:                    # how much of a batch this source gives
              weight: 1.0                # its part, for `weight_strategy: proportional_to_weight`
              batch_size: 512            # its events, for `weight_strategy: user_specified`

            partitioned:                 # read the classes in parallel, see `PartitionedConfig`
              partitions:                # the files of each partition, as regular expressions
                sig: ['^signal_.*.root$']
                bkg: ['^background_.*.root$']
              partition_mode: max_size_cycle  # `min_size`, `max_size` or `max_size_cycle`
              partition_batch_size: 512  # the events of one batch, from all the partitions together
              shuffle_partitions: true   # read the partitions in a random order
              shuffle_batch_partitions: false     # mix the events of the partitions inside a batch
              shuffle_batch_partitions_in_eval: false  # the same, outside the training stage
              partition_drop_last_batch: false    # drop the last batch if it is small, train only
              equalize_partition_chunks: false    # give each worker the same chunks of each partition

            imbalanced_sampler:          # make the classes of each chunk equal
              sampler_name: RandomResampleToTarget  # or `RandomUnderSampler`, `RandomOverSampler`
              sampler_kwargs:            # the arguments of that sampler
                sampling_strategy: {sig: 4096, bkg: 2048}
              class_labels: {sig: 0, bkg: 1}  # the number of each class, for names in the strategy
              label_field: y             # the field of the class, which `collate` must read
              random_state: 42           # the seed of the sampler

            feature_scaling:             # how to scale the fields of this source
              numer_scaler_type: quantile     # the scaler of the numbers
              categ_scaler_type: label        # the scaler of the classes
              save_path: scalers.pkl     # where the fitted scalers go
              n_max: 1000000             # the events to fit on
              quantile_bins: 100         # the bins of the quantile scaler
              quantile_clip: [0.01, 0.99]     # the quantiles to cut at, `0 <= lo < hi <= 1`
              scaler_params: {}          # more arguments of the scalers

            processors:                  # the processors graph, see `AnalysisBuilder`
              start_graph:               # each key is one subgraph
                chain: [CheckpointProcessor, JetSelection]   # give `chain` or `connect`
                CheckpointProcessor: {name: input}           # the arguments of one processor
                JetSelection: {pt_cut: 20.0}
                root_processors: [JetSelection]   # `<reader>_processors` runs an entry only for
                piles_processors: []              #   those readers, see `filter_chain_by_reader`

        mixing:                          # how the sources go into one batch
          combined_mode: min_size        # `min_size`, `max_size` or `max_size_cycle`
          total_batch_size: 1024         # the events of one batch, divided between the sources and the GPUs
          weight_strategy: user_specified
          batch_mode: sub_batch          # `sub_batch` keeps one sub-batch per source, `unified`
          unified_shuffle: false         #   concatenates them into one batch, shuffled if wanted
        ```

        `weight_strategy` tells how each source gets its `batch_size` from `total_batch_size`:

          - `user_specified`: each source gives `sampling.batch_size`, and `total_batch_size` does
            nothing.
          - `uniform`: every source gets the same part.
          - `proportional_to_weight`: each source gets a part of the size of its `sampling.weight`.
          - `proportional_to_size`: each source gets a part of the size of its number of events, rounded
            down. With `drop_last` in every source, a training epoch stops at the first one that ends, so
            that no batch misses a source and no event repeats. The events that are left out are less
            than one per batch and source, the log gives the part of each source that an epoch reads.

        Under DDP the ranks divide the batch, so `total_batch_size` and `sampling.batch_size` count the
        events of one step on all the GPUs together.
        """
        raw = cls.to_plain_dict(config)

        sources_raw = raw.get("sources", [])
        if not sources_raw:
            raise ValueError("Sources config must contain a non-empty 'sources' list!")

        builder = cls()
        for s in sources_raw:
            # `build_source` has validated already, `_append_source` only checks the name
            builder._append_source(cls.build_source(s))

        return builder.set_mixing(cls.build_mixing(raw.get("mixing", None)))

    @staticmethod
    def _raw_source_data(data: SourceData) -> dict[str, Any]:
        """The raw dict of one `data` block, with the dataloader kwargs flattened back in."""
        raw = asdict(data)

        raw.pop("stage")  # not a config key, the builders set it per stage
        extra = raw.pop("extra_dataloader_kwargs") or {}

        if raw.get("stage_paths") is not None:
            # `paths` was derived from the first stage, `from_config` derives it again
            raw.pop("paths")
        else:
            raw.pop("stage_paths")

        # an absent optional and `None` parse the same, keep the raw block small
        cleaned: dict[str, Any] = {}
        for key, value in raw.items():
            if value is not None:
                cleaned[key] = value

        return cleaned | extra

    @classmethod
    def to_raw_config(cls, config: SourcesConfig) -> dict[str, Any]:
        """The raw dict form of a `SourcesConfig`, the inverse of `from_config`."""
        sources: list[dict[str, Any]] = []

        for source in config.sources:
            raw: dict[str, Any] = {
                "name": source.name,
                "id": source.source_id,
                "data": cls._raw_source_data(source.data),
                "sampling": asdict(source.sampling),
            }

            if source.collate_config is not None:
                collate = asdict(source.collate_config)
                if collate.pop("collate_fn", None) is not None:
                    logging.warning(f"Source {source.name!r}: dropping `collate_fn`, a callable has no raw form.")
                raw["collate"] = collate

            if source.partitioned_config is not None:
                raw["partitioned"] = asdict(source.partitioned_config)

            if source.processors_config is not None:
                raw["processors"] = copy.deepcopy(source.processors_config)

            if source.feature_scaling is not None:
                raw["feature_scaling"] = asdict(source.feature_scaling)

            if source.imbalanced_sampler_config is not None:
                raw["imbalanced_sampler"] = asdict(source.imbalanced_sampler_config)

            sources.append(raw)

        return {"sources": sources, "mixing": asdict(config.mixing)}


class BaseSourcesBuilder(ABC):
    """Base class for the sources builders, which build one dataloader per source."""

    def __init__(
        self,
        config: SourcesConfig | dict[str, Any] | str | Path | Any | None = None,
        extra_processors: list[type[Processor]] | None = None,
    ) -> None:
        self.extra_processors = list(extra_processors) if extra_processors else []

        if config is None:
            self._config: SourcesConfig | None = None
            self._config_builder: SourcesConfigBuilder | None = SourcesConfigBuilder()
        elif isinstance(config, SourcesConfig):
            self._config = config
            self._config_builder = None
        else:
            self._config = SourcesConfigBuilder.from_config(config).build()
            self._config_builder = None

    @property
    def config(self) -> SourcesConfig:
        """The `SourcesConfig` to build from. The first access finalizes a step-by-step build."""
        if self._config is None:
            assert self._config_builder is not None
            self._config = self._config_builder.build()

        return self._config

    @property
    def sources(self) -> list[SourceConfig]:
        return self.config.sources

    def _assert_mutable(self) -> None:
        if self._config_builder is None:
            raise RuntimeError(
                f"{type(self).__name__} was constructed from a config! Pass no config to build source by source."
            )

        if self._config is not None:
            raise RuntimeError("The config is already finalized, add every source before build() or .config!")

    def add_source(
        self,
        name: str,
        data: SourceData | dict[str, Any],
        *,
        source_id: int | None = None,
        sampling: SourceSampling | dict[str, Any] | None = None,
        collate: CollateConfig | dict[str, Any] | None = None,
        partitioned: PartitionedConfig | dict[str, Any] | None = None,
        processors: dict[str, Any] | None = None,
        feature_scaling: FeatureScalingConfig | dict[str, Any] | None = None,
        imbalanced_sampler: ImbalancedSamplerConfig | dict[str, Any] | None = None,
    ) -> Self:
        """Add one source, see `SourcesConfigBuilder.add_source`. Returns `self` for chaining."""
        self._assert_mutable()
        assert self._config_builder is not None
        self._config_builder.add_source(
            name,
            data,
            source_id=source_id,
            sampling=sampling,
            collate=collate,
            partitioned=partitioned,
            processors=processors,
            feature_scaling=feature_scaling,
            imbalanced_sampler=imbalanced_sampler,
        )
        return self

    def add_source_config(self, source: SourceConfig) -> Self:
        """Add a prebuilt `SourceConfig`, see `SourcesConfigBuilder.add_source_config`."""
        self._assert_mutable()
        assert self._config_builder is not None
        self._config_builder.add_source_config(source)
        return self

    def set_mixing(
        self,
        mixing: MixingConfig | dict[str, Any] | None = None,
        *,
        combined_mode: MixingStrategy = "min_size",
        total_batch_size: int | None = None,
        weight_strategy: WeightStrategy = "user_specified",
        batch_mode: BatchMode = "sub_batch",
        unified_shuffle: bool = False,
    ) -> Self:
        """Set the mixing, see `SourcesConfigBuilder.set_mixing`. Returns `self` for chaining."""
        self._assert_mutable()
        assert self._config_builder is not None
        self._config_builder.set_mixing(
            mixing,
            combined_mode=combined_mode,
            total_batch_size=total_batch_size,
            weight_strategy=weight_strategy,
            batch_mode=batch_mode,
            unified_shuffle=unified_shuffle,
        )
        return self

    @staticmethod
    def _inject_source_id(processors_config: dict[str, Any], source_id: int, source_name: str) -> dict[str, Any]:
        """Auto-append a `SourceIdProcessor(source_id=...)` to every chain in `processors_config`."""
        cfg = copy.deepcopy(processors_config)

        for subgraph in cfg.values():
            if not isinstance(subgraph, dict):
                continue

            chain = subgraph.get("chain", None)
            if not isinstance(chain, list):
                continue

            for yaml_key in chain:
                if yaml_key == "SourceIdProcessor" or yaml_key.endswith("_SourceIdProcessor"):
                    raise ValueError(
                        f"Source {source_name!r}: `SourceIdProcessor` must not be declared in the user "
                        "`processors` block! It is auto-injected from the source's `id`."
                    )

            chain.append("SourceIdProcessor")
            subgraph["SourceIdProcessor"] = {"source_id": source_id}

        return cfg

    def processors_graph(self, source: SourceConfig) -> ProcessorsGraph:
        """The processors graph of a source: the chain of its reader, with its `SourceIdProcessor`."""
        cfg = source.processors_config or {
            "start_graph": {
                "chain": ["CheckpointProcessor"],
                "CheckpointProcessor": {"name": "input"},
            }
        }

        cfg = filter_chain_by_reader(cfg, source.data.reader)
        cfg = self._inject_source_id(cfg, source.source_id, source.name)

        ab = AnalysisBuilder(cfg)
        if self.extra_processors:
            ab.add_processors(*self.extra_processors)

        graph, _ = ab.build()

        logging.info(str(graph))

        return graph

    @staticmethod
    def _make_imbalanced_sampler(source: SourceConfig) -> ImbalancedSampler | None:
        """The class resampler of a source, `None` when it declares no `imbalanced_sampler` block."""
        config = source.imbalanced_sampler_config
        if config is None:
            return None

        return ImbalancedSampler(
            sampler_name=config.sampler_name,
            sampler_kwargs=config.sampler_kwargs,
            random_state=config.random_state,
            class_labels=config.class_labels,
            label_field=config.label_field,
        )

    @staticmethod
    def reader_for_source(source: SourceConfig, extra_fields: list[str] | None = None) -> ChunkReader:
        """The `ChunkReader` of a source, reading only the branches of its collate config and `extra_fields`.

        A pile holds the flat fields in its `events` dataset, so the piles reader reads `extra_fields` there.
        """
        if source.collate_config is None:
            raise ValueError(f"Source {source.name!r}: a reader needs the branch names from the 'collate' block.")

        if source.data.reader == "piles":
            modalities = merge_pile_modalities(
                source.collate_config.modalities,
                source.collate_config.modalities_metadata,
                {"events": extra_fields},
            )
            pad_values = source.collate_config.pad_values

            return get_chunk_reader(
                source.data.reader,
                modalities=modalities,
                # the writer records how it packed the piles, the reader must unpack them the same way
                varlen=pile_varlen(resolve_pile_files(source.data.paths_for_stage())),
                pad_values=pad_values if isinstance(pad_values, dict) else None,
            )

        branches: set[str] = set()
        for fields in source.collate_config.modalities.values():
            branches.update(fields)

        for meta_fields in (source.collate_config.modalities_metadata or {}).values():
            branches.update(meta_fields or [])

        branches.update(extra_fields or [])

        return get_chunk_reader(
            source.data.reader,
            # no declared branches means read whatever the files hold, as the collate branch filter did
            fields=sorted(branches) if branches else None,
            key=source.data.key,
            layout=source.data.layout,
            # training reads every event once, the uproot cache would only cost memory
            cache_factor=0.0,
        )

    def _chunk_dataloader(
        self,
        source: SourceConfig,
        batch_size: int | None,
        *,
        name: str | None = None,
        partitioned: PartitionedConfig | None = None,
        shuffle: bool = False,
        drop_last: bool = False,
        imbalanced_sampler: ImbalancedSampler | None = None,
        base_seed: int | None = None,
        resumable: bool = False,
    ) -> tuple[DataLoader, int]:
        """Build the chunk dataloader of one source, of any reader."""
        if source.collate_config is None:
            raise ValueError(f"Source {source.name!r}: {source.data.reader} sources must provide a 'collate' block.")

        is_piles = source.data.reader == "piles"

        if source.data.step_size is None and not is_piles:
            raise ValueError(f"Source {source.name!r}: {source.data.reader} sources require 'data.step_size'!")

        dl_kwargs = dict(source.data.extra_dataloader_kwargs)
        if source.data.prefetch_factor is not None and source.data.num_workers > 0:
            dl_kwargs.setdefault("prefetch_factor", source.data.prefetch_factor)

        processors = self.processors_graph(source)
        # a training batch does not need the graph bookkeeping (event counts, timings, payloads)
        processors.collect_metadata = False

        result = get_chunk_dataloader(
            name or source.name,
            source.data.paths_for_stage(),
            self.reader_for_source(source),
            source.data.step_size,
            source.data.num_workers,
            processors=processors,
            # a pile already holds a random mix of every class, so a block of piles is as good as windows
            step_size_split=not is_piles,
            partitioned_config=partitioned,
            collate_config=source.collate_config,
            shuffle_chunks=shuffle,
            shuffle_batch=shuffle,
            # a partitioned source batches by cycling its partitions, everything else batches here
            batch_size=None if partitioned is not None else batch_size,
            drop_last=drop_last,
            imbalanced_sampler=imbalanced_sampler,
            base_seed=base_seed,
            resumable=resumable,
            dataloader_kwargs=dl_kwargs,
            stage=source.data.stage if is_piles else None,
            stage_split_piles=source.data.stage_split_piles,
        )

        if result is None:
            raise RuntimeError(f"Source {source.name!r}: no files with entries found.")

        dl, total, _ = result
        return dl, total


class CombinedSourcesBuilder(BaseSourcesBuilder):
    def __init__(
        self,
        config: SourcesConfig | dict[str, Any] | str | Path | Any | None = None,
        extra_processors: list[type[Processor]] | None = None,
        batch_mode: BatchMode | None = None,
        seed: int | None = None,
        resumable: bool = False,
        equalize_ranks: bool = True,
    ) -> None:
        """Build a `CombinedLoader`, from a parsed `SourcesConfig` or source by source.

        Parameters
        ----------
        config :
            One of: a parsed `SourcesConfig`, a YAML file path, a plain `dict`,
            or an OmegaConf `DictConfig`.
        extra_processors :
            User-defined `Processor` classes.
        batch_mode :
            `sub_batch` or `unified`. `None` uses `mixing.batch_mode` of the config.
        seed :
            The seed of the shuffles. Each source gets its own seed from this number and its name.
            `None` lets each worker use its torch seed.
        resumable :
            Build `ResumableDataLoader`s, which can continue an epoch from a checkpoint. A source
            that shuffles needs `seed` for this.
        equalize_ranks :
            Stop every DDP rank at the step count of the shortest rank, which training needs.
            Validation and test turn it off, so that every rank reads all of its events.
        """
        super().__init__(config, extra_processors=extra_processors)

        self._batch_mode = batch_mode
        self.seed = seed
        self.resumable = resumable
        self.equalize_ranks = bool(equalize_ranks)

        self._dataloaders: dict[str, DataLoader] = {}
        self._source_sizes: dict[str, int] = {}

    @property
    def batch_mode(self) -> BatchMode:
        """The batch mode to build: the constructor override, or `mixing.batch_mode`."""
        if self._batch_mode is not None:
            return self._batch_mode

        return self.config.mixing.batch_mode

    @property
    def dataloaders(self) -> dict[str, DataLoader]:
        if not self._dataloaders:
            raise RuntimeError("CombinedSourcesBuilder.build() must be called before accessing dataloaders!")

        return self._dataloaders

    @property
    def _ends_with_first_source(self) -> bool:
        """Whether an epoch stops at the first source that ends. `drop_last` is only on in training."""
        if self.config.mixing.weight_strategy != "proportional_to_size":
            return False

        for source in self.sources:
            if not source.data.drop_last or source.partitioned_config is not None:
                return False

        return True

    def _resolve_batch_sizes(self) -> dict[str, int]:
        """The events of every source in the batch of one DDP rank, the config gives the batch of all ranks."""
        mixing = self.config.mixing
        strategy = mixing.weight_strategy
        _, world_size = resolve_ddp_context()

        if strategy == "user_specified":
            out: dict[str, int] = {}
            for s in self.sources:
                if s.sampling.batch_size is None:
                    raise ValueError(
                        f"weight_strategy='user_specified' requires 'sampling.batch_size' for source {s.name!r}!"
                    )

                out[s.name] = int(s.sampling.batch_size) // world_size
                if out[s.name] == 0:
                    raise ValueError(f"Source {s.name!r} has less than one event per batch for {world_size} GPUs!")

            return out

        if mixing.total_batch_size is None:
            raise ValueError(f"weight_strategy={strategy!r} requires 'mixing.total_batch_size' to be set!")

        total = int(mixing.total_batch_size) // world_size

        if strategy == "uniform":
            weights = [1.0 for _ in self.sources]
        elif strategy == "proportional_to_weight":
            weights = [float(s.sampling.weight) for s in self.sources]
        elif strategy == "proportional_to_size":
            weights = [float(self._get_source_size(s)) for s in self.sources]
        else:
            raise ValueError(f"Unknown weight_strategy {strategy!r}!")

        norm = sum(weights)
        if norm <= 0:
            raise ValueError(f"weight_strategy={strategy!r} produced non-positive total weight.")

        raw_sizes = [total * w / norm for w in weights]

        if self._ends_with_first_source and min(raw_sizes) < 1.0:
            smallest = self.sources[raw_sizes.index(min(raw_sizes))].name
            raise ValueError(f"Source {smallest!r} has less than one event per batch, increase 'total_batch_size'!")

        # round down then give the missing events to the highest fractional parts to keep total exact, a
        # proportional size stays rounded down, a source that is rounded up would end before the others
        floor_sizes = [max(1, int(rs)) for rs in raw_sizes]
        if strategy != "proportional_to_size":
            fractions = [rs - int(rs) for rs in raw_sizes]
            while sum(floor_sizes) < total:
                i = fractions.index(max(fractions))
                floor_sizes[i] += 1
                fractions[i] = 0.0

        if strategy == "proportional_to_size":
            steps = min(size // bs for size, bs in zip(weights, floor_sizes, strict=True))
            lines = [f"Resolved batch sizes (strategy={strategy!r}, total={total}):"]
            for i, s in enumerate(self.sources):
                size = int(weights[i])
                bs = floor_sizes[i]
                frac = 100.0 * bs / total
                line = f"  {s.name}: size={size}, batch_size={bs} ({frac:.1f}%)"
                if self._ends_with_first_source:
                    line += f", an epoch reads {100.0 * steps * bs / size:.1f}% of it"
                lines.append(line)
            logging.info("\n".join(lines))

        return {self.sources[i].name: floor_sizes[i] for i in range(len(self.sources))}

    def _get_source_size(self, source: SourceConfig) -> int:
        """Estimate the source's number of events. Requires the dataloader to be built first."""
        if source.name in self._source_sizes:
            return self._source_sizes[source.name]

        raise RuntimeError(f"Source size for {source.name!r} not known yet!")

    def _build_chunk_dataloader(self, source: SourceConfig, batch_size: int | None) -> tuple[DataLoader, int]:
        """Build the training loader of one source, of any reader."""
        partitioned = source.partitioned_config
        if partitioned is not None and partitioned.partition_batch_size is None:
            partitioned = replace(partitioned, partition_batch_size=batch_size)

        base_seed = None
        if self.seed is not None:
            # the name gives each source its own seed, whatever the sequence of the sources
            base_seed = int(np.random.SeedSequence([self.seed, zlib.crc32(source.name.encode())]).generate_state(1)[0])

        # a partitioned source shuffles, batches and balances its classes by cycling its partitions
        return self._chunk_dataloader(
            source,
            batch_size,
            partitioned=partitioned,
            shuffle=source.data.shuffle and partitioned is None,
            drop_last=source.data.drop_last and partitioned is None,
            imbalanced_sampler=None if partitioned is not None else self._make_imbalanced_sampler(source),
            base_seed=base_seed,
            resumable=self.resumable,
        )

    def _build_one(self, source: SourceConfig, batch_size: int | None) -> None:
        dl, total = self._build_chunk_dataloader(source, batch_size)

        self._dataloaders[source.name] = dl
        self._source_sizes[source.name] = int(total)

    def _validate_unified_sources(self) -> None:
        """The unified mode concatenates the sub-batches, every source must give the same modalities."""
        reference = self.sources[0]
        if reference.collate_config is None:
            raise ValueError(f"Source {reference.name!r}: batch_mode='unified' needs a 'collate' block.")

        for source in self.sources:
            if source.collate_config is not None and source.collate_config.fill:
                raise ValueError(f"Source {source.name!r}: batch_mode='unified' cannot merge batches with filler rows.")

        for source in self.sources[1:]:
            if source.collate_config is None:
                raise ValueError(f"Source {source.name!r}: batch_mode='unified' needs a 'collate' block.")

            for attribute in ("modalities", "modalities_metadata", "layout", "combine_varlen_objects"):
                ref_value = getattr(reference.collate_config, attribute)
                value = getattr(source.collate_config, attribute)
                if value != ref_value:
                    raise ValueError(
                        f"batch_mode='unified' cannot merge source {source.name!r}: its collate "
                        f"`{attribute}` is {value!r}, but source {reference.name!r} has {ref_value!r}."
                    )

    def build(self) -> CombinedLoader:
        """Resolve per-source batch sizes, build each DataLoader, and return a CombinedLoader."""
        if self.batch_mode == "unified":
            self._validate_unified_sources()

        strategy = self.config.mixing.weight_strategy

        if strategy == "proportional_to_size":
            logging.info(
                "CombinedSourcesBuilder: weight_strategy='proportional_to_size' requires per-source "
                "event counts. Building each dataloader twice (first pass to measure sizes, then final "
                "pass with size-proportional batch sizes)."
            )
            for source in self.sources:
                self._build_one(source, None)

            batch_sizes = self._resolve_batch_sizes()
            logging.info(
                f"CombinedSourcesBuilder: first pass complete (source_sizes={self._source_sizes}). "
                f"Rebuilding with proportional batch sizes {batch_sizes}."
            )
            self._dataloaders.clear()
            for source in self.sources:
                self._build_one(source, batch_sizes[source.name])
        else:
            batch_sizes = self._resolve_batch_sizes()
            for source in self.sources:
                self._build_one(source, batch_sizes[source.name])

        _, world_size = resolve_ddp_context()
        if world_size > 1:
            logging.info(f"CombinedSourcesBuilder: {sum(batch_sizes.values()):,} events per GPU on {world_size} GPUs.")

        # the sizes are whole numbers, so the sources end at slightly different steps, and later batches miss a source
        mode = "min_size" if self._ends_with_first_source else self.config.mixing.combined_mode

        logging.info(
            f"CombinedSourcesBuilder: built {len(self._dataloaders)} sources with weight_strategy "
            f"'{strategy}' (combined_mode '{mode}')."
        )

        if self.batch_mode == "unified":
            return UnifiedCombinedLoader(
                self._dataloaders,
                mode=mode,
                source_ids={s.name: s.source_id for s in self.sources},
                shuffle=self.config.mixing.unified_shuffle,
                equalize_ranks=self.equalize_ranks,
            )

        return DDPEqualizedCombinedLoader(self._dataloaders, mode=mode, equalize_ranks=self.equalize_ranks)


class StaticCombinedSourcesBuilder(BaseSourcesBuilder):
    def __init__(
        self,
        config: SourcesConfig | dict[str, Any] | str | Path | Any,
        extra_hash: str = "",
        extra_processors: list[type[Processor]] | None = None,
        disable_augmentations: bool = True,
        stage: Stage | None = "train",
    ) -> None:
        """Per-source deterministic dataloaders from a `SourcesConfig`.

        Parameters
        ----------
        config :
            One of: a parsed `SourcesConfig`, a YAML file path, a plain `dict`,
            or an OmegaConf `DictConfig`. Note that a passed `SourcesConfig` is
            modified in place: it gets the `stage`, no filler rows, and no
            augmentations with `disable_augmentations`.
        extra_hash :
            Extra string for the cache keys of the fitters, to separate the fits
            of different configs.
        extra_processors :
            User-defined `Processor` classes.
        disable_augmentations :
            Disable `collate.augmentations` from every source.
        stage :
            The stage whose events every source reads, `train` by default so the
            fits never see val/test events. It is written into each source's
            `StageSplitProcessor` (or its `data` block, for a source that splits
            by path or by pile index). `None` reads all events.
        """
        super().__init__(config, extra_processors=extra_processors)

        for src in self.config.sources:
            if src.collate_config is not None:
                # a fit reads every row of a batch
                src.collate_config.fill = False
                if disable_augmentations:
                    src.collate_config.augmentations = None

        self.extra_hash = extra_hash

        # force stage on every source StageSplitProcessor
        if stage is not None:
            for src in self.config.sources:
                # a source that splits by path or by pile index carries the stage in its `data` block
                splits_by_path = src.data.stage_paths is not None or src.data.stage_split_piles is not None
                if splits_by_path:
                    src.data.stage = stage

                if src.processors_config is None:
                    if not splits_by_path:
                        logging.warning(
                            f"Source {src.name!r}: no `processors` block - stage={stage!r} not "
                            "enforced, fit will leak val/test stats!"
                        )
                    continue

                src.processors_config = copy.deepcopy(src.processors_config)
                patch_stage_split_processor(
                    src.processors_config,
                    stage,
                    src.name,
                    extra_processors=self.extra_processors,
                    required=not splits_by_path,
                    splits_by_path=splits_by_path,
                )

    @property
    def sources_config(self) -> SourcesConfig:
        """The resolved `SourcesConfig`, an alias of `config`."""
        return self.config

    def build_source_dataloader(self, source: SourceConfig) -> DataLoader:
        """Construct a fresh deterministic `DataLoader` for a single source.

        No shuffling, no drop-last, no batch-level reshuffling. A partitioned source uses
        `partition_mode='max_size'`, so every event is visited exactly once whatever the reader.
        """
        # `sampling.batch_size` is only filled in for weight_strategy='user_specified', the mixing
        # strategies size the batches of the combined loader instead, which this loader is not part of
        batch_size = source.sampling.batch_size
        if batch_size is None:
            mixing = self.config.mixing
            if mixing.total_batch_size is None:
                raise ValueError("`sampling.batch_size` or `mixing.total_batch_size` need be set.")

            batch_size = int(mixing.total_batch_size)

        partitioned = source.partitioned_config
        if partitioned is not None:
            partitioned = replace(
                partitioned,
                partition_mode="max_size",
                shuffle_partitions=False,
                partition_batch_size=batch_size,
                shuffle_batch_partitions=False,
                partition_drop_last_batch=False,
                equalize_partition_chunks=False,
            )

        dl, _ = self._chunk_dataloader(
            source,
            batch_size,
            name=f"perSource-{source.name}",
            partitioned=partitioned,
        )
        return dl
