"""Multi-source dataloader for combined ML training.

Full example config (every option populated)::

    defaults: &source_defaults
      shuffle: true             # SourceData.shuffle (HDF5: drives shuffle_files + shuffle_batch)
      drop_last: true           # SourceData.drop_last
      num_workers: -1           # SourceData.num_workers
      prefetch_factor: 2        # SourceData.prefetch_factor (forwarded to DataLoader if num_workers>0)
      step_size: 8192           # SourceData.step_size (chunk size for HDF5 / uproot iterate)

    sources:
      # ------------------- HDF5 source --------------------------------------
      - name: 2L_Run2           # SourceConfig.name (unique across sources)
        id: 0                   # SourceConfig.id   (unique across sources)

        data:
          <<: *source_defaults
          reader: hdf5
          paths:                # SourceData.paths - globs are expanded
            - /path/to/2L_Run2/*.h5
          # extra DataLoader kwargs (pin_memory, persistent_workers,
          # multiprocessing_context, timeout) flow into
          # SourceData.extra_dataloader_kwargs and are forwarded to the
          # PyTorch DataLoader constructor.
          pin_memory: true

        # CollateConfig - required for every source (HDF5 + ROOT).
        collate:
          modalities:
            events: [run_number, mc_event_weight, label_type, weights]
            jets:   [jet_pt, jet_eta, jet_phi]
            leps:   [el_pt, el_eta, mu_pt, mu_eta]
          modalities_metadata:  # optional: fields exposed as ModalityBatch.metadata
            events: [event_number]
          sort_by_variable:     # optional: descending sort per modality at write time
            jets: jet_pt
          layout: varlen        # 'varlen' or 'padding'
          max_lengths:          # only relevant for layout='padding'
            jets: 10
            leps: 6
          pad_values:           # only relevant for layout='padding'
            jets: 0.0
            leps: -1.0
          combine_varlen_objects: true  # attach cross-modality reorder perm

        sampling:
          weight: 1.0           # used by weight_strategy='proportional_to_weight'
          batch_size: 64        # used by weight_strategy='user_specified'

        # Optional per-batch class re-balancing (HDF5 sources only - ROOT
        # uses `partitioned.partition_mode` for the same purpose).
        # `label_field` MUST be loaded by the iterator: declare it under
        # `collate.modalities` or `collate.modalities_metadata`.
        # Three sampler backends are supported:
        #   * RandomUnderSampler - drop majority-class samples
        #   * RandomOverSampler  - duplicate minority-class samples
        #   * RandomResampleToTarget - exact per-class targets
        #
        # Example (RandomUnderSampler - drop every non-minority class down
        # to the minority-class size. `sampling_strategy` MUST be a string,
        # imblearn convention):
        #
        #   imbalanced_sampler:
        #     sampler_name: RandomUnderSampler
        #     sampler_kwargs:
        #       sampling_strategy: auto    # or 'not minority' / 'majority'
        #     random_state: 42
        #     label_field: y
        #
        # Example (RandomResampleToTarget - exact target count per class.
        # Supply `class_labels` when strategy keys are class-name strings):
        imbalanced_sampler:
          sampler_name: RandomResampleToTarget
          sampler_kwargs:
            sampling_strategy:
              ttH_cc: 4096
              ttH_bb: 2048
          class_labels: { ttH_cc: 0, ttH_bb: 1 }
          random_state: 42
          label_field: y

      # ------------------- ROOT source --------------------------------------
      - name: 2L_Run3
        id: 1

        data:
          <<: *source_defaults
          reader: root
          paths:
            - /path/to/2L_Run3/*.root
          key: physics          # TTree name (ROOT-only, REQUIRED)

        # ROOT sources MUST also provide a partitioned block.
        # If partition_batch_size is omitted, the resolved
        # per-source batch_size is auto-injected.
        # `partition_mode` controls per-class balancing within ONE source
        # (only meaningful for ROOT readers - HDF5 sources are pre-shuffled
        # at write time, so they do not partition).
        partitioned:
          partitions:               # PartitionedRootConfig.partitions
            mc:   ['^mc_.*.root$']
            data: ['^data_.*.root$']
          partition_mode: max_size_cycle  # 'min_size' | 'max_size' | 'max_size_cycle'
          shuffle_partitions: true
          partition_batch_size: 64
          shuffle_batch_partitions: true
          shuffle_batch_partitions_in_eval: false  # keep the row shuffle on for val/test too
          partition_drop_last_batch: true

        # CollateConfig - same shape as the HDF5 source above.
        collate:
          modalities:
            events: [run_number, mc_event_weight]
            jets:   [jet_pt, jet_eta]
          layout: varlen
          combine_varlen_objects: true

        # Per-source processors graph (HDF5 + ROOT). Same YAML schema consumed
        # by AnalysisBuilder: every top-level key is a *subgraph* and must
        # contain either a `chain` list or a `connect` topology.
        processors:
          start_graph:
            chain:
              - CheckpointProcessor
              - JetSelection

            CheckpointProcessor: {name: input}

            JetSelection:
              sel_jet: true
              pt_cut: 20.0
              n_jet: null
              forward_jets: false
              sel_tau: false

        sampling:
          weight: 1.5           # up-weighted relative to 2L_Run2
          batch_size: 64

    mixing:
      # `combined_mode` controls how multiple SOURCES are combined by the
      # `CombinedLoader` (lightning.pytorch.utilities.combined_loader):
      #   * min_size       : stop when the shortest source is exhausted
      #   * max_size_cycle : stop when the longest source is exhausted; cycle the rest
      #   * max_size       : stop when the longest is exhausted; emit None for exhausted
      #   * sequential     : iterate each source sequentially (yields (data, idx, src_idx))
      # Independent of per-source `partition_mode` (which balances classes
      # WITHIN one source); they can match or differ deliberately.
      combined_mode: max_size_cycle

      # Total batch size budget, required for every weight_strategy except 'user_specified'.
      total_batch_size: 256

      # How per-source `batch_size` is derived from `total_batch_size`:
      #
      # * user_specified
      #     Each source MUST set `sampling.batch_size`. Those values are used
      #     as such and `total_batch_size` is ignored. Pick this when you want
      #     full manual control (e.g. fixed class ratios per step).
      #
      # * uniform
      #     `total_batch_size` is split equally across all sources
      #     (per_source_batch = total_batch_size / n_sources). Use when every
      #     source should contribute the same number of events per step.
      #
      # * proportional_to_weight
      #     `total_batch_size` is split in proportion to each source's
      #     `sampling.weight` (per_source_batch_i = total * w_i / sum(w)).
      #     Use to bias batches toward specific sources by tweaking weights
      #
      # * proportional_to_size
      #     `total_batch_size` is split in proportion to each source's event
      #     count (per_source_batch_i = total * N_i / sum(N)). Use when you
      #     want each source's contribution to track its dataset size so a
      #     full epoch sees roughly one pass over each source under
      #     `combined_mode='min_size'`.
      #
      # In all 'proportional_*' / 'uniform' cases, fractional sizes are
      # floor-rounded and the leftover slots go to the largest sources, so
      # the per-source sizes always sum to exactly `total_batch_size`.
      weight_strategy: proportional_to_weight
"""

import copy
import glob
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from lightning.pytorch.utilities.combined_loader import CombinedLoader
from torch.utils.data import DataLoader

from f9columnar.ak_collate_fn import CollateConfig
from f9columnar.analysis.analysis_builder import AnalysisBuilder
from f9columnar.hdf5_dataloader import get_hdf5_dataloader
from f9columnar.ml.ddp_combined_loader import DDPEqualizedCombinedLoader
from f9columnar.ml.imbalanced_sampler import ImbalancedSampler
from f9columnar.ml.stage_split import StageSplitProcessor
from f9columnar.processors import Processor, ProcessorsGraph
from f9columnar.root_dataloader import PartitionedRootConfig, get_root_dataloader

Reader = Literal["hdf5", "root"]
MixingStrategy = Literal["min_size", "max_size_cycle", "max_size"]
WeightStrategy = Literal["user_specified", "uniform", "proportional_to_weight", "proportional_to_size"]
Stage = Literal["train", "val", "test"]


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
        message = (
            f"source {source_name!r} processors graph has no `StageSplitProcessor` entry "
            f"— stage={stage!r} cannot be enforced."
        )
        if required:
            raise RuntimeError(message)

        logging.warning(
            f"{message} Offline fit will see ALL events (train+val+test) — fitted artifacts will leak "
            f"val/test statistics into training. Add a `StageSplitProcessor` to the source's "
            f"`processors` block."
        )

    return found


def filter_chain_by_reader(processors_config: dict[str, Any], reader: Reader) -> dict[str, Any]:
    """Strip reader-gated entries from each subgraph chain.

    Each subgraph may declare two optional sibling keys next to `chain`:
    `root_processors` lists entries that should run only when the source
    reads ROOT files. `hdf5_processors` lists entries that should run
    only when the source reads HDF5 files. Anything not in either list
    runs for both readers. The two sibling keys are consumed (popped)
    so the downstream `AnalysisBuilder` never sees them.
    """
    cfg = copy.deepcopy(processors_config)

    for subgraph_name, subgraph in cfg.items():
        if not isinstance(subgraph, dict):
            continue

        chain = subgraph.get("chain")
        if not isinstance(chain, list):
            subgraph.pop("root_processors", None)
            subgraph.pop("hdf5_processors", None)
            continue

        root_only = list(subgraph.pop("root_processors", None) or [])
        hdf5_only = list(subgraph.pop("hdf5_processors", None) or [])

        chain_set = set(chain)
        for key, names in (("root_processors", root_only), ("hdf5_processors", hdf5_only)):
            for name in names:
                if name not in chain_set:
                    raise ValueError(f"Subgraph {subgraph_name!r}: {key} lists {name!r}, which is not in `chain`.")

        overlap = set(root_only) & set(hdf5_only)
        if overlap:
            raise ValueError(
                f"Subgraph {subgraph_name!r}: {sorted(overlap)!r} declared in both "
                "`root_processors` and `hdf5_processors`."
            )

        if reader == "root":
            excluded = set(hdf5_only)
        elif reader == "hdf5":
            excluded = set(root_only)
        else:
            raise ValueError(f"Unknown reader {reader!r}; expected 'root' or 'hdf5'.")

        subgraph["chain"] = [name for name in chain if name not in excluded]

    return cfg


@dataclass
class SourceData:
    reader: Reader
    paths: list[str]
    key: str | None = None  # TTree key, ROOT only
    shuffle: bool = False
    drop_last: bool = False
    num_workers: int = 0
    prefetch_factor: int | None = None
    step_size: int | None = None
    extra_dataloader_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class SourceSampling:
    weight: float = 1.0
    batch_size: int | None = None


@dataclass
class FeatureScalingConfig:
    """Per-source feature-scaling parameters consumed by `MultiSourceDatasetScaler`
    and the model-side `build_per_source_field_feature_scalers`.
    """

    numer_scaler_type: str | None = None
    categ_scaler_type: str | None = None
    save_path: str | None = None
    n_max: int | float | None = None
    quantile_bins: int | None = None
    quantile_clip: tuple[float, float] = (0.0, 1.0)
    scaler_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ImbalancedSamplerConfig:
    """Per-source imbalanced-sampler config (HDF5-only).

    The sampler resamples each per-step batch by class label so that the
    resulting batch follows the configured class distribution. The label
    field must be loaded by the iterator - declare it under `modalities`
    or `modalities_metadata` in the source's `collate` block.
    """

    sampler_name: str
    sampler_kwargs: dict[str, Any] = field(default_factory=dict)
    random_state: int | None = None
    class_labels: dict[str, int] | None = None
    label_field: str = "y"


@dataclass
class SourceConfig:
    name: str
    source_id: int
    data: SourceData
    sampling: SourceSampling = field(default_factory=SourceSampling)
    collate_config: CollateConfig | None = None
    partitioned_config: PartitionedRootConfig | None = None
    processors_config: dict[str, Any] | None = None  # AnalysisBuilder YAML block
    feature_scaling: FeatureScalingConfig | None = None  # per-source scaler config
    imbalanced_sampler_config: ImbalancedSamplerConfig | None = None  # HDF5-only


@dataclass
class MixingConfig:
    combined_mode: MixingStrategy = "min_size"
    total_batch_size: int | None = None
    weight_strategy: WeightStrategy = "user_specified"


@dataclass
class SourcesConfig:
    sources: list[SourceConfig]
    mixing: MixingConfig = field(default_factory=MixingConfig)


_DATALOADER_KEYS = {"prefetch_factor", "multiprocessing_context", "pin_memory", "persistent_workers", "timeout"}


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


def _build_source_data(reader_default: Reader | None, raw: dict[str, Any]) -> SourceData:
    raw = dict(raw)

    reader = raw.pop("reader", reader_default)
    if reader is None:
        raise ValueError("Source 'data' block must specify 'reader' (either 'hdf5' or 'root').")

    if reader not in ("hdf5", "root"):
        raise ValueError(f"Unsupported reader {reader!r}; expected 'hdf5' or 'root'.")

    paths = raw.pop("paths", None)
    if paths is None:
        raise ValueError("Source 'data' block must specify 'paths'.")

    extra: dict[str, Any] = {}
    for k in list(raw.keys()):
        if k in _DATALOADER_KEYS:
            extra[k] = raw.pop(k)

    return SourceData(
        reader=reader,
        paths=_resolve_paths(paths),
        key=raw.pop("key", None),
        shuffle=bool(raw.pop("shuffle", False)),
        drop_last=bool(raw.pop("drop_last", False)),
        num_workers=int(raw.pop("num_workers", 0)),
        prefetch_factor=raw.pop("prefetch_factor", None),
        step_size=raw.pop("step_size", None),
        extra_dataloader_kwargs=extra | raw,
    )


def _build_collate_config(raw: dict[str, Any] | None) -> CollateConfig | None:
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
        augmentations=raw.get("augmentations"),
        augmentation_strength=float(raw.get("augmentation_strength", 1.0)),
    )


def _build_partitioned_config(raw: dict[str, Any] | None) -> PartitionedRootConfig | None:
    if raw is None:
        return None

    return PartitionedRootConfig(
        partitions=raw["partitions"],
        partition_mode=raw.get("partition_mode", "max_size_cycle"),
        shuffle_partitions=raw.get("shuffle_partitions", True),
        partition_batch_size=raw.get("partition_batch_size"),
        shuffle_batch_partitions=raw.get("shuffle_batch_partitions", False),
        shuffle_batch_partitions_in_eval=raw.get("shuffle_batch_partitions_in_eval", False),
        partition_drop_last_batch=raw.get("partition_drop_last_batch", False),
        equalize_partition_chunks=raw.get("equalize_partition_chunks", False),
    )


def _build_sampling(raw: dict[str, Any] | None) -> SourceSampling:
    if raw is None:
        return SourceSampling()

    return SourceSampling(
        weight=float(raw.get("weight", 1.0)),
        batch_size=raw.get("batch_size", None),
    )


def _build_feature_scaling(raw: dict[str, Any] | None) -> FeatureScalingConfig | None:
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


def _build_imbalanced_sampler(raw: dict[str, Any] | None) -> ImbalancedSamplerConfig | None:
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


def _parse_source(raw: dict[str, Any]) -> SourceConfig:
    raw = dict(raw)

    name = raw.pop("name")
    source_id = int(raw.pop("id"))

    data = _build_source_data(reader_default=None, raw=dict(raw.pop("data")))
    sampling = _build_sampling(raw.pop("sampling", None))
    collate_config = _build_collate_config(raw.pop("collate", None))
    partitioned_config = _build_partitioned_config(raw.pop("partitioned", None))

    processors_config = raw.pop("processors", None)
    feature_scaling = _build_feature_scaling(raw.pop("feature_scaling", None))
    imbalanced_sampler_config = _build_imbalanced_sampler(raw.pop("imbalanced_sampler", None))

    if data.reader == "root" and data.key is None:
        raise ValueError(f"Source {name!r}: ROOT sources must specify 'data.key' (TTree name).")

    if data.reader == "hdf5" and partitioned_config is not None:
        logging.warning(f"Source {name!r}: 'partitioned' block ignored for HDF5 reader.")

    if data.reader == "root" and imbalanced_sampler_config is not None:
        logging.warning(
            f"Source {name!r}: 'imbalanced_sampler' block ignored for ROOT reader. "
            "Use the partitioned loader's `partition_mode` for class balancing on ROOT."
        )

    return SourceConfig(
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


def _parse_mixing(raw: dict[str, Any] | None) -> MixingConfig:
    if raw is None:
        return MixingConfig()

    combined_mode = raw.get("combined_mode", "min_size")
    valid_modes = get_args(MixingStrategy)
    if combined_mode not in valid_modes:
        raise ValueError(f"Invalid combined_mode {combined_mode!r}! Expected one of {valid_modes}.")

    weight_strategy = raw.get("weight_strategy", "user_specified")
    valid_weight_strategies = get_args(WeightStrategy)
    if weight_strategy not in valid_weight_strategies:
        raise ValueError(
            f"Invalid mixing weight_strategy {weight_strategy!r}! Expected one of {valid_weight_strategies}."
        )

    if weight_strategy == "proportional_to_size" and combined_mode != "max_size":
        raise ValueError(
            f"weight_strategy='proportional_to_size' requires combined_mode='max_size', got {combined_mode!r}. "
        )

    return MixingConfig(
        combined_mode=combined_mode,
        total_batch_size=raw.get("total_batch_size"),
        weight_strategy=weight_strategy,
    )


def _to_plain_dict(config: Any) -> dict[str, Any]:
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


def parse_sources_config(config: dict[str, Any] | str | Path | Any) -> SourcesConfig:
    """Load a sources YAML config into `SourcesConfig`."""
    raw = _to_plain_dict(config)

    sources_raw = raw.get("sources")
    if not sources_raw:
        raise ValueError("Sources config must contain a non-empty 'sources' list!")

    sources = [_parse_source(s) for s in sources_raw]

    seen_names: set[str] = set()
    for s in sources:
        if s.name in seen_names:
            raise ValueError(f"Duplicate source name {s.name!r}.")
        seen_names.add(s.name)

    return SourcesConfig(sources=sources, mixing=_parse_mixing(raw.get("mixing", None)))


class CombinedSourcesBuilder:
    """Build a `CombinedLoader` from a parsed `SourcesConfig`."""

    def __init__(
        self,
        config: SourcesConfig | dict[str, Any] | str | Path | Any,
        extra_processors: list[type[Processor]] | None = None,
    ) -> None:
        """Build per-source dataloaders and combine them into a `CombinedLoader`.

        Parameters
        ----------
        config :
            One of: a parsed `SourcesConfig`, a YAML file path, a plain
            `dict`, or an OmegaConf `DictConfig` (typical Hydra payload).
            Anything that is not already a `SourcesConfig` is passed
            through `parse_sources_config`, which handles all three
            non-dataclass forms.
        extra_processors :
            User-defined `Processor` classes registered with `AnalysisBuilder`
            for any source (HDF5 or ROOT) that declares a `processors` block.
        """
        self.config = config if isinstance(config, SourcesConfig) else parse_sources_config(config)
        self.extra_processors = list(extra_processors) if extra_processors else []

        self._dataloaders: dict[str, DataLoader] = {}
        self._source_sizes: dict[str, int] = {}

    @property
    def sources(self) -> list[SourceConfig]:
        return self.config.sources

    @property
    def dataloaders(self) -> dict[str, DataLoader]:
        if not self._dataloaders:
            raise RuntimeError("CombinedSourcesBuilder.build() must be called before accessing dataloaders!")

        return self._dataloaders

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

    def _build_processors_graph(self, source: SourceConfig) -> ProcessorsGraph | None:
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
        return graph

    def _resolve_batch_sizes(self) -> dict[str, int]:
        mixing = self.config.mixing
        strategy = mixing.weight_strategy

        if strategy == "user_specified":
            out: dict[str, int] = {}
            for s in self.sources:
                if s.sampling.batch_size is None:
                    raise ValueError(
                        f"weight_strategy='user_specified' requires 'sampling.batch_size' for source {s.name!r}!"
                    )
                out[s.name] = int(s.sampling.batch_size)
            return out

        if mixing.total_batch_size is None:
            raise ValueError(f"weight_strategy={strategy!r} requires 'mixing.total_batch_size' to be set!")

        total = int(mixing.total_batch_size)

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

        raw_sizes = [total * (w / norm) for w in weights]

        # round down then distribute remainder to highest fractional parts to keep total exact
        floor_sizes = [max(1, int(rs)) for rs in raw_sizes]
        remainder = total - sum(floor_sizes)
        fractional = sorted(
            range(len(self.sources)),
            key=lambda i: raw_sizes[i] - int(raw_sizes[i]),
            reverse=True,
        )

        for i in fractional[: max(0, remainder)]:
            floor_sizes[i] += 1

        if strategy == "proportional_to_size":
            lines = [f"Resolved batch sizes (strategy={strategy!r}, total={total}):"]
            for i, s in enumerate(self.sources):
                size = int(weights[i])
                bs = floor_sizes[i]
                frac = 100.0 * bs / total
                lines.append(f"  {s.name}: size={size}, batch_size={bs} ({frac:.1f}%)")
            logging.info("\n".join(lines))

        return {self.sources[i].name: floor_sizes[i] for i in range(len(self.sources))}

    def _get_source_size(self, source: SourceConfig) -> int:
        """Estimate the source's number of events. Requires the dataloader to be built first."""
        if source.name in self._source_sizes:
            return self._source_sizes[source.name]

        raise RuntimeError(
            f"Source size for {source.name!r} not known yet! "
            "weight_strategy='proportional_to_size' must run after dataloaders are constructed."
        )

    def _build_hdf5_dataloader(self, source: SourceConfig, batch_size: int) -> tuple[DataLoader, int]:
        if source.collate_config is None:
            raise ValueError(f"Source {source.name!r}: HDF5 sources must provide a 'collate' block.")

        dl_kwargs = dict(source.data.extra_dataloader_kwargs)
        if source.data.prefetch_factor is not None and source.data.num_workers > 0:
            dl_kwargs.setdefault("prefetch_factor", source.data.prefetch_factor)

        sampler_cfg = source.imbalanced_sampler_config

        imbalanced_sampler = None
        if sampler_cfg is not None:
            imbalanced_sampler = ImbalancedSampler(
                sampler_name=sampler_cfg.sampler_name,
                sampler_kwargs=sampler_cfg.sampler_kwargs,
                random_state=sampler_cfg.random_state,
                class_labels=sampler_cfg.class_labels,
                label_field=sampler_cfg.label_field,
            )

        dl, total = get_hdf5_dataloader(
            name=source.name,
            files=source.data.paths,
            collate_config=source.collate_config,
            step_size=source.data.step_size,
            num_workers=source.data.num_workers,
            processors=self._build_processors_graph(source),
            shuffle_files=source.data.shuffle,
            shuffle_batch=source.data.shuffle,
            batch_size=batch_size,
            drop_last=source.data.drop_last,
            dataloader_kwargs=dl_kwargs,
            imbalanced_sampler=imbalanced_sampler,
        )
        return dl, total

    def _build_root_dataloader(self, source: SourceConfig, batch_size: int) -> tuple[DataLoader, int]:
        if source.collate_config is None:
            raise ValueError(f"Source {source.name!r}: ROOT sources must provide a 'collate' block.")

        if source.data.key is None:
            raise ValueError(f"Source {source.name!r}: ROOT sources must specify 'data.key'.")

        partitioned = source.partitioned_config
        if partitioned is not None and partitioned.partition_batch_size is None:
            partitioned = replace(partitioned, partition_batch_size=batch_size)

        if partitioned is None:
            raise ValueError(f"Source {source.name!r}: ROOT sources require a 'partitioned' block!")

        dl_kwargs = dict(source.data.extra_dataloader_kwargs)
        if source.data.prefetch_factor is not None and source.data.num_workers > 0:
            dl_kwargs.setdefault("prefetch_factor", source.data.prefetch_factor)

        if source.data.step_size is None:
            raise ValueError(f"Source {source.name!r}: ROOT sources require 'data.step_size' to be set!")

        result = get_root_dataloader(
            name=source.name,
            files=source.data.paths,
            key=source.data.key,
            step_size=source.data.step_size,
            num_workers=source.data.num_workers,
            processors=self._build_processors_graph(source),
            step_size_split=True,
            partitioned_config=partitioned,
            collate_config=source.collate_config,
            cache_factor=0.0,
            dataloader_kwargs=dl_kwargs,
        )

        if result is None:
            raise RuntimeError(f"Source {source.name!r}: get_root_dataloader returned None (no valid files).")

        dl, total, _ = result
        return dl, total

    def build(self) -> CombinedLoader:
        """Resolve per-source batch sizes, build each DataLoader, and return a CombinedLoader."""
        strategy = self.config.mixing.weight_strategy

        if strategy == "proportional_to_size":
            logging.info(
                "[yellow]CombinedSourcesBuilder: weight_strategy='proportional_to_size' requires per-source "
                "event counts. Building each dataloader twice (first pass to measure sizes, then final "
                "pass with size-proportional batch sizes).[/yellow]"
            )
            placeholder_sizes = self._resolve_user_specified_or_default()
            for source in self.sources:
                self._build_one(source, placeholder_sizes[source.name])

            batch_sizes = self._resolve_batch_sizes()
            logging.info(
                f"[yellow]CombinedSourcesBuilder: first pass complete (source_sizes={self._source_sizes}). "
                f"Rebuilding with proportional batch sizes {batch_sizes}.[/yellow]"
            )
            self._dataloaders.clear()
            for source in self.sources:
                self._build_one(source, batch_sizes[source.name])
        else:
            batch_sizes = self._resolve_batch_sizes()
            for source in self.sources:
                self._build_one(source, batch_sizes[source.name])

        logging.info(
            f"[green]CombinedSourcesBuilder: built {len(self._dataloaders)} sources with weight_strategy "
            f"'{strategy}' (combined_mode '{self.config.mixing.combined_mode}').[/green]"
        )

        return DDPEqualizedCombinedLoader(self._dataloaders, mode=self.config.mixing.combined_mode)

    def _resolve_user_specified_or_default(self) -> dict[str, int]:
        """For 'proportional_to_size': pick a provisional batch_size per source for the first build."""
        out: dict[str, int] = {}
        for s in self.sources:
            out[s.name] = int(s.sampling.batch_size) if s.sampling.batch_size is not None else 1
        return out

    def _build_one(self, source: SourceConfig, batch_size: int) -> None:
        if source.data.reader == "hdf5":
            dl, total = self._build_hdf5_dataloader(source, batch_size)
        elif source.data.reader == "root":
            dl, total = self._build_root_dataloader(source, batch_size)
        else:
            raise ValueError(f"Unsupported reader {source.data.reader!r} for source {source.name!r}.")

        self._dataloaders[source.name] = dl
        self._source_sizes[source.name] = int(total)


class StaticCombinedSourcesBuilder:
    """Per-source deterministic dataloaders from a `SourcesConfig`.

    Builds one dataloader per source on demand, with shuffling disabled
    and (by default) augmentations stripped from each source's collate
    config. Suitable for one-shot setup tasks like scaler fitting,
    quantile computation, or class-weight counting that need a single
    deterministic pass per source. Subclass to add task-specific
    validation and a driver method.
    """

    def __init__(
        self,
        config: SourcesConfig | dict[str, Any] | str,
        extra_hash: str = "",
        extra_processors: list[type[Processor]] | None = None,
        disable_augmentations: bool = True,
        stage: Stage | None = "train",
    ) -> None:
        self.sources_config = config if isinstance(config, SourcesConfig) else parse_sources_config(config)

        if disable_augmentations:
            for src in self.sources_config.sources:
                if src.collate_config is not None:
                    src.collate_config.augmentations = None

        self.extra_hash = extra_hash

        extra = list(extra_processors) if extra_processors else []

        # force stage routing on every source's StageSplitProcessor so offline
        # fitters (scalers, quantiles, class weights) see only `stage` events
        if stage is not None:
            for src in self.sources_config.sources:
                if src.processors_config is None:
                    logging.warning(
                        f"Source {src.name!r}: no `processors` block — stage={stage!r} not "
                        "enforced, fit will leak val/test stats."
                    )
                    continue

                src.processors_config = copy.deepcopy(src.processors_config)
                patch_stage_split_processor(
                    src.processors_config,
                    stage,
                    src.name,
                    extra_processors=extra,
                    required=True,
                )

        self._sources_builder = CombinedSourcesBuilder(self.sources_config, extra_processors=extra)

    def build_source_dataloader(self, source: SourceConfig) -> DataLoader:
        """Construct a fresh deterministic `DataLoader` for a single source.

        No shuffling, no drop-last, no batch-level reshuffling. ROOT
        sources use `partition_mode='max_size'` so every event is
        visited exactly once.
        """
        if source.collate_config is None:
            raise ValueError(f"Source {source.name!r}: per-source dataloader requires a `collate` block.")

        batch_size = source.sampling.batch_size

        if source.data.reader == "hdf5":
            dl_kwargs = dict(source.data.extra_dataloader_kwargs)
            if source.data.prefetch_factor is not None and source.data.num_workers > 0:
                dl_kwargs.setdefault("prefetch_factor", source.data.prefetch_factor)

            dl, _ = get_hdf5_dataloader(
                name=f"perSource-{source.name}",
                files=source.data.paths,
                collate_config=source.collate_config,
                step_size=source.data.step_size,
                num_workers=source.data.num_workers,
                processors=self._sources_builder._build_processors_graph(source),
                shuffle_files=False,
                shuffle_batch=False,
                batch_size=batch_size,
                drop_last=False,
                dataloader_kwargs=dl_kwargs,
            )
            return dl

        if source.data.reader == "root":
            if source.data.key is None:
                raise ValueError(f"Source {source.name!r}: ROOT sources must specify `data.key`.")

            partitioned = source.partitioned_config
            if partitioned is None:
                raise ValueError(f"Source {source.name!r}: ROOT source missing `partitioned` block!")

            partitioned = replace(
                partitioned,
                partition_mode="max_size",
                shuffle_partitions=False,
                partition_batch_size=batch_size,
                shuffle_batch_partitions=False,
                partition_drop_last_batch=False,
                equalize_partition_chunks=False,
            )

            if source.data.step_size is None:
                raise ValueError(f"Source {source.name!r}: source must specify `data.step_size`!")

            dl_kwargs = dict(source.data.extra_dataloader_kwargs)
            if source.data.prefetch_factor is not None and source.data.num_workers > 0:
                dl_kwargs.setdefault("prefetch_factor", source.data.prefetch_factor)

            result = get_root_dataloader(
                name=f"perSource-{source.name}",
                files=source.data.paths,
                key=source.data.key,
                step_size=source.data.step_size,
                num_workers=source.data.num_workers,
                processors=self._sources_builder._build_processors_graph(source),
                step_size_split=True,
                partitioned_config=partitioned,
                collate_config=source.collate_config,
                cache_factor=0.0,
                dataloader_kwargs=dl_kwargs,
            )
            if result is None:
                raise RuntimeError(f"Source {source.name!r}: get_root_dataloader returned None for per-source loader.")

            dl, _, _ = result
            return dl

        raise ValueError(f"Source {source.name!r}: unsupported reader {source.data.reader!r}.")
