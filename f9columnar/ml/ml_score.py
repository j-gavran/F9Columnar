from dataclasses import MISSING, asdict, dataclass, field, fields
from typing import Any, ClassVar

import awkward as ak
import numpy as np
import torch

from f9columnar.hdf5_writer import sanitize_invalid
from f9columnar.ml.inference_server import InferenceServer
from f9columnar.processors import Processor
from f9columnar.utils.ak_helpers import ak_pack
from f9columnar.utils.hdf5_dataloader_helpers import ColumnSelection, torch_compute_varlen_reorder_perm


@dataclass(frozen=True)
class ModelMetadata:
    selection: ColumnSelection
    events_only: bool
    use_varlen: bool
    score_cut: tuple[float, float]
    ml_mass: float | list[float] | None


@dataclass(frozen=True)
class DiscriminantConfig:
    """Public configuration for one discriminant entry."""

    name: str
    class_name: str | None = None
    signal_classes: list[str] | None = None
    background_classes: list[str] | None = None


@dataclass
class DiscriminantBase:
    key: ClassVar[str] = ""
    is_multiclass: ClassVar[bool] = False
    is_binary: ClassVar[bool] = False
    needs_probabilities: ClassVar[bool] = True
    epsilon: float = field(default=1e-12, kw_only=True)

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


@dataclass
class BinaryLogits(DiscriminantBase):
    """Raw model output logits for binary classifiers."""

    key: ClassVar[str] = "binary_logits"
    is_binary: ClassVar[bool] = True
    needs_probabilities: ClassVar[bool] = False

    def compute(self, logits: torch.Tensor) -> torch.Tensor:
        return logits


@dataclass
class BinaryProbability(DiscriminantBase):
    """Raw signal probability p for binary classifiers."""

    key: ClassVar[str] = "binary_probability"
    is_binary: ClassVar[bool] = True

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        return probabilities


@dataclass
class BinaryDensityRatio(DiscriminantBase):
    """Signal-to-background density ratio p / (1 - p) for binary classifiers."""

    key: ClassVar[str] = "binary_density_ratio"
    is_binary: ClassVar[bool] = True

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        p = probabilities
        return p / (1.0 - p)


@dataclass
class BinaryLogDensityRatio(BinaryDensityRatio):
    """Log signal-to-background density ratio log[p / (1 - p)] for binary classifiers."""

    key: ClassVar[str] = "binary_log_density_ratio"

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        ratio = super().compute(probabilities)
        return torch.log(torch.clamp(ratio, min=self.epsilon))


@dataclass
class PriorCorrectedBinaryDensityRatio(DiscriminantBase):
    """Prior-corrected signal-to-background density ratio for binary classifiers.

    Class weights are defined as  w_i = N / (n_i x C),  which gives an
    effective per-class training contribution of  w_i x n_i = N / C — a
    constant that is identical for every class.  The training prior is
    therefore uniform, and the class-weight correction cancels exactly.

    The only remaining correction is the true physics prior:

        pi_i^phys = (sum of MC event weights for class i) / total_weight

    where  total_weight = sum of all MC event weights across both classes.
    Since only the ratio pi_sig^phys / pi_bkg^phys enters the formula, this
    simplifies to:

        LR(x) = [p / (1 - p)] x (signal_weight_sum / background_weight_sum)

    Parameters
    ----------
    signal_weight_sum:
        Sum of MC event weights over all signal events  (pi_sig^phys).
    background_weight_sum:
        Sum of MC event weights over all background events (pi_bkg^phys).
    """

    key: ClassVar[str] = "prior_corrected_binary_density_ratio"
    is_binary: ClassVar[bool] = True
    signal_weight_sum: float
    background_weight_sum: float

    def _prior_ratio(self, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(self.signal_weight_sum / self.background_weight_sum, dtype=dtype)

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        p = probabilities
        return (p / (1.0 - p)) * self._prior_ratio(probabilities.dtype)


@dataclass
class PriorCorrectedBinaryLogDensityRatio(PriorCorrectedBinaryDensityRatio):
    """Log prior-corrected signal-to-background density ratio for binary classifiers.

    Log of PriorCorrectedBinaryDensityRatio:

        log(p / (1 - p)) + log(signal_weight_sum / background_weight_sum)

    Equivalent to shifting the raw logit by a constant physics-prior offset.
    """

    key: ClassVar[str] = "prior_corrected_binary_log_density_ratio"

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        ratio = super().compute(probabilities)
        return torch.log(torch.clamp(ratio, min=self.epsilon))


@dataclass
class OneVsRestRatio(DiscriminantBase):
    key: ClassVar[str] = "one_vs_rest_ratio"
    is_multiclass: ClassVar[bool] = True
    class_idx: int

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        num = probabilities[:, self.class_idx]
        den = torch.clamp(1.0 - num, min=self.epsilon)
        return num / den


@dataclass
class OneVsRestLogRatio(OneVsRestRatio):
    key: ClassVar[str] = "one_vs_rest_log_ratio"

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        ratio = super().compute(probabilities)
        return torch.log(torch.clamp(ratio, min=self.epsilon))


@dataclass
class GroupVsRestRatio(DiscriminantBase):
    key: ClassVar[str] = "group_vs_rest_ratio"
    is_multiclass: ClassVar[bool] = True
    signal_classes: list[int]

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        p_sig = torch.sum(probabilities[:, self.signal_classes], dim=1)
        p_bkg = torch.clamp(1.0 - p_sig, min=self.epsilon)
        return p_sig / p_bkg


@dataclass
class GroupVsRestLogRatio(GroupVsRestRatio):
    key: ClassVar[str] = "group_vs_rest_log_ratio"

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        ratio = super().compute(probabilities)
        return torch.log(torch.clamp(ratio, min=self.epsilon))


@dataclass
class GroupsRatio(DiscriminantBase):
    key: ClassVar[str] = "groups_ratio"
    is_multiclass: ClassVar[bool] = True
    signal_classes: list[int]
    background_classes: list[int]

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        p_sig = torch.sum(probabilities[:, self.signal_classes], dim=1)
        p_bkg = torch.sum(probabilities[:, self.background_classes], dim=1)
        p_bkg = torch.clamp(p_bkg, min=self.epsilon)
        return p_sig / p_bkg


@dataclass
class GroupsLogRatio(GroupsRatio):
    key: ClassVar[str] = "groups_log_ratio"

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        ratio = super().compute(probabilities)
        return torch.log(torch.clamp(ratio, min=self.epsilon))


@dataclass
class PriorCorrectedGroupsRatio(DiscriminantBase):
    key: ClassVar[str] = "prior_corrected_groups_ratio"
    is_multiclass: ClassVar[bool] = True
    signal_classes: list[int]
    background_classes: list[int]
    # total_weight = sum of all event weights
    # pi_i^phys = (sum of weights for class i) / total_weight
    signal_priors: list[float]
    background_priors: list[float]

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        sig_prior_t = torch.tensor(self.signal_priors, dtype=probabilities.dtype)
        bkg_prior_t = torch.tensor(self.background_priors, dtype=probabilities.dtype)

        p_sig = torch.sum(probabilities[:, self.signal_classes] * sig_prior_t, dim=1)
        p_bkg = torch.sum(probabilities[:, self.background_classes] * bkg_prior_t, dim=1)
        p_bkg = torch.clamp(p_bkg, min=self.epsilon)
        return p_sig / p_bkg


@dataclass
class PriorCorrectedGroupsLogRatio(PriorCorrectedGroupsRatio):
    key: ClassVar[str] = "prior_corrected_groups_log_ratio"

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        ratio = super().compute(probabilities)
        return torch.log(torch.clamp(ratio, min=self.epsilon))


@dataclass
class ConditionalSignalProbability(DiscriminantBase):
    key: ClassVar[str] = "conditional_signal_probability"
    is_multiclass: ClassVar[bool] = True
    signal_classes: list[int]
    background_classes: list[int]

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        p_sig = torch.sum(probabilities[:, self.signal_classes], dim=1)
        p_bkg_subset = torch.sum(probabilities[:, self.background_classes], dim=1)
        den = torch.clamp(p_sig + p_bkg_subset, min=self.epsilon)
        return p_sig / den


@dataclass
class Top1Probability(DiscriminantBase):
    key: ClassVar[str] = "top1_probability"
    is_multiclass: ClassVar[bool] = True

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        return torch.max(probabilities, dim=1).values


@dataclass
class MarginTop2(DiscriminantBase):
    key: ClassVar[str] = "margin_top2"
    is_multiclass: ClassVar[bool] = True

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        top2 = torch.topk(probabilities, k=2, dim=1).values
        return top2[:, 0] - top2[:, 1]


@dataclass
class Entropy(DiscriminantBase):
    key: ClassVar[str] = "entropy"
    is_multiclass: ClassVar[bool] = True

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        return -torch.sum(probabilities * torch.log(probabilities), dim=1)


@dataclass
class BernoulliEntropy(DiscriminantBase):
    """Bernoulli predictive entropy for binary classifiers."""

    key: ClassVar[str] = "bernoulli_entropy"
    is_binary: ClassVar[bool] = True

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        p = probabilities
        return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))


class LabelParser:
    def __init__(self, labels: dict[str, int]) -> None:
        self.labels = labels
        self.inverse_labels = {v: k for k, v in labels.items()}

    def get_class_idx(self, label: str) -> int:
        if label not in self.labels:
            raise ValueError(f"Label '{label}' not found in labels dictionary.")
        return self.labels[label]

    def get_class_indices(self, label_list: list[str]) -> list[int]:
        return [self.get_class_idx(label) for label in label_list]


class PriorWeightsParser:
    def __init__(self, mc_class_weights: dict[str, dict[str, Any]], stage: str | None = None) -> None:
        self.mc_class_weights: dict[int, float] = {}

        if mc_class_weights is not None:
            self._setup_weights(mc_class_weights, stage)

    def _setup_weights(self, mc_class_weights: dict[str, dict[str, Any]], stage: str | None) -> None:
        if stage is not None:
            stage_weights = mc_class_weights[stage]
            sum_w = stage_weights["sum_w"]
            self.mc_class_weights = {int(label): weight for label, weight in sum_w.items()}
        else:
            for stage_weights in mc_class_weights.values():
                sum_w = stage_weights["sum_w"]
                for label, weight in sum_w.items():
                    label_idx = int(label)
                    if label_idx not in self.mc_class_weights:
                        self.mc_class_weights[label_idx] = 0.0
                    self.mc_class_weights[label_idx] += weight

    def get_weight(self, label_idx: int) -> float:
        if label_idx not in self.mc_class_weights:
            raise ValueError(f"Label index '{label_idx}' not found in MC class weights.")
        return self.mc_class_weights[label_idx]

    def get_weights(self, label_indices: list[int]) -> list[float]:
        return [self.get_weight(idx) for idx in label_indices]

    def get_sum_weights(self, label_indices: list[int]) -> float:
        return sum(self.get_weights(label_indices))


@dataclass(frozen=True)
class _DiscriminantConfig:
    """Private internal configuration for discriminant construction, with all label names resolved to
    indices and all MC weight sums/prior factors filled in.

    Attributes
    ----------
    name:
        Discriminant key to build.
    class_idx:
        Target class index for one-vs-rest discriminants.
    signal_classes:
        Indices of classes treated as signal.
    background_classes:
        Indices of classes treated as background.
    signal_priors:
        Per-class prior MC weight factors for signal classes.
    background_priors:
        Per-class prior MC weight factors for background classes.
    signal_weight_sum:
        Total signal MC weight.
    background_weight_sum:
        Total background MC weight.
    """

    name: str
    class_idx: int | None = None
    signal_classes: list[int] | None = None
    background_classes: list[int] | None = None
    signal_priors: list[float] | None = None
    background_priors: list[float] | None = None
    signal_weight_sum: float | None = None
    background_weight_sum: float | None = None

    def to_dict(self) -> dict[str, Any]:
        config = asdict(self)
        config.pop("name", None)

        filtered: dict[str, Any] = {}
        for key, value in config.items():
            if value is not None:
                filtered[key] = value

        return filtered


class MLDiscriminants:
    """Compute common discriminator variables from multiclass logits."""

    DISCRIMINANTS: ClassVar[dict[str, type[DiscriminantBase]]] = {
        BinaryLogits.key: BinaryLogits,
        BinaryProbability.key: BinaryProbability,
        BinaryDensityRatio.key: BinaryDensityRatio,
        BinaryLogDensityRatio.key: BinaryLogDensityRatio,
        PriorCorrectedBinaryDensityRatio.key: PriorCorrectedBinaryDensityRatio,
        PriorCorrectedBinaryLogDensityRatio.key: PriorCorrectedBinaryLogDensityRatio,
        BernoulliEntropy.key: BernoulliEntropy,
        OneVsRestRatio.key: OneVsRestRatio,
        OneVsRestLogRatio.key: OneVsRestLogRatio,
        GroupVsRestRatio.key: GroupVsRestRatio,
        GroupVsRestLogRatio.key: GroupVsRestLogRatio,
        GroupsRatio.key: GroupsRatio,
        GroupsLogRatio.key: GroupsLogRatio,
        PriorCorrectedGroupsRatio.key: PriorCorrectedGroupsRatio,
        PriorCorrectedGroupsLogRatio.key: PriorCorrectedGroupsLogRatio,
        ConditionalSignalProbability.key: ConditionalSignalProbability,
        Top1Probability.key: Top1Probability,
        MarginTop2.key: MarginTop2,
        Entropy.key: Entropy,
    }

    def __init__(
        self,
        discriminants: list[DiscriminantConfig] | None = None,
        label_parser: LabelParser | None = None,
        weights_parser: PriorWeightsParser | None = None,
        epsilon: float = 1e-12,
    ) -> None:
        self.discriminants = discriminants
        self.epsilon = epsilon

        self._discriminant_instances: dict[str, DiscriminantBase] | None = None

        if discriminants is not None:
            self._discriminant_instances = self._build_discriminants(discriminants, label_parser, weights_parser)

        self._cached_probs: torch.Tensor | None = None

    def _to_internal_config(
        self,
        config: DiscriminantConfig,
        label_parser: LabelParser | None,
    ) -> _DiscriminantConfig:
        class_idx: int | None = None
        if config.class_name is not None:
            if label_parser is None:
                raise ValueError(
                    f"Discriminant '{config.name}' uses class_name but labels were not provided to MLScoreProcessor."
                )
            class_idx = label_parser.get_class_idx(config.class_name)

        signal_classes: list[int] | None = None
        if config.signal_classes is not None:
            if label_parser is None:
                raise ValueError(
                    f"Discriminant '{config.name}' uses signal_classes but labels were not provided to MLScoreProcessor."
                )
            signal_classes = label_parser.get_class_indices(config.signal_classes)

        background_classes: list[int] | None = None
        if config.background_classes is not None:
            if label_parser is None:
                raise ValueError(
                    f"Discriminant '{config.name}' uses background_classes but labels were not provided to MLScoreProcessor."
                )
            background_classes = label_parser.get_class_indices(config.background_classes)

        return _DiscriminantConfig(
            name=config.name,
            class_idx=class_idx,
            signal_classes=signal_classes,
            background_classes=background_classes,
        )

    def _all_class_indices(self, label_parser: LabelParser | None) -> list[int] | None:
        if label_parser is None:
            return None

        return sorted(label_parser.inverse_labels.keys())

    def _resolve_discriminant_kwargs(
        self,
        config: _DiscriminantConfig,
        label_parser: LabelParser | None,
        weights_parser: PriorWeightsParser | None,
    ) -> dict[str, Any]:
        config_kwargs = config.to_dict()

        class_idx = config_kwargs.get("class_idx", None)
        signal_classes = config_kwargs.get("signal_classes", None)
        background_classes = config_kwargs.get("background_classes", None)

        if signal_classes is None and class_idx is not None:
            signal_classes = [class_idx]
            config_kwargs["signal_classes"] = signal_classes

        if background_classes is None and signal_classes is not None:
            all_classes = self._all_class_indices(label_parser)
            if all_classes is not None:
                signal_set = set(signal_classes)
                background_classes = [idx for idx in all_classes if idx not in signal_set]
                config_kwargs["background_classes"] = background_classes

        signal_classes = config_kwargs.get("signal_classes", None)
        background_classes = config_kwargs.get("background_classes", None)

        if weights_parser is not None and signal_classes is not None:
            if config.signal_priors is None:
                config_kwargs["signal_priors"] = weights_parser.get_weights(signal_classes)
            if config.signal_weight_sum is None:
                config_kwargs["signal_weight_sum"] = weights_parser.get_sum_weights(signal_classes)

        if weights_parser is not None and background_classes is not None:
            if config.background_priors is None:
                config_kwargs["background_priors"] = weights_parser.get_weights(background_classes)
            if config.background_weight_sum is None:
                config_kwargs["background_weight_sum"] = weights_parser.get_sum_weights(background_classes)

        return config_kwargs

    def _build_discriminants(
        self,
        discriminants: list[DiscriminantConfig],
        label_parser: LabelParser | None,
        weights_parser: PriorWeightsParser | None,
    ) -> dict[str, DiscriminantBase]:
        instances: dict[str, DiscriminantBase] = {}
        for public_config in discriminants:
            config = self._to_internal_config(public_config, label_parser)
            disc = config.name
            if disc not in self.DISCRIMINANTS:
                raise ValueError(f"Invalid discriminant '{disc}'! Valid options are: {set(self.DISCRIMINANTS)}")

            discr_cls = self.DISCRIMINANTS[disc]
            required = [
                field.name
                for field in fields(discr_cls)
                if field.name != "epsilon" and field.default is MISSING and field.default_factory is MISSING
            ]

            config_kwargs = self._resolve_discriminant_kwargs(config, label_parser, weights_parser)
            missing = [k for k in required if k not in config_kwargs]
            if len(missing) > 0:
                raise ValueError(f"Missing required kwargs for discriminant '{disc}': {missing}! Required: {required}.")

            discr_kwargs = {name: config_kwargs[name] for name in required}
            instances[disc] = discr_cls(epsilon=self.epsilon, **discr_kwargs)

        return instances

    def _probabilities(self, logits: torch.Tensor, is_multiclass: bool) -> torch.Tensor:
        if self._cached_probs is None:
            if is_multiclass:
                probs = torch.softmax(logits, dim=-1)
            else:
                probs = torch.sigmoid(logits)

            self._cached_probs = torch.clamp(probs, min=self.epsilon, max=1.0 - self.epsilon)

        return self._cached_probs

    def _compute_one(self, key: str, logits: torch.Tensor, is_multiclass: bool) -> np.ndarray:
        if self._discriminant_instances is None:
            raise RuntimeError("No discriminant instances configured.")

        discr = self._discriminant_instances.get(key, None)
        if discr is None:
            raise ValueError(f"Unknown discriminant key: {key}")

        if discr.is_multiclass and not is_multiclass:
            raise ValueError(f"Discriminant '{key}' is configured for multiclass but input is not multiclass!")

        if discr.is_binary and is_multiclass:
            raise ValueError(f"Discriminant '{key}' is configured for binary but input is multiclass!")

        score = self._probabilities(logits, is_multiclass) if discr.needs_probabilities else logits

        return discr.compute(score).numpy()

    def get(self, logits: torch.Tensor, is_multiclass: bool) -> dict[str, np.ndarray] | None:
        if self.discriminants is None:
            return None

        out: dict[str, np.ndarray] = {}

        for config in self.discriminants:
            name = config.name
            out[name] = self._compute_one(name, logits, is_multiclass)

        self._cached_probs = None

        return out


class ValidProcessor(Processor):
    """Compute or propagate per-object `_valid_{obj_name}` masks on an awkward array.

    When data comes from HDF5 (via `WeightedDatasetBatchToAwkward`), the
    `_valid_` fields are already present and this processor is a no-op.

    When data comes from ROOT, the processor creates the masks from scratch:
    all non-padding slots are marked valid, optionally AND-ed with a type-field
    filter identical to the one used by `Hdf5WriterProcessor`.

    Parameters
    ----------
    object_names : list[str]
        Names of the jagged object datasets (e.g. `["jets", "electrons", "muons"]`).
    valid_type_fields : dict[str, dict[str, Any]] | None
        Per-object type-field filtering config.  Each key is an object name (or
        prefix) mapping to `{"type_field": str, "values": list[int]}`.
    """

    def __init__(
        self,
        object_names: list[str],
        valid_type_fields: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(name="ValidProcessor")
        self.object_names = object_names
        self.valid_type_fields = valid_type_fields or {}

    def _type_spec(self, obj_name: str) -> tuple[str, list[int]] | None:
        for key, spec in self.valid_type_fields.items():
            if obj_name == key or obj_name.startswith(key):
                return spec["type_field"], spec["values"]
        return None

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        for obj_name in self.object_names:
            valid_field = f"_valid_{obj_name}"

            if obj_name not in ak.fields(arrays):
                continue

            # HDF5 path: _valid_ field already attached by WeightedDatasetBatchToAwkward
            obj = arrays[obj_name]
            if valid_field in ak.fields(obj):
                continue

            # ROOT path: build valid from scratch
            ref_col = ak.fields(obj)[0]
            valid_jagged = ak.values_astype(ak.ones_like(obj[ref_col]), np.bool_)

            spec = self._type_spec(obj_name)
            if spec is not None:
                type_field, keep_values = spec
                type_values = obj[type_field]

                type_mask = type_values == keep_values[0]
                for v in keep_values[1:]:
                    type_mask = type_mask | (type_values == v)

                valid_jagged = valid_jagged & type_mask

            arrays[obj_name, valid_field] = valid_jagged

        return {"arrays": arrays}


class MLScoreProcessor(Processor):
    def __init__(
        self,
        selection: ColumnSelection,
        discriminants: list[DiscriminantConfig] | None = None,
        model_key: str = "model",
        labels: dict[str, int] | None = None,
        mc_class_weights: dict[str, dict[str, dict[str, float]]] | None = None,
        stage: str | None = None,
    ) -> None:
        super().__init__(name="MLScoreProcessor")
        self.selection = selection
        self.discriminants = discriminants
        self.model_key = model_key

        label_parser = LabelParser(labels) if labels is not None else None
        weights_parser = PriorWeightsParser(mc_class_weights, stage=stage) if mc_class_weights is not None else None

        self.ml_discriminants = MLDiscriminants(
            discriminants=discriminants,
            label_parser=label_parser,
            weights_parser=weights_parser,
        )

        self.model_metadata: ModelMetadata | None = None
        self.inference_server: InferenceServer | None = None

    @staticmethod
    def _prepare_tensor(features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 1:
            features = features[:, None]

        return features.to(dtype=torch.float32)

    @staticmethod
    def _prepare_numpy(features: np.ndarray) -> np.ndarray:
        if features.ndim == 1:
            features = features[:, None]

        return features.astype(np.float32, copy=False)

    @staticmethod
    def _prepare_tensor_list(features: list[torch.Tensor]) -> list[torch.Tensor]:
        return [x.to(dtype=torch.float32) for x in features]

    def _ordered_object_names(self, available_names: list[str]) -> list[str]:
        grouped = [name for name in self.selection.keys() if name != "events" and name in available_names]
        if len(grouped) > 0:
            return grouped

        ordered = [name for name in self.selection.keys() if name != "events"]
        if len(ordered) == 0:
            raise RuntimeError("No object datasets defined in the model selection.")

        return ordered

    def _validate_feature_shape(self, ds_name: str, x: torch.Tensor) -> torch.Tensor:
        expected_n_features = len(self.selection[ds_name].offset_used_columns)
        actual_n_features = int(x.shape[-1])

        if actual_n_features == expected_n_features:
            return x

        if actual_n_features == 0 and expected_n_features > 0:
            return x.new_zeros(*x.shape[:-1], expected_n_features)

        if actual_n_features != expected_n_features:
            raise RuntimeError(
                f"Feature mismatch for dataset '{ds_name}': got {actual_n_features}, expected {expected_n_features}."
            )

        return x

    @staticmethod
    def _get_ak_source(arrays: ak.Array, dataset_name: str, columns: list[str]) -> ak.Array:
        if dataset_name in arrays.fields:
            source = arrays[dataset_name]
            source_fields = set(ak.fields(source))

            if len(columns) == 0 or all(col in source_fields for col in columns):
                return source

        return arrays

    def _events_from_ak(self, arrays: ak.Array) -> torch.Tensor:
        if self.selection is None:
            raise RuntimeError("Column selection is required to build features from awkward arrays.")

        event_columns = self.selection["events"].offset_used_columns
        if len(event_columns) == 0:
            raise RuntimeError("No event columns selected for ML inference.")

        source = self._get_ak_source(arrays, "events", event_columns)

        missing = [col for col in event_columns if col not in source.fields]
        if len(missing) > 0:
            raise RuntimeError(f"Missing required event columns for inference: {missing}")

        features = np.column_stack([sanitize_invalid(ak.to_numpy(source[col]), None) for col in event_columns])
        features = self._prepare_numpy(features)
        return torch.from_numpy(features)

    def _objects_from_ak(
        self, arrays: ak.Array, object_names: list[str], use_varlen: bool
    ) -> tuple[list[torch.Tensor], dict[str, Any]]:
        Xs: list[torch.Tensor] = []
        valid: list[torch.Tensor] = []
        all_culens: list[torch.Tensor] = []

        for ds_name in object_names:
            obj_columns = self.selection[ds_name].offset_used_columns
            if len(obj_columns) == 0:
                continue

            source = self._get_ak_source(arrays, ds_name, obj_columns)

            missing = [col for col in obj_columns if col not in source.fields]
            if len(missing) > 0:
                raise RuntimeError(f"Missing required object columns for dataset '{ds_name}': {missing}")

            valid_field = f"_valid_{ds_name}"
            has_valid = valid_field in source.fields

            if use_varlen:
                culens_np, packed_first = ak_pack(source[obj_columns[0]])
                packed_cols = [sanitize_invalid(packed_first, None)]

                for col in obj_columns[1:]:
                    col_culens, packed_col = ak_pack(source[col])
                    if not np.array_equal(col_culens, culens_np):
                        raise RuntimeError(f"Inconsistent jagged offsets detected in dataset '{ds_name}'.")
                    packed_cols.append(sanitize_invalid(packed_col, None))

                packed = np.column_stack(packed_cols)
                packed = self._prepare_numpy(packed)

                X = torch.from_numpy(packed)
                X = self._validate_feature_shape(ds_name, X)
                Xs.append(X)
                all_culens.append(torch.from_numpy(culens_np.astype(np.int32)))

                if has_valid:
                    _, packed_valid = ak_pack(source[valid_field])
                    valid.append(torch.from_numpy(packed_valid.astype(np.bool_)))
                else:
                    valid.append(torch.ones(X.shape[0], dtype=torch.bool))
            else:
                ds_col = self.selection[ds_name]
                max_length = ds_col.max_length
                pad_value = ds_col.pad_value if ds_col.pad_value is not None else np.nan

                cols = []
                for col in obj_columns:
                    arr = source[col]
                    if max_length is not None:
                        arr = ak.fill_none(ak.pad_none(arr, max_length, clip=True), pad_value)
                    cols.append(sanitize_invalid(ak.to_numpy(arr), None))

                stacked = np.stack(cols, axis=-1)
                stacked = self._prepare_numpy(stacked)

                X = torch.from_numpy(stacked)
                X = self._validate_feature_shape(ds_name, X)
                Xs.append(X)

                if has_valid:
                    v = source[valid_field]
                    if max_length is not None:
                        v = ak.fill_none(ak.pad_none(v, max_length, clip=True), False)
                    valid.append(torch.from_numpy(ak.to_numpy(v).astype(np.bool_)))
                else:
                    valid.append(~torch.all(X == pad_value, dim=-1))

        if len(Xs) == 0:
            raise RuntimeError("Full model inference requires at least one object dataset.")

        Xs = self._prepare_tensor_list(Xs)

        kwargs: dict[str, Any] = {"valid": valid}
        if use_varlen:
            culens_perm, culens = torch_compute_varlen_reorder_perm(all_culens)
            kwargs["culens"] = culens
            kwargs["culens_perm"] = culens_perm
            kwargs["max_len"] = int((culens[1:] - culens[:-1]).max().item())

        return Xs, kwargs

    def _extract_model_inputs(self, arrays: ak.Array) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if self.model_metadata is None:
            raise RuntimeError("model_metadata is not set on MLScoreProcessor.")

        events_only = self.model_metadata.events_only
        use_varlen = self.model_metadata.use_varlen

        X_events = self._events_from_ak(arrays)

        if events_only:
            return (X_events,), {}

        if self.selection is None:
            raise RuntimeError("Column selection is required to build object features from awkward arrays.")

        object_names = self._ordered_object_names(list(ak.fields(arrays)))
        Xs, kwargs = self._objects_from_ak(arrays, object_names, use_varlen=use_varlen)

        return (X_events, Xs), kwargs

    def run(self, arrays: ak.Array) -> dict[str, dict[str, np.ndarray] | None]:
        if self.inference_server is None:
            raise RuntimeError("inference_server is not set on MLScoreProcessor.")

        model_args, model_kwargs = self._extract_model_inputs(arrays)
        model_out = self.inference_server.infer(*model_args, model_key=self.model_key, **model_kwargs)

        model_out = model_out.to(torch.float32)

        if model_out.shape[-1] == 1:
            model_out = model_out.squeeze(-1)
            is_multiclass = False
        else:
            is_multiclass = True

        discr_dct = self.ml_discriminants.get(model_out, is_multiclass)

        return {"discriminants": discr_dct}


class DiscriminantArraysSaver(Processor):
    def __init__(self, output_key: str = "discriminants") -> None:
        super().__init__(name="discriminantArraysSaver")
        self.output_key = output_key

    def run(self, arrays: ak.Array, discriminants: dict[str, np.ndarray] | None = None) -> dict[str, ak.Array]:
        if discriminants is None:
            return {"arrays": arrays}

        for key, value in discriminants.items():
            arrays[key] = value

        return {"arrays": arrays}
