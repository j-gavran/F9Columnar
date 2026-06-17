from dataclasses import MISSING, asdict, dataclass, field, fields
from typing import Any, ClassVar

import awkward as ak
import numpy as np
import torch

from f9columnar.ml.inference_server import InferenceServer
from f9columnar.processors import Processor


@dataclass(frozen=True)
class DiscriminantConfig:
    """Public configuration for one discriminant entry.

    `name` is the unique output-array key for this entry. `kind` is the registered
    discriminant type to compute; it defaults to `name`, so single-instance configs are
    unchanged. Set `kind` to run several entries of the same type under distinct names
    (e.g. one prior-corrected ratio per signal, each with its own signal_classes).
    """

    name: str
    class_name: str | None = None
    signal_classes: list[str] | None = None
    background_classes: list[str] | None = None
    kind: str | None = None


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
    """Log of PriorCorrectedBinaryDensityRatio.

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

            # `name` is the unique output key for this entry; `kind` is the discriminant
            # type to look up (defaults to `name`). Separating them lets several entries
            # run the same type with different kwargs under distinct output names.
            kind = public_config.kind or public_config.name
            out_key = public_config.name

            if kind not in self.DISCRIMINANTS:
                raise ValueError(
                    f"Invalid discriminant kind '{kind}' (entry '{out_key}')! "
                    f"Valid options are: {set(self.DISCRIMINANTS)}"
                )
            if out_key in instances:
                raise ValueError(f"Duplicate discriminant name '{out_key}'! Each entry needs a unique name.")

            discr_cls = self.DISCRIMINANTS[kind]
            required = [
                fld.name
                for fld in fields(discr_cls)
                if fld.name != "epsilon" and fld.default is MISSING and fld.default_factory is MISSING
            ]

            config_kwargs = self._resolve_discriminant_kwargs(config, label_parser, weights_parser)
            missing = [k for k in required if k not in config_kwargs]
            if len(missing) > 0:
                raise ValueError(f"Missing required kwargs for discriminant '{kind}': {missing}! Required: {required}.")

            discr_kwargs = {name: config_kwargs[name] for name in required}
            instances[out_key] = discr_cls(epsilon=self.epsilon, **discr_kwargs)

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


@dataclass(frozen=True)
class FlatModalityLayout:
    """One flat modality slot inside the concatenated `X` tensor.

    The tensor `X` is the column-wise concatenation of every
    `FlatModalityLayout` listed under `ModelInputSpec.flat`.

    Parameters
    ----------
    modality : str
        Awkward field this modality reads from (e.g. `"events"`).
    columns : list[str]
        Column names within `modality` to read, in declaration order.
        Their values are stacked column-wise into `X` in this order.
    """

    modality: str
    columns: list[str]


@dataclass(frozen=True)
class JaggedModalityLayout:
    """One jagged modality, packed into `Xs[i]` with shape `(B, max_length, len(columns) + 1)`.

    Parameters
    ----------
    modality : str
        Awkward field this modality reads from (e.g. `"jet"`, `"el"`).
    columns : list[str]
        Feature column names within `modality`, in declaration order.
        Become the leading `len(columns)` channels of the per-event
        `(N, F+1)` tensor.
    max_length : int
        Per-event slot budget. The post-filter, post-sort awkward array
        is padded with `pad_value` (or clipped) to this length.
    valid_type_field : str | None
        Optional integer-valued column that the wrapper converts to a
        boolean valid mask. When set, this field's value populates the
        trailing column of `Xs[i]`. When `None`, the trailing column is
        a pre-computed boolean mask built from `ak.num`.
    valid_type_values : list[int] | None
        Set of values on `valid_type_field` that count as "valid". When
        both `valid_type_field` and `valid_type_values` are set, the
        processor filters the awkward array down to particles whose
        type is in this set before sort/pad — so invalid particles
        never consume `max_length` slots. Should match the wrapper's
        `valid_type_values` exactly.
    sort_by_variable : str | None
        Column name to sort each event's particle list by, descending,
        after the valid-type filter and *before* padding. Mirrors the
        training collator's `sort_by_variable` so closure inference
        sees the same top-N selection training did. `None` keeps ROOT
        order.
    pad_value : float
        Fill value used by `ak.fill_none` for both feature columns and
        the trailing column on padded slots. Choose a value that is
        NOT in `valid_type_values` so the wrapper marks padded slots
        invalid.
    """

    modality: str
    columns: list[str]
    max_length: int
    valid_type_field: str | None = None
    valid_type_values: list[int] | None = None
    sort_by_variable: str | None = None
    pad_value: float = 0.0


@dataclass(frozen=True)
class ModelInputSpec:
    """Per-modality flat / jagged layout consumed by `MLScoreProcessor`."""

    flat: list[FlatModalityLayout] = field(default_factory=list)
    jagged: list[JaggedModalityLayout] = field(default_factory=list)


class MLScoreProcessor(Processor):
    def __init__(
        self,
        input_spec: ModelInputSpec,
        discriminants: list[DiscriminantConfig] | None = None,
        labels: dict[str, int] | None = None,
        mc_class_weights: dict[str, dict[str, Any]] | None = None,
        stage: str | None = None,
        model_key: str = "model",
        is_multiclass: bool = True,
    ) -> None:
        """Pack an awkward batch into `(X, *Xs)` tensors, run inference, compute discriminants.

        Input layout: drives how MLScoreProcessor packs an awkward batch into
        the (X, *Xs) tensor signature served by InferenceWrapper.forward.

        Inference runs through the `InferenceServer` set on the graph's
        `global_attributes` (`{"inference_server": server}`). The server's model
        must accept `forward(X, *Xs)` where `X` is the concatenated flat tensor
        and `Xs[i]` is the `(B, max_length, len(cols)+1)` tensor for jagged
        modality `i`.

        Parameters
        ----------
        input_spec : ModelInputSpec
            Per-modality flat / jagged layout. Drives how each event's
            awkward array is filtered (`valid_type_values`), sorted
            (`sort_by_variable`), padded (`max_length`, `pad_value`) and
            stacked into the `(X, *Xs)` tensor tuple consumed by the
            served model.
        discriminants : list[DiscriminantConfig] | None
            Public `DiscriminantConfig` list naming which discriminants
            to compute from the model's logits (e.g. `groups_log_ratio`,
            `entropy`, `top1_probability`). `None` skips discriminant
            computation; `MLScoreProcessor` then only emits the raw
            inference call.
        labels : dict[str, int] | None
            `{class_name: class_idx}` map used by `LabelParser` to
            resolve `class_name` / `signal_classes` /
            `background_classes` strings on each `DiscriminantConfig`.
            Required whenever any discriminant references classes by
            name.
        mc_class_weights : dict[str, dict[str, Any]] | None
            Per-stage MC class-weight pickle in the shape produced by
            `seesawml weights` (`{stage: {"sum_w": {label_idx: weight}}}`).
            Drives the prior-correction factors for
            `prior_corrected_*` discriminants. `None` disables prior
            correction.
        stage : str | None
            Which stage of `mc_class_weights` to read (e.g. `"train"`,
            `"closure"`). Required iff `mc_class_weights` is set.
        model_key : str
            Key into the `InferenceServer.models` dict for the model
            that should serve this processor's inference requests.
        is_multiclass : bool
            `True` when the served model returns one logit per class
            (softmax-style head); `False` for a binary head returning
            a single column. Drives the multiclass / binary branch in
            `MLDiscriminants` and the trailing-dim handling on the
            received logits.
        """
        super().__init__(name="MLScoreProcessor")
        self.input_spec = input_spec
        self.model_key = model_key
        self.is_multiclass = is_multiclass

        label_parser = LabelParser(labels) if labels is not None else None
        weights_parser = PriorWeightsParser(mc_class_weights, stage=stage) if mc_class_weights is not None else None

        self.ml_discriminants = MLDiscriminants(
            discriminants=discriminants,
            label_parser=label_parser,
            weights_parser=weights_parser,
        )

        self.inference_server: InferenceServer | None = None

    @staticmethod
    def _read_column(arrays: ak.Array, modality: str, col: str) -> ak.Array:
        """Read `col` from `arrays`. Supports flat top-level layout (`arrays[col]`)
        and the nested record layout (`arrays[modality][col]`) so the same
        processor works on both ROOT-side flat awkward arrays and HDF5-side
        nested records.
        """
        if modality in arrays.fields and col in ak.fields(arrays[modality]):
            return arrays[modality][col]
        return arrays[col]

    def _build_flat_tensor(self, arrays: ak.Array) -> torch.Tensor | None:
        if not self.input_spec.flat:
            return None

        cols: list[np.ndarray] = []
        for fm in self.input_spec.flat:
            for col in fm.columns:
                cols.append(np.asarray(ak.to_numpy(self._read_column(arrays, fm.modality, col)), dtype=np.float32))

        return torch.from_numpy(np.stack(cols, axis=-1))

    @staticmethod
    def _prepare_column(
        arrays: ak.Array,
        modality: str,
        col_name: str,
        keep_mask: ak.Array | None,
        sort_indices: ak.Array | None,
    ) -> ak.Array:
        """Read a single column and apply (optional) valid-type filter + sort."""
        raw = MLScoreProcessor._read_column(arrays, modality, col_name)
        if keep_mask is not None:
            raw = raw[keep_mask]
        if sort_indices is not None:
            raw = raw[sort_indices]
        return raw

    def _build_jagged_tensor(self, arrays: ak.Array, jm: JaggedModalityLayout) -> torch.Tensor:
        # filter by `valid_type_field
        keep_mask: ak.Array | None = None
        if jm.valid_type_field is not None and jm.valid_type_values:
            type_raw = self._read_column(arrays, jm.modality, jm.valid_type_field)
            keep_mask = type_raw == jm.valid_type_values[0]
            for v in jm.valid_type_values[1:]:
                keep_mask = keep_mask | (type_raw == v)

        # sort by `sort_by_variable` descending so the top-N particles fill the slot budget
        sort_indices: ak.Array | None = None
        if jm.sort_by_variable is not None:
            sort_field = self._read_column(arrays, jm.modality, jm.sort_by_variable)
            if keep_mask is not None:
                sort_field = sort_field[keep_mask]
            sort_indices = ak.argsort(sort_field, axis=-1, ascending=False, stable=True)

        feature_blocks: list[np.ndarray] = []
        for col in jm.columns:
            raw = self._prepare_column(arrays, jm.modality, col, keep_mask, sort_indices)
            padded = ak.fill_none(ak.pad_none(raw, jm.max_length, clip=True), jm.pad_value)
            feature_blocks.append(np.asarray(ak.to_numpy(padded), dtype=np.float32))

        if jm.valid_type_field is not None:
            type_raw = self._prepare_column(arrays, jm.modality, jm.valid_type_field, keep_mask, sort_indices)
            type_pad = ak.fill_none(ak.pad_none(type_raw, jm.max_length, clip=True), jm.pad_value)
            feature_blocks.append(np.asarray(ak.to_numpy(type_pad), dtype=np.float32))
        else:
            ref = self._read_column(arrays, jm.modality, jm.columns[0])
            counts = np.asarray(ak.to_numpy(ak.num(ref, axis=1)), dtype=np.int64)
            valid = counts[:, None] > np.arange(jm.max_length)[None, :]
            feature_blocks.append(valid.astype(np.float32, copy=False))

        return torch.from_numpy(np.stack(feature_blocks, axis=-1))

    def run(self, arrays: ak.Array) -> dict[str, Any]:
        if self.inference_server is None:
            raise RuntimeError("inference_server is not set on MLScoreProcessor.")

        X = self._build_flat_tensor(arrays)
        Xs = [self._build_jagged_tensor(arrays, jm) for jm in self.input_spec.jagged]

        if X is None and not Xs:
            raise RuntimeError("MLScoreProcessor: input_spec has neither flat nor jagged modalities.")

        if X is None:
            result = self.inference_server.infer(*Xs, model_key=self.model_key)
        else:
            result = self.inference_server.infer(X, *Xs, model_key=self.model_key)

        if isinstance(result, torch.Tensor):
            logits = result.to(torch.float32)
        else:
            logits = torch.as_tensor(np.asarray(result), dtype=torch.float32)

        if logits.ndim == 1:
            logits = logits.unsqueeze(-1)

        if logits.shape[-1] == 1 and self.is_multiclass:
            raise RuntimeError(
                "MLScoreProcessor: is_multiclass=True but model returned a single-column tensor; "
                "set is_multiclass=False for binary heads."
            )

        if not self.is_multiclass:
            logits = logits.squeeze(-1)

        discr_dct = self.ml_discriminants.get(logits, is_multiclass=self.is_multiclass)
        return {"discriminants": discr_dct, "arrays": arrays}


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
