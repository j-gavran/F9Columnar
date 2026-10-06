from dataclasses import MISSING, asdict, dataclass, field, fields
from typing import Any, ClassVar

import numpy as np
import torch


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
    classes: list[str] | None = None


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
class Argmax(DiscriminantBase):
    """The label index of the most probable class of `classes`, for the regions of the largest score."""

    key: ClassVar[str] = "argmax"
    is_multiclass: ClassVar[bool] = True
    classes: list[int]

    def __post_init__(self) -> None:
        if not self.classes:
            raise ValueError(f"{self.key}: `classes` is empty, give the classes to compare.")

    def _scores(self, probabilities: torch.Tensor) -> torch.Tensor:
        return probabilities[:, self.classes]

    def compute(self, probabilities: torch.Tensor) -> torch.Tensor:
        best = torch.argmax(self._scores(probabilities), dim=1)
        return torch.tensor(self.classes, dtype=probabilities.dtype)[best]


@dataclass
class PriorFreeArgmax(Argmax):
    """The label index of the largest p_k / Y_k of `classes`, with Y_k the MC weight sum of class k.

    For a physical posterior p_k ~ Y_k f_k(x), this is the class of the largest density f_k(x): every class is
    equally likely before the event is seen.
    """

    key: ClassVar[str] = "prior_free_argmax"
    class_priors: list[float]

    def __post_init__(self) -> None:
        super().__post_init__()

        for prior in self.class_priors:
            if not np.isfinite(prior) or prior <= 0.0:
                raise ValueError(
                    f"{self.key}: the MC weight sums of the classes {self.classes} are {self.class_priors}, each must "
                    "be finite and positive to divide by it."
                )

    def _scores(self, probabilities: torch.Tensor) -> torch.Tensor:
        priors = torch.tensor(self.class_priors, dtype=probabilities.dtype)
        return probabilities[:, self.classes] / priors


@dataclass
class EventCountsArgmax(Argmax):
    """The label index of the largest p_k / Z_k of `classes`, with Z_k = E[W | k] the mean MC event weight of class k.

    For a physical posterior p_k ~ Y_k f_k(x) = N_k Z_k f_k(x), this weights every class by its number of MC events
    N_k instead of its yield Y_k.
    """

    key: ClassVar[str] = "event_counts_argmax"
    class_means: list[float]

    def __post_init__(self) -> None:
        super().__post_init__()

        for mean in self.class_means:
            if not np.isfinite(mean) or mean <= 0.0:
                raise ValueError(
                    f"{self.key}: the mean MC weights of the classes {self.classes} are {self.class_means}, each must "
                    "be finite and positive to divide by it."
                )

    def _scores(self, probabilities: torch.Tensor) -> torch.Tensor:
        means = torch.tensor(self.class_means, dtype=probabilities.dtype)
        return probabilities[:, self.classes] / means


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
        # the mean MC event weight of each class, E[W | k], when the stage gives one (`mean_w`)
        self.mc_class_means: dict[int, float] = {}

        if mc_class_weights is not None:
            self._setup_weights(mc_class_weights, stage)

    def _setup_weights(self, mc_class_weights: dict[str, dict[str, Any]], stage: str | None) -> None:
        if stage is not None:
            stage_weights = mc_class_weights[stage]
            sum_w = stage_weights["sum_w"]
            self.mc_class_weights = {int(label): weight for label, weight in sum_w.items()}

            # means do not add up over stages, so only a single stage gives them
            mean_w = stage_weights.get("mean_w", None) or {}
            self.mc_class_means = {int(label): mean for label, mean in mean_w.items()}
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

    def has_means(self) -> bool:
        return len(self.mc_class_means) > 0

    def get_means(self, label_indices: list[int]) -> list[float]:
        missing = [idx for idx in label_indices if idx not in self.mc_class_means]
        if missing:
            raise ValueError(f"Label indices {missing} have no mean MC weight (`mean_w`) in the MC class weights.")
        return [self.mc_class_means[idx] for idx in label_indices]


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
    classes: list[int] | None = None
    class_priors: list[float] | None = None
    class_means: list[float] | None = None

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
        Argmax.key: Argmax,
        PriorFreeArgmax.key: PriorFreeArgmax,
        EventCountsArgmax.key: EventCountsArgmax,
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

        classes: list[int] | None = None
        if config.classes is not None:
            if label_parser is None:
                raise ValueError(
                    f"Discriminant '{config.name}' uses classes but labels were not provided to MLScoreProcessor."
                )
            classes = label_parser.get_class_indices(config.classes)

        return _DiscriminantConfig(
            name=config.name,
            class_idx=class_idx,
            signal_classes=signal_classes,
            background_classes=background_classes,
            classes=classes,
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

        classes = config_kwargs.get("classes", None)
        if weights_parser is not None and classes is not None and config.class_priors is None:
            config_kwargs["class_priors"] = weights_parser.get_weights(classes)

        if weights_parser is not None and classes is not None and config.class_means is None:
            if weights_parser.has_means():
                config_kwargs["class_means"] = weights_parser.get_means(classes)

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
