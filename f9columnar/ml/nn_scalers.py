from __future__ import annotations

from abc import abstractmethod
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from f9columnar.ml.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from f9columnar.utils.helpers import INVALID_CATEG_TOKEN

SUPPORTED_NN_SCALERS = {
    "standard",
    "log_standard",
    "asinh_standard",
    "minmax",
    "logit",
    "standard_logit",
    "categorical",
}

ModalityDict = dict[str, torch.Tensor]
BatchDict = dict[str, ModalityDict]


class NNFeatureScaler(nn.Module):
    """Base class wrapping a fitted scaler in a torch nn.Module.

    Subclasses implement :meth:`forward` (dense tensor transform), :meth:`inverse`
    (inverse transform), and :meth:`_apply_by_indices` (transform a subset of
    columns by parameter index — used by the batch-dict helpers).
    """

    def __init__(self, scaler: NumericalFeatureScaler | CategoricalFeatureScaler, column_names: Sequence[str]) -> None:
        super().__init__()
        if not scaler.is_fitted:
            raise ValueError("Scaler must be fitted before wrapping in an nn.Module!")
        self.column_names: tuple[str, ...] = tuple(column_names)

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def _apply_by_indices(self, x: torch.Tensor, indices: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        """Apply the transform to `x` using only parameter rows at `indices`.

        `x` has shape `(..., len(indices))` with entries already laid out in
        the order given by `indices`. Returns a tensor of the same shape with
        the transform applied column-by-column.
        """
        pass

    @staticmethod
    def _inf_to_nan(x: torch.Tensor) -> torch.Tensor:
        """Replace +/-Inf with NaN so the offline NaN-only invalid-marker contract holds.

        No-op for non-floating tensors. NaN inputs are preserved.
        """
        if not x.is_floating_point():
            return x

        return torch.where(torch.isinf(x), torch.full_like(x, float("nan")), x)

    @staticmethod
    def _nan_to_zero(x: torch.Tensor) -> torch.Tensor:
        """Replace any non-finite (NaN, +/-Inf) value with 0 so the model never sees one.

        `NumericalFeatureScaler` masks NaNs during fit, so the scaling parameters
        are valid but the NaN slots survive the transform. Downstream layers
        cannot consume NaN/Inf, so we zero them out post-scaling. No-op for
        non-floating tensors since they can't represent NaN/Inf.
        """
        if not x.is_floating_point():
            return x

        return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    @torch.no_grad()
    def forward_batch(self, batch: ModalityDict) -> ModalityDict:
        """Return a new dict where columns in `self.column_names` are scaled in place."""
        return self._batch_transform(batch, inverse=False)

    @torch.no_grad()
    def inverse_batch(self, batch: ModalityDict) -> ModalityDict:
        """Return a new dict where columns in `self.column_names` are inverse-scaled."""
        return self._batch_transform(batch, inverse=True)

    def _batch_transform(self, batch: ModalityDict, inverse: bool) -> ModalityDict:
        out = dict(batch)

        present: list[tuple[int, str]] = [(i, n) for i, n in enumerate(self.column_names) if n in out]
        if not present:
            return out

        ref = out[present[0][1]]
        indices = torch.tensor([i for i, _ in present], dtype=torch.long, device=ref.device)
        stacked = torch.stack([out[n] for _, n in present], dim=-1)

        scaled = self._apply_by_indices(stacked, indices, inverse=inverse)

        for j, (_, name) in enumerate(present):
            out[name] = scaled[..., j]

        return out


class NNStandardScaler(NNFeatureScaler):
    """Wraps a fitted NumericalFeatureScaler with StandardScaler in a torch nn.Module.

    Registers mean and scale as non-trainable buffers so they move with
    the model across devices and are included in state_dict.

    Applies: X_scaled = (X - mean) / scale
    """

    mean: torch.Tensor
    scale: torch.Tensor

    def __init__(self, scaler: NumericalFeatureScaler, column_names: Sequence[str]) -> None:
        super().__init__(scaler, column_names)

        sklearn_scaler = scaler.scaler
        if not hasattr(sklearn_scaler, "mean_") or not hasattr(sklearn_scaler, "scale_"):
            raise ValueError("Underlying sklearn scaler does not have mean_/scale_ attributes (not a StandardScaler?).")

        self.register_buffer("mean", torch.tensor(sklearn_scaler.mean_, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(sklearn_scaler.scale_, dtype=torch.float32))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._inf_to_nan(x)
        return self._nan_to_zero((x - self.mean) / self.scale)

    @torch.no_grad()
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.mean

    def _apply_by_indices(self, x: torch.Tensor, indices: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        mean = self.mean[indices]
        scale = self.scale[indices]
        if inverse:
            return x * scale + mean

        x = self._inf_to_nan(x)
        return self._nan_to_zero((x - mean) / scale)


class NNLogStandardScaler(NNStandardScaler):
    """Wraps a fitted NumericalFeatureScaler with LogStandardScaler in a torch nn.Module.

    Applies: X_scaled = (ln(max(X, 1e-6)) - mean) / scale
    """

    @staticmethod
    def _log(x: torch.Tensor) -> torch.Tensor:
        # NaN and Inf stay invalid, whatever the clamp makes of them
        return torch.where(torch.isfinite(x), torch.log(x.clamp(min=1e-6)), float("nan"))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(self._log(x))

    @torch.no_grad()
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(super().inverse(x))

    def _apply_by_indices(self, x: torch.Tensor, indices: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        if inverse:
            return torch.exp(super()._apply_by_indices(x, indices, inverse=True))

        return super()._apply_by_indices(self._log(x), indices)


class NNAsinhStandardScaler(NNStandardScaler):
    """Wraps a fitted NumericalFeatureScaler with AsinhStandardScaler in a torch nn.Module.

    Applies: X_scaled = (asinh(X / asinh_scale) - mean) / scale
    """

    asinh_scale: torch.Tensor

    def __init__(self, scaler: NumericalFeatureScaler, column_names: Sequence[str]) -> None:
        super().__init__(scaler, column_names)

        # one number per column, also if the scaler has one for all
        asinh_scale = np.broadcast_to(scaler.scaler.asinh_scale, len(column_names))
        self.register_buffer("asinh_scale", torch.tensor(asinh_scale, dtype=torch.float32))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(torch.asinh(x / self.asinh_scale))

    @torch.no_grad()
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sinh(super().inverse(x)) * self.asinh_scale

    def _apply_by_indices(self, x: torch.Tensor, indices: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        asinh_scale = self.asinh_scale[indices]
        if inverse:
            return torch.sinh(super()._apply_by_indices(x, indices, inverse=True)) * asinh_scale

        return super()._apply_by_indices(torch.asinh(x / asinh_scale), indices)


class NNMinMaxScaler(NNFeatureScaler):
    """Wraps a fitted NumericalFeatureScaler with MinMaxScaler in a torch nn.Module.

    Registers the following as non-trainable buffers:
        - data_min: minimum value observed in the training data per feature.
        - data_range: (data_max - data_min) per feature, i.e. the span of the training data.
        - feature_min: desired lower bound of the output range (from sklearn's feature_range parameter).
        - feature_range: desired span of the output range (feature_max - feature_min).

    Applies: X_scaled = (X - data_min) / data_range * feature_range + feature_min
    """

    data_min: torch.Tensor
    data_range: torch.Tensor
    feature_min: torch.Tensor
    feature_range: torch.Tensor

    def __init__(self, scaler: NumericalFeatureScaler, column_names: Sequence[str]) -> None:
        super().__init__(scaler, column_names)

        sklearn_scaler = scaler.scaler
        if not hasattr(sklearn_scaler, "data_min_") or not hasattr(sklearn_scaler, "data_range_"):
            raise ValueError(
                "Underlying sklearn scaler does not have data_min_/data_range_ attributes (not a MinMaxScaler?)."
            )

        self.register_buffer("data_min", torch.tensor(sklearn_scaler.data_min_, dtype=torch.float32))
        self.register_buffer("data_range", torch.tensor(sklearn_scaler.data_range_, dtype=torch.float32))
        self.register_buffer("feature_min", torch.tensor(sklearn_scaler.feature_range[0], dtype=torch.float32))
        self.register_buffer(
            "feature_range",
            torch.tensor(sklearn_scaler.feature_range[1] - sklearn_scaler.feature_range[0], dtype=torch.float32),
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._inf_to_nan(x)
        return self._nan_to_zero((x - self.data_min) / self.data_range * self.feature_range + self.feature_min)

    @torch.no_grad()
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.feature_min) / self.feature_range * self.data_range + self.data_min

    def _apply_by_indices(self, x: torch.Tensor, indices: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        dmin = self.data_min[indices]
        drange = self.data_range[indices]

        if inverse:
            return (x - self.feature_min) / self.feature_range * drange + dmin

        x = self._inf_to_nan(x)
        return self._nan_to_zero((x - dmin) / drange * self.feature_range + self.feature_min)


class NNLogitScaler(NNFeatureScaler):
    """Wraps a fitted NumericalFeatureScaler with Pipeline(MinMaxScaler, LogitTransform) in a torch nn.Module.

    Applies: X_scaled = logit(clamp(minmax(X)))
        where minmax(X) = (X - data_min) / data_range, clamped to [0, 1]
        and   logit(x)  = log(x' / (1 - x'))  with x' = x * (1 - alpha) + 0.5 * alpha

    The clamp prevents float32 rounding from pushing MinMax output outside [0, 1],
    which would cause logit to produce NaN or extreme values.
    """

    data_min: torch.Tensor
    data_range: torch.Tensor

    def __init__(self, scaler: NumericalFeatureScaler, column_names: Sequence[str]) -> None:
        super().__init__(scaler, column_names)

        pipeline = scaler.scaler
        minmax_scaler = pipeline.named_steps["minmax"]
        logit_step = pipeline.named_steps["logit"]

        self.register_buffer("data_min", torch.tensor(minmax_scaler.data_min_, dtype=torch.float32))
        self.register_buffer("data_range", torch.tensor(minmax_scaler.data_range_, dtype=torch.float32))
        self.alpha = logit_step.alpha

    def _minmax_forward(
        self, x: torch.Tensor, data_min: torch.Tensor | None = None, data_range: torch.Tensor | None = None
    ) -> torch.Tensor:
        dmin = self.data_min if data_min is None else data_min
        drange = self.data_range if data_range is None else data_range
        return ((x - dmin) / drange).clamp(0.0, 1.0)

    def _minmax_inverse(
        self, x: torch.Tensor, data_min: torch.Tensor | None = None, data_range: torch.Tensor | None = None
    ) -> torch.Tensor:
        dmin = self.data_min if data_min is None else data_min
        drange = self.data_range if data_range is None else data_range
        return x * drange + dmin

    def _logit(self, x: torch.Tensor) -> torch.Tensor:
        x = x * (1 - self.alpha) + 0.5 * self.alpha
        return torch.log(x / (1 - x))

    def _logistic(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - 0.5 * self.alpha) / (1 - self.alpha)
        return 1 / (1 + torch.exp(-x))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._inf_to_nan(x)
        return self._nan_to_zero(self._logit(self._minmax_forward(x)))

    @torch.no_grad()
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return self._minmax_inverse(self._logistic(x))

    def _apply_by_indices(self, x: torch.Tensor, indices: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        dmin = self.data_min[indices]
        drange = self.data_range[indices]

        if inverse:
            return self._minmax_inverse(self._logistic(x), dmin, drange)

        x = self._inf_to_nan(x)
        return self._nan_to_zero(self._logit(self._minmax_forward(x, dmin, drange)))


class NNStandardLogitScaler(NNLogitScaler):
    """Wraps a fitted NumericalFeatureScaler with Pipeline(MinMaxScaler, LogitTransform, StandardScaler).

    Applies: X_scaled = standard(logit(clamp(minmax(X))))
    """

    mean: torch.Tensor
    scale: torch.Tensor

    def __init__(self, scaler: NumericalFeatureScaler, column_names: Sequence[str]) -> None:
        # bypass NNLogitScaler.__init__ since pipeline step names differ
        NNFeatureScaler.__init__(self, scaler, column_names)

        pipeline = scaler.scaler
        minmax_scaler = pipeline.named_steps["sigmoid transform"]
        logit_step = pipeline.named_steps["logit transform"]
        standard_scaler = pipeline.named_steps["normal transform"]

        self.register_buffer("data_min", torch.tensor(minmax_scaler.data_min_, dtype=torch.float32))
        self.register_buffer("data_range", torch.tensor(minmax_scaler.data_range_, dtype=torch.float32))
        self.alpha = logit_step.alpha
        self.register_buffer("mean", torch.tensor(standard_scaler.mean_, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(standard_scaler.scale_, dtype=torch.float32))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._inf_to_nan(x)
        return self._nan_to_zero((self._logit(self._minmax_forward(x)) - self.mean) / self.scale)

    @torch.no_grad()
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return self._minmax_inverse(self._logistic(x * self.scale + self.mean))

    def _apply_by_indices(self, x: torch.Tensor, indices: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        dmin = self.data_min[indices]
        drange = self.data_range[indices]
        mean = self.mean[indices]
        scale = self.scale[indices]

        if inverse:
            return self._minmax_inverse(self._logistic(x * scale + mean), dmin, drange)

        x = self._inf_to_nan(x)
        return self._nan_to_zero((self._logit(self._minmax_forward(x, dmin, drange)) - mean) / scale)


class NNCategoricalScaler(NNFeatureScaler):
    """Wraps a fitted CategoricalFeatureScaler in a torch nn.Module.

    For each column, stores the original category values as a buffer (category_keys).
    Forward maps original category values to sequential indices.
    Inverse maps indices back to original category values.
    Preserves invalid_categ_token (-2147483648) in both directions.

    Both look up all columns at once. A loop over them would read the column numbers back from the GPU.
    """

    invalid_categ_token: int = int(INVALID_CATEG_TOKEN)
    float_invalid_categ_token: float = float(INVALID_CATEG_TOKEN)

    category_keys: torch.Tensor
    n_categories: torch.Tensor

    def __init__(self, scaler: CategoricalFeatureScaler, column_names: Sequence[str]) -> None:
        super().__init__(scaler, column_names)

        n_columns = len(scaler.categories)
        max_cats = max(len(d) for d in scaler.categories)

        # category_keys[col, idx] = original float value for that index
        keys = torch.full((n_columns, max_cats), fill_value=float("nan"), dtype=torch.float32)
        n_cats = torch.zeros(n_columns, dtype=torch.long)

        for col, cat_dict in enumerate(scaler.categories):
            for orig_val, idx in cat_dict.items():
                keys[col, idx] = orig_val
            n_cats[col] = len(cat_dict)

        self.register_buffer("category_keys", keys)
        self.register_buffer("n_categories", n_cats)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map original category values to indices. Returns a long tensor."""
        all_idx = torch.arange(x.shape[-1], device=x.device)
        return self._apply_by_indices(x, all_idx, inverse=False)

    @torch.no_grad()
    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """Map indices back to original category values. Returns a float tensor."""
        all_idx = torch.arange(x.shape[-1], device=x.device)
        return self._apply_by_indices(x, all_idx, inverse=True)

    def _apply_by_indices(self, x: torch.Tensor, indices: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        if inverse:
            return self._inverse_by_indices(x, indices)

        return self._forward_by_indices(x, indices)

    def _forward_by_indices(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        matches = x.unsqueeze(-1) == self.category_keys[indices]  # (..., n_columns, n_categories)
        # the token matches no key, and a comparison with it would turn it into 0 for int8 and int16
        known = matches.any(dim=-1) & torch.isfinite(x)
        return torch.where(known, matches.to(torch.long).argmax(dim=-1), self.invalid_categ_token)

    def _inverse_by_indices(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        category = x.long()
        values = self.category_keys[indices, category.clamp(0, self.category_keys.shape[-1] - 1)]
        return torch.where(category != self.invalid_categ_token, values, self.float_invalid_categ_token)
