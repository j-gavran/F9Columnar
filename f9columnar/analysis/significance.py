import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

SignificanceType = Literal["SsqrtB", "SsqrtSB", "Log"]
SignificancePlotType = Literal["Significance", "IntegratedSignificance"]

_VALID_SIG_TYPES: frozenset[str] = frozenset(("SsqrtB", "SsqrtSB", "Log"))
_VALID_PLOT_TYPES: frozenset[str] = frozenset(("Significance", "IntegratedSignificance"))


@dataclass
class SignificanceResult:
    """Output of :meth:`Significance.compute`.

    Attributes
    ----------
    values
        Per-bin significance, same length as `signal`.
    max_value
        Largest finite, non-NaN entry in `values`. `-inf` if no such
        entry exists.
    total_significance
        sqrt(sum of squared per-bin significances). Only set when
        `plot_type` is `"Significance"`; otherwise `None`.
    """

    values: NDArray[np.float64]
    max_value: float
    total_significance: float | None


def _to_array(h: ArrayLike) -> NDArray[np.float64]:
    """Coerce input to a 1D float64 array. Accepts numpy arrays, lists, or
    objects with a `values()` method (e.g. `hist.Hist`)."""
    if hasattr(h, "values") and callable(h.values):
        h = h.values()

    arr = np.asarray(h, dtype=np.float64)

    if arr.ndim != 1:
        raise ValueError(f"Expected 1D input, got shape {arr.shape}")

    return arr


class Significance:
    """Compute per-bin or integrated significance from signal and background.

    Implementation from: https://gitlab.cern.ch/TNAnalysisProject/TNAnalysis/-/blob/main/src/plot/Significance.cxx

    Parameters
    ----------
    significance_type
        Per-bin formula. One of `"SsqrtB"`, `"SsqrtSB"`, `"Log"`.
    plot_type
        Aggregation across bins. One of `"Significance"` (per-bin) or
        `"IntegratedSignificance"` (cumulative).
    symmetric
        Only used with `plot_type="IntegratedSignificance"`. When `True`,
        integrate the bins symmetrically from both ends inwards.
    reverse
        Only used with `plot_type="IntegratedSignificance"` and when
        `symmetric` is `False`. When `True`, integrate from bin 1 up to
        bin `i` (cumulative from the left). When `False`, integrate from
        bin `i` up to bin `N` (cumulative from the right).
    """

    def __init__(
        self,
        significance_type: SignificanceType = "SsqrtB",
        plot_type: SignificancePlotType = "Significance",
        *,
        symmetric: bool = False,
        reverse: bool = False,
    ) -> None:
        if significance_type not in _VALID_SIG_TYPES:
            raise ValueError(
                f"Unknown significance_type {significance_type!r}; expected one of {sorted(_VALID_SIG_TYPES)}"
            )
        if plot_type not in _VALID_PLOT_TYPES:
            raise ValueError(f"Unknown plot_type {plot_type!r}; expected one of {sorted(_VALID_PLOT_TYPES)}")

        self.significance_type: SignificanceType = significance_type
        self.plot_type: SignificancePlotType = plot_type
        self.symmetric = symmetric
        self.reverse = reverse

    @staticmethod
    def compute_bin_significance(
        significance_type: SignificanceType,
        sum_sig: float,
        sum_bkg: float,
    ) -> float:
        """Per-bin significance for a single (signal, background) yield pair.

        Negative inputs are clamped to zero, matching the C++ implementation.
        """
        sum_sig = sum_sig if sum_sig > 0 else 0.0
        sum_bkg = sum_bkg if sum_bkg > 0 else 0.0

        if significance_type == "SsqrtB":
            return sum_sig / math.sqrt(sum_bkg) if sum_bkg > 0 else 0.0

        if significance_type == "SsqrtSB":
            denom = sum_sig + sum_bkg
            if denom == 0.0:
                # C++ returns 0/0 = NaN here; preserve that.
                return math.nan

            return sum_sig / math.sqrt(denom)

        if significance_type == "Log":
            if sum_bkg <= 0:
                return 0.0

            # The argument is mathematically >= 0, but floating-point rounding can make
            # it a tiny negative (~ -1e-12) when sum_sig << sum_bkg; clamp to avoid a
            # ValueError from math.sqrt.
            return math.sqrt(max(0.0, 2.0 * (((sum_sig + sum_bkg) * math.log((sum_sig / sum_bkg) + 1.0)) - sum_sig)))

        raise ValueError(f"Unknown significance_type: {significance_type!r}")

    def compute(self, signal: ArrayLike, background: ArrayLike) -> SignificanceResult:
        """Compute the significance histogram for the configured mode."""
        sig = _to_array(signal)
        bkg = _to_array(background)

        if sig.shape != bkg.shape:
            raise ValueError(f"Signal and background must have the same shape; got {sig.shape} vs {bkg.shape}")

        if self.plot_type == "IntegratedSignificance":
            values, max_value = self._integrated(sig, bkg)
            return SignificanceResult(values=values, max_value=max_value, total_significance=None)

        return self._per_bin(sig, bkg)

    def _per_bin(
        self,
        sig: NDArray[np.float64],
        bkg: NDArray[np.float64],
    ) -> SignificanceResult:
        n = sig.size
        out = np.zeros(n, dtype=np.float64)
        max_value = -math.inf
        total_sq = 0.0

        for i in range(n):
            value = self.compute_bin_significance(self.significance_type, float(sig[i]), float(bkg[i]))
            total_sq += value * value
            out[i] = value
            max_value = _update_max(max_value, value)

        return SignificanceResult(
            values=out,
            max_value=max_value,
            total_significance=math.sqrt(total_sq),
        )

    def _integrated(
        self,
        sig: NDArray[np.float64],
        bkg: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], float]:
        n = sig.size
        out = np.zeros(n, dtype=np.float64)
        max_value = -math.inf

        if self.symmetric:
            # C++: for i in 1..nbins/2, sum bins [i, nbins-i+1]
            # 0-based: for i in 0..n//2-1, sum bins [i, n-i-1] inclusive
            for i in range(n // 2):
                sum_sig = float(sig[i : n - i].sum())
                sum_bkg = float(bkg[i : n - i].sum())
                value = self.compute_bin_significance(self.significance_type, sum_sig, sum_bkg)
                out[i] = value
                out[n - i - 1] = value
                max_value = _update_max(max_value, value)
        elif self.reverse:
            # C++: for i in nbins..1, sum bins [1, i]
            # 0-based: for i in n-1..0, sum bins [0, i] inclusive
            for i in range(n - 1, -1, -1):
                sum_sig = float(sig[: i + 1].sum())
                sum_bkg = float(bkg[: i + 1].sum())
                value = self.compute_bin_significance(self.significance_type, sum_sig, sum_bkg)
                out[i] = value
                max_value = _update_max(max_value, value)
        else:
            # C++: for i in 1..nbins, sum bins [i, nbins]
            # 0-based: for i in 0..n-1, sum bins [i, n-1] inclusive
            for i in range(n):
                sum_sig = float(sig[i:].sum())
                sum_bkg = float(bkg[i:].sum())
                value = self.compute_bin_significance(self.significance_type, sum_sig, sum_bkg)
                out[i] = value
                max_value = _update_max(max_value, value)

        return out, max_value


def _update_max(current: float, value: float) -> float:
    """Mirror C++ `if (!isinf(value)) *max = std::max(*max, value)`.

    C++ `std::max(prev, nan)` returns `prev` since `prev < nan` is
    false, so NaN values also leave the max unchanged.
    """
    if math.isinf(value) or math.isnan(value):
        return current
    return value if value > current else current
