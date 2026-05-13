from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import awkward as ak
import numpy as np


@dataclass
class ConstituentDropoutSpec:
    """Drop each constituent of a jagged modality with probability `p`."""

    p: float


@dataclass
class PhiRotationSpec:
    """Rotate each listed phi field by a per-event delta in [-pi, pi]."""

    fields: list[str]


@dataclass
class FlipSignSpec:
    """With probability `prob`, negate every listed field."""

    fields: list[str]
    prob: float = 0.5


@dataclass
class PtSmearingSpec:
    """Multiplicative pT smearing: per-element relative resolution: `sigma_rel = a / sqrt(pt + 1) + b`."""

    fields: list[str]
    a: float = 0.05
    b: float = 0.01


@dataclass
class AngularSmearingSpec:
    """Additive Gaussian noise on listed angular fields with sigma `sigma * strength`."""

    fields: list[str]
    sigma: float = 0.005


@dataclass
class ModalityAugmentationSpec:
    """All augmentations configured for a single modality."""

    constituent_dropout: ConstituentDropoutSpec | None = None
    phi_rotation: PhiRotationSpec | None = None
    flip_sign: FlipSignSpec | None = None
    pt_smearing: PtSmearingSpec | None = None
    angular_smearing: AngularSmearingSpec | None = None

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> ModalityAugmentationSpec:
        """Build from a yaml-style mapping (see `AwkwardAugment.from_config` for the schema)."""
        spec = cls()
        for k, v in cfg.items():
            if k == "constituent_dropout":
                if isinstance(v, (int, float)):
                    spec.constituent_dropout = ConstituentDropoutSpec(p=float(v))
                else:
                    raise ValueError(f"Invalid constituent_dropout config {v!r} (expected scalar dropout probability).")
            elif k == "phi_rotation":
                spec.phi_rotation = PhiRotationSpec(**v)
            elif k == "flip_sign":
                spec.flip_sign = FlipSignSpec(**v)
            elif k == "pt_smearing":
                spec.pt_smearing = PtSmearingSpec(**v)
            elif k == "angular_smearing":
                spec.angular_smearing = AngularSmearingSpec(**v)
            else:
                raise ValueError(f"Unknown augmentation type {k!r}!")

        return spec


class AwkwardAugment:
    """Augmentations applied to `ak.Array`.

    Designed to run at the top of `AwkwardCollate.__call__` so each
    augmentation operates on the awkward record before any varlen / dense
    layout choices are made downstream.

    Augmentations are organised per-modality. Each modality declares which
    of the augmentations it participates in, and with what parameters.

    Most per-modality augmentations are independent: each draws its own
    RNG samples (flip decision, noise). For physically-correlated behaviour
    across modalities (e.g. a single global eta-flip decision that applies
    to jets, electrons, muons together), declare the same `prob` on every
    modality and accept that they will diverge per call, or pre-merge the
    field lists into one synthetic modality.

    `phi_rotation` is the exception: it is always applied globally with a
    single per-event `delta_phi` shared across the union of all
    `phi_rotation.fields` from every modality. Azimuthal symmetry is only
    physically meaningful when the entire event rotates together.

    YAML schema for the upstream parser to convert into `ModalityAugmentationSpec`s::

        augmentations:
          <modality>:
            constituent_dropout: <float>          # scalar shorthand for p
            phi_rotation:     {fields: [...]}
            flip_sign:        {fields: [...], prob: <float>}
            pt_smearing:      {fields: [...], a: <float>, b: <float>}
            angular_smearing: {fields: [...], sigma: <float>}

    Use `ModalityAugmentationSpec.from_dict` per modality to build the specs
    from the yaml mapping.

    Parameters
    ----------
    per_modality_specs : dict[str, ModalityAugmentationSpec]
        Per-modality augmentation specs.
    modality_fields : dict[str, list[str]]
        Maps each modality name to the list of fields belonging to it.
        Used by constituent dropout to determine which fields to filter.
        Typically the same dict the collate uses to group modalities.
    strength : float
        Multiplier on every stochastic strength.
    rng : np.random.Generator | None
        Optional NumPy generator for reproducible tests.
    """

    def __init__(
        self,
        per_modality_specs: dict[str, ModalityAugmentationSpec],
        modality_fields: dict[str, list[str]],
        strength: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.per_modality_specs = per_modality_specs
        self.modality_fields = modality_fields
        self.strength = strength
        self.rng = rng if rng is not None else np.random.default_rng()
        self._global_phi_spec = self._build_global_phi_spec(per_modality_specs)
        self._worker_id_seeded: int | None = None

    def _maybe_reseed_for_worker(self) -> None:
        try:
            import torch.utils.data as torch_data
        except ImportError:
            return None

        info = torch_data.get_worker_info()
        if info is None or info.id == self._worker_id_seeded:
            return None

        self.rng = np.random.default_rng(info.seed)
        self._worker_id_seeded = info.id
        return None

    @staticmethod
    def _build_global_phi_spec(
        per_modality_specs: Mapping[str, ModalityAugmentationSpec],
    ) -> PhiRotationSpec | None:
        seen: set[str] = set()
        ordered: list[str] = []
        for spec in per_modality_specs.values():
            if spec.phi_rotation is None:
                continue

            for f in spec.phi_rotation.fields:
                if f not in seen:
                    seen.add(f)
                    ordered.append(f)

        return PhiRotationSpec(fields=ordered) if ordered else None

    def __call__(self, arrays: ak.Array) -> ak.Array:
        if len(arrays) == 0:
            return arrays

        self._maybe_reseed_for_worker()

        # phi_rotation runs once per event across the union of all listed phi
        # fields so cross-modal dPhi correlations are preserved
        if self._global_phi_spec is not None:
            arrays = self._apply_phi_rotation(arrays, self._global_phi_spec)

        for modality, spec in self.per_modality_specs.items():
            if spec.flip_sign is not None and spec.flip_sign.prob > 0:
                arrays = self._apply_flip_sign(arrays, spec.flip_sign)
            if spec.pt_smearing is not None:
                arrays = self._apply_pt_smearing(arrays, spec.pt_smearing)
            if spec.angular_smearing is not None:
                arrays = self._apply_angular_smearing(arrays, spec.angular_smearing)
            if spec.constituent_dropout is not None and spec.constituent_dropout.p * self.strength > 0:
                arrays = self._apply_constituent_dropout(arrays, modality, spec.constituent_dropout)

        return arrays

    @staticmethod
    def _jagged_or_flat_op(field_arr: ak.Array, op: Callable[..., np.ndarray], *args: Any) -> ak.Array:
        """Apply an elementwise numpy `op` to an awkward field, preserving its shape.

        Parameters
        ----------
        field_arr : ak.Array
            The field to transform. Either flat (1D) or jagged (2D).
        op : Callable[..., np.ndarray]
            Elementwise op `(flat: np.ndarray, *args) -> np.ndarray`. Must return
            an array of the same length as the input flat slice.
        *args : Any
            Extra positional args forwarded to `op` (e.g. smearing coefficients).

        Returns
        -------
        ak.Array
            Transformed field with the same layout (flat or jagged) as the input.
        """
        if field_arr.ndim == 1:
            return ak.Array(op(ak.to_numpy(field_arr), *args))

        flat = ak.to_numpy(ak.flatten(field_arr, axis=1))
        counts = ak.to_numpy(ak.num(field_arr, axis=1)).astype(np.int64)

        return ak.unflatten(op(flat, *args), counts)

    def _apply_phi_rotation(self, arrays: ak.Array, spec: PhiRotationSpec) -> ak.Array:
        present = [f for f in spec.fields if f in arrays.fields]
        if not present:
            return arrays

        delta_phi = self.rng.uniform(-math.pi, math.pi, size=len(arrays))
        for f in present:
            x = arrays[f]
            dtype = self._ak_primitive_dtype(x)
            dp = delta_phi.astype(dtype)
            zero = dtype.type(0.0)
            two_pi = dtype.type(2 * math.pi)
            pi = dtype.type(math.pi)
            finite = np.isfinite(x)
            safe = ak.where(finite, x, zero)
            rotated = (safe + dp) % two_pi - pi
            arrays[f] = ak.values_astype(ak.where(finite, rotated, x), dtype)

        return arrays

    @staticmethod
    def _ak_primitive_dtype(x: ak.Array) -> np.dtype:
        if x.ndim == 1:
            return ak.to_numpy(x).dtype
        return ak.to_numpy(ak.flatten(x, axis=1)).dtype

    def _apply_flip_sign(self, arrays: ak.Array, spec: FlipSignSpec) -> ak.Array:
        if self.rng.random() >= spec.prob:
            return arrays

        for f in spec.fields:
            if f in arrays.fields:
                arrays[f] = -arrays[f]

        return arrays

    def _smear_pt(self, flat: np.ndarray, a: float, b: float) -> np.ndarray:
        sigma_rel = (a / np.sqrt(np.fmax(flat + 1.0, 1.0)) + b) * self.strength
        noise = self.rng.standard_normal(flat.shape).astype(flat.dtype) * sigma_rel
        scale = np.maximum(1.0 + noise, 0.1)
        return (flat * scale).astype(flat.dtype, copy=False)

    def _apply_pt_smearing(self, arrays: ak.Array, spec: PtSmearingSpec) -> ak.Array:
        for f in spec.fields:
            if f not in arrays.fields:
                continue

            arrays[f] = self._jagged_or_flat_op(arrays[f], self._smear_pt, spec.a, spec.b)

        return arrays

    def _add_normal(self, flat: np.ndarray, sigma: float) -> np.ndarray:
        noise = self.rng.standard_normal(flat.shape).astype(flat.dtype) * sigma
        return (flat + noise).astype(flat.dtype, copy=False)

    def _apply_angular_smearing(self, arrays: ak.Array, spec: AngularSmearingSpec) -> ak.Array:
        sigma = spec.sigma * self.strength
        if sigma == 0:
            return arrays

        for f in spec.fields:
            if f not in arrays.fields:
                continue

            arrays[f] = self._jagged_or_flat_op(arrays[f], self._add_normal, sigma)

        return arrays

    def _apply_constituent_dropout(self, arrays: ak.Array, modality: str, spec: ConstituentDropoutSpec) -> ak.Array:
        p = spec.p * self.strength

        if modality not in self.modality_fields:
            raise RuntimeError(
                f"constituent_dropout requested for modality {modality!r} but no field list "
                f"was provided in `modality_fields` (known: {sorted(self.modality_fields)})."
            )

        fields = [f for f in self.modality_fields[modality] if f in arrays.fields]
        if not fields:
            return arrays

        ref = next((f for f in fields if arrays[f].ndim > 1), None)
        if ref is None:
            return arrays

        counts = ak.to_numpy(ak.num(arrays[ref], axis=1)).astype(np.int64)
        total = int(counts.sum())
        if total == 0:
            return arrays

        keep_flat = self.rng.random(total) > p
        keep_jagged = ak.unflatten(keep_flat, counts)

        for f in fields:
            if arrays[f].ndim > 1:
                arrays[f] = arrays[f][keep_jagged]

        return arrays
