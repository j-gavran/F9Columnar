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
    """Negate each element of the listed fields independently with probability `prob`."""

    fields: list[str]
    prob: float = 0.5


@dataclass
class BeamFlipSpec:
    """With per-event probability `prob`, negate all listed eta and phi fields together.

    The rotation by pi about a beam-transverse axis (eta -> -eta,
    phi -> -phi) exchanges the two proton beams, an exact symmetry of
    unpolarized pp collisions - hence the name. Like `phi_rotation`, this
    is applied globally.
    """

    eta_fields: list[str] | None = None
    phi_fields: list[str] | None = None
    prob: float = 0.5


@dataclass
class PtSmearingSpec:
    """Multiplicative pT smearing: per-element relative resolution: `sigma_rel = a / sqrt(pt + 1) + b`.

    Note
    ----
    The resolution formula assumes GeV. `unit_factor` multiplies the stored
    values into GeV for the sigma computation only.
    """

    fields: list[str]
    a: float = 0.05
    b: float = 0.01
    unit_factor: float = 1.0


@dataclass
class MetPropagationSpec:
    """Propagate per-object pT scale changes into the MET vector.

    MET is the negative vector sum of the visible transverse momenta, so a
    JER fluctuation on object `i` (scale `s_i`) shifts MET by
    `-(s_i - 1) * ptvec_i`. Without this, smeared events are kinematically
    inconsistent - jets move but MET does not respond, teaching the model
    that transverse balance is noise.
    """

    phi_field: str
    magnitude_field: str
    met_phi_field: str
    unit_factor: float = 1.0


@dataclass
class ScaleSmearingSpec:
    """Coherent 4-vector JER: one scale per object applied to ALL listed fields.

    The resolution `sigma_rel = a / sqrt(pt + 1) + b` is computed from the
    first field (the pT reference), a single scale `max(1 + noise, 0.1)` is
    drawn per object, and every listed field is multiplied by that same
    scale. Scaling `(pt, E)` together preserves the `E`/`pt` correlation, so
    the jet mass scales physically instead of being destroyed.

    All listed fields must share the reference field's jagged structure
    (same per-event counts) - true for `jet_pt` / `jet_e`.

    Note
    ----
    The resolution formula assumes GeV. `unit_factor` multiplies the stored
    values into GeV for the sigma computation only. Set `propagate_met`
    to keep the event kinematically consistent.
    """

    fields: list[str]
    a: float = 0.05
    b: float = 0.01
    unit_factor: float = 1.0
    propagate_met: MetPropagationSpec | None = None


@dataclass
class AngularSmearingSpec:
    """Additive Gaussian noise on listed angular fields with sigma `sigma * strength`."""

    fields: list[str]
    sigma: float = 0.005


@dataclass
class BinMigrationSpec:
    """Migrate categorical bins to an adjacent bin with per-element probability `prob`.

    For each element independently: with probability `prob * strength` a
    direction (+1 or -1, equal odds) is proposed. The move is applied only
    if both the current and the proposed value lie inside
    `[min_bin, max_bin]`. Everything else is left untouched, so sentinel
    values outside the window (e.g. -1 = untagged for a tagger quantile)
    can neither migrate nor be migrated into. Edge bins migrate at half the
    interior rate (only one valid direction) - the physical behaviour for
    quantile bins, where a downward fluctuation from the lowest bin stays
    in the lowest bin.
    """

    fields: list[str]
    prob: float
    min_bin: int
    max_bin: int


@dataclass
class VectorSmearingSpec:
    """Isotropic Gaussian smearing of a transverse vector stored as (magnitude, phi).

    Independent `N(0, sigma * strength)` noise is added to the x and y
    components and the result is converted back to (magnitude, phi). This is
    the physically right model for MET: the soft-term noise is isotropic in
    the transverse plane, so the relative magnitude smear falls off as
    `sigma / |v|` and the direction smear is ~ `sigma / |v|` rad, and the two
    are coherently correlated instead of drawn separately. The output phi is
    exactly wrapped into [-pi, pi] by `arctan2`.
    """

    magnitude_field: str
    phi_field: str
    sigma: float


@dataclass
class ModalityAugmentationSpec:
    """All augmentations configured for a single modality."""

    constituent_dropout: ConstituentDropoutSpec | None = None
    phi_rotation: PhiRotationSpec | None = None
    flip_sign: FlipSignSpec | None = None
    beam_flip: BeamFlipSpec | None = None
    pt_smearing: PtSmearingSpec | None = None
    scale_smearing: ScaleSmearingSpec | None = None
    angular_smearing: AngularSmearingSpec | None = None
    vector_smearing: VectorSmearingSpec | None = None
    bin_migration: BinMigrationSpec | None = None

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
            elif k == "beam_flip":
                spec.beam_flip = BeamFlipSpec(**v)
            elif k == "pt_smearing":
                spec.pt_smearing = PtSmearingSpec(**v)
            elif k == "scale_smearing":
                v = dict(v)
                propagate_met = v.pop("propagate_met", None)
                spec.scale_smearing = ScaleSmearingSpec(**v)
                if propagate_met is not None:
                    spec.scale_smearing.propagate_met = MetPropagationSpec(**propagate_met)
            elif k == "angular_smearing":
                spec.angular_smearing = AngularSmearingSpec(**v)
            elif k == "vector_smearing":
                spec.vector_smearing = VectorSmearingSpec(**v)
            elif k == "bin_migration":
                spec.bin_migration = BinMigrationSpec(**v)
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
    RNG samples (noise per element or per object).

    `phi_rotation` and `beam_flip` are the exceptions: both are always
    applied globally with a single per-event draw shared across the union
    of the fields from every modality. Their underlying symmetries
    (azimuthal rotation, rotation by pi about a transverse axis) are only
    physically meaningful when the entire event transforms together.

    YAML schema for the upstream parser to convert into `ModalityAugmentationSpec`s::

        augmentations:
          <modality>:
            constituent_dropout: <float>          # scalar shorthand for p
            phi_rotation:     {fields: [...]}
            flip_sign:        {fields: [...], prob: <float>}
            beam_flip:        {eta_fields: [...], phi_fields: [...], prob: <float>}
            pt_smearing:      {fields: [...], a: <float>, b: <float>, unit_factor: <float>}
            scale_smearing:   {fields: [pt, e], a: <float>, b: <float>, unit_factor: <float>,
                               propagate_met: {phi_field: <str>, magnitude_field: <str>,
                                               met_phi_field: <str>, unit_factor: <float>}}
            angular_smearing: {fields: [...], sigma: <float>}
            vector_smearing:  {magnitude_field: <str>, phi_field: <str>, sigma: <float>}
            bin_migration:    {fields: [...], prob: <float>, min_bin: <int>, max_bin: <int>}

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
        self._global_beam_flip_spec = self._build_global_beam_flip_spec(per_modality_specs)
        self._worker_id_seeded: int | None = None

    def _maybe_reseed_for_worker(self) -> None:
        import torch.utils.data as torch_data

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

    @staticmethod
    def _build_global_beam_flip_spec(
        per_modality_specs: Mapping[str, ModalityAugmentationSpec],
    ) -> BeamFlipSpec | None:
        seen: set[str] = set()
        eta_ordered: list[str] = []
        phi_ordered: list[str] = []
        probs: set[float] = set()
        for spec in per_modality_specs.values():
            if spec.beam_flip is None:
                continue

            probs.add(spec.beam_flip.prob)
            for f in spec.beam_flip.eta_fields or []:
                if f not in seen:
                    seen.add(f)
                    eta_ordered.append(f)
            for f in spec.beam_flip.phi_fields or []:
                if f not in seen:
                    seen.add(f)
                    phi_ordered.append(f)

        if not seen:
            return None

        if len(probs) > 1:
            raise ValueError(
                f"beam_flip is applied globally (one per-event decision across all modalities), "
                f"so every modality must declare the same `prob` - got {sorted(probs)}."
            )

        return BeamFlipSpec(eta_fields=eta_ordered, phi_fields=phi_ordered, prob=probs.pop())

    def __call__(self, arrays: ak.Array) -> ak.Array:
        if len(arrays) == 0:
            return arrays

        self._maybe_reseed_for_worker()

        # phi_rotation and beam_flip run once per event across the union of
        # all listed fields so cross-modal correlations are preserved
        if self._global_phi_spec is not None:
            arrays = self._apply_phi_rotation(arrays, self._global_phi_spec)
        if self._global_beam_flip_spec is not None and self._global_beam_flip_spec.prob > 0:
            arrays = self._apply_beam_flip(arrays, self._global_beam_flip_spec)

        for modality, spec in self.per_modality_specs.items():
            if spec.flip_sign is not None and spec.flip_sign.prob > 0:
                arrays = self._apply_flip_sign(arrays, spec.flip_sign)
            if spec.pt_smearing is not None:
                arrays = self._apply_pt_smearing(arrays, spec.pt_smearing)
            if spec.scale_smearing is not None:
                arrays = self._apply_scale_smearing(arrays, spec.scale_smearing)
            if spec.angular_smearing is not None:
                arrays = self._apply_angular_smearing(arrays, spec.angular_smearing)
            if spec.vector_smearing is not None:
                arrays = self._apply_vector_smearing(arrays, spec.vector_smearing)
            if spec.bin_migration is not None and spec.bin_migration.prob * self.strength > 0:
                arrays = self._apply_bin_migration(arrays, spec.bin_migration)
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

    def _apply_beam_flip(self, arrays: ak.Array, spec: BeamFlipSpec) -> ak.Array:
        present = [f for f in (spec.eta_fields or []) + (spec.phi_fields or []) if f in arrays.fields]
        if not present:
            return arrays

        flip = self.rng.random(len(arrays)) < spec.prob
        if not flip.any():
            return arrays

        for f in present:
            x = arrays[f]
            if x.ndim == 1:
                flat = ak.to_numpy(x)
                arrays[f] = ak.Array(np.where(flip, -flat, flat).astype(flat.dtype, copy=False))
            else:
                counts = ak.to_numpy(ak.num(x, axis=1)).astype(np.int64)
                flat = ak.to_numpy(ak.flatten(x, axis=1))
                mask = np.repeat(flip, counts)
                arrays[f] = ak.unflatten(np.where(mask, -flat, flat).astype(flat.dtype, copy=False), counts)

        return arrays

    def _flip_elements(self, flat: np.ndarray, prob: float) -> np.ndarray:
        mask = self.rng.random(flat.shape) < prob
        return np.where(mask, -flat, flat).astype(flat.dtype, copy=False)

    def _apply_flip_sign(self, arrays: ak.Array, spec: FlipSignSpec) -> ak.Array:
        for f in spec.fields:
            if f not in arrays.fields:
                continue

            arrays[f] = self._jagged_or_flat_op(arrays[f], self._flip_elements, spec.prob)

        return arrays

    def _smear_pt(self, flat: np.ndarray, a: float, b: float, unit_factor: float) -> np.ndarray:
        pt = flat * unit_factor
        sigma_rel = (a / np.sqrt(np.fmax(pt + 1.0, 1.0)) + b) * self.strength
        noise = self.rng.standard_normal(flat.shape).astype(flat.dtype) * sigma_rel
        scale = np.maximum(1.0 + noise, 0.1)
        return (flat * scale).astype(flat.dtype, copy=False)

    def _apply_pt_smearing(self, arrays: ak.Array, spec: PtSmearingSpec) -> ak.Array:
        for f in spec.fields:
            if f not in arrays.fields:
                continue

            arrays[f] = self._jagged_or_flat_op(arrays[f], self._smear_pt, spec.a, spec.b, spec.unit_factor)

        return arrays

    def _apply_scale_smearing(self, arrays: ak.Array, spec: ScaleSmearingSpec) -> ak.Array:
        present = [f for f in spec.fields if f in arrays.fields]
        if not present:
            return arrays

        # resolution + the single shared scale are derived from the FIRST field (pT)
        ref = arrays[present[0]]
        if ref.ndim == 1:
            pt_flat = ak.to_numpy(ref)
            counts = None
        else:
            pt_flat = ak.to_numpy(ak.flatten(ref, axis=1))
            counts = ak.to_numpy(ak.num(ref, axis=1)).astype(np.int64)

        pt_ref = pt_flat * spec.unit_factor
        sigma_rel = (spec.a / np.sqrt(np.fmax(pt_ref + 1.0, 1.0)) + spec.b) * self.strength
        noise = self.rng.standard_normal(pt_flat.shape).astype(pt_flat.dtype) * sigma_rel
        scale = np.maximum(1.0 + noise, 0.1).astype(pt_flat.dtype)

        for f in present:
            x = arrays[f]
            if x.ndim == 1:
                flat = ak.to_numpy(x)
                if flat.shape != scale.shape:
                    raise RuntimeError(f"scale_smearing field {f!r} shape {flat.shape} != reference {scale.shape}.")

                arrays[f] = ak.Array((flat * scale).astype(flat.dtype, copy=False))
            else:
                f_counts = ak.to_numpy(ak.num(x, axis=1)).astype(np.int64)
                if counts is None or not np.array_equal(f_counts, counts):
                    raise RuntimeError(
                        f"scale_smearing field {f!r} must share the reference field {present[0]!r} jagged structure."
                    )
                flat = ak.to_numpy(ak.flatten(x, axis=1))
                arrays[f] = ak.unflatten((flat * scale).astype(flat.dtype, copy=False), counts)

        if spec.propagate_met is not None:
            arrays = self._propagate_scale_to_met(arrays, spec.propagate_met, pt_flat, scale, counts, present[0])

        return arrays

    @staticmethod
    def _propagate_scale_to_met(
        arrays: ak.Array,
        pm: MetPropagationSpec,
        pt_flat: np.ndarray,
        scale: np.ndarray,
        counts: np.ndarray | None,
        ref_field: str,
    ) -> ak.Array:
        """Shift the MET vector by `-(scale - 1) * ptvec` summed per event.

        `pt_flat` / `scale` are the PRE-smear pT reference and the applied
        per-object scales from `_apply_scale_smearing`, so the delta is exact:
        the vector sum of (smeared objects + MET) equals the original one.
        """
        needed = (pm.phi_field, pm.magnitude_field, pm.met_phi_field)
        if any(f not in arrays.fields for f in needed):
            return arrays

        obj_phi = arrays[pm.phi_field]
        if counts is None:
            phi_flat = ak.to_numpy(obj_phi)
            if phi_flat.shape != pt_flat.shape:
                raise RuntimeError(f"propagate_met phi_field {pm.phi_field!r} shape != reference {ref_field!r}.")
        else:
            phi_counts = ak.to_numpy(ak.num(obj_phi, axis=1)).astype(np.int64)
            if not np.array_equal(phi_counts, counts):
                raise RuntimeError(
                    f"propagate_met phi_field {pm.phi_field!r} must share the reference field "
                    f"{ref_field!r} jagged structure."
                )
            phi_flat = ak.to_numpy(ak.flatten(obj_phi, axis=1))

        met = arrays[pm.magnitude_field]
        met_phi = arrays[pm.met_phi_field]
        if met.ndim != 1 or met_phi.ndim != 1:
            raise RuntimeError(
                f"propagate_met MET fields {pm.magnitude_field!r} / {pm.met_phi_field!r} must be flat event-level."
            )

        # per-object pT-vector change, converted into MET units
        delta = (scale - 1.0) * pt_flat * pm.unit_factor
        dx = delta * np.cos(phi_flat)
        dy = delta * np.sin(phi_flat)
        if counts is None:
            dx_event, dy_event = dx, dy
        else:
            dx_event = ak.to_numpy(ak.sum(ak.unflatten(dx, counts), axis=1))
            dy_event = ak.to_numpy(ak.sum(ak.unflatten(dy, counts), axis=1))

        met_flat = ak.to_numpy(met)
        met_phi_flat = ak.to_numpy(met_phi)
        mex = met_flat * np.cos(met_phi_flat) - dx_event
        mey = met_flat * np.sin(met_phi_flat) - dy_event
        arrays[pm.magnitude_field] = ak.Array(np.hypot(mex, mey).astype(met_flat.dtype, copy=False))
        arrays[pm.met_phi_field] = ak.Array(np.arctan2(mey, mex).astype(met_phi_flat.dtype, copy=False))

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

    def _apply_vector_smearing(self, arrays: ak.Array, spec: VectorSmearingSpec) -> ak.Array:
        sigma = spec.sigma * self.strength
        if sigma == 0 or spec.magnitude_field not in arrays.fields or spec.phi_field not in arrays.fields:
            return arrays

        mag = arrays[spec.magnitude_field]
        phi = arrays[spec.phi_field]
        if mag.ndim != phi.ndim:
            raise RuntimeError(
                f"vector_smearing fields {spec.magnitude_field!r} / {spec.phi_field!r} must share the same layout."
            )

        if mag.ndim == 1:
            mag_flat = ak.to_numpy(mag)
            phi_flat = ak.to_numpy(phi)
            counts = None
        else:
            counts = ak.to_numpy(ak.num(mag, axis=1)).astype(np.int64)
            phi_counts = ak.to_numpy(ak.num(phi, axis=1)).astype(np.int64)
            if not np.array_equal(counts, phi_counts):
                raise RuntimeError(
                    f"vector_smearing fields {spec.magnitude_field!r} / {spec.phi_field!r} must share "
                    "the same per-event counts."
                )
            mag_flat = ak.to_numpy(ak.flatten(mag, axis=1))
            phi_flat = ak.to_numpy(ak.flatten(phi, axis=1))

        vx = mag_flat * np.cos(phi_flat) + self.rng.standard_normal(mag_flat.shape).astype(mag_flat.dtype) * sigma
        vy = mag_flat * np.sin(phi_flat) + self.rng.standard_normal(mag_flat.shape).astype(mag_flat.dtype) * sigma
        new_mag = np.hypot(vx, vy).astype(mag_flat.dtype, copy=False)
        new_phi = np.arctan2(vy, vx).astype(phi_flat.dtype, copy=False)

        if counts is None:
            arrays[spec.magnitude_field] = ak.Array(new_mag)
            arrays[spec.phi_field] = ak.Array(new_phi)
        else:
            arrays[spec.magnitude_field] = ak.unflatten(new_mag, counts)
            arrays[spec.phi_field] = ak.unflatten(new_phi, counts)

        return arrays

    def _migrate_bins(self, flat: np.ndarray, prob: float, min_bin: int, max_bin: int) -> np.ndarray:
        p = prob * self.strength
        eligible = (flat >= min_bin) & (flat <= max_bin)
        attempt = (self.rng.random(flat.shape) < p) & eligible
        direction = np.where(self.rng.random(flat.shape) < 0.5, -1, 1).astype(flat.dtype)
        proposed = flat + direction
        valid = (proposed >= min_bin) & (proposed <= max_bin)
        return np.where(attempt & valid, proposed, flat).astype(flat.dtype, copy=False)

    def _apply_bin_migration(self, arrays: ak.Array, spec: BinMigrationSpec) -> ak.Array:
        for f in spec.fields:
            if f not in arrays.fields:
                continue

            arrays[f] = self._jagged_or_flat_op(arrays[f], self._migrate_bins, spec.prob, spec.min_bin, spec.max_bin)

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
