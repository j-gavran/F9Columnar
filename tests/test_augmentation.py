from __future__ import annotations

import math
from typing import Any

import awkward as ak
import numpy as np
import pytest
from f9columnar.ml.augmentation import (
    AngularSmearingSpec,
    AwkwardAugment,
    ConstituentDropoutSpec,
    FlipSignSpec,
    ModalityAugmentationSpec,
    PhiRotationSpec,
    PtSmearingSpec,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture()
def arrays() -> ak.Array:
    """Awkward record with jet (jagged), el (jagged), and event-level (flat) fields."""
    return ak.Array(
        {
            # jet: 4 events with 3, 1, 0, 2 jets
            "jet_pt": [[50.0, 30.0, 20.0], [120.0], [], [25.0, 15.0]],
            "jet_eta": [[0.5, -1.2, 2.0], [0.0], [], [2.4, -0.8]],
            "jet_phi": [[0.5, -1.2, 2.0], [0.0], [], [2.4, -0.8]],
            # el: 4 events with 0, 2, 1, 0 electrons
            "el_pt": [[], [40.0, 20.0], [60.0], []],
            "el_eta": [[], [-1.5, 0.7], [0.3], []],
            "el_phi": [[], [-1.0, 1.0], [2.5], []],
            # event-level scalars (flat)
            "metphi": [0.5, -1.0, 2.0, -2.5],
            "meteta": [0.1, 0.2, 0.3, 0.4],
            "met": [40.0, 80.0, 30.0, 20.0],
            "mbb": [123.0, 100.0, 50.0, 200.0],
            "eventNumber": [1, 2, 3, 4],
        }
    )


@pytest.fixture()
def example_modality_fields() -> dict[str, list[str]]:
    """Mirrors the `jagged_modalities` block users define alongside `augmentations`."""
    return {
        "jet": ["jet_pt", "jet_eta", "jet_phi"],
        "el": ["el_pt", "el_eta", "el_phi"],
        "mu": ["mu_pt", "mu_eta", "mu_phi"],
        "events": ["met", "metphi", "meteta", "mbb"],
    }


@pytest.fixture()
def example_yaml_config() -> dict[str, dict]:
    """The schema users write in yaml — also the canonical from_config input."""
    return {
        "jet": {
            "constituent_dropout": 0.1,
            "phi_rotation": {"fields": ["jet_phi"]},
            "flip_sign": {"fields": ["jet_eta"], "prob": 0.5},
            "pt_smearing": {"fields": ["jet_pt"], "a": 0.05, "b": 0.01},
            "angular_smearing": {"fields": ["jet_eta", "jet_phi"], "sigma": 0.01},
        },
        "el": {
            "constituent_dropout": 0.1,
            "phi_rotation": {"fields": ["el_phi"]},
            "flip_sign": {"fields": ["el_eta"], "prob": 0.5},
            "pt_smearing": {"fields": ["el_pt"], "a": 0.05, "b": 0.01},
            "angular_smearing": {"fields": ["el_eta", "el_phi"], "sigma": 0.01},
        },
        "events": {
            "pt_smearing": {"fields": ["met"], "a": 0.05, "b": 0.01},
            "angular_smearing": {"fields": ["metphi"], "sigma": 0.01},
        },
    }


def _all_phi_in_range(arrs: ak.Array, name: str) -> bool:
    flat = ak.to_numpy(ak.flatten(arrs[name], axis=None))
    return bool(np.all((flat >= -math.pi) & (flat < math.pi)))


def _aug_from_yaml(
    config: dict[str, dict],
    modality_fields: dict[str, list[str]] | None = None,
    **kwargs: Any,
) -> AwkwardAugment:
    """Mimic the upstream parser: yaml-style dict -> built specs -> AwkwardAugment."""
    per_modality = {m: ModalityAugmentationSpec.from_dict(c) for m, c in config.items()}
    return AwkwardAugment(
        per_modality_specs=per_modality,
        modality_fields=modality_fields if modality_fields is not None else {},
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Spec parsing (from_config)
# ---------------------------------------------------------------------------


class TestFromConfig:
    def test_full_yaml_schema_parses(self, example_yaml_config: dict[str, dict]) -> None:
        aug = _aug_from_yaml(example_yaml_config)

        assert set(aug.per_modality_specs.keys()) == {"jet", "el", "events"}

        jet = aug.per_modality_specs["jet"]
        assert isinstance(jet.constituent_dropout, ConstituentDropoutSpec)
        assert jet.constituent_dropout.p == 0.1
        assert isinstance(jet.phi_rotation, PhiRotationSpec)
        assert jet.phi_rotation.fields == ["jet_phi"]
        assert isinstance(jet.flip_sign, FlipSignSpec)
        assert jet.flip_sign.prob == 0.5
        assert isinstance(jet.pt_smearing, PtSmearingSpec)
        assert (jet.pt_smearing.a, jet.pt_smearing.b) == (0.05, 0.01)
        assert isinstance(jet.angular_smearing, AngularSmearingSpec)
        assert jet.angular_smearing.sigma == 0.01

        # `events` modality is allowed to declare only flat-field augmentations
        events = aug.per_modality_specs["events"]
        assert events.constituent_dropout is None
        assert events.pt_smearing is not None
        assert events.angular_smearing is not None

    def test_constituent_dropout_scalar_shorthand(self) -> None:
        spec = ModalityAugmentationSpec.from_dict({"constituent_dropout": 0.25})
        assert spec.constituent_dropout == ConstituentDropoutSpec(p=0.25)

    def test_constituent_dropout_dict_form_rejected(self) -> None:
        with pytest.raises(ValueError, match="Invalid constituent_dropout config"):
            ModalityAugmentationSpec.from_dict({"constituent_dropout": {"p": 0.3}})

    def test_unknown_augmentation_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown augmentation type 'foo'"):
            ModalityAugmentationSpec.from_dict({"foo": 1.0})

    def test_empty_modality_spec(self) -> None:
        spec = ModalityAugmentationSpec.from_dict({})
        assert all(
            getattr(spec, n) is None
            for n in ("constituent_dropout", "phi_rotation", "flip_sign", "pt_smearing", "angular_smearing")
        )

    def test_strength_and_rng_threaded_through(self) -> None:
        rng = np.random.default_rng(123)
        aug = _aug_from_yaml({"jet": {}}, strength=0.5, rng=rng)
        assert aug.strength == 0.5
        assert aug.rng is rng

    def test_modality_fields_threaded_through(
        self, example_yaml_config: dict[str, dict], example_modality_fields: dict[str, list[str]]
    ) -> None:
        aug = _aug_from_yaml(example_yaml_config, modality_fields=example_modality_fields)
        assert aug.modality_fields == example_modality_fields


# ---------------------------------------------------------------------------
# Pipeline-level
# ---------------------------------------------------------------------------


class TestPipeline:
    def test_empty_input_is_noop(
        self, example_yaml_config: dict[str, dict], example_modality_fields: dict[str, list[str]]
    ) -> None:
        empty = ak.Array({"jet_pt": [], "jet_phi": [], "metphi": [], "met": []})
        aug = _aug_from_yaml(example_yaml_config, modality_fields=example_modality_fields, rng=np.random.default_rng(0))
        out = aug(empty)
        assert len(out) == 0

    def test_full_pipeline_preserves_fields_and_event_count(
        self,
        arrays: ak.Array,
        example_yaml_config: dict[str, dict],
        example_modality_fields: dict[str, list[str]],
        rng: np.random.Generator,
    ) -> None:
        original_fields = set(arrays.fields)
        original_n = len(arrays)
        aug = _aug_from_yaml(example_yaml_config, modality_fields=example_modality_fields, rng=rng)
        out = aug(arrays)
        assert set(out.fields) == original_fields
        assert len(out) == original_n


# ---------------------------------------------------------------------------
# Phi rotation (per-modality, jagged + flat fields)
# ---------------------------------------------------------------------------


class TestPhiRotation:
    def test_only_listed_fields_are_rotated(self, arrays: ak.Array, rng: np.random.Generator) -> None:
        original_jet = ak.to_list(arrays["jet_phi"])
        original_el = ak.to_list(arrays["el_phi"])
        original_metphi = ak.to_list(arrays["metphi"])

        aug = AwkwardAugment(
            per_modality_specs={"jet": ModalityAugmentationSpec(phi_rotation=PhiRotationSpec(fields=["jet_phi"]))},
            modality_fields={},
            rng=rng,
        )
        out = aug(arrays)
        assert ak.to_list(out["jet_phi"]) != original_jet
        assert ak.to_list(out["el_phi"]) == original_el
        assert ak.to_list(out["metphi"]) == original_metphi

    def test_works_on_flat_event_field(self, arrays: ak.Array, rng: np.random.Generator) -> None:
        original_metphi = ak.to_numpy(arrays["metphi"]).copy()
        aug = AwkwardAugment(
            per_modality_specs={"events": ModalityAugmentationSpec(phi_rotation=PhiRotationSpec(fields=["metphi"]))},
            modality_fields={},
            rng=rng,
        )
        out = aug(arrays)
        new_metphi = ak.to_numpy(out["metphi"])
        assert not np.allclose(new_metphi, original_metphi)
        assert np.all((new_metphi >= -math.pi) & (new_metphi < math.pi))

    def test_keeps_phi_in_range_jagged(self, arrays: ak.Array, rng: np.random.Generator) -> None:
        aug = AwkwardAugment(
            per_modality_specs={"jet": ModalityAugmentationSpec(phi_rotation=PhiRotationSpec(fields=["jet_phi"]))},
            modality_fields={},
            rng=rng,
        )
        out = aug(arrays)
        assert _all_phi_in_range(out, "jet_phi")

    def test_per_event_delta_consistent_within_a_modality(self, rng: np.random.Generator) -> None:
        """Same delta applied to every listed field of one modality (single rng draw)."""
        arrs = ak.Array(
            {
                "jet_phi": [[0.5, -1.2], [0.0]],
                "jet_phi2": [[0.5, -1.2], [0.0]],  # synthetic second phi field
            }
        )
        aug = AwkwardAugment(
            per_modality_specs={
                "jet": ModalityAugmentationSpec(phi_rotation=PhiRotationSpec(fields=["jet_phi", "jet_phi2"])),
            },
            modality_fields={},
            rng=rng,
        )
        out = aug(arrs)
        # both fields share the same delta -> per-event diff is zero (mod 2pi)
        a = ak.to_numpy(ak.flatten(out["jet_phi"]))
        b = ak.to_numpy(ak.flatten(out["jet_phi2"]))
        assert np.allclose(a, b, atol=1e-6)

    def test_field_not_in_arrays_is_silently_skipped(self, arrays: ak.Array, rng: np.random.Generator) -> None:
        original = ak.to_list(arrays["jet_phi"])
        aug = AwkwardAugment(
            per_modality_specs={
                "jet": ModalityAugmentationSpec(phi_rotation=PhiRotationSpec(fields=["nonexistent_phi"]))
            },
            modality_fields={},
            rng=rng,
        )
        out = aug(arrays)
        assert ak.to_list(out["jet_phi"]) == original

    def test_per_event_delta_shared_across_modalities(self, rng: np.random.Generator) -> None:
        """Per-modality phi_rotation entries must share one delta per event.

        Cross-modal Δφ correlations (jet–MET, lepton–MET, lepton–jet, ...) are
        physical features the network depends on; rotating each modality with
        its own delta would destroy them.
        """
        arrs = ak.Array(
            {
                "jet_phi": [[0.5, -1.2], [0.0, 1.0]],
                "el_phi": [[0.3], [-0.4]],
                "metphi": [0.5, -1.0],
            }
        )
        original_jet_minus_el = [
            ak.to_numpy(arrs["jet_phi"][i])[0] - ak.to_numpy(arrs["el_phi"][i])[0] for i in range(len(arrs))
        ]
        original_jet_minus_met = [
            ak.to_numpy(arrs["jet_phi"][i])[0] - float(arrs["metphi"][i]) for i in range(len(arrs))
        ]

        aug = AwkwardAugment(
            per_modality_specs={
                "jet": ModalityAugmentationSpec(phi_rotation=PhiRotationSpec(fields=["jet_phi"])),
                "el": ModalityAugmentationSpec(phi_rotation=PhiRotationSpec(fields=["el_phi"])),
                "met": ModalityAugmentationSpec(phi_rotation=PhiRotationSpec(fields=["metphi"])),
            },
            modality_fields={},
            rng=rng,
        )
        out = aug(arrs)

        def _wrap(x: float) -> float:
            return (x + math.pi) % (2 * math.pi) - math.pi

        for i in range(len(out)):
            new_jet_minus_el = ak.to_numpy(out["jet_phi"][i])[0] - ak.to_numpy(out["el_phi"][i])[0]
            new_jet_minus_met = ak.to_numpy(out["jet_phi"][i])[0] - float(out["metphi"][i])
            assert math.isclose(_wrap(new_jet_minus_el), _wrap(original_jet_minus_el[i]), abs_tol=1e-6)
            assert math.isclose(_wrap(new_jet_minus_met), _wrap(original_jet_minus_met[i]), abs_tol=1e-6)


# ---------------------------------------------------------------------------
# Eta flip
# ---------------------------------------------------------------------------


class TestFlipSign:
    def test_prob_zero_no_change(self, arrays: ak.Array, rng: np.random.Generator) -> None:
        original_jet = ak.to_list(arrays["jet_eta"])
        aug = AwkwardAugment(
            per_modality_specs={"jet": ModalityAugmentationSpec(flip_sign=FlipSignSpec(fields=["jet_eta"], prob=0.0))},
            modality_fields={},
            rng=rng,
        )
        out = aug(arrays)
        assert ak.to_list(out["jet_eta"]) == original_jet

    def test_prob_one_negates_listed_fields_only(self, arrays: ak.Array, rng: np.random.Generator) -> None:
        orig_jet_eta = ak.to_list(arrays["jet_eta"])
        orig_el_eta = ak.to_list(arrays["el_eta"])
        aug = AwkwardAugment(
            per_modality_specs={"jet": ModalityAugmentationSpec(flip_sign=FlipSignSpec(fields=["jet_eta"], prob=1.0))},
            modality_fields={},
            rng=rng,
        )
        out = aug(arrays)
        for o, n in zip(orig_jet_eta, ak.to_list(out["jet_eta"])):
            assert all(nn == -oo for oo, nn in zip(o, n))
        # el_eta untouched (not in spec)
        assert ak.to_list(out["el_eta"]) == orig_el_eta

    def test_works_on_flat_event_field(self, arrays: ak.Array, rng: np.random.Generator) -> None:
        original = ak.to_numpy(arrays["meteta"]).copy()
        aug = AwkwardAugment(
            per_modality_specs={
                "events": ModalityAugmentationSpec(flip_sign=FlipSignSpec(fields=["meteta"], prob=1.0))
            },
            modality_fields={},
            rng=rng,
        )
        out = aug(arrays)
        assert np.allclose(ak.to_numpy(out["meteta"]), -original)


# ---------------------------------------------------------------------------
# pT smearing (jagged + flat)
# ---------------------------------------------------------------------------


class TestPtSmearing:
    def test_strength_zero_no_change(self, arrays: ak.Array, rng: np.random.Generator) -> None:
        original = ak.to_list(arrays["jet_pt"])
        aug = AwkwardAugment(
            per_modality_specs={"jet": ModalityAugmentationSpec(pt_smearing=PtSmearingSpec(fields=["jet_pt"]))},
            modality_fields={},
            strength=0.0,
            rng=rng,
        )
        out = aug(arrays)
        assert ak.to_list(out["jet_pt"]) == original

    def test_changes_pt_and_stays_positive_jagged(self, rng: np.random.Generator) -> None:
        rng_data = np.random.default_rng(1)
        evt_counts = rng_data.integers(1, 10, size=200)
        jet_pt = [list(rng_data.uniform(20.0, 200.0, n).astype(np.float32)) for n in evt_counts]
        arrs = ak.Array({"jet_pt": jet_pt})
        original = ak.to_numpy(ak.flatten(arrs["jet_pt"]))

        aug = AwkwardAugment(
            per_modality_specs={
                "jet": ModalityAugmentationSpec(pt_smearing=PtSmearingSpec(fields=["jet_pt"], a=0.05, b=0.01))
            },
            modality_fields={},
            rng=rng,
        )
        out = aug(arrs)
        new = ak.to_numpy(ak.flatten(out["jet_pt"]))
        assert not np.allclose(new, original)
        assert np.all(new > 0)
        assert (np.abs(new - original) / original).mean() < 0.2

    def test_works_on_flat_event_field(self, arrays: ak.Array, rng: np.random.Generator) -> None:
        original_met = ak.to_numpy(arrays["met"]).copy()
        aug = AwkwardAugment(
            per_modality_specs={
                "events": ModalityAugmentationSpec(pt_smearing=PtSmearingSpec(fields=["met"], a=0.05, b=0.01))
            },
            modality_fields={},
            rng=rng,
        )
        out = aug(arrays)
        new_met = ak.to_numpy(out["met"])
        assert not np.allclose(new_met, original_met)
        assert np.all(new_met > 0)

    def test_per_modality_a_b_independent(self, rng: np.random.Generator) -> None:
        """Different a/b coefficients per modality are honoured independently."""
        # build deterministic RNG per construction so we can compare
        arrs = ak.Array({"jet_pt": [[100.0]] * 100, "el_pt": [[100.0]] * 100})

        aug = AwkwardAugment(
            per_modality_specs={
                "jet": ModalityAugmentationSpec(pt_smearing=PtSmearingSpec(fields=["jet_pt"], a=0.0, b=0.0)),
                "el": ModalityAugmentationSpec(pt_smearing=PtSmearingSpec(fields=["el_pt"], a=1.0, b=0.0)),
            },
            modality_fields={},
            rng=rng,
        )
        out = aug(arrs)
        # a=b=0 => sigma=0 => exact pT preserved (clamp keeps factor=1.0)
        jet_new = ak.to_numpy(ak.flatten(out["jet_pt"]))
        assert np.allclose(jet_new, 100.0)
        # large a => non-trivial spread
        el_new = ak.to_numpy(ak.flatten(out["el_pt"]))
        assert el_new.std() > 1.0


# ---------------------------------------------------------------------------
# Angular smearing (jagged + flat)
# ---------------------------------------------------------------------------


class TestAngularSmearing:
    def test_strength_zero_no_change(self, arrays: ak.Array, rng: np.random.Generator) -> None:
        original_eta = ak.to_list(arrays["jet_eta"])
        aug = AwkwardAugment(
            per_modality_specs={
                "jet": ModalityAugmentationSpec(angular_smearing=AngularSmearingSpec(fields=["jet_eta"], sigma=0.005))
            },
            modality_fields={},
            strength=0.0,
            rng=rng,
        )
        out = aug(arrays)
        assert ak.to_list(out["jet_eta"]) == original_eta

    def test_works_on_flat_metphi(self, arrays: ak.Array, rng: np.random.Generator) -> None:
        original = ak.to_numpy(arrays["metphi"]).copy()
        aug = AwkwardAugment(
            per_modality_specs={
                "events": ModalityAugmentationSpec(angular_smearing=AngularSmearingSpec(fields=["metphi"], sigma=0.01))
            },
            modality_fields={},
            rng=rng,
        )
        out = aug(arrays)
        new = ak.to_numpy(out["metphi"])
        assert not np.allclose(new, original)
        assert np.abs(new - original).max() < 0.1  # well under 5*sigma

    def test_sigma_calibration(self, rng: np.random.Generator) -> None:
        evt_counts = np.full(500, 5, dtype=np.int64)
        eta = [list(np.linspace(-2.0, 2.0, n).astype(np.float32)) for n in evt_counts]
        arrs = ak.Array({"jet_eta": eta})
        original = ak.to_numpy(ak.flatten(arrs["jet_eta"]))

        aug = AwkwardAugment(
            per_modality_specs={
                "jet": ModalityAugmentationSpec(angular_smearing=AngularSmearingSpec(fields=["jet_eta"], sigma=0.005))
            },
            modality_fields={},
            rng=rng,
        )
        out = aug(arrs)
        delta = ak.to_numpy(ak.flatten(out["jet_eta"])) - original
        assert delta.std() == pytest.approx(0.005, rel=0.5)


# ---------------------------------------------------------------------------
# Constituent dropout
# ---------------------------------------------------------------------------


class TestConstituentDropout:
    def test_p_zero_no_change(
        self, arrays: ak.Array, example_modality_fields: dict[str, list[str]], rng: np.random.Generator
    ) -> None:
        original = ak.to_list(arrays["jet_pt"])
        aug = AwkwardAugment(
            per_modality_specs={"jet": ModalityAugmentationSpec(constituent_dropout=ConstituentDropoutSpec(p=0.0))},
            modality_fields=example_modality_fields,
            rng=rng,
        )
        out = aug(arrays)
        assert ak.to_list(out["jet_pt"]) == original

    def test_p_one_drops_all_constituents_for_listed_modality(
        self, arrays: ak.Array, example_modality_fields: dict[str, list[str]], rng: np.random.Generator
    ) -> None:
        orig_el = ak.to_list(arrays["el_pt"])
        aug = AwkwardAugment(
            per_modality_specs={"jet": ModalityAugmentationSpec(constituent_dropout=ConstituentDropoutSpec(p=1.0))},
            modality_fields=example_modality_fields,
            rng=rng,
        )
        out = aug(arrays)
        assert all(len(evt) == 0 for evt in ak.to_list(out["jet_pt"]))
        assert all(len(evt) == 0 for evt in ak.to_list(out["jet_eta"]))
        assert all(len(evt) == 0 for evt in ak.to_list(out["jet_phi"]))
        assert ak.to_list(out["el_pt"]) == orig_el  # different modality untouched

    def test_keeps_modality_fields_aligned(self, rng: np.random.Generator) -> None:
        evt_counts = rng.integers(3, 12, size=100)
        jet_pt = [list(rng.uniform(20.0, 200.0, n).astype(np.float32)) for n in evt_counts]
        jet_eta = [list(rng.uniform(-2.5, 2.5, n).astype(np.float32)) for n in evt_counts]
        jet_phi = [list(rng.uniform(-math.pi, math.pi, n).astype(np.float32)) for n in evt_counts]
        arrs = ak.Array({"jet_pt": jet_pt, "jet_eta": jet_eta, "jet_phi": jet_phi})

        aug = AwkwardAugment(
            per_modality_specs={"jet": ModalityAugmentationSpec(constituent_dropout=ConstituentDropoutSpec(p=0.3))},
            modality_fields={"jet": ["jet_pt", "jet_eta", "jet_phi"]},
            rng=rng,
        )
        out = aug(arrs)
        n_pt = ak.to_numpy(ak.num(out["jet_pt"], axis=1))
        n_eta = ak.to_numpy(ak.num(out["jet_eta"], axis=1))
        n_phi = ak.to_numpy(ak.num(out["jet_phi"], axis=1))
        assert np.array_equal(n_pt, n_eta)
        assert np.array_equal(n_eta, n_phi)
        kept_frac = int(n_pt.sum()) / int(sum(evt_counts))
        assert 0.6 < kept_frac < 0.8

    def test_skips_flat_only_modality(
        self, arrays: ak.Array, example_modality_fields: dict[str, list[str]], rng: np.random.Generator
    ) -> None:
        """An `events` modality has only flat fields — dropout has no jagged ref and is a no-op."""
        original_met = ak.to_list(arrays["met"])
        aug = AwkwardAugment(
            per_modality_specs={"events": ModalityAugmentationSpec(constituent_dropout=ConstituentDropoutSpec(p=1.0))},
            modality_fields=example_modality_fields,
            rng=rng,
        )
        out = aug(arrays)
        assert ak.to_list(out["met"]) == original_met

    def test_strength_scales_p(self, rng: np.random.Generator) -> None:
        evt_counts = np.full(200, 16, dtype=np.int64)
        jet_pt = [list(rng.uniform(20.0, 100.0, n).astype(np.float32)) for n in evt_counts]
        arrs = ak.Array({"jet_pt": jet_pt})

        aug = AwkwardAugment(
            per_modality_specs={"jet": ModalityAugmentationSpec(constituent_dropout=ConstituentDropoutSpec(p=0.5))},
            modality_fields={"jet": ["jet_pt"]},
            strength=0.2,  # effective p = 0.1
            rng=rng,
        )
        out = aug(arrs)
        n_kept = int(ak.to_numpy(ak.num(out["jet_pt"], axis=1)).sum())
        kept_frac = n_kept / int(sum(evt_counts))
        assert 0.85 < kept_frac < 0.95

    def test_missing_modality_fields_raises(self, arrays: ak.Array, rng: np.random.Generator) -> None:
        aug = AwkwardAugment(
            per_modality_specs={"jet": ModalityAugmentationSpec(constituent_dropout=ConstituentDropoutSpec(p=0.5))},
            modality_fields={},  # 'jet' missing
            rng=rng,
        )
        with pytest.raises(RuntimeError, match="constituent_dropout requested for modality 'jet'"):
            aug(arrays)
