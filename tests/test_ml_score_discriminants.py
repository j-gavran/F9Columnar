"""Tests for `DiscriminantConfig.kind` — decoupling the output name from the discriminant type.

`name` is the unique output-array key; `kind` is the registered discriminant type (defaults
to `name`). This lets several entries run the SAME type with DIFFERENT kwargs under distinct
output names (e.g. one prior-corrected ratio per signal), which is impossible when one key
must serve as both the type lookup and the output array name.
"""

import numpy as np
import pytest
import torch
from f9columnar.ml.discriminants import DiscriminantConfig, LabelParser, MLDiscriminants

LABELS = {"sigA": 0, "sigB": 1, "bkg0": 2, "bkg1": 3}


def _logits(rows: list[list[float]]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.float64)


def _md(configs: list[DiscriminantConfig]) -> MLDiscriminants:
    return MLDiscriminants(configs, label_parser=LabelParser(LABELS))


def _ratio(name: str, kind: str | None, signal: str) -> DiscriminantConfig:
    return DiscriminantConfig(
        name=name,
        kind=kind,
        signal_classes=[signal],
        background_classes=["bkg0", "bkg1"],
    )


class TestKindDecoupling:
    def test_same_kind_distinct_names_give_distinct_outputs(self) -> None:
        """Two entries of one type with different signal_classes -> two distinct arrays."""
        md = _md(
            [
                _ratio("ratio_A", "groups_log_ratio", "sigA"),
                _ratio("ratio_B", "groups_log_ratio", "sigB"),
            ]
        )
        out = md.get(_logits([[2.0, 1.0, 0.0, 0.0], [0.0, 3.0, 1.0, 1.0]]), is_multiclass=True)

        assert out is not None
        assert set(out) == {"ratio_A", "ratio_B"}
        # different numerator class -> genuinely different per-event values
        assert not np.allclose(out["ratio_A"], out["ratio_B"])

    def test_kind_defaults_to_name_backward_compatible(self) -> None:
        """No `kind`: `name` doubles as the type, exactly as before this field existed."""
        md = _md([_ratio("groups_log_ratio", None, "sigA")])
        out = md.get(_logits([[2.0, 1.0, 0.0, 0.0]]), is_multiclass=True)

        assert out is not None
        assert set(out) == {"groups_log_ratio"}

    def test_aliased_entry_matches_plain_entry_with_same_kwargs(self) -> None:
        """An aliased entry equals the plain discriminant computed with the same classes."""
        md = _md(
            [
                _ratio("ratio_A", "groups_log_ratio", "sigA"),
                _ratio("groups_log_ratio", None, "sigA"),
            ]
        )
        out = md.get(_logits([[2.0, 1.0, 0.5, 0.5], [1.0, 1.0, 1.0, 1.0]]), is_multiclass=True)

        assert out is not None
        np.testing.assert_allclose(out["ratio_A"], out["groups_log_ratio"])


class TestValidation:
    def test_duplicate_name_raises(self) -> None:
        with pytest.raises(ValueError, match="Duplicate discriminant name"):
            _md(
                [
                    _ratio("dup", "groups_log_ratio", "sigA"),
                    _ratio("dup", "groups_log_ratio", "sigB"),
                ]
            )

    def test_invalid_kind_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid discriminant kind"):
            _md([DiscriminantConfig(name="x", kind="not_a_real_discriminant")])

    def test_invalid_name_as_kind_raises(self) -> None:
        """Backward-compat path: `name` doubles as `kind`, so an unknown name is an invalid kind."""
        with pytest.raises(ValueError, match="Invalid discriminant kind"):
            _md([DiscriminantConfig(name="not_a_real_discriminant")])
