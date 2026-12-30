from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from f9columnar.ml.dataset_scaling import DatasetScaler, _classify_fields, _flatten_modality_fields
from f9columnar.ml.nn_scalers import (
    NNAsinhStandardScaler,
    NNCategoricalScaler,
    NNLogStandardScaler,
    NNMinMaxScaler,
    NNStandardScaler,
)
from f9columnar.ml.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from f9columnar.utils.helpers import INVALID_CATEG_TOKEN

try:
    import onnx
    import onnxruntime

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

ONNX_DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture()
def standard_scaler() -> NumericalFeatureScaler:
    scaler = NumericalFeatureScaler("standard")
    data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    scaler.fit(data)
    scaler.force_fit()
    return scaler


@pytest.fixture()
def minmax_scaler() -> NumericalFeatureScaler:
    scaler = NumericalFeatureScaler("minmax")
    data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    scaler.fit(data)
    scaler.force_fit()
    return scaler


@pytest.fixture()
def categ_scaler(tmp_path: pytest.TempPathFactory) -> CategoricalFeatureScaler:
    scaler = CategoricalFeatureScaler("categorical", save_path=str(tmp_path))
    # col0: 3 classes (-1, 0, 1), col1: 4 classes (-2, 0, 1, 2)
    data = np.array([[-1, -2], [0, 0], [1, 1], [0, 2], [-1, 0], [1, -2], [INVALID_CATEG_TOKEN, INVALID_CATEG_TOKEN]])
    scaler.fit(data)
    scaler.save()
    return scaler


# NNStandardScaler


class TestNNStandardScaler:
    def test_not_fitted_raises(self) -> None:
        scaler = NumericalFeatureScaler("standard")
        with pytest.raises(ValueError, match="fitted"):
            NNStandardScaler(scaler, column_names=["c0", "c1"])

    def test_forward_matches_sklearn(self, standard_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNStandardScaler(standard_scaler, column_names=["c0", "c1"])

        data = np.array([[2.0, 3.0], [6.0, 7.0]])
        expected = standard_scaler.transform(data)

        x = torch.tensor(data, dtype=torch.float32)
        result = nn_scaler(x).numpy()

        np.testing.assert_allclose(result, expected, rtol=1e-5)

    def test_inverse_matches_sklearn(self, standard_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNStandardScaler(standard_scaler, column_names=["c0", "c1"])

        data = np.array([[2.0, 3.0], [6.0, 7.0]])
        scaled = standard_scaler.transform(data)

        x = torch.tensor(scaled, dtype=torch.float32)
        result = nn_scaler.inverse(x).numpy()

        np.testing.assert_allclose(result, data, rtol=1e-5)

    def test_roundtrip(self, standard_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNStandardScaler(standard_scaler, column_names=["c0", "c1"])

        x = torch.tensor([[1.5, 3.5], [5.5, 7.5]], dtype=torch.float32)
        roundtripped = nn_scaler.inverse(nn_scaler(x))

        np.testing.assert_allclose(roundtripped.numpy(), x.numpy(), rtol=1e-5)

    def test_buffers_in_state_dict(self, standard_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNStandardScaler(standard_scaler, column_names=["c0", "c1"])
        state = nn_scaler.state_dict()
        assert "mean" in state
        assert "scale" in state

    def test_no_grad(self, standard_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNStandardScaler(standard_scaler, column_names=["c0", "c1"])
        x = torch.tensor([[1.0, 2.0]], dtype=torch.float32, requires_grad=True)
        y = nn_scaler(x)
        assert not y.requires_grad

    def test_forward_batch_scales_matching_columns(self, standard_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNStandardScaler(standard_scaler, column_names=["c0", "c1"])
        batch = {
            "c0": torch.tensor([2.0, 6.0], dtype=torch.float32),
            "c1": torch.tensor([3.0, 7.0], dtype=torch.float32),
            "unrelated": torch.tensor([99.0, 100.0], dtype=torch.float32),
        }
        out = nn_scaler.forward_batch(batch)

        expected = standard_scaler.transform(np.array([[2.0, 3.0], [6.0, 7.0]]))
        np.testing.assert_allclose(out["c0"].numpy(), expected[:, 0], rtol=1e-5)
        np.testing.assert_allclose(out["c1"].numpy(), expected[:, 1], rtol=1e-5)
        # untouched key passes through identically
        assert torch.equal(out["unrelated"], batch["unrelated"])

    def test_forward_batch_missing_columns_pass_through(self, standard_scaler: NumericalFeatureScaler) -> None:
        """Columns not present in the batch are simply skipped."""
        nn_scaler = NNStandardScaler(standard_scaler, column_names=["c0", "c1"])
        batch = {"c1": torch.tensor([3.0, 7.0], dtype=torch.float32)}

        out = nn_scaler.forward_batch(batch)

        # only c1 present — scaled using scaler's second-column mean/scale
        expected = (3.0 - standard_scaler.scaler.mean_[1]) / standard_scaler.scaler.scale_[1]
        assert abs(out["c1"][0].item() - expected) < 1e-5

    def test_inverse_batch_roundtrip(self, standard_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNStandardScaler(standard_scaler, column_names=["c0", "c1"])
        batch = {
            "c0": torch.tensor([1.5, 5.5], dtype=torch.float32),
            "c1": torch.tensor([3.5, 7.5], dtype=torch.float32),
        }
        recovered = nn_scaler.inverse_batch(nn_scaler.forward_batch(batch))
        for k in batch:
            torch.testing.assert_close(recovered[k], batch[k], rtol=1e-5, atol=1e-5)

    def test_forward_batch_preserves_non_feature_shape(self, standard_scaler: NumericalFeatureScaler) -> None:
        """Columns with arbitrary leading dims (e.g. padded [B, N]) are scaled along the final axis implicitly."""
        nn_scaler = NNStandardScaler(standard_scaler, column_names=["c0", "c1"])
        batch = {
            "c0": torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.float32),
            "c1": torch.tensor([[3.0, 5.0], [7.0, 9.0]], dtype=torch.float32),
        }
        out = nn_scaler.forward_batch(batch)
        assert out["c0"].shape == (2, 2)
        assert out["c1"].shape == (2, 2)


# NNLogStandardScaler


class TestNNLogStandardScaler:
    @pytest.mark.parametrize("partial_fit", [False, True])
    def test_equals_the_standard_scaler_of_the_logarithm(self, partial_fit: bool) -> None:
        data = np.random.default_rng(0).lognormal(4.0, 1.0, size=(1000, 2))
        scaler = NumericalFeatureScaler("log_standard", partial_fit=partial_fit)
        standard = NumericalFeatureScaler("standard", partial_fit=partial_fit)
        for chunk in np.split(data, 4):
            scaler.fit(chunk)
            standard.fit(np.log(chunk))
        if not partial_fit:
            scaler.force_fit()
            standard.force_fit()

        expected = standard.transform(np.log(data))
        np.testing.assert_allclose(scaler.transform(data), expected, atol=1e-9)

        nn_scaler = NNLogStandardScaler(scaler, column_names=["c0", "c1"])
        x = torch.tensor(data, dtype=torch.float32)
        np.testing.assert_allclose(nn_scaler(x).numpy(), expected, atol=1e-5)
        np.testing.assert_allclose(nn_scaler.inverse(nn_scaler(x)).numpy(), data, rtol=1e-4)

        out = nn_scaler.forward_batch({"c1": x[:, 1]})  # one column of the two
        np.testing.assert_allclose(out["c1"].numpy(), expected[:, 1], atol=1e-5)
        np.testing.assert_allclose(nn_scaler.inverse_batch(out)["c1"].numpy(), data[:, 1], rtol=1e-4)

    def test_values_without_a_logarithm(self) -> None:
        """Zero and negative values count as 1e-6, invalid ones become 0 as in every scaler."""
        scaler = NumericalFeatureScaler("log_standard", partial_fit=True)
        scaler.fit(np.array([[1.0], [10.0], [100.0]]))
        nn_scaler = NNLogStandardScaler(scaler, column_names=["c0"])

        x = torch.tensor([[1e-6], [0.0], [-5.0], [float("nan")], [float("inf")], [float("-inf")]])
        out = nn_scaler(x)
        torch.testing.assert_close(out[1:3], out[:1].expand(2, 1))
        assert torch.isfinite(out).all()
        assert out[0] < -5.0
        assert (out[3:] == 0.0).all()

    def test_save_and_load(self, tmp_path: Path) -> None:
        scaler = NumericalFeatureScaler("log_standard", partial_fit=True, save_path=str(tmp_path))
        scaler.fit(np.array([[1.0], [10.0], [100.0]]))
        scaler.save(["c0"])
        loaded = NumericalFeatureScaler("log_standard", save_path=str(tmp_path)).load(["c0"])
        assert loaded is not None
        np.testing.assert_array_equal(loaded.transform(np.array([[5.0]])), scaler.transform(np.array([[5.0]])))


# NNAsinhStandardScaler


class TestNNAsinhStandardScaler:
    @pytest.mark.parametrize("partial_fit", [False, True])
    @pytest.mark.parametrize("asinh_scale", [0.01, [0.01, 2.0]])
    def test_equals_the_standard_scaler_of_asinh(self, asinh_scale: float | list[float], partial_fit: bool) -> None:
        data = np.random.default_rng(0).standard_t(2.0, size=(1000, 2))  # both signs and long tails
        mapped = np.arcsinh(data / asinh_scale)
        scaler = NumericalFeatureScaler("asinh_standard", partial_fit=partial_fit, asinh_scale=asinh_scale)
        standard = NumericalFeatureScaler("standard", partial_fit=partial_fit)
        for chunk, mapped_chunk in zip(np.split(data, 4), np.split(mapped, 4), strict=True):
            scaler.fit(chunk)
            standard.fit(mapped_chunk)
        if not partial_fit:
            scaler.force_fit()
            standard.force_fit()

        expected = standard.transform(mapped)
        np.testing.assert_allclose(scaler.transform(data), expected, atol=1e-9)
        np.testing.assert_allclose(scaler.inverse_transform(expected), data, atol=1e-9)

        nn_scaler = NNAsinhStandardScaler(scaler, column_names=["c0", "c1"])
        x = torch.tensor(data, dtype=torch.float32)
        np.testing.assert_allclose(nn_scaler(x).numpy(), expected, atol=1e-5)
        np.testing.assert_allclose(nn_scaler.inverse(nn_scaler(x)).numpy(), data, rtol=1e-3, atol=1e-5)

        out = nn_scaler.forward_batch({"c1": x[:, 1]})  # one column of the two, with its own `asinh_scale`
        np.testing.assert_allclose(out["c1"].numpy(), expected[:, 1], atol=1e-5)
        np.testing.assert_allclose(nn_scaler.inverse_batch(out)["c1"].numpy(), data[:, 1], rtol=1e-3, atol=1e-5)

    def test_invalid_values_become_zero(self) -> None:
        scaler = NumericalFeatureScaler("asinh_standard", partial_fit=True, asinh_scale=0.1)
        scaler.fit(np.array([[1.0], [2.0], [6.0]]))
        nn_scaler = NNAsinhStandardScaler(scaler, column_names=["c0"])

        out = nn_scaler(torch.tensor([[0.0], [float("nan")], [float("inf")], [float("-inf")]]))
        assert out[0] < -1.0
        assert (out[1:] == 0.0).all()

    def test_every_asinh_scale_has_its_own_file(self, tmp_path: Path) -> None:
        """A fit with another `asinh_scale` must never be loaded instead."""
        x = np.array([[0.5]])
        expected = {}
        for asinh_scale in (0.01, 1.0):
            scaler = NumericalFeatureScaler(
                "asinh_standard", partial_fit=True, save_path=str(tmp_path), asinh_scale=[asinh_scale]
            )
            scaler.fit(np.array([[-1.0], [0.1], [3.0]]))
            scaler.save(["c0"])
            expected[asinh_scale] = scaler.transform(x)

        for asinh_scale, value in expected.items():
            scaler = NumericalFeatureScaler("asinh_standard", save_path=str(tmp_path), asinh_scale=[asinh_scale])
            loaded = scaler.load(["c0"])
            assert loaded is not None
            np.testing.assert_array_equal(loaded.transform(x), value)

        scaler = NumericalFeatureScaler("asinh_standard", save_path=str(tmp_path), asinh_scale=[0.5])
        assert scaler.load(["c0"]) is None

    @pytest.mark.parametrize("asinh_scale", [0.0, [1.0, -2.0]])
    def test_asinh_scale_must_be_positive(self, asinh_scale: float | list[float]) -> None:
        with pytest.raises(ValueError, match="asinh_scale > 0"):
            NumericalFeatureScaler("asinh_standard", asinh_scale=asinh_scale)


# NNMinMaxScaler


class TestNNMinMaxScaler:
    def test_not_fitted_raises(self) -> None:
        scaler = NumericalFeatureScaler("minmax")
        with pytest.raises(ValueError, match="fitted"):
            NNMinMaxScaler(scaler, ["c0", "c1"])

    def test_forward_matches_sklearn(self, minmax_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNMinMaxScaler(minmax_scaler, ["c0", "c1"])

        data = np.array([[2.0, 3.0], [6.0, 7.0]])
        expected = minmax_scaler.transform(data)

        x = torch.tensor(data, dtype=torch.float32)
        result = nn_scaler(x).numpy()

        np.testing.assert_allclose(result, expected, rtol=1e-5)

    def test_inverse_matches_sklearn(self, minmax_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNMinMaxScaler(minmax_scaler, ["c0", "c1"])

        data = np.array([[2.0, 3.0], [6.0, 7.0]])
        scaled = minmax_scaler.transform(data)

        x = torch.tensor(scaled, dtype=torch.float32)
        result = nn_scaler.inverse(x).numpy()

        np.testing.assert_allclose(result, data, rtol=1e-5)

    def test_roundtrip(self, minmax_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNMinMaxScaler(minmax_scaler, ["c0", "c1"])

        x = torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.float32)
        roundtripped = nn_scaler.inverse(nn_scaler(x))

        np.testing.assert_allclose(roundtripped.numpy(), x.numpy(), rtol=1e-5)

    def test_output_range(self, minmax_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNMinMaxScaler(minmax_scaler, ["c0", "c1"])

        # Use values within training range
        x = torch.tensor([[1.0, 2.0], [7.0, 8.0]], dtype=torch.float32)
        result = nn_scaler(x)

        assert result.min() >= 0.0 - 1e-6
        assert result.max() <= 1.0 + 1e-6

    def test_buffers_in_state_dict(self, minmax_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNMinMaxScaler(minmax_scaler, ["c0", "c1"])
        state = nn_scaler.state_dict()
        assert "data_min" in state
        assert "data_range" in state
        assert "feature_min" in state
        assert "feature_range" in state

    def test_no_grad(self, minmax_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNMinMaxScaler(minmax_scaler, ["c0", "c1"])
        x = torch.tensor([[1.0, 2.0]], dtype=torch.float32, requires_grad=True)
        y = nn_scaler(x)
        assert not y.requires_grad


# NNCategoricalScaler


class TestNNCategoricalScaler:
    def test_not_fitted_raises(self) -> None:
        scaler = CategoricalFeatureScaler("categorical")
        with pytest.raises(ValueError, match="fitted"):
            NNCategoricalScaler(scaler, column_names=["c0", "c1"])

    def test_forward_maps_to_indices(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler, ["c0", "c1"])

        # categories after save are sorted: col0: {-1.0: 0, 0.0: 1, 1.0: 2}, col1: {-2.0: 0, 0.0: 1, 1.0: 2, 2.0: 3}
        x = torch.tensor([[0.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
        result = nn_scaler(x)

        assert result.dtype == torch.long
        expected = torch.tensor([[1, 1], [2, 3]], dtype=torch.long)
        torch.testing.assert_close(result, expected)

    def test_forward_preserves_invalid_token(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler, ["c0", "c1"])

        inv = float(INVALID_CATEG_TOKEN)
        x = torch.tensor([[0.0, inv], [inv, 1.0]], dtype=torch.float32)
        result = nn_scaler(x)

        assert result[0, 1].item() == int(INVALID_CATEG_TOKEN)
        assert result[1, 0].item() == int(INVALID_CATEG_TOKEN)
        assert result[0, 0].item() == 1
        assert result[1, 1].item() == 2

    def test_inverse_maps_to_original(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler, ["c0", "c1"])

        x = torch.tensor([[0, 0], [2, 3]], dtype=torch.long)
        result = nn_scaler.inverse(x)

        assert result.dtype == torch.float32
        expected = torch.tensor([[-1.0, -2.0], [1.0, 2.0]], dtype=torch.float32)
        torch.testing.assert_close(result, expected)

    def test_inverse_preserves_invalid_token(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler, ["c0", "c1"])

        inv = int(INVALID_CATEG_TOKEN)
        x = torch.tensor([[0, inv], [inv, 1]], dtype=torch.long)
        result = nn_scaler.inverse(x)

        assert result[0, 1].item() == float(INVALID_CATEG_TOKEN)
        assert result[1, 0].item() == float(INVALID_CATEG_TOKEN)
        assert result[0, 0].item() == -1.0
        assert result[1, 1].item() == 0.0

    def test_roundtrip(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler, ["c0", "c1"])

        x = torch.tensor([[-1.0, 1.0], [1.0, -2.0]], dtype=torch.float32)
        indices = nn_scaler(x)
        recovered = nn_scaler.inverse(indices)

        torch.testing.assert_close(recovered, x)

    def test_negative_values_map_to_positive_indices(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler, ["c0", "c1"])

        x = torch.tensor([[-1.0, -2.0]], dtype=torch.float32)
        result = nn_scaler(x)

        assert (result >= 0).all()
        expected = torch.tensor([[0, 0]], dtype=torch.long)
        torch.testing.assert_close(result, expected)

    def test_3d_input(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler, ["c0", "c1"])

        x = torch.tensor([[[-1.0, -2.0], [1.0, 1.0]], [[0.0, 2.0], [1.0, 0.0]]], dtype=torch.float32)
        result = nn_scaler(x)

        assert result.shape == (2, 2, 2)
        expected = torch.tensor([[[0, 0], [2, 2]], [[1, 3], [2, 1]]], dtype=torch.long)
        torch.testing.assert_close(result, expected)

    def test_unknown_and_missing_values_give_the_invalid_token(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler, ["c0", "c1"])

        # 2 is a category of c1, but not of c0
        x = torch.tensor([[2.0, 2.0], [float("nan"), float("inf")], [0.5, float("-inf")]])
        invalid = int(INVALID_CATEG_TOKEN)
        assert nn_scaler(x).tolist() == [[invalid, 3], [invalid, invalid], [invalid, invalid]]

    @pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.float32])
    def test_every_dtype_gives_the_same_indices(
        self, categ_scaler: CategoricalFeatureScaler, dtype: torch.dtype
    ) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler, ["c0", "c1"])

        x = torch.tensor([[0, 0], [1, 2], [3, 3]], dtype=dtype)

        invalid = int(INVALID_CATEG_TOKEN)
        assert nn_scaler(x).tolist() == [[1, 1], [2, 3], [invalid, invalid]]

    def test_batch_with_some_of_the_columns(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler, ["c0", "c1"])

        batch = {"other": torch.tensor([0.5, 1.5]), "c1": torch.tensor([2.0, -2.0])}
        scaled = nn_scaler.forward_batch(batch)
        assert scaled["c1"].tolist() == [3, 0]
        torch.testing.assert_close(scaled["other"], batch["other"])
        torch.testing.assert_close(nn_scaler.inverse_batch(scaled)["c1"], batch["c1"])

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="only a GPU can be waited for")
    def test_does_not_wait_for_the_gpu(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler, ["c0", "c1"]).cuda()
        x = torch.tensor([[-1.0, 1.0], [1.0, -2.0]], device="cuda")

        torch.cuda.set_sync_debug_mode("error")
        try:
            recovered = nn_scaler.inverse(nn_scaler(x))
        finally:
            torch.cuda.set_sync_debug_mode("default")

        torch.testing.assert_close(recovered, x)

    def test_buffers_in_state_dict(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler, ["c0", "c1"])
        state = nn_scaler.state_dict()
        assert "category_keys" in state
        assert "n_categories" in state


# DatasetScaler (awkward-collate driver)


def _t(v, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(v, dtype=dtype)


def _events_modality(B: int = 8, seed: int = 0) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    rng = np.random.RandomState(seed)
    cols = {
        "pt": _t(rng.randn(B).astype(np.float32)),
        "eta": _t(rng.randn(B).astype(np.float32)),
        "ftag": _t(rng.randint(0, 4, size=B), dtype=torch.int64),
    }
    return cols, {}


def _padded_modality(
    B: int = 8, N: int = 4, n_valid: list[int] | None = None
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    rng = np.random.RandomState(1)
    pt = _t(rng.randn(B, N).astype(np.float32))
    cat = _t(rng.randint(0, 3, size=(B, N)), dtype=torch.int64)
    if n_valid is None:
        n_valid = [N] * B
    valid = torch.zeros(B, N, dtype=torch.bool)
    for i, n in enumerate(n_valid):
        valid[i, :n] = True
    return {"jet_pt": pt, "jet_type": cat}, {"valid": valid}


def _varlen_modality() -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    pt = _t([1.0, 2.0, 3.0, 4.0, 5.0])
    cat = _t([0, 1, 2, 0, 1], dtype=torch.int64)
    cu = _t([0, 3, 5], dtype=torch.int32)
    return {"el_pt": pt, "el_type": cat}, {"cu_seqlens": cu, "max_seqlen": 3}


class _StubLoader:
    """Tiny stand-in for a DataLoader that yields AwkwardCollate-style tuples."""

    def __init__(self, batches: list[dict[str, tuple]]) -> None:
        self._batches = batches

    def __iter__(self):
        for mods in self._batches:
            yield mods, {}


class TestClassifyFields:
    def test_floats_and_ints_split(self) -> None:
        cols = {
            "pt": _t([1.0, 2.0]),
            "ftag": _t([0, 1], dtype=torch.int64),
            "weight": _t([0.5, 0.5]),
            "label": _t([0, 1], dtype=torch.int32),
        }
        numer, categ = _classify_fields(cols)
        assert numer == ["pt", "weight"]
        assert categ == ["ftag", "label"]

    def test_bool_excluded(self) -> None:
        cols = {"flag": _t([True, False], dtype=torch.bool), "pt": _t([1.0])}
        numer, categ = _classify_fields(cols)
        assert numer == ["pt"]
        assert categ == []


class TestFlattenModalityFields:
    def test_flat_events_stack(self) -> None:
        cols, layout = _events_modality(B=4)
        out = _flatten_modality_fields(cols, layout, ["pt", "eta"])
        assert out.shape == (4, 2)

    def test_padded_uses_valid_mask(self) -> None:
        cols, layout = _padded_modality(B=3, N=4, n_valid=[2, 0, 4])
        out = _flatten_modality_fields(cols, layout, ["jet_pt"])
        # 2 + 0 + 4 = 6 valid slots
        assert out.shape == (6, 1)

    def test_padded_no_mask_falls_back_to_reshape(self) -> None:
        cols, _ = _padded_modality(B=2, N=3)
        out = _flatten_modality_fields(cols, {}, ["jet_pt"])
        assert out.shape == (2 * 3, 1)

    def test_varlen_packed_kept_as_is(self) -> None:
        cols, layout = _varlen_modality()
        out = _flatten_modality_fields(cols, layout, ["el_pt"])
        assert out.shape == (5, 1)

    def test_empty_field_list_returns_empty(self) -> None:
        out = _flatten_modality_fields({}, {}, [])
        assert out.shape == (0, 0)


class TestDatasetScaler:
    def test_fit_classifies_and_saves(self, tmp_path: Path) -> None:
        ev_cols, ev_layout = _events_modality(B=32, seed=0)
        batch1: dict[str, tuple] = {"events": (ev_cols, ev_layout, {})}

        ev_cols2, ev_layout2 = _events_modality(B=32, seed=1)
        batch2: dict[str, tuple] = {"events": (ev_cols2, ev_layout2, {})}

        loader = _StubLoader([batch1, batch2])

        ds = DatasetScaler(
            dataloader=loader,  # type: ignore[arg-type]
            modalities={"events": ["pt", "eta", "ftag"]},
            numer_scaler_type="standard",
            categ_scaler_type="categorical",
            scaler_save_path=str(tmp_path),
            extra_hash="h",
            postfix_prefix="src",
        )
        ds.feature_scale()

        assert ds.numer_fields == {"events": ["eta", "pt"]}
        assert ds.categ_fields == {"events": ["ftag"]}

        # both pickles were written
        files = sorted(p.name for p in tmp_path.iterdir())
        assert any(name.startswith("standard_") and name.endswith("_src_events.p") for name in files)
        assert any(name.startswith("categorical_") and name.endswith("_src_events.p") for name in files)

    def test_field_kinds_override_dtype_classification(self, tmp_path: Path) -> None:
        """A seeded modality fits the given split and skips the columns it does not list."""
        ev_cols, ev_layout = _events_modality(B=32, seed=0)
        loader = _StubLoader([{"events": (ev_cols, ev_layout, {})}])

        ds = DatasetScaler(
            dataloader=loader,  # type: ignore[arg-type]
            modalities={"events": ["pt", "eta", "ftag"]},
            numer_scaler_type="standard",
            categ_scaler_type="categorical",
            scaler_save_path=str(tmp_path),
            extra_hash="h",
            field_kinds={"events": (["pt"], ["ftag", "eta"])},  # `eta` is float but declared categorical
        )
        ds.feature_scale()

        assert ds.numer_fields == {"events": ["pt"]}
        assert ds.categ_fields == {"events": ["eta", "ftag"]}
        # the pickle is named after the seeded list, which is what a model loading `["pt"]` looks for
        file_hash = hashlib.md5(("pt" + "h").encode()).hexdigest()
        assert (tmp_path / f"standard_{file_hash}_events.p").exists()

    def test_a_source_fits_only_the_fields_it_declares(self, tmp_path: Path) -> None:
        """`field_kinds` holds the fields of a model, of which this source has no `ftag` and no electrons."""
        ev_cols, ev_layout = _events_modality(B=32, seed=0)
        loader = _StubLoader([{"events": ({"pt": ev_cols["pt"], "eta": ev_cols["eta"]}, ev_layout, {})}])

        ds = DatasetScaler(
            dataloader=loader,  # type: ignore[arg-type]
            modalities={"events": ["pt", "eta"]},
            numer_scaler_type="standard",
            categ_scaler_type="categorical",
            scaler_save_path=str(tmp_path),
            field_kinds={"events": (["eta", "pt"], ["ftag"]), "electrons": (["el_pt"], ["el_type"])},
        )
        ds.feature_scale()

        assert ds.numer_fields == {"events": ["eta", "pt"]}
        assert ds.categ_fields == {"events": []}
        file_hash = hashlib.md5(b"etapt").hexdigest()
        assert [path.name for path in tmp_path.iterdir()] == [f"standard_{file_hash}_events.p"]

    def test_asinh_scales_go_to_the_columns_of_their_modality(self, tmp_path: Path) -> None:
        ev_cols, ev_layout = _events_modality(B=32, seed=0)
        loader = _StubLoader([{"events": (ev_cols, ev_layout, {})}])

        ds = DatasetScaler(
            dataloader=loader,  # type: ignore[arg-type]
            modalities={"events": ["pt", "eta", "ftag"]},
            numer_scaler_type="asinh_standard",
            categ_scaler_type=None,
            scaler_save_path=str(tmp_path),
            scaler_kwargs={"partial_fit": True, "copy": True},
            asinh_scales={"events": {"pt": 0.01}, "jets": {"eta": 5.0}},
        )
        ds.feature_scale()

        numer = ds.numer_scalers["events"]
        assert numer is not None
        assert ds.numer_fields["events"] == ["eta", "pt"]
        mapped = np.stack([np.arcsinh(ev_cols["eta"].numpy()), np.arcsinh(ev_cols["pt"].numpy() / 0.01)], axis=-1)
        np.testing.assert_allclose(numer.scaler.mean_, mapped.mean(axis=0), rtol=1e-5)

        # a model gives the values in the same order
        scaler = NumericalFeatureScaler("asinh_standard", save_path=str(tmp_path), asinh_scale=[1.0, 0.01])
        assert scaler.load(["eta", "pt"], postfix="events") is not None

    @pytest.mark.parametrize("partial_fit", [False, True])
    @pytest.mark.parametrize(("numer", "categ"), [("standard", None), (None, "categorical")])
    def test_a_modality_without_objects_is_named(
        self, tmp_path: Path, numer: str | None, categ: str | None, partial_fit: bool
    ) -> None:
        ev_cols, ev_layout = _events_modality(B=2)
        el_cols = {"el_pt": _t([]), "el_type": _t([], dtype=torch.int64)}
        el_layout = {"cu_seqlens": _t([0, 0, 0], dtype=torch.int32), "max_seqlen": 0}
        loader = _StubLoader([{"events": (ev_cols, ev_layout, {}), "electrons": (el_cols, el_layout, {})}])

        ds = DatasetScaler(
            dataloader=loader,  # type: ignore[arg-type]
            modalities={"events": ["pt", "ftag"], "electrons": ["el_pt", "el_type"]},
            numer_scaler_type=numer,
            categ_scaler_type=categ,
            scaler_save_path=str(tmp_path),
            postfix_prefix="run3",
            scaler_kwargs={"partial_fit": partial_fit},
        )
        with pytest.raises(RuntimeError, match=r"run3: .* have no 'electrons'"):
            ds.feature_scale()

        assert not list(tmp_path.iterdir())

    def test_padded_modality_uses_valid_mask_for_fit(self, tmp_path: Path) -> None:
        cols, layout = _padded_modality(B=4, N=3, n_valid=[2, 1, 3, 0])  # 6 valid rows
        loader = _StubLoader([{"jets": (cols, layout, {})}])

        ds = DatasetScaler(
            dataloader=loader,  # type: ignore[arg-type]
            modalities={"jets": ["jet_pt", "jet_type"]},
            numer_scaler_type="standard",
            categ_scaler_type="categorical",
            scaler_save_path=str(tmp_path),
            extra_hash="h",
        )
        ds.feature_scale()

        # categorical scaler categories list length matches number of categ columns (1)
        categ = ds.categ_scalers["jets"]
        assert isinstance(categ, CategoricalFeatureScaler)
        assert len(categ.categories) == 1

    def test_disabled_numer_scaling_only_fits_categ(self, tmp_path: Path) -> None:
        ev_cols, ev_layout = _events_modality(B=8, seed=2)
        loader = _StubLoader([{"events": (ev_cols, ev_layout, {})}])

        ds = DatasetScaler(
            dataloader=loader,  # type: ignore[arg-type]
            modalities={"events": ["pt", "eta", "ftag"]},
            numer_scaler_type=None,
            categ_scaler_type="categorical",
            scaler_save_path=str(tmp_path),
        )
        ds.feature_scale()

        assert ds.numer_scalers["events"] is None
        assert ds.categ_scalers["events"] is not None

        # only categorical pickle present
        names = [p.name for p in tmp_path.iterdir()]
        assert any("categorical_" in n for n in names)
        assert not any(n.startswith("standard_") for n in names)

    def test_n_max_breaks_early(self, tmp_path: Path) -> None:
        # produce 4 batches of 100 events each; stop after ~150 events.
        batches: list[dict[str, tuple]] = []
        for seed in range(4):
            cols, layout = _events_modality(B=100, seed=seed)
            batches.append({"events": (cols, layout, {})})

        loader = _StubLoader(batches)

        ds = DatasetScaler(
            dataloader=loader,  # type: ignore[arg-type]
            modalities={"events": ["pt", "eta"]},
            numer_scaler_type="standard",
            categ_scaler_type=None,
            scaler_save_path=str(tmp_path),
            n_max=150,
        )
        ds.feature_scale()

        numer = ds.numer_scalers["events"]
        assert isinstance(numer, NumericalFeatureScaler)
        assert numer.is_fitted
        assert numer.n_total <= 200  # may have processed up to 2 batches (100 events each)

    def test_n_max_counts_events_not_objects_padded(self, tmp_path: Path) -> None:
        # padded 'jets': 50 events/batch, 4 jets each (all valid) -> 200 objects/batch.
        # n_max=120 EVENTS must run ~3 batches (150 events >= 120), NOT stop after the
        # first batch (which already holds 200 objects). Guards the object-vs-event regression.
        batches: list[dict[str, tuple]] = []
        for _ in range(5):
            cols, layout = _padded_modality(B=50, N=4)  # all valid
            batches.append({"jets": (cols, layout, {})})

        loader = _StubLoader(batches)

        ds = DatasetScaler(
            dataloader=loader,  # type: ignore[arg-type]
            modalities={"jets": ["jet_pt"]},
            numer_scaler_type="standard",
            categ_scaler_type=None,
            scaler_save_path=str(tmp_path),
            n_max=120,
        )
        ds.feature_scale()

        numer = ds.numer_scalers["jets"]
        assert isinstance(numer, NumericalFeatureScaler)
        assert numer.is_fitted
        # event-based: crossed 120 at batch 3 (150 events). Object count would be 600.
        assert numer.n_total == 150

    def test_n_max_per_modality_event_aligned(self, tmp_path: Path) -> None:
        # Two modalities with different object density: 'jets' (4/event), 'leps' (1/event).
        # Both see the same 40 events/batch. With event-based counting they reach n_max
        # together and both end up fitted on the SAME number of events - not truncated by
        # the densest modality (old behaviour: a global break the moment 'jets' filled up).
        batches: list[dict[str, tuple]] = []
        for _ in range(5):
            jcols, jlay = _padded_modality(B=40, N=4)
            lcols, llay = _padded_modality(B=40, N=1)
            batches.append({"jets": (jcols, jlay, {}), "leps": (lcols, llay, {})})

        loader = _StubLoader(batches)

        ds = DatasetScaler(
            dataloader=loader,  # type: ignore[arg-type]
            modalities={"jets": ["jet_pt"], "leps": ["jet_pt"]},
            numer_scaler_type="standard",
            categ_scaler_type=None,
            scaler_save_path=str(tmp_path),
            n_max=100,
        )
        ds.feature_scale()

        jets = ds.numer_scalers["jets"]
        leps = ds.numer_scalers["leps"]
        assert isinstance(jets, NumericalFeatureScaler) and isinstance(leps, NumericalFeatureScaler)
        assert jets.is_fitted and leps.is_fitted
        # both counted EVENTS, so identical totals despite 4x vs 1x object density
        assert jets.n_total == leps.n_total == 120  # 40 * 3 = 120 >= 100 at batch 3

    def test_round_trip_via_loaded_pickle(self, tmp_path: Path) -> None:
        """Sanity: the saved standard-scaler pickle contains a fitted sklearn StandardScaler."""
        ev_cols, ev_layout = _events_modality(B=64, seed=7)
        loader = _StubLoader([{"events": (ev_cols, ev_layout, {})}])

        ds = DatasetScaler(
            dataloader=loader,  # type: ignore[arg-type]
            modalities={"events": ["pt", "eta"]},
            numer_scaler_type="standard",
            categ_scaler_type=None,
            scaler_save_path=str(tmp_path),
            extra_hash="h",
            postfix_prefix="src",
        )
        ds.feature_scale()

        # loadable via NumericalFeatureScaler.load with the same column list + postfix + hash
        loader_scaler = NumericalFeatureScaler("standard", save_path=str(tmp_path))
        loaded = loader_scaler.load(["eta", "pt"], postfix="src_events", extra_hash="h")
        assert loaded is not None
        assert loaded.is_fitted

        # raw pickle contains scaler state
        pkls = list(tmp_path.glob("standard_*_src_events.p"))
        assert pkls, "expected at least one pickle"
        with pkls[0].open("rb") as f:
            blob = pickle.load(f)
        assert blob["is_fitted"] is True

    @pytest.mark.skipif(not HAS_ONNX, reason="onnx or onnxruntime not installed")
    def test_onnx_export_standalone_numer_scaler(self, standard_scaler: NumericalFeatureScaler) -> None:
        """`NNStandardScaler` (dense tensor API) remains ONNX-exportable.

        The new dataset scaler is a fit-side driver, not an nn.Module, so it
        is not itself ONNX-exported.
        """
        import onnx
        import onnxruntime as ort

        nn_scaler = NNStandardScaler(standard_scaler, column_names=["c0", "c1"])
        nn_scaler.eval()

        x = torch.randn(4, 2)
        ref = nn_scaler(x.clone())

        onnx_path = ONNX_DATA_DIR / "standard_scaler.onnx"
        torch.onnx.export(
            nn_scaler,
            (x.clone(),),
            str(onnx_path),
            input_names=["x"],
            output_names=["y"],
            dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
            opset_version=17,
            external_data=False,
        )

        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)

        sess = ort.InferenceSession(str(onnx_path))
        ort_out = sess.run(None, {"x": x.numpy()})
        np.testing.assert_allclose(ort_out[0], ref.numpy(), rtol=1e-5)
