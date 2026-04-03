from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from f9columnar.ml.nn_scalers import NNCategoricalScaler, NNDatasetScaler, NNMinMaxScaler, NNStandardScaler
from f9columnar.ml.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from f9columnar.utils.data_containers import ColumnSelection, DatasetColumn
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
            NNStandardScaler(scaler)

    def test_forward_matches_sklearn(self, standard_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNStandardScaler(standard_scaler)

        data = np.array([[2.0, 3.0], [6.0, 7.0]])
        expected = standard_scaler.transform(data)

        x = torch.tensor(data, dtype=torch.float32)
        result = nn_scaler(x).numpy()

        np.testing.assert_allclose(result, expected, rtol=1e-5)

    def test_inverse_matches_sklearn(self, standard_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNStandardScaler(standard_scaler)

        data = np.array([[2.0, 3.0], [6.0, 7.0]])
        scaled = standard_scaler.transform(data)

        x = torch.tensor(scaled, dtype=torch.float32)
        result = nn_scaler.inverse(x).numpy()

        np.testing.assert_allclose(result, data, rtol=1e-5)

    def test_roundtrip(self, standard_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNStandardScaler(standard_scaler)

        x = torch.tensor([[1.5, 3.5], [5.5, 7.5]], dtype=torch.float32)
        roundtripped = nn_scaler.inverse(nn_scaler(x))

        np.testing.assert_allclose(roundtripped.numpy(), x.numpy(), rtol=1e-5)

    def test_buffers_in_state_dict(self, standard_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNStandardScaler(standard_scaler)
        state = nn_scaler.state_dict()
        assert "mean" in state
        assert "scale" in state

    def test_no_grad(self, standard_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNStandardScaler(standard_scaler)
        x = torch.tensor([[1.0, 2.0]], dtype=torch.float32, requires_grad=True)
        y = nn_scaler(x)
        assert not y.requires_grad


# NNMinMaxScaler


class TestNNMinMaxScaler:
    def test_not_fitted_raises(self) -> None:
        scaler = NumericalFeatureScaler("minmax")
        with pytest.raises(ValueError, match="fitted"):
            NNMinMaxScaler(scaler)

    def test_forward_matches_sklearn(self, minmax_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNMinMaxScaler(minmax_scaler)

        data = np.array([[2.0, 3.0], [6.0, 7.0]])
        expected = minmax_scaler.transform(data)

        x = torch.tensor(data, dtype=torch.float32)
        result = nn_scaler(x).numpy()

        np.testing.assert_allclose(result, expected, rtol=1e-5)

    def test_inverse_matches_sklearn(self, minmax_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNMinMaxScaler(minmax_scaler)

        data = np.array([[2.0, 3.0], [6.0, 7.0]])
        scaled = minmax_scaler.transform(data)

        x = torch.tensor(scaled, dtype=torch.float32)
        result = nn_scaler.inverse(x).numpy()

        np.testing.assert_allclose(result, data, rtol=1e-5)

    def test_roundtrip(self, minmax_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNMinMaxScaler(minmax_scaler)

        x = torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.float32)
        roundtripped = nn_scaler.inverse(nn_scaler(x))

        np.testing.assert_allclose(roundtripped.numpy(), x.numpy(), rtol=1e-5)

    def test_output_range(self, minmax_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNMinMaxScaler(minmax_scaler)

        # Use values within training range
        x = torch.tensor([[1.0, 2.0], [7.0, 8.0]], dtype=torch.float32)
        result = nn_scaler(x)

        assert result.min() >= 0.0 - 1e-6
        assert result.max() <= 1.0 + 1e-6

    def test_buffers_in_state_dict(self, minmax_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNMinMaxScaler(minmax_scaler)
        state = nn_scaler.state_dict()
        assert "data_min" in state
        assert "data_range" in state
        assert "feature_min" in state
        assert "feature_range" in state

    def test_no_grad(self, minmax_scaler: NumericalFeatureScaler) -> None:
        nn_scaler = NNMinMaxScaler(minmax_scaler)
        x = torch.tensor([[1.0, 2.0]], dtype=torch.float32, requires_grad=True)
        y = nn_scaler(x)
        assert not y.requires_grad


# NNCategoricalScaler


class TestNNCategoricalScaler:
    def test_not_fitted_raises(self) -> None:
        scaler = CategoricalFeatureScaler("categorical")
        with pytest.raises(ValueError, match="fitted"):
            NNCategoricalScaler(scaler)

    def test_forward_maps_to_indices(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler)

        # categories after save are sorted: col0: {-1.0: 0, 0.0: 1, 1.0: 2}, col1: {-2.0: 0, 0.0: 1, 1.0: 2, 2.0: 3}
        x = torch.tensor([[0.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
        result = nn_scaler(x)

        assert result.dtype == torch.long
        expected = torch.tensor([[1, 1], [2, 3]], dtype=torch.long)
        torch.testing.assert_close(result, expected)

    def test_forward_preserves_invalid_token(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler)

        inv = float(INVALID_CATEG_TOKEN)
        x = torch.tensor([[0.0, inv], [inv, 1.0]], dtype=torch.float32)
        result = nn_scaler(x)

        assert result[0, 1].item() == int(INVALID_CATEG_TOKEN)
        assert result[1, 0].item() == int(INVALID_CATEG_TOKEN)
        assert result[0, 0].item() == 1
        assert result[1, 1].item() == 2

    def test_inverse_maps_to_original(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler)

        x = torch.tensor([[0, 0], [2, 3]], dtype=torch.long)
        result = nn_scaler.inverse(x)

        assert result.dtype == torch.float32
        expected = torch.tensor([[-1.0, -2.0], [1.0, 2.0]], dtype=torch.float32)
        torch.testing.assert_close(result, expected)

    def test_inverse_preserves_invalid_token(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler)

        inv = int(INVALID_CATEG_TOKEN)
        x = torch.tensor([[0, inv], [inv, 1]], dtype=torch.long)
        result = nn_scaler.inverse(x)

        assert result[0, 1].item() == float(INVALID_CATEG_TOKEN)
        assert result[1, 0].item() == float(INVALID_CATEG_TOKEN)
        assert result[0, 0].item() == -1.0
        assert result[1, 1].item() == 0.0

    def test_roundtrip(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler)

        x = torch.tensor([[-1.0, 1.0], [1.0, -2.0]], dtype=torch.float32)
        indices = nn_scaler(x)
        recovered = nn_scaler.inverse(indices)

        torch.testing.assert_close(recovered, x)

    def test_negative_values_map_to_positive_indices(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler)

        x = torch.tensor([[-1.0, -2.0]], dtype=torch.float32)
        result = nn_scaler(x)

        assert (result >= 0).all()
        expected = torch.tensor([[0, 0]], dtype=torch.long)
        torch.testing.assert_close(result, expected)

    def test_3d_input(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler)

        x = torch.tensor([[[-1.0, -2.0], [1.0, 1.0]], [[0.0, 2.0], [1.0, 0.0]]], dtype=torch.float32)
        result = nn_scaler(x)

        assert result.shape == (2, 2, 2)
        expected = torch.tensor([[[0, 0], [2, 2]], [[1, 3], [2, 1]]], dtype=torch.long)
        torch.testing.assert_close(result, expected)

    def test_buffers_in_state_dict(self, categ_scaler: CategoricalFeatureScaler) -> None:
        nn_scaler = NNCategoricalScaler(categ_scaler)
        state = nn_scaler.state_dict()
        assert "category_keys" in state
        assert "n_categories" in state


# NNDatasetScaler


def _make_dataset_column(
    name: str,
    numer_cols: list[str],
    categ_cols: list[str],
    shape: tuple[int, ...],
    pad_value: float | None = None,
) -> DatasetColumn:
    all_cols = numer_cols + categ_cols
    return DatasetColumn(
        column_name=name,
        all_columns=all_cols,
        used_columns=all_cols,
        extra_columns=[],
        numer_columns=numer_cols,
        categ_columns=categ_cols,
        numer_columns_idx=np.arange(len(numer_cols)),
        categ_columns_idx=np.arange(len(numer_cols), len(numer_cols) + len(categ_cols)),
        shape=shape,
        pad_value=pad_value,
        max_length=None,
        labels=None,
    )


@pytest.fixture()
def dataset_scaler(tmp_path: pytest.TempPathFactory) -> tuple[NNDatasetScaler, ColumnSelection]:
    """Build an NNDatasetScaler with events (2D, 2 numer + 1 categ) and electrons (3D, 2 numer + 1 categ)."""
    selection = ColumnSelection()
    selection["events"] = _make_dataset_column("events", ["pt", "eta"], ["type"], shape=(100, 3))
    selection["electrons"] = _make_dataset_column(
        "electrons", ["el_pt", "el_eta"], ["el_type"], shape=(100, 4, 3), pad_value=0.0
    )

    # fit numerical scalers
    numer_data = np.random.RandomState(42).randn(200, 2).astype(np.float32)

    ev_numer = NumericalFeatureScaler("standard")
    ev_numer.fit(numer_data)
    ev_numer.force_fit()

    el_numer = NumericalFeatureScaler("standard")
    el_numer.fit(numer_data * 0.5 + 1.0)
    el_numer.force_fit()

    # fit categorical scalers
    categ_data = np.array([[0], [1], [2], [0], [1]], dtype=np.float64)

    ev_categ = CategoricalFeatureScaler("categorical", save_path=str(tmp_path / "ev"))  # type: ignore[operator]
    ev_categ.fit(categ_data)
    ev_categ.save()

    el_categ = CategoricalFeatureScaler("categorical", save_path=str(tmp_path / "el"))  # type: ignore[operator]
    el_categ.fit(categ_data)
    el_categ.save()

    scaler_util = SimpleNamespace(
        numer_feature_scaler_dct={"events": ev_numer, "electrons": el_numer},
        categ_feature_scaler_dct={"events": ev_categ, "electrons": el_categ},
        disable_numer_scaling=False,
        disable_categ_scaling=False,
    )

    nn_scaler = NNDatasetScaler(scaler_util, selection)  # type: ignore[arg-type]
    return nn_scaler, selection


class TestNNDatasetScaler:
    def test_forward_shapes(self, dataset_scaler: tuple[NNDatasetScaler, ColumnSelection]) -> None:
        nn_scaler, _ = dataset_scaler

        X_events = torch.randn(8, 3)
        X_electrons = torch.randn(8, 4, 3)

        X_ev_out, Xs_out = nn_scaler(X_events, [X_electrons])

        assert X_ev_out.shape == (8, 3)
        assert len(Xs_out) == 1
        assert Xs_out[0].shape == (8, 4, 3)

    def test_forward_scales_numer_columns(self, dataset_scaler: tuple[NNDatasetScaler, ColumnSelection]) -> None:
        nn_scaler, _ = dataset_scaler

        X_events = torch.tensor([[1.0, 2.0, 0.0]], dtype=torch.float32)
        X_events_orig = X_events.clone()

        X_ev_out, _ = nn_scaler(X_events, [])

        # numerical columns (0, 1) should be scaled in the output
        assert not torch.equal(X_ev_out[:, :2], X_events_orig[:, :2])
        # input should NOT be modified (clone inside scaler)
        assert torch.equal(X_events, X_events_orig)

    def test_forward_scales_categ_columns(self, dataset_scaler: tuple[NNDatasetScaler, ColumnSelection]) -> None:
        nn_scaler, _ = dataset_scaler

        # categ column has categories {0.0: 0, 1.0: 1, 2.0: 2}
        X_events = torch.tensor([[0.5, 0.5, 2.0]], dtype=torch.float32)
        X_events_orig = X_events.clone()

        X_ev_out, _ = nn_scaler(X_events, [])

        # categ value 2.0 should be mapped to index 2.0 (cast back to float)
        assert X_ev_out[0, 2].item() == 2.0
        # input should NOT be modified
        assert torch.equal(X_events, X_events_orig)

        # verify that an unknown value gets mapped to invalid token
        X_events2 = torch.tensor([[0.5, 0.5, 99.0]], dtype=torch.float32)
        X_ev_out2, _ = nn_scaler(X_events2, [])
        assert X_ev_out2[0, 2].item() == float(INVALID_CATEG_TOKEN)

    def test_inverse_roundtrip(self, dataset_scaler: tuple[NNDatasetScaler, ColumnSelection]) -> None:
        nn_scaler, _ = dataset_scaler

        # use valid category values in categ column
        X_events = torch.tensor([[1.0, 2.0, 0.0], [-0.5, 0.3, 1.0]], dtype=torch.float32)
        X_electrons = torch.tensor([[[0.1, 0.2, 2.0], [0.3, 0.4, 0.0]]], dtype=torch.float32)

        X_ev_orig = X_events.clone()
        X_el_orig = X_electrons.clone()

        X_ev_scaled, Xs_scaled = nn_scaler(X_events, [X_electrons])
        X_ev_inv, Xs_inv = nn_scaler.inverse(X_ev_scaled, Xs_scaled)

        np.testing.assert_allclose(X_ev_inv[:, :2].numpy(), X_ev_orig[:, :2].numpy(), rtol=1e-5)  # type: ignore[index]
        np.testing.assert_allclose(Xs_inv[0][..., :2].numpy(), X_el_orig[..., :2].numpy(), rtol=1e-5)  # type: ignore[index]

    @pytest.mark.skipif(not HAS_ONNX, reason="onnx or onnxruntime not installed")
    def test_onnx_export(self, dataset_scaler: tuple[NNDatasetScaler, ColumnSelection]) -> None:
        import onnx
        import onnxruntime as ort

        nn_scaler, _ = dataset_scaler
        nn_scaler.eval()

        X_events = torch.randn(4, 3)
        X_electrons = torch.randn(4, 4, 3)

        # get pytorch reference output
        X_ev_ref, Xs_ref = nn_scaler(X_events.clone(), [X_electrons.clone()])

        # export to ONNX file
        onnx_path = ONNX_DATA_DIR / "dataset_scaler.onnx"
        torch.onnx.export(
            nn_scaler,
            (X_events.clone(), [X_electrons.clone()]),
            str(onnx_path),
            input_names=["X_events", "X_electrons"],
            output_names=["Y_events", "Y_electrons"],
            dynamic_axes={
                "X_events": {0: "batch"},
                "X_electrons": {0: "batch"},
                "Y_events": {0: "batch"},
                "Y_electrons": {0: "batch"},
            },
            opset_version=17,
            external_data=False,
        )

        # load from disk and validate with onnxruntime
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)

        sess = ort.InferenceSession(str(onnx_path))
        ort_out = sess.run(None, {"X_events": X_events.numpy(), "X_electrons": X_electrons.numpy()})

        np.testing.assert_allclose(ort_out[0], X_ev_ref.numpy(), rtol=1e-5)
        np.testing.assert_allclose(ort_out[1], Xs_ref[0].numpy(), rtol=1e-5)

    @pytest.mark.skipif(not HAS_ONNX, reason="onnx or onnxruntime not installed")
    def test_onnx_export_numer_only(self) -> None:
        """ONNX export works when there are no categorical columns."""
        import onnx
        import onnxruntime as ort

        selection = ColumnSelection()
        selection["events"] = _make_dataset_column("events", ["pt", "eta"], [], shape=(100, 2))

        numer_data = np.random.RandomState(0).randn(50, 2).astype(np.float32)
        ev_numer = NumericalFeatureScaler("standard")
        ev_numer.fit(numer_data)
        ev_numer.force_fit()

        scaler_util = SimpleNamespace(
            numer_feature_scaler_dct={"events": ev_numer},
            categ_feature_scaler_dct={"events": None},
            disable_numer_scaling=False,
            disable_categ_scaling=True,
        )
        nn_scaler = NNDatasetScaler(scaler_util, selection)  # type: ignore[arg-type]
        nn_scaler.eval()

        X_events = torch.randn(4, 2)

        X_ev_ref, _ = nn_scaler(X_events.clone(), [])

        # export to ONNX file
        onnx_path = ONNX_DATA_DIR / "numer_only_scaler.onnx"
        torch.onnx.export(
            nn_scaler,
            (X_events.clone(), []),
            str(onnx_path),
            input_names=["X_events"],
            output_names=["Y_events"],
            opset_version=17,
            external_data=False,
        )

        # load from disk and validate with onnxruntime
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)

        sess = ort.InferenceSession(str(onnx_path))
        ort_out = sess.run(None, {"X_events": X_events.numpy()})

        np.testing.assert_allclose(ort_out[0], X_ev_ref.numpy(), rtol=1e-5)
