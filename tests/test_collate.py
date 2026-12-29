from __future__ import annotations

import math
from typing import Any, cast

import awkward as ak
import numpy as np
import pytest
import torch
from f9columnar.ml.collate import AwkwardCollate, ModalitiesDict, ModalityBatch, SourceBatch

from tests.conftest import ArrayDataset

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def jagged_ak_array() -> ak.Array:
    """3 events with varying jet/lep multiplicities and flat-event fields."""
    return ak.Array(
        {
            "jet_pt": [[30.0, 50.0, 10.0], [], [20.0, 40.0]],
            "jet_eta": [[0.1, 0.2, 0.3], [], [0.4, 0.5]],
            "jet_phi": [[1.1, 1.2, 1.3], [], [1.4, 1.5]],
            "lep_pt": [[80.0, 60.0], [70.0], [90.0]],
            "lep_eta": [[-1.0, -2.0], [-3.0], [-4.0]],
            "met_pt": np.array([100.0, 200.0, 300.0], dtype=np.float32),
            "n_jet": np.array([3, 0, 2], dtype=np.int32),
            "run_number": np.array([1001, 1002, 1003], dtype=np.int64),
        }
    )


@pytest.fixture
def jagged_modalities() -> dict[str, list[str]]:
    return {
        "jets": ["jet_pt", "jet_eta", "jet_phi"],
        "leptons": ["lep_pt", "lep_eta"],
        "events": ["met_pt", "n_jet"],
    }


# ---------------------------------------------------------------------------
# ModalityBatch
# ---------------------------------------------------------------------------


class TestModalityBatch:
    def test_flat_layout(self) -> None:
        cols = {"x": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
        mb = ModalityBatch(cols)

        assert mb.is_varlen is False
        assert mb.cu_seqlens is None
        assert mb.max_seqlen is None
        assert mb.valid is None
        assert mb.n_events == 3
        assert isinstance(mb["x"], torch.Tensor)
        assert mb["x"].dtype == torch.float32
        np.testing.assert_array_equal(mb["x"].numpy(), [1.0, 2.0, 3.0])

    def test_varlen_layout_auto_max_seqlen(self) -> None:
        cols = {"pt": np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32)}
        cu = np.array([0, 3, 3, 5], dtype=np.int32)
        mb = ModalityBatch(cols, cu_seqlens=cu)

        assert mb.is_varlen is True
        assert mb.cu_seqlens is not None
        assert mb.cu_seqlens.dtype == torch.int32
        assert mb.max_seqlen == 3
        assert mb.valid is None
        assert mb.n_events == 3

    def test_varlen_layout_explicit_max_seqlen_overrides(self) -> None:
        cu = np.array([0, 2, 4], dtype=np.int32)
        mb = ModalityBatch({"x": np.zeros(4)}, cu_seqlens=cu, max_seqlen=10)
        assert mb.max_seqlen == 10

    def test_varlen_layout_empty_lengths(self) -> None:
        cu = np.array([0], dtype=np.int32)
        mb = ModalityBatch({"x": np.zeros(0)}, cu_seqlens=cu)
        assert mb.n_events == 0
        assert mb.max_seqlen is None  # auto-derive falls through when shape[0] <= 1

    def test_dense_layout(self) -> None:
        cols = {"pt": np.zeros((3, 4), dtype=np.float32)}
        valid = np.array(
            [[True, True, False, False], [False, False, False, False], [True, True, True, False]],
            dtype=np.bool_,
        )
        mb = ModalityBatch(cols, valid=valid)

        assert mb.is_varlen is False
        assert mb.cu_seqlens is None
        assert mb.max_seqlen is None
        assert mb.valid is not None
        assert mb.valid.dtype == torch.bool
        assert mb.n_events == 3

    def test_numpy_to_tensor_conversion(self) -> None:
        mb = ModalityBatch(
            {"a": np.array([1, 2], dtype=np.int64)},
            cu_seqlens=np.array([0, 1, 2], dtype=np.int32),
            valid=np.array([[True], [False]]),
            metadata={"m": np.array([7.0])},
        )
        assert isinstance(mb["a"], torch.Tensor)
        assert isinstance(mb.cu_seqlens, torch.Tensor)
        assert isinstance(mb.valid, torch.Tensor)
        assert isinstance(mb.metadata["m"], torch.Tensor)

    def test_existing_tensor_passes_through(self) -> None:
        t = torch.tensor([1.0, 2.0])
        mb = ModalityBatch({"x": t})
        assert mb["x"] is t

    def test_n_events_no_layout_no_columns(self) -> None:
        mb = ModalityBatch({})
        assert mb.n_events == 0

    def test_n_events_uses_first_column_when_flat(self) -> None:
        mb = ModalityBatch({"x": np.zeros(7), "y": np.zeros(7)})
        assert mb.n_events == 7

    def test_setitem_and_contains(self) -> None:
        mb = ModalityBatch({"x": np.array([1, 2])})
        mb["y"] = np.array([3, 4])
        assert "y" in mb and "x" in mb
        assert isinstance(mb["y"], torch.Tensor)

    def test_get_returns_default(self) -> None:
        mb = ModalityBatch({"x": np.array([1])})
        assert mb.get("missing", "default") == "default"
        assert mb.get("x") is mb["x"]

    def test_keys_and_items(self) -> None:
        mb = ModalityBatch({"a": np.array([1]), "b": np.array([2])})
        assert mb.keys() == ["a", "b"]
        assert dict(mb.items()).keys() == {"a", "b"}

    def test_to_dict_flat(self) -> None:
        mb = ModalityBatch({"x": np.array([1.0])})
        cols, layout, meta = mb.to_dict()
        assert "cu_seqlens" not in layout
        assert "max_seqlen" not in layout
        assert "valid" not in layout
        assert "x" in cols
        assert meta == {}

    def test_to_dict_varlen(self) -> None:
        mb = ModalityBatch(
            {"x": np.zeros(5)},
            cu_seqlens=np.array([0, 3, 5], dtype=np.int32),
        )
        _, layout, _ = mb.to_dict()
        assert "cu_seqlens" in layout
        assert layout["max_seqlen"] == 3
        assert "valid" not in layout

    def test_to_dict_dense(self) -> None:
        mb = ModalityBatch(
            {"x": np.zeros((2, 3))},
            valid=np.ones((2, 3), dtype=np.bool_),
        )
        _, layout, _ = mb.to_dict()
        assert "valid" in layout
        assert "cu_seqlens" not in layout

    def test_to_dict_max_seqlen_zero_when_none(self) -> None:
        # If cu_seqlens is provided but max_seqlen not derivable, to_dict surfaces 0.
        mb = ModalityBatch({"x": np.zeros(0)}, cu_seqlens=np.array([0], dtype=np.int32))
        _, layout, _ = mb.to_dict()
        assert layout["cu_seqlens"] is mb.cu_seqlens
        assert layout["max_seqlen"] == 0

    def test_repr(self) -> None:
        mb_flat = ModalityBatch({"x": np.zeros(2)})
        mb_var = ModalityBatch({"x": np.zeros(0)}, cu_seqlens=np.array([0, 0, 0], dtype=np.int32))
        mb_dense = ModalityBatch({"x": np.zeros((2, 3))}, valid=np.ones((2, 3), dtype=np.bool_))
        assert "flat" in repr(mb_flat)
        assert "varlen" in repr(mb_var)
        assert "dense" in repr(mb_dense)


# ---------------------------------------------------------------------------
# SourceBatch
# ---------------------------------------------------------------------------


class TestSourceBatch:
    def test_setitem_typecheck(self) -> None:
        sb = SourceBatch()
        with pytest.raises(TypeError):
            sb["jets"] = "not a modality batch"  # type: ignore[assignment]

    def test_basic_access(self) -> None:
        sb = SourceBatch()
        mb = ModalityBatch({"x": np.zeros(2)})
        sb["jets"] = mb
        assert "jets" in sb
        assert sb["jets"] is mb
        assert len(sb) == 1
        assert sb.keys() == ["jets"]
        assert sb.values() == [mb]
        assert dict(sb.items()) == {"jets": mb}

    def test_n_events_empty_raises(self) -> None:
        sb = SourceBatch()
        with pytest.raises(RuntimeError):
            sb.n_events  # noqa: B018
        with pytest.raises(RuntimeError):
            sb.dim  # noqa: B018

    def test_n_events_prefers_events_modality(self) -> None:
        sb = SourceBatch()
        sb["jets"] = ModalityBatch({"x": np.zeros(7)}, cu_seqlens=np.array([0, 3, 5, 7], dtype=np.int32))
        sb["events"] = ModalityBatch({"met": np.zeros(3)})
        assert sb.n_events == 3
        assert sb.dim == 3

    def test_n_events_skips_varlen_when_no_events_key(self) -> None:
        sb = SourceBatch()
        sb["jets"] = ModalityBatch({"x": np.zeros(5)}, cu_seqlens=np.array([0, 3, 5], dtype=np.int32))
        sb["leptons"] = ModalityBatch({"y": np.zeros((2, 4))}, valid=np.ones((2, 4), dtype=np.bool_))
        assert sb.n_events == 2  # leptons (dense) wins over jets (varlen)

    def test_n_events_falls_back_to_first_when_all_varlen(self) -> None:
        sb = SourceBatch()
        sb["jets"] = ModalityBatch({"x": np.zeros(5)}, cu_seqlens=np.array([0, 3, 5], dtype=np.int32))
        sb["leps"] = ModalityBatch({"x": np.zeros(2)}, cu_seqlens=np.array([0, 1, 2], dtype=np.int32))
        assert sb.n_events == 2  # falls back to first modality

    def test_to_dict_without_metadata(self) -> None:
        sb = SourceBatch()
        sb["jets"] = ModalityBatch({"x": np.zeros(2)})
        out = sb.to_dict()
        assert "jets" in out
        assert "metadata" not in out
        cols, layout, meta = out["jets"]
        assert "x" in cols
        assert layout == {}
        assert meta == {}

    def test_to_dict_with_metadata(self) -> None:
        sb = SourceBatch()
        sb["jets"] = ModalityBatch({"x": np.zeros(2)})
        sb.metadata = {"combined_max_seqlen": 7}
        out = sb.to_dict()
        assert "metadata" in out
        cols, layout, meta = out["metadata"]
        assert cols == {} and meta == {}
        assert layout["combined_max_seqlen"] == 7


# ---------------------------------------------------------------------------
# AwkwardCollate — construction + helpers
# ---------------------------------------------------------------------------


class TestCollateConfig:
    def test_invalid_layout_raises(self) -> None:
        with pytest.raises(ValueError):
            AwkwardCollate(modalities={"jets": ["jet_pt"]}, layout="bogus")  # type: ignore[arg-type]

    def test_max_length_for_none(self) -> None:
        c = AwkwardCollate(modalities={"j": ["jet_pt"]})
        assert c.max_length_for("j") is None

    def test_max_length_for_int_applies_to_all(self) -> None:
        c = AwkwardCollate(modalities={"j": ["jet_pt"]}, max_lengths=8)
        assert c.max_length_for("j") == 8
        assert c.max_length_for("anything") == 8

    def test_max_length_for_dict_returns_none_on_miss(self) -> None:
        c = AwkwardCollate(modalities={"j": ["jet_pt"]}, max_lengths={"j": 5})
        assert c.max_length_for("j") == 5
        assert c.max_length_for("absent") is None

    def test_pad_value_for_scalar(self) -> None:
        c = AwkwardCollate(modalities={"j": ["jet_pt"]}, pad_values=3.5)
        assert c._pad_value_for("j") == pytest.approx(3.5)
        assert c._pad_value_for("other") == pytest.approx(3.5)

    def test_pad_value_for_dict_default_zero(self) -> None:
        c = AwkwardCollate(modalities={"j": ["jet_pt"]}, pad_values={"j": -1.0})
        assert c._pad_value_for("j") == pytest.approx(-1.0)
        assert c._pad_value_for("absent") == pytest.approx(0.0)

    def test_ak_inner_dtype_jagged_and_flat(self) -> None:
        arr = ak.Array({"jet_pt": [[1.0, 2.0], [3.0]], "met_pt": np.array([1, 2], dtype=np.int32)})
        assert AwkwardCollate._ak_inner_dtype(arr["jet_pt"]) == np.dtype(np.float64)
        assert AwkwardCollate._ak_inner_dtype(arr["met_pt"]) == np.dtype(np.int32)


# ---------------------------------------------------------------------------
# AwkwardCollate — sorting
# ---------------------------------------------------------------------------


class TestSorting:
    def test_sort_descending_within_modality(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt", "jet_eta", "jet_phi"]},
            sort_by_variable={"jets": "jet_pt"},
        )
        sorted_arr = c._sort_modalities(jagged_ak_array)

        # Event 0 jet_pt was [30, 50, 10] → sorted [50, 30, 10]; perm = [1, 0, 2]
        np.testing.assert_array_equal(sorted_arr["jet_pt"][0].to_list(), [50.0, 30.0, 10.0])
        np.testing.assert_array_equal(sorted_arr["jet_eta"][0].to_list(), [0.2, 0.1, 0.3])
        np.testing.assert_array_equal(sorted_arr["jet_phi"][0].to_list(), [1.2, 1.1, 1.3])
        # Empty event remains empty
        assert sorted_arr["jet_pt"][1].to_list() == []
        # Event 2 jet_pt was [20, 40] → sorted [40, 20]; perm = [1, 0]
        np.testing.assert_array_equal(sorted_arr["jet_pt"][2].to_list(), [40.0, 20.0])
        np.testing.assert_array_equal(sorted_arr["jet_eta"][2].to_list(), [0.5, 0.4])

    def test_sort_does_not_affect_other_modalities(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt", "jet_eta"], "leptons": ["lep_pt"]},
            sort_by_variable={"jets": "jet_pt"},
        )
        sorted_arr = c._sort_modalities(jagged_ak_array)
        # leptons not sorted: lep_pt event 0 stays [80, 60]
        assert sorted_arr["lep_pt"][0].to_list() == [80.0, 60.0]

    def test_sort_skips_flat_fields(self, jagged_ak_array: ak.Array) -> None:
        # jet_pt is jagged but include a flat field too — flat must be untouched.
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt", "met_pt"]},
            sort_by_variable={"jets": "jet_pt"},
        )
        sorted_arr = c._sort_modalities(jagged_ak_array)
        np.testing.assert_array_equal(ak.to_numpy(sorted_arr["met_pt"]), [100.0, 200.0, 300.0])

    def test_sort_field_none_is_skipped(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt"]},
            sort_by_variable={"jets": None},
        )
        sorted_arr = c._sort_modalities(jagged_ak_array)
        # Unchanged
        assert sorted_arr["jet_pt"][0].to_list() == [30.0, 50.0, 10.0]

    def test_sort_missing_field_raises(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt"]},
            sort_by_variable={"jets": "jet_does_not_exist"},
        )
        with pytest.raises(RuntimeError, match="not found"):
            c._sort_modalities(jagged_ak_array)


# ---------------------------------------------------------------------------
# AwkwardCollate — varlen grouping
# ---------------------------------------------------------------------------


class TestVarlenGrouping:
    def test_cu_seqlens_correct_for_jagged_modality(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(modalities={"jets": ["jet_pt", "jet_eta"]})
        arrays_dct, culens_dct = c._group_ak_fields_varlen(jagged_ak_array)

        cu = culens_dct["jets"]
        assert cu is not None
        assert cu.dtype == np.int32
        np.testing.assert_array_equal(cu, [0, 3, 3, 5])

    def test_jagged_values_packed_correctly(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(modalities={"jets": ["jet_pt", "jet_eta"]})
        arrays_dct, _ = c._group_ak_fields_varlen(jagged_ak_array)

        np.testing.assert_array_equal(arrays_dct["jets"]["jet_pt"], [30.0, 50.0, 10.0, 20.0, 40.0])
        np.testing.assert_array_equal(arrays_dct["jets"]["jet_eta"], [0.1, 0.2, 0.3, 0.4, 0.5])

    def test_flat_modality_has_no_culens(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(modalities={"events": ["met_pt", "n_jet"]})
        arrays_dct, culens_dct = c._group_ak_fields_varlen(jagged_ak_array)

        assert culens_dct["events"] is None
        np.testing.assert_array_equal(arrays_dct["events"]["met_pt"], [100.0, 200.0, 300.0])
        np.testing.assert_array_equal(arrays_dct["events"]["n_jet"], [3, 0, 2])

    def test_missing_field_silently_skipped(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(modalities={"jets": ["jet_pt", "absent_field"]})
        arrays_dct, _ = c._group_ak_fields_varlen(jagged_ak_array)
        assert "absent_field" not in arrays_dct["jets"]
        assert "jet_pt" in arrays_dct["jets"]

    def test_results_are_contiguous(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(modalities={"jets": ["jet_pt"], "events": ["met_pt"]})
        arrays_dct, _ = c._group_ak_fields_varlen(jagged_ak_array)
        assert arrays_dct["jets"]["jet_pt"].flags["C_CONTIGUOUS"]
        assert arrays_dct["events"]["met_pt"].flags["C_CONTIGUOUS"]

    def test_max_lengths_keeps_the_first_objects_after_the_sort(self, jagged_ak_array: ak.Array) -> None:
        collate = AwkwardCollate(
            modalities={"jets": ["jet_pt"], "leptons": ["lep_pt"], "events": ["met_pt"]},
            sort_by_variable={"jets": "jet_pt"},
            modalities_metadata={"jets": ["jet_eta", "n_jet"]},
            max_lengths={"jets": 2},
        )
        batch, _ = collate((jagged_ak_array, {}))
        columns, layout, metadata = batch["jets"]

        # the jets of the first event have a pt of 30, 50 and 10, the second event has none
        assert columns["jet_pt"].tolist() == [50.0, 30.0, 40.0, 20.0]
        assert metadata["jet_eta"].tolist() == pytest.approx([0.2, 0.1, 0.5, 0.4])
        assert metadata["n_jet"].tolist() == [3, 0, 2]
        assert cast(torch.Tensor, layout["cu_seqlens"]).tolist() == [0, 2, 2, 4]
        assert layout["max_seqlen"] == 2

        # the leptons have no cap
        plain, _ = AwkwardCollate({"leptons": ["lep_pt"]})((jagged_ak_array, {}))
        assert torch.equal(batch["leptons"][0]["lep_pt"], plain["leptons"][0]["lep_pt"])


# ---------------------------------------------------------------------------
# AwkwardCollate — padding grouping
# ---------------------------------------------------------------------------


class TestPaddingGrouping:
    def test_target_n_uses_max_count_when_no_max_length(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(modalities={"jets": ["jet_pt", "jet_eta"]}, layout="padding")
        arrays_dct, valid_dct = c._group_ak_fields_padding(jagged_ak_array)

        assert arrays_dct["jets"]["jet_pt"].shape == (3, 3)
        np.testing.assert_array_equal(
            arrays_dct["jets"]["jet_pt"],
            np.array([[30.0, 50.0, 10.0], [0.0, 0.0, 0.0], [20.0, 40.0, 0.0]]),
        )

    def test_valid_mask_correct(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(modalities={"jets": ["jet_pt"]}, layout="padding")
        _, valid_dct = c._group_ak_fields_padding(jagged_ak_array)
        valid = valid_dct["jets"]
        assert valid is not None
        assert valid.dtype == np.bool_
        np.testing.assert_array_equal(
            valid,
            np.array(
                [[True, True, True], [False, False, False], [True, True, False]],
                dtype=np.bool_,
            ),
        )

    def test_max_lengths_clip_when_smaller(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt"]},
            layout="padding",
            max_lengths={"jets": 2},
        )
        arrays_dct, valid_dct = c._group_ak_fields_padding(jagged_ak_array)

        assert arrays_dct["jets"]["jet_pt"].shape == (3, 2)
        np.testing.assert_array_equal(
            arrays_dct["jets"]["jet_pt"],
            np.array([[30.0, 50.0], [0.0, 0.0], [20.0, 40.0]]),
        )
        np.testing.assert_array_equal(
            valid_dct["jets"],
            np.array([[True, True], [False, False], [True, True]], dtype=np.bool_),
        )

    def test_max_lengths_pad_when_larger(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt"]},
            layout="padding",
            max_lengths=5,
        )
        arrays_dct, valid_dct = c._group_ak_fields_padding(jagged_ak_array)

        assert arrays_dct["jets"]["jet_pt"].shape == (3, 5)
        np.testing.assert_array_equal(
            valid_dct["jets"],
            np.array(
                [
                    [True, True, True, False, False],
                    [False, False, False, False, False],
                    [True, True, False, False, False],
                ],
                dtype=np.bool_,
            ),
        )
        # Padded slots are 0.0 by default.
        assert arrays_dct["jets"]["jet_pt"][1].sum() == 0.0
        assert arrays_dct["jets"]["jet_pt"][2, 2:].sum() == 0.0

    def test_pad_value_applied(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt"]},
            layout="padding",
            max_lengths={"jets": 4},
            pad_values={"jets": -99.0},
        )
        arrays_dct, _ = c._group_ak_fields_padding(jagged_ak_array)
        arr = arrays_dct["jets"]["jet_pt"]
        assert arr[0, 3] == pytest.approx(-99.0)
        np.testing.assert_array_equal(arr[1], np.full(4, -99.0))

    def test_pad_value_dtype_preserved_for_int(self) -> None:
        arr = ak.Array(
            {
                "jet_n": ak.values_astype([[1, 2], [3]], np.int32),
            }
        )
        c = AwkwardCollate(
            modalities={"jets": ["jet_n"]},
            layout="padding",
            pad_values={"jets": 0.0},
        )
        arrays_dct, _ = c._group_ak_fields_padding(arr)
        out = arrays_dct["jets"]["jet_n"]
        assert out.dtype == np.int32
        np.testing.assert_array_equal(out, np.array([[1, 2], [3, 0]], dtype=np.int32))

    def test_flat_modality_no_valid(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(modalities={"events": ["met_pt"]}, layout="padding")
        arrays_dct, valid_dct = c._group_ak_fields_padding(jagged_ak_array)
        assert valid_dct["events"] is None
        np.testing.assert_array_equal(arrays_dct["events"]["met_pt"], [100.0, 200.0, 300.0])

    def test_missing_field_skipped(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(modalities={"jets": ["jet_pt", "missing"]}, layout="padding")
        arrays_dct, _ = c._group_ak_fields_padding(jagged_ak_array)
        assert "missing" not in arrays_dct["jets"]


# ---------------------------------------------------------------------------
# AwkwardCollate — combine_varlen_objects
# ---------------------------------------------------------------------------


class TestCombineVarlen:
    def test_combine_perm_reorders_into_per_event_blocks(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt"], "leptons": ["lep_pt"]},
            combine_varlen_objects=True,
        )
        out, _ = c((jagged_ak_array, {}))

        meta_layout = out["metadata"][1]
        combined_cu = cast(torch.Tensor, meta_layout["combined_cu_seqlens"])
        perm = cast(torch.Tensor, meta_layout["combined_perm"])

        # Per-event combined lengths: jet_counts + lep_counts = [3+2, 0+1, 2+1] = [5, 1, 3]
        # Combined cu_seqlens: [0, 5, 6, 9]
        np.testing.assert_array_equal(combined_cu.numpy(), [0, 5, 6, 9])
        assert meta_layout["combined_max_seqlen"] == 5
        # lower-triangle pairs per event, diagonal included: 5*6/2 + 1*2/2 + 3*4/2
        assert meta_layout["combined_num_pairs"] == 15 + 1 + 6

        # Concat raw blocks: jets then leptons (fields packed in that source order).
        jets_pt = out["jets"][0]["jet_pt"]
        leps_pt = out["leptons"][0]["lep_pt"]
        concatenated = torch.cat([jets_pt, leps_pt])

        # Apply perm: result[dst] = source[src] means we gather source[perm] to get the reordered output.
        reordered = concatenated[perm]
        # Expected: event0 jets [30,50,10] then event0 leps [80,60]; event1 jets [] + leps [70];
        # event2 jets [20,40] + leps [90].
        expected = torch.tensor([30.0, 50.0, 10.0, 80.0, 60.0, 70.0, 20.0, 40.0, 90.0], dtype=reordered.dtype)
        torch.testing.assert_close(reordered, expected)

    def test_combine_skipped_when_no_varlen_modalities(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(
            modalities={"events": ["met_pt"]},
            combine_varlen_objects=True,
        )
        out, _ = c((jagged_ak_array, {}))
        assert "metadata" not in out  # no varlen → no metadata attached

    def test_combine_disabled_skips_metadata(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt"]},
            combine_varlen_objects=False,
        )
        out, _ = c((jagged_ak_array, {}))
        assert "metadata" not in out


# ---------------------------------------------------------------------------
# AwkwardCollate — filler rows
# ---------------------------------------------------------------------------


class TestFill:
    MODALITIES = {"jets": ["jet_pt", "jet_eta"], "leptons": ["lep_pt"], "events": ["met_pt"]}

    @staticmethod
    def _events(n_events: int, seed: int, max_objects: int = 6) -> ak.Array:
        rng = np.random.default_rng(seed)
        n_jets, n_leps = rng.integers(0, max_objects, n_events), rng.integers(1, 3, n_events)
        return ak.Array(
            {
                "jet_pt": ak.unflatten(rng.random(n_jets.sum()).astype(np.float32), n_jets),
                "jet_eta": ak.unflatten(rng.random(n_jets.sum()).astype(np.float32), n_jets),
                "lep_pt": ak.unflatten(rng.random(n_leps.sum()).astype(np.float32), n_leps),
                "met_pt": rng.random(n_events).astype(np.float32),
            }
        )

    @staticmethod
    def _sizes(batch: ModalitiesDict) -> tuple[int, ...]:
        layout = cast(dict[str, Any], batch["metadata"][1])
        rows = [batch[name][0][field].shape[0] for name, field in (("jets", "jet_pt"), ("leptons", "lep_pt"))]
        return (*rows, layout["combined_perm"].shape[0], layout["combined_max_seqlen"], layout["combined_num_pairs"])

    @pytest.mark.parametrize("n_events", [1, 50])
    def test_the_filler_follows_the_objects(self, n_events: int) -> None:
        arrays = self._events(n_events, seed=0)
        plain, _ = AwkwardCollate(self.MODALITIES)((arrays, {}))
        filled, _ = AwkwardCollate(self.MODALITIES, fill=True)((arrays, {}))

        for name in ("jets", "leptons"):
            cu_seqlens = cast(torch.Tensor, filled[name][1]["cu_seqlens"])
            assert torch.equal(cu_seqlens, cast(torch.Tensor, plain[name][1]["cu_seqlens"]))

            for field, column in filled[name][0].items():
                n_objects = int(cu_seqlens[-1])
                assert torch.equal(column[:n_objects], plain[name][0][field])
                assert column.shape[0] == math.ceil(1.05 * n_objects) + 8
                assert (column[n_objects:] == column[n_objects - 1]).all()

        assert torch.equal(filled["events"][0]["met_pt"], plain["events"][0]["met_pt"])

        # the packed stream of all objects is the same, and all filler rows come after it
        exact, layout = cast(dict[str, Any], plain["metadata"][1]), cast(dict[str, Any], filled["metadata"][1])
        assert torch.equal(layout["combined_cu_seqlens"], exact["combined_cu_seqlens"])

        n_objects = exact["combined_perm"].shape[0]
        streams = []
        for batch in (plain, filled):
            rows = torch.cat([batch["jets"][0]["jet_pt"], batch["leptons"][0]["lep_pt"]])
            streams.append(rows[cast(torch.Tensor, batch["metadata"][1]["combined_perm"])])

        assert torch.equal(streams[1][:n_objects], streams[0])
        assert layout["combined_perm"].sort().values.tolist() == list(range(streams[1].shape[0]))
        assert layout["combined_max_seqlen"] == exact["combined_max_seqlen"]
        assert layout["combined_num_pairs"] == math.ceil(1.05 * exact["combined_num_pairs"]) + 8

    def test_batches_share_their_sizes(self) -> None:
        collate = AwkwardCollate(self.MODALITIES, fill=True)
        largest, _ = collate((self._events(200, seed=0, max_objects=9), {}))

        for seed in range(1, 5):
            batch, _ = collate((self._events(200, seed=seed), {}))
            assert self._sizes(batch) == self._sizes(largest)

        # a larger batch raises them, and they stay there
        larger, _ = collate((self._events(400, seed=5, max_objects=9), {}))
        assert self._sizes(larger) > self._sizes(largest)

        batch, _ = collate((self._events(200, seed=6), {}))
        assert self._sizes(batch) == self._sizes(larger)

    def test_batch_without_objects(self) -> None:
        arrays = ak.Array({"jet_pt": ak.values_astype(ak.Array([[], []]), np.float32)})
        batch, _ = AwkwardCollate({"jets": ["jet_pt"]}, fill=True)((arrays, {}))

        assert batch["jets"][0]["jet_pt"].tolist() == [0.0] * 8
        assert cast(torch.Tensor, batch["jets"][1]["cu_seqlens"]).tolist() == [0, 0, 0]
        assert batch["metadata"][1]["combined_max_seqlen"] == 1

    def test_fill_needs_packed_tensors(self) -> None:
        with pytest.raises(ValueError, match="layout: varlen"):
            AwkwardCollate(self.MODALITIES, layout="padding", fill=True)


# ---------------------------------------------------------------------------
# AwkwardCollate — metadata extraction
# ---------------------------------------------------------------------------


class TestMetadataExtraction:
    def test_metadata_extracted(self, jagged_ak_array: ak.Array, jagged_modalities: dict[str, list[str]]) -> None:
        c = AwkwardCollate(
            modalities=jagged_modalities,
            modalities_metadata={"events": ["run_number"]},
        )
        out, _ = c((jagged_ak_array, {}))
        _, _, meta = out["events"]
        assert "run_number" in meta
        np.testing.assert_array_equal(meta["run_number"].numpy(), [1001, 1002, 1003])

    def test_metadata_missing_field_skipped(
        self, jagged_ak_array: ak.Array, jagged_modalities: dict[str, list[str]]
    ) -> None:
        c = AwkwardCollate(
            modalities=jagged_modalities,
            modalities_metadata={"events": ["run_number", "absent"]},
        )
        out, _ = c((jagged_ak_array, {}))
        _, _, meta = out["events"]
        assert "run_number" in meta
        assert "absent" not in meta

    def test_metadata_only_modality_still_emitted(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt"]},
            modalities_metadata={"meta_only": ["run_number"]},
            combine_varlen_objects=False,
        )
        out, _ = c((jagged_ak_array, {}))
        assert "meta_only" in out
        cols, _, meta = out["meta_only"]
        assert cols == {}
        assert "run_number" in meta

    def test_metadata_empty_or_none_modality_dropped(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt"]},
            modalities_metadata={"jets": None, "events": []},
            combine_varlen_objects=False,
        )
        out, _ = c((jagged_ak_array, {}))
        # No metadata attached.
        _, _, meta = out["jets"]
        assert meta == {}
        assert "events" not in out


# ---------------------------------------------------------------------------
# AwkwardCollate — end-to-end __call__
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_call_varlen_full_shape_and_values(
        self, jagged_ak_array: ak.Array, jagged_modalities: dict[str, list[str]]
    ) -> None:
        c = AwkwardCollate(
            modalities=jagged_modalities,
            layout="varlen",
            combine_varlen_objects=False,
        )
        out, reports = c((jagged_ak_array, {"key": "val"}))

        assert reports == {"key": "val"}
        assert set(out.keys()) == {"jets", "leptons", "events"}

        # Jets varlen
        jet_cols, jet_layout, _ = out["jets"]
        assert "cu_seqlens" in jet_layout
        np.testing.assert_array_equal(cast(torch.Tensor, jet_layout["cu_seqlens"]).numpy(), [0, 3, 3, 5])
        assert jet_layout["max_seqlen"] == 3
        assert jet_cols["jet_pt"].shape == (5,)

        # Leptons varlen
        lep_cols, lep_layout, _ = out["leptons"]
        np.testing.assert_array_equal(cast(torch.Tensor, lep_layout["cu_seqlens"]).numpy(), [0, 2, 3, 4])
        assert lep_layout["max_seqlen"] == 2
        assert lep_cols["lep_pt"].shape == (4,)

        # Events flat
        ev_cols, ev_layout, _ = out["events"]
        assert ev_layout == {}
        assert ev_cols["met_pt"].shape == (3,)
        assert ev_cols["n_jet"].shape == (3,)

    def test_call_padding_full_shape_and_values(
        self, jagged_ak_array: ak.Array, jagged_modalities: dict[str, list[str]]
    ) -> None:
        c = AwkwardCollate(
            modalities=jagged_modalities,
            layout="padding",
            max_lengths={"jets": 4, "leptons": 3},
            pad_values={"jets": -1.0, "leptons": -2.0},
            combine_varlen_objects=False,
        )
        out, _ = c((jagged_ak_array, {}))

        # Jets dense [3, 4]
        jet_cols, jet_layout, _ = out["jets"]
        assert "valid" in jet_layout
        assert jet_cols["jet_pt"].shape == (3, 4)
        np.testing.assert_array_equal(
            cast(torch.Tensor, jet_layout["valid"]).numpy(),
            np.array(
                [
                    [True, True, True, False],
                    [False, False, False, False],
                    [True, True, False, False],
                ]
            ),
        )
        np.testing.assert_array_equal(
            jet_cols["jet_pt"].numpy(),
            np.array(
                [
                    [30.0, 50.0, 10.0, -1.0],
                    [-1.0, -1.0, -1.0, -1.0],
                    [20.0, 40.0, -1.0, -1.0],
                ]
            ),
        )

        # Leptons dense [3, 3]
        lep_cols, lep_layout, _ = out["leptons"]
        assert lep_cols["lep_pt"].shape == (3, 3)
        np.testing.assert_array_equal(
            lep_cols["lep_pt"].numpy(),
            np.array([[80.0, 60.0, -2.0], [70.0, -2.0, -2.0], [90.0, -2.0, -2.0]]),
        )

    def test_varlen_and_padding_carry_same_valid_information(
        self, jagged_ak_array: ak.Array, jagged_modalities: dict[str, list[str]]
    ) -> None:
        """The two layouts must agree: gathering varlen via cu_seqlens equals padded[valid]."""
        var = AwkwardCollate(modalities=jagged_modalities, layout="varlen", combine_varlen_objects=False)
        pad = AwkwardCollate(modalities=jagged_modalities, layout="padding", combine_varlen_objects=False)
        out_var, _ = var((jagged_ak_array, {}))
        out_pad, _ = pad((jagged_ak_array, {}))

        for mod in ("jets", "leptons"):
            for field in jagged_modalities[mod]:
                varlen = out_var[mod][0][field]
                padded = out_pad[mod][0][field]
                valid = out_pad[mod][1]["valid"]
                gathered = padded[valid]
                torch.testing.assert_close(gathered, varlen)

    def test_call_passes_reports_through(self, jagged_ak_array: ak.Array) -> None:
        c = AwkwardCollate(modalities={"events": ["met_pt"]})
        reports = {"foo": 1, "bar": [1, 2, 3]}
        out, returned = c((jagged_ak_array, reports))
        assert returned is reports
        assert "events" in out

    def test_empty_modality_returns_empty_dict(self) -> None:
        empty = ak.Array({"unused": [1, 2, 3]})
        c = AwkwardCollate(modalities={"jets": ["jet_pt"]})
        out, reports = c((empty, {"r": 1}))
        assert out == {}
        assert reports == {"r": 1}

    def test_zero_length_event_array(self) -> None:
        empty = ak.Array(
            {
                "jet_pt": ak.Array([[]] * 0).layout if False else ak.Array([[]] * 0),
                "met_pt": np.array([], dtype=np.float32),
            }
        )
        # awkward construction subtlety: build a 0-event array with known fields.
        empty = ak.Array(
            {
                "jet_pt": ak.values_astype([[1.0]], np.float64)[0:0],
                "met_pt": np.array([], dtype=np.float32),
            }
        )
        c = AwkwardCollate(modalities={"jets": ["jet_pt"], "events": ["met_pt"]})
        out, _ = c((empty, {}))

        cu = cast(torch.Tensor, out["jets"][1]["cu_seqlens"])
        np.testing.assert_array_equal(cu.numpy(), [0])
        assert out["jets"][0]["jet_pt"].shape == (0,)
        assert out["events"][0]["met_pt"].shape == (0,)


# ---------------------------------------------------------------------------
# Integration test against the synthetic ntuple fixture
# ---------------------------------------------------------------------------


class TestIntegrationSyntheticNtuple:
    def test_varlen_matches_awkward_truth(self, simple_array_ntuples: ArrayDataset) -> None:
        arr = simple_array_ntuples.arrays
        modalities = {
            "jets": ["jet_pt", "jet_eta", "jet_phi"],
            "leps": ["el_pt", "el_eta", "el_phi", "mu_pt", "mu_eta", "mu_phi"],
            "events": ["run_number", "generator_weight"],
        }
        c = AwkwardCollate(
            modalities=modalities,
            layout="varlen",
            combine_varlen_objects=True,
        )
        out, _ = c((arr, {}))

        # Jet pt totals
        cu = cast(torch.Tensor, out["jets"][1]["cu_seqlens"])
        n_events = len(arr)
        assert cu.shape == (n_events + 1,)
        truth_pt = ak.to_numpy(ak.flatten(arr["jet_pt"], axis=1))
        np.testing.assert_array_equal(out["jets"][0]["jet_pt"].numpy(), truth_pt)

        # Cumulative lens
        truth_counts = ak.to_numpy(ak.num(arr["jet_pt"], axis=1))
        truth_cu = np.concatenate([[0], np.cumsum(truth_counts)]).astype(np.int32)
        np.testing.assert_array_equal(cu.numpy(), truth_cu)

        # Flat events
        np.testing.assert_array_equal(out["events"][0]["run_number"].numpy(), ak.to_numpy(arr["run_number"]))

        # Combined metadata exists with correct structure
        assert "metadata" in out
        meta = out["metadata"][1]
        combined_cu = cast(torch.Tensor, meta["combined_cu_seqlens"])
        combined_perm = cast(torch.Tensor, meta["combined_perm"])
        assert combined_cu.shape == (n_events + 1,)
        assert combined_perm.shape[0] == int(combined_cu[-1].item())

    def test_padding_matches_awkward_truth(self, simple_array_ntuples: ArrayDataset) -> None:
        arr = simple_array_ntuples.arrays
        modalities = {"jets": ["jet_pt", "jet_eta"]}
        c = AwkwardCollate(
            modalities=modalities,
            layout="padding",
            max_lengths=10,
            pad_values=0.0,
            combine_varlen_objects=False,
        )
        out, _ = c((arr, {}))

        cols, layout, _ = out["jets"]
        valid = cast(torch.Tensor, layout["valid"])
        n_events = len(arr)

        assert cols["jet_pt"].shape == (n_events, 10)
        assert valid.shape == (n_events, 10)

        # Valid mask matches per-event jet count clipped to 10
        truth_counts = np.minimum(ak.to_numpy(ak.num(arr["jet_pt"], axis=1)), 10)
        derived_counts = valid.numpy().sum(axis=1)
        np.testing.assert_array_equal(derived_counts, truth_counts)

        # Gathering valid entries reproduces the awkward truth (clipped to 10 per event)
        flat_valid_pt = cols["jet_pt"].numpy()[valid.numpy()]
        truth_clipped = np.concatenate([ak.to_numpy(arr["jet_pt"][i])[:10] for i in range(n_events)])
        np.testing.assert_allclose(flat_valid_pt, truth_clipped)

    def test_sort_descending_invariant(self, simple_array_ntuples: ArrayDataset) -> None:
        arr = simple_array_ntuples.arrays
        c = AwkwardCollate(
            modalities={"jets": ["jet_pt", "jet_eta"]},
            sort_by_variable={"jets": "jet_pt"},
            layout="varlen",
            combine_varlen_objects=False,
        )
        out, _ = c((arr, {}))

        cu = cast(torch.Tensor, out["jets"][1]["cu_seqlens"]).numpy()
        pt = out["jets"][0]["jet_pt"].numpy()

        for i in range(len(cu) - 1):
            block = pt[cu[i] : cu[i + 1]]
            if block.size > 1:
                assert np.all(block[:-1] >= block[1:]), f"Event {i} not sorted descending"
