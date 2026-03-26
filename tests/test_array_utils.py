import numpy as np
import pytest
import torch
from f9columnar.utils.array_utils import (
    column_stack_structured_array,
    make_packed_batch,
    pack_array,
    pack_arrays,
    pack_tensor,
    pack_tensors,
    padding_mask,
    shuffle_packed_array,
    unpack_array,
    unpack_arrays,
    unpack_tensor,
    unpack_tensors,
)


@pytest.fixture
def jagged_data() -> tuple[np.ndarray, np.ndarray]:
    """3 events with lengths [3, 0, 2] → mask (3, 3) and array (3, 3, 2)."""
    mask = np.array(
        [[True, True, True], [False, False, False], [True, True, False]],
        dtype=np.bool_,
    )
    array = np.array(
        [
            [[1, 2], [3, 4], [5, 6]],
            [[0, 0], [0, 0], [0, 0]],
            [[7, 8], [9, 10], [0, 0]],
        ],
        dtype=np.float32,
    )
    return mask, array


@pytest.fixture
def packed_data() -> tuple[np.ndarray, np.ndarray]:
    """Pre-packed: cu_seqlens [0,3,3,5], packed shape (5, 2)."""
    cu_seqlens = np.array([0, 3, 3, 5], dtype=np.int32)
    packed = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]], dtype=np.float32)
    return cu_seqlens, packed


# column_stack_structured_array


def test_column_stack_structured_array_all_fields() -> None:
    dt = np.dtype([("a", np.float32), ("b", np.float32), ("c", np.float32)])
    arr = np.array([(1, 2, 3), (4, 5, 6)], dtype=dt)

    result = column_stack_structured_array(arr)
    expected = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    np.testing.assert_array_equal(result, expected)


def test_column_stack_structured_array_subset() -> None:
    dt = np.dtype([("a", np.float32), ("b", np.float32), ("c", np.float32)])
    arr = np.array([(1, 2, 3), (4, 5, 6)], dtype=dt)

    result = column_stack_structured_array(arr, fields=["a", "c"])
    expected = np.array([[1, 3], [4, 6]], dtype=np.float32)
    np.testing.assert_array_equal(result, expected)


# padding_mask


def test_padding_mask_returns_none_when_no_pad_value() -> None:
    X = np.ones((3, 4, 2))
    assert padding_mask(X, pad_value=None) is None


def test_padding_mask_detects_padded_rows() -> None:
    # padding_mask: ~(X == pad).all(axis=1), on (B, N) input returns (B,)
    X = np.array(
        [
            [1.0, 2.0, 3.0],
            [-1.0, -1.0, -1.0],
            [0.0, -1.0, -1.0],
        ],
        dtype=np.float32,
    )
    result = padding_mask(X, pad_value=-1.0)
    expected = np.array([True, False, True], dtype=np.bool_)
    np.testing.assert_array_equal(result, expected)


# pack_arrays / pack_array


def test_pack_arrays_shapes_and_values(jagged_data: tuple[np.ndarray, np.ndarray]) -> None:
    mask, array = jagged_data
    cu_seqlens, (packed,) = pack_arrays(mask, array)

    assert cu_seqlens.shape == (4,)
    np.testing.assert_array_equal(cu_seqlens, [0, 3, 3, 5])
    assert packed.shape == (5, 2)
    np.testing.assert_array_equal(packed, [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])


def test_pack_arrays_multiple_arrays(jagged_data: tuple[np.ndarray, np.ndarray]) -> None:
    mask, array = jagged_data
    array2 = array * 10
    cu_seqlens, (packed1, packed2) = pack_arrays(mask, array, array2)

    np.testing.assert_array_equal(packed2, packed1 * 10)
    np.testing.assert_array_equal(cu_seqlens, [0, 3, 3, 5])


def test_pack_arrays_rejects_non_bool_mask() -> None:
    mask = np.ones((2, 3), dtype=np.float32)
    array = np.ones((2, 3, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="boolean"):
        pack_arrays(mask, array)


def test_pack_arrays_rejects_1d_array() -> None:
    mask = np.ones((2, 3), dtype=np.bool_)
    array = np.ones((6,), dtype=np.float32)
    with pytest.raises(ValueError, match="2-dimensional"):
        pack_arrays(mask, array)


def test_pack_arrays_rejects_shape_mismatch() -> None:
    mask = np.ones((2, 3), dtype=np.bool_)
    array = np.ones((2, 4, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="must match"):
        pack_arrays(mask, array)


def test_pack_array_convenience(jagged_data: tuple[np.ndarray, np.ndarray]) -> None:
    mask, array = jagged_data
    cu_seqlens, packed = pack_array(mask, array)

    assert cu_seqlens.shape == (4,)
    assert packed.shape == (5, 2)


# unpack_arrays / unpack_array


def test_unpack_arrays_roundtrip(jagged_data: tuple[np.ndarray, np.ndarray]) -> None:
    mask, array = jagged_data
    cu_seqlens, (packed,) = pack_arrays(mask, array)

    recovered_mask, (recovered,) = unpack_arrays(cu_seqlens, packed)

    np.testing.assert_array_equal(recovered_mask, mask)
    np.testing.assert_array_equal(recovered[recovered_mask], packed)


def test_unpack_arrays_custom_max_length(packed_data: tuple[np.ndarray, np.ndarray]) -> None:
    cu_seqlens, packed = packed_data
    mask, (batched,) = unpack_arrays(cu_seqlens, packed, max_length=5)

    assert batched.shape == (3, 5, 2)
    assert mask.shape == (3, 5)
    # extra columns should be zero-padded
    np.testing.assert_array_equal(batched[0, 3:], 0)


def test_unpack_array_convenience(packed_data: tuple[np.ndarray, np.ndarray]) -> None:
    cu_seqlens, packed = packed_data
    mask, batched = unpack_array(cu_seqlens, packed)

    assert mask.shape == (3, 3)
    assert batched.shape == (3, 3, 2)


# pack_tensors / pack_tensor


def test_pack_tensors_shapes_and_values() -> None:
    mask = torch.tensor(
        [[True, True, True], [False, False, False], [True, True, False]],
        dtype=torch.bool,
    )
    tensor = torch.tensor(
        [
            [[1, 2], [3, 4], [5, 6]],
            [[0, 0], [0, 0], [0, 0]],
            [[7, 8], [9, 10], [0, 0]],
        ],
        dtype=torch.float32,
    )
    cu_seqlens, (packed,) = pack_tensors(mask, tensor)

    assert cu_seqlens.shape == (4,)
    torch.testing.assert_close(cu_seqlens, torch.tensor([0, 3, 3, 5]))
    assert packed.shape == (5, 2)


def test_pack_tensors_multiple() -> None:
    mask = torch.tensor([[True, False], [True, True]], dtype=torch.bool)
    t1 = torch.ones(2, 2, 3)
    t2 = torch.ones(2, 2, 3) * 2
    cu, (p1, p2) = pack_tensors(mask, t1, t2)

    torch.testing.assert_close(p2, p1 * 2)
    torch.testing.assert_close(cu, torch.tensor([0, 1, 3]))


def test_pack_tensors_rejects_non_bool() -> None:
    mask = torch.ones(2, 3, dtype=torch.float32)
    tensor = torch.ones(2, 3, 1)
    with pytest.raises(ValueError, match="boolean"):
        pack_tensors(mask, tensor)


def test_pack_tensors_rejects_1d() -> None:
    mask = torch.ones(2, 3, dtype=torch.bool)
    tensor = torch.ones(6)
    with pytest.raises(ValueError, match="2-dimensional"):
        pack_tensors(mask, tensor)


def test_pack_tensors_rejects_shape_mismatch() -> None:
    mask = torch.ones(2, 3, dtype=torch.bool)
    tensor = torch.ones(2, 4, 1)
    with pytest.raises(ValueError, match="must match"):
        pack_tensors(mask, tensor)


def test_pack_tensor_convenience() -> None:
    mask = torch.tensor([[True, True], [True, False]], dtype=torch.bool)
    tensor = torch.arange(8).reshape(2, 2, 2).float()
    cu, packed = pack_tensor(mask, tensor)

    assert cu.shape == (3,)
    assert packed.shape == (3, 2)


# unpack_tensors / unpack_tensor


def test_unpack_tensors_roundtrip() -> None:
    mask = torch.tensor(
        [[True, True, True], [False, False, False], [True, True, False]],
        dtype=torch.bool,
    )
    tensor = torch.tensor(
        [
            [[1, 2], [3, 4], [5, 6]],
            [[0, 0], [0, 0], [0, 0]],
            [[7, 8], [9, 10], [0, 0]],
        ],
        dtype=torch.float32,
    )
    cu_seqlens, (packed,) = pack_tensors(mask, tensor)
    recovered_mask, (recovered,) = unpack_tensors(cu_seqlens, packed)

    torch.testing.assert_close(recovered_mask, mask)
    torch.testing.assert_close(recovered[recovered_mask], packed)


def test_unpack_tensors_custom_max_length() -> None:
    cu = torch.tensor([0, 3, 3, 5], dtype=torch.int32)
    packed = torch.arange(10).reshape(5, 2).float()
    mask, (batched,) = unpack_tensors(cu, packed, max_length=5)

    assert batched.shape == (3, 5, 2)
    assert mask.shape == (3, 5)


def test_unpack_tensor_convenience() -> None:
    cu = torch.tensor([0, 2, 2, 3], dtype=torch.int32)
    packed = torch.arange(6).reshape(3, 2).float()
    mask, batched = unpack_tensor(cu, packed)

    assert mask.shape == (3, 2)
    assert batched.shape == (3, 2, 2)


# make_packed_batch


def test_make_packed_batch_basic() -> None:
    cu = np.array([0, 3, 3, 5, 6, 10], dtype=np.int64)
    packed = np.arange(10, dtype=np.float32)

    batch_cu, batch_pk = make_packed_batch(np.array([1, 3, 4]), cu, packed)

    np.testing.assert_array_equal(batch_cu, [0, 0, 1, 5])
    np.testing.assert_array_equal(batch_pk, [5, 6, 7, 8, 9])


def test_make_packed_batch_single_event() -> None:
    cu = np.array([0, 3, 3, 5], dtype=np.int64)
    packed = np.arange(5, dtype=np.float32)

    batch_cu, batch_pk = make_packed_batch(np.array([0]), cu, packed)

    np.testing.assert_array_equal(batch_cu, [0, 3])
    np.testing.assert_array_equal(batch_pk, [0, 1, 2])


def test_make_packed_batch_empty_events() -> None:
    cu = np.array([0, 0, 0, 0], dtype=np.int64)
    packed = np.array([], dtype=np.float32)

    batch_cu, batch_pk = make_packed_batch(np.array([0, 1, 2]), cu, packed)

    np.testing.assert_array_equal(batch_cu, [0, 0, 0, 0])
    assert len(batch_pk) == 0


def test_make_packed_batch_preserves_features() -> None:
    cu = np.array([0, 2, 5], dtype=np.int64)
    packed = np.arange(15).reshape(5, 3).astype(np.float32)

    _, batch_pk = make_packed_batch(np.array([1]), cu, packed)

    assert batch_pk.shape == (3, 3)
    np.testing.assert_array_equal(batch_pk, packed[2:5])


def test_make_packed_batch_all_events_identity() -> None:
    cu = np.array([0, 2, 5, 7], dtype=np.int64)
    packed = np.arange(7, dtype=np.float32)

    batch_cu, batch_pk = make_packed_batch(np.array([0, 1, 2]), cu, packed)

    np.testing.assert_array_equal(batch_cu, cu)
    np.testing.assert_array_equal(batch_pk, packed)


# shuffle_packed_array


def test_shuffle_packed_array_preserves_total() -> None:
    cu = np.array([0, 3, 3, 5, 6, 10], dtype=np.int64)
    packed = np.arange(10, dtype=np.float32)

    scu, spk = shuffle_packed_array(cu, packed, rng=np.random.default_rng(0))

    assert scu[0] == 0
    assert scu[-1] == 10
    assert len(spk) == 10
    assert len(scu) == len(cu)


def test_shuffle_packed_array_preserves_lengths() -> None:
    cu = np.array([0, 3, 3, 5, 6, 10], dtype=np.int64)
    packed = np.arange(10, dtype=np.float32)
    original_lengths = sorted(np.diff(cu))

    scu, _ = shuffle_packed_array(cu, packed, rng=np.random.default_rng(42))
    shuffled_lengths = sorted(np.diff(scu))

    np.testing.assert_array_equal(shuffled_lengths, original_lengths)
