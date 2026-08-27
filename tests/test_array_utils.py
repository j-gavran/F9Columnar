import numpy as np
import pytest
import torch
from f9columnar.utils.array_utils import (
    compute_varlen_reorder_perm,
    make_packed_batch,
    pack_array,
    pack_arrays,
    pack_tensor,
    pack_tensors,
    shuffle_packed_array,
    torch_compute_varlen_reorder_perm,
    unpack_array,
    unpack_arrays,
    unpack_tensor,
    unpack_tensors,
    unpack_to_ak,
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


def test_unpack_to_ak_gives_one_list_per_event() -> None:
    cu = torch.tensor([0, 2, 2, 5], dtype=torch.int32)
    pt = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    eta = torch.arange(5.0, requires_grad=True)  # detached before the conversion

    pt_ak, eta_ak = unpack_to_ak(cu, pt, eta)

    assert pt_ak.to_list() == [[1.0, 2.0], [], [3.0, 4.0, 5.0]]
    assert eta_ak.to_list() == [[0.0, 1.0], [], [2.0, 3.0, 4.0]]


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


# torch_compute_varlen_reorder_perm / compute_varlen_reorder_perm


def _build_object_grouped(culens: list[np.ndarray]) -> np.ndarray:
    """Build an object-grouped sentinel: each token labeled (object_idx, batch_idx, intra_idx)."""
    rows: list[tuple[int, int, int]] = []
    for t, cu in enumerate(culens):
        for b in range(len(cu) - 1):
            for j in range(int(cu[b + 1] - cu[b])):
                rows.append((t, b, j))
    return np.array(rows, dtype=np.int32)


def _expected_batch_grouped(culens: list[np.ndarray]) -> np.ndarray:
    """Build the expected batch-grouped order: for each batch, all objects in object-list order."""
    rows: list[tuple[int, int, int]] = []
    B = len(culens[0]) - 1
    for b in range(B):
        for t, cu in enumerate(culens):
            for j in range(int(cu[b + 1] - cu[b])):
                rows.append((t, b, j))
    return np.array(rows, dtype=np.int32)


def test_torch_compute_varlen_reorder_perm_basic() -> None:
    # Two objects, three batch elements:
    #   jets: lengths [3, 0, 2]  → cu [0, 3, 3, 5]
    #   leps: lengths [2, 1, 1]  → cu [0, 2, 3, 4]
    jets_cu = torch.tensor([0, 3, 3, 5], dtype=torch.int32)
    leps_cu = torch.tensor([0, 2, 3, 4], dtype=torch.int32)

    perm, new_cu = torch_compute_varlen_reorder_perm([jets_cu, leps_cu])

    assert new_cu.dtype == torch.int32
    np.testing.assert_array_equal(new_cu.numpy(), [0, 5, 6, 9])

    # Permutation is a valid permutation of [0, total)
    total = 9
    assert perm.shape == (total,)
    assert perm.dtype == torch.int64
    np.testing.assert_array_equal(np.sort(perm.numpy()), np.arange(total))

    # Apply the perm: source[perm] should equal the expected batch-grouped order.
    src = _build_object_grouped([jets_cu.numpy(), leps_cu.numpy()])
    expected = _expected_batch_grouped([jets_cu.numpy(), leps_cu.numpy()])
    np.testing.assert_array_equal(src[perm.numpy()], expected)


def test_torch_compute_varlen_reorder_perm_three_objects() -> None:
    a = torch.tensor([0, 2, 4, 4, 5], dtype=torch.int32)  # lengths [2, 2, 0, 1]
    b = torch.tensor([0, 0, 3, 3, 5], dtype=torch.int32)  # lengths [0, 3, 0, 2]
    c = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)  # lengths [1, 1, 1, 1]

    perm, new_cu = torch_compute_varlen_reorder_perm([a, b, c])

    np.testing.assert_array_equal(new_cu.numpy(), [0, 3, 9, 10, 14])

    total = int(new_cu[-1].item())
    np.testing.assert_array_equal(np.sort(perm.numpy()), np.arange(total))

    src = _build_object_grouped([a.numpy(), b.numpy(), c.numpy()])
    expected = _expected_batch_grouped([a.numpy(), b.numpy(), c.numpy()])
    np.testing.assert_array_equal(src[perm.numpy()], expected)


def test_torch_compute_varlen_reorder_perm_single_object_is_identity() -> None:
    cu = torch.tensor([0, 2, 3, 7], dtype=torch.int32)
    perm, new_cu = torch_compute_varlen_reorder_perm([cu])

    np.testing.assert_array_equal(new_cu.numpy(), cu.numpy())
    np.testing.assert_array_equal(perm.numpy(), np.arange(int(cu[-1].item())))


def test_torch_compute_varlen_reorder_perm_all_empty_events() -> None:
    a = torch.tensor([0, 0, 0], dtype=torch.int32)
    b = torch.tensor([0, 0, 0], dtype=torch.int32)
    perm, new_cu = torch_compute_varlen_reorder_perm([a, b])

    np.testing.assert_array_equal(new_cu.numpy(), [0, 0, 0])
    assert perm.shape == (0,)


def test_torch_compute_varlen_reorder_perm_one_object_empty() -> None:
    full = torch.tensor([0, 2, 5], dtype=torch.int32)
    empty = torch.tensor([0, 0, 0], dtype=torch.int32)
    perm, new_cu = torch_compute_varlen_reorder_perm([full, empty])

    np.testing.assert_array_equal(new_cu.numpy(), [0, 2, 5])
    src = _build_object_grouped([full.numpy(), empty.numpy()])
    expected = _expected_batch_grouped([full.numpy(), empty.numpy()])
    np.testing.assert_array_equal(src[perm.numpy()], expected)


def test_torch_compute_varlen_reorder_perm_matches_numpy_reference() -> None:
    rng = np.random.default_rng(0)
    B = 6
    np_culens: list[np.ndarray] = []
    torch_culens: list[torch.Tensor] = []
    for _ in range(4):
        lengths = rng.integers(0, 5, size=B)
        cu = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
        np_culens.append(cu)
        torch_culens.append(torch.from_numpy(cu.copy()))

    np_perm, np_new_cu = compute_varlen_reorder_perm(np_culens)
    t_perm, t_new_cu = torch_compute_varlen_reorder_perm(torch_culens)

    np.testing.assert_array_equal(t_perm.numpy(), np_perm)
    np.testing.assert_array_equal(t_new_cu.numpy(), np_new_cu)


def test_torch_compute_varlen_reorder_perm_applies_to_packed_data() -> None:
    """Concrete check: gathering packed object arrays via perm yields the per-event interleaving."""
    # jets: event0 [10, 20, 30], event1 [], event2 [40, 50]
    # leps: event0 [80, 60],     event1 [70], event2 [90]
    jets_cu = torch.tensor([0, 3, 3, 5], dtype=torch.int32)
    leps_cu = torch.tensor([0, 2, 3, 4], dtype=torch.int32)
    jets_pt = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
    leps_pt = torch.tensor([80.0, 60.0, 70.0, 90.0])

    perm, _ = torch_compute_varlen_reorder_perm([jets_cu, leps_cu])
    combined = torch.cat([jets_pt, leps_pt])
    reordered = combined[perm]

    expected = torch.tensor(
        [10.0, 20.0, 30.0, 80.0, 60.0, 70.0, 40.0, 50.0, 90.0],
        dtype=reordered.dtype,
    )
    torch.testing.assert_close(reordered, expected)


def test_torch_compute_varlen_reorder_perm_no_batch_elements() -> None:
    a = torch.tensor([0], dtype=torch.int32)
    b = torch.tensor([0], dtype=torch.int32)
    perm, new_cu = torch_compute_varlen_reorder_perm([a, b])

    np.testing.assert_array_equal(new_cu.numpy(), [0])
    assert perm.shape == (0,)
