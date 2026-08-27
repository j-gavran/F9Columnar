import awkward as ak
import numpy as np
import pytest

from f9columnar.utils.ak_helpers import ak_pack, ak_unpack

BASE = ak.Array([[1.0, 2.0, 3.0], [4.0], [], [5.0, 6.0], [7.0, 8.0, 9.0, 10.0]])


@pytest.mark.parametrize(
    ("label", "arrays"),
    [
        ("fresh", BASE),
        ("masked", BASE[np.array([True, False, True, True, False])]),
        ("sliced", BASE[2:]),
        ("reordered", BASE[[4, 0, 2]]),
        ("empty", BASE[np.zeros(5, dtype=bool)]),
    ],
)
def test_pack_reads_the_array_as_seen(label: str, arrays: ak.Array) -> None:
    """A processor that selects events leaves a layout whose stored offsets no longer describe it."""
    cu_seqlens, packed = ak_pack(arrays)

    assert cu_seqlens[0] == 0
    assert cu_seqlens[-1] == len(packed)
    assert len(cu_seqlens) == len(arrays) + 1
    assert ak.to_list(ak_unpack(cu_seqlens, packed)) == ak.to_list(arrays)


def test_pack_keeps_the_event_counts() -> None:
    masked = BASE[np.array([True, False, True, True, False])]
    cu_seqlens, _ = ak_pack(masked)

    assert np.diff(cu_seqlens).tolist() == ak.to_list(ak.num(masked, axis=1))


@pytest.mark.parametrize(
    ("label", "arrays"),
    [
        ("missing list row", ak.Array([[1.0, 2.0], None, [3.0]])),
        ("masked list rows", ak.mask(BASE, np.array([True, False, True, True, False]))),
        ("missing leaf value", ak.Array([[1.0, None], [3.0]])),
    ],
)
def test_pack_rejects_option_types(label: str, arrays: ak.Array) -> None:
    """A missing list has no length and a missing value packs into a masked array."""
    with pytest.raises(ValueError, match="option type"):
        ak_pack(arrays)
