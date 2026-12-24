from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import torch

# the bytes between the starts of two tensors are a multiple of this, a tensor can only start at a multiple of its dtype
_ALIGNMENT = 64


class TensorPlace(NamedTuple):
    """The place of a tensor in the buffer."""

    start: int
    stop: int
    dtype: torch.dtype
    shape: tuple[int, ...]


def _map_leaves(batch: Any, function: Callable[[Any], Any]) -> Any:
    """Apply `function` to everything in `batch` that is not a dict, a list or a tuple."""
    if type(batch) is dict:
        return {key: _map_leaves(value, function) for key, value in batch.items()}

    if type(batch) in (list, tuple):
        return type(batch)(_map_leaves(value, function) for value in batch)

    return function(batch)


def pack_tensors(batch: Any) -> tuple[Any, torch.Tensor]:
    """Copy the tensors of `batch` into one buffer. Returns the batch with their places instead, and the buffer.

    Torch puts every tensor in a shared memory file of its own, and the main process connects to the worker once per
    file. It does this in Python, which blocks the training loop. For a batch of many small tensors it takes longer than
    a training step. One buffer with all the tensors needs one file.
    """
    parts: list[torch.Tensor] = []
    size = 0

    def pack(leaf: Any) -> Any:
        nonlocal size
        # a tensor of another kind travels as before
        if type(leaf) is not torch.Tensor or leaf.device.type != "cpu" or leaf.is_nested or leaf.is_sparse:
            return leaf

        data = leaf.contiguous().view(-1).view(torch.uint8)
        place = TensorPlace(size, size + data.numel(), leaf.dtype, tuple(leaf.shape))
        gap = data.new_zeros(-data.numel() % _ALIGNMENT)

        parts.extend((data, gap))
        size = place.stop + gap.numel()
        return place

    places = _map_leaves(batch, pack)
    return places, torch.cat(parts) if parts else torch.empty(0, dtype=torch.uint8)


def unpack_tensors(places: Any, buffer: torch.Tensor) -> Any:
    """The batch that `pack_tensors` packed."""

    def unpack(leaf: Any) -> Any:
        if not isinstance(leaf, TensorPlace):
            return leaf

        # a copy, otherwise one tensor that somebody keeps would keep the shared memory of the whole batch
        return buffer[leaf.start : leaf.stop].view(leaf.dtype).view(leaf.shape).clone()

    return _map_leaves(places, unpack)


class WorkerBatch:
    """A batch on its way to the main process, where its pickle gives the batch itself.

    The tensors travel in one piece of shared memory, see `pack_tensors`.
    """

    def __init__(self, batch: Any) -> None:
        self.places, self.buffer = pack_tensors(batch)

    def __reduce__(self) -> tuple[Callable[..., Any], tuple[Any, torch.Tensor]]:
        return unpack_tensors, (self.places, self.buffer)


class WorkerCollate:
    """The collate function of a dataloader with workers, see `WorkerBatch`."""

    def __init__(self, collate_fn: Callable[..., Any]) -> None:
        self.collate_fn = collate_fn

    def __call__(self, item: Any) -> WorkerBatch:
        return WorkerBatch(self.collate_fn(item))
