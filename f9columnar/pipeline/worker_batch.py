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


def unpack_tensors(places: Any, buffer: torch.Tensor, copy: bool = True) -> Any:
    """The batch that `pack_tensors` packed. Without `copy`, its tensors are views of `buffer`."""

    def unpack(leaf: Any) -> Any:
        if not isinstance(leaf, TensorPlace):
            return leaf

        tensor = buffer[leaf.start : leaf.stop].view(leaf.dtype).view(leaf.shape)
        return tensor.clone() if copy else tensor

    return _map_leaves(places, unpack)


def move_tensors(places: Any, buffer: torch.Tensor, device: torch.device) -> Any:
    """The batch that `pack_tensors` packed, on a GPU. Its tensors share the memory of one copy of `buffer`."""
    storage = buffer.to(device, non_blocking=True).untyped_storage()

    def unpack(leaf: Any) -> Any:
        if not isinstance(leaf, TensorPlace):
            return leaf

        # every tensor has its own storage: with views of one tensor, `torch.compile` takes several times as long
        tensor = torch.empty(0, dtype=leaf.dtype, device=device)
        return tensor.set_(storage[leaf.start : leaf.stop], 0, leaf.shape)  # type: ignore[call-overload]

    return _map_leaves(places, unpack)


class PackedBatch:
    """A batch that arrived in the main process, with its tensors still in one piece, see `pack_tensors`.

    With `pin_memory`, the dataloader receives the batches in a thread next to the training loop. Only one of the two
    runs Python at a time, and every call of torch in the thread costs the loop a turn. So the thread pins one buffer
    instead of every tensor, and the loop itself unpacks the batch.
    """

    def __init__(self, places: Any, buffer: torch.Tensor, pinned: bool = False) -> None:
        self.places, self.buffer, self.pinned = places, buffer, pinned

    def pin_memory(self) -> PackedBatch:
        """The same batch in pinned memory. The dataloader calls it."""
        return PackedBatch(self.places, self.buffer.pin_memory(), pinned=True)

    def unpack(self, device: torch.device | None = None) -> Any:
        """The batch itself, on the GPU `device` if it is given."""
        if device is not None:
            return move_tensors(self.places, self.buffer, device)

        # without pinning, copy the tensors: a tensor that is kept would hold the shared memory of the whole batch
        return unpack_tensors(self.places, self.buffer, copy=not self.pinned)


class WorkerBatch:
    """A batch on its way to the main process, where its pickle gives a `PackedBatch`.

    The tensors travel in one piece of shared memory, see `pack_tensors`.
    """

    def __init__(self, batch: Any) -> None:
        self.places, self.buffer = pack_tensors(batch)

    def __reduce__(self) -> tuple[Callable[..., Any], tuple[Any, torch.Tensor]]:
        return PackedBatch, (self.places, self.buffer)


class WorkerCollate:
    """The collate function of a dataloader with workers, see `WorkerBatch`."""

    def __init__(self, collate_fn: Callable[..., Any]) -> None:
        self.collate_fn = collate_fn

    def __call__(self, item: Any) -> WorkerBatch:
        return WorkerBatch(self.collate_fn(item))
