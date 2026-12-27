from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.distributed as dist
from lightning.pytorch.utilities.combined_loader import CombinedLoader

from f9columnar.pipeline.dataloader import ResumableDataLoader
from f9columnar.utils.helpers import resolve_ddp_context

# TODO: remove this once Lightning is updated to a version that doesn't trigger this warning
warnings.filterwarnings("ignore", message=r".*isinstance\(treespec, LeafSpec\).*")


class DDPEqualizedCombinedLoader(CombinedLoader):
    """`CombinedLoader` that truncates every DDP rank to the global-minimum step count.

    Each `__next__` here reduces a "do I still have a batch" flag with `MIN` across ranks. The
    moment any rank's loader is exhausted, every rank raises `StopIteration` on the same step,
    so all ranks run an identical number of steps (and an identical number of control
    collectives, so the control collective itself never deadlocks). The longer ranks discard
    their extra batches.

    The ranks agree on a batch while they train on the one before it. Otherwise, every step would
    wait for the rank that comes last.

    Training needs this, because every step all-reduces the gradients. Validation and test run
    no collective per step, so they pass `equalize_ranks=False` and every rank reads all of its
    events instead of dropping them.
    """

    def __init__(self, *args: Any, equalize_ranks: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.equalize_ranks = bool(equalize_ranks)
        self._ddp_active = False

        # the next batch, whether every rank has one, and the reduction that finds it out
        self._ahead: tuple[Any, torch.Tensor, Any] | None = None

    def __iter__(self) -> DDPEqualizedCombinedLoader:
        # recompute each epoch
        _, world_size = resolve_ddp_context()
        self._ddp_active = self.equalize_ranks and world_size > 1 and dist.is_available() and dist.is_initialized()
        self._ahead = None
        super().__iter__()

        # a resumed loader past its first pass ended that pass before the checkpoint, so the epoch can end without it
        if self._mode == "max_size_cycle":
            for index, loader in enumerate(self.flattened):
                if isinstance(loader, ResumableDataLoader) and loader.pass_index > 0:
                    self._iterator._consumed[index] = True  # type: ignore[union-attr]

        return self

    def __next__(self) -> Any:
        if not self._ddp_active:
            return super().__next__()

        out, flag, reduction = self._ahead or self._load_ahead()
        reduction.wait()

        if int(flag.item()) == 0:
            # some rank is exhausted: every rank stops on this same step
            raise StopIteration

        self._ahead = self._load_ahead()
        return out

    def _load_ahead(self) -> tuple[Any, torch.Tensor, Any]:
        """Take the next batch, and start to ask whether every rank has one."""
        try:
            out = super().__next__()
            has_batch = 1
        except StopIteration:
            out = None
            has_batch = 0

        flag = torch.tensor([has_batch], dtype=torch.int64)
        if torch.cuda.is_available() and dist.get_backend() == "nccl":
            flag = flag.cuda()

        return out, flag, dist.all_reduce(flag, op=dist.ReduceOp.MIN, async_op=True)  # default group
