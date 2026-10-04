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
    collectives, so the control collective itself never deadlocks). The longer rank discards
    its one extra batch.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._ddp_active = False

    def __iter__(self) -> DDPEqualizedCombinedLoader:
        # recompute each epoch
        _, world_size = resolve_ddp_context()
        self._ddp_active = world_size > 1 and dist.is_available() and dist.is_initialized()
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

        try:
            out = super().__next__()
            has_batch = 1
        except StopIteration:
            out = None
            has_batch = 0

        flag = torch.tensor([has_batch], dtype=torch.int64)
        if torch.cuda.is_available() and dist.get_backend() == "nccl":
            flag = flag.cuda()

        dist.all_reduce(flag, op=dist.ReduceOp.MIN)  # default group

        if int(flag.item()) == 0:
            # some rank is exhausted: every rank stops on this same step
            raise StopIteration

        return out
