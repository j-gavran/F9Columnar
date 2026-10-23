from typing import Any

import torch

from f9columnar.ml.collate import FieldsDict, LayoutDict, ModalitiesDict, ReportsDict, SourceBatchTuple
from f9columnar.ml.ddp_combined_loader import DDPEqualizedCombinedLoader
from f9columnar.utils.array_utils import torch_compute_varlen_reorder_perm

ModalityTuple = tuple[FieldsDict, LayoutDict, FieldsDict]


def _modality_kind(layout: LayoutDict) -> str:
    if "cu_seqlens" in layout:
        return "varlen"

    if "valid" in layout:
        return "padded"

    return "flat"


def _n_events(modalities: ModalitiesDict) -> int:
    """The number of events of one sub-batch, from its first modality that knows it."""
    for name, (columns, layout, _) in modalities.items():
        if name == "metadata":
            continue

        if "cu_seqlens" in layout:
            return int(layout["cu_seqlens"].shape[0]) - 1  # type: ignore[union-attr]

        if "valid" in layout:
            return int(layout["valid"].shape[0])  # type: ignore[union-attr]

        for tensor in columns.values():
            return int(tensor.shape[0])

    raise RuntimeError("Cannot infer the number of events, the sub-batch has no populated modality.")


def _cat_fields(fields: list[FieldsDict]) -> FieldsDict:
    keys = list(fields[0].keys())
    for other in fields[1:]:
        if list(other.keys()) != keys:
            raise RuntimeError(f"Cannot merge sources, field names differ: {keys} vs {list(other.keys())}.")

    merged: FieldsDict = {}
    for key in keys:
        merged[key] = torch.cat([f[key] for f in fields], dim=0)

    return merged


def _merge_cu_seqlens(cus: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate per-source `cu_seqlens` into the offsets of the merged batch."""
    parts = [torch.zeros(1, dtype=cus[0].dtype, device=cus[0].device)]

    offset = 0
    for cu in cus:
        parts.append(cu[1:] + offset)
        offset += int(cu[-1].item())

    return torch.cat(parts)


def _merge_varlen(subs: list[ModalityTuple]) -> ModalityTuple:
    cus, max_seqlen = [], 0
    for _, layout, _ in subs:
        cus.append(layout["cu_seqlens"])
        max_seqlen = max(max_seqlen, int(layout["max_seqlen"]))  # type: ignore[arg-type]

    columns = _cat_fields([sub[0] for sub in subs])
    metadata = _cat_fields([sub[2] for sub in subs]) if any(sub[2] for sub in subs) else {}

    return columns, {"cu_seqlens": _merge_cu_seqlens(cus), "max_seqlen": max_seqlen}, metadata  # type: ignore[arg-type]


def _pad_dim1(tensor: torch.Tensor, target_n: int, fill: float | bool) -> torch.Tensor:
    if tensor.shape[1] == target_n:
        return tensor

    pad_shape = (tensor.shape[0], target_n - tensor.shape[1], *tensor.shape[2:])
    pad = torch.full(pad_shape, fill, dtype=tensor.dtype, device=tensor.device)

    return torch.cat([tensor, pad], dim=1)


def _merge_padded(subs: list[ModalityTuple]) -> ModalityTuple:
    target_n = 0
    for _, layout, _ in subs:
        target_n = max(target_n, int(layout["valid"].shape[1]))  # type: ignore[union-attr]

    padded: list[FieldsDict] = []
    valid_parts = []
    for columns, layout, _ in subs:
        fields: FieldsDict = {}
        for key, tensor in columns.items():
            fields[key] = _pad_dim1(tensor, target_n, 0.0)

        padded.append(fields)
        valid_parts.append(_pad_dim1(layout["valid"], target_n, False))  # type: ignore[arg-type]

    columns = _cat_fields(padded)
    metadata = _cat_fields([sub[2] for sub in subs]) if any(sub[2] for sub in subs) else {}

    return columns, {"valid": torch.cat(valid_parts, dim=0)}, metadata


def _merge_flat(subs: list[ModalityTuple]) -> ModalityTuple:
    columns = _cat_fields([sub[0] for sub in subs]) if any(sub[0] for sub in subs) else {}
    metadata = _cat_fields([sub[2] for sub in subs]) if any(sub[2] for sub in subs) else {}

    return columns, {}, metadata


def _combined_metadata(modalities: ModalitiesDict, modality_names: list[str]) -> ModalityTuple:
    """The combined-varlen payload of the merged batch, the same fields the collate attaches."""
    jagged_culens = [modalities[name][1]["cu_seqlens"] for name in modality_names]  # type: ignore[misc]

    perm, new_culens = torch_compute_varlen_reorder_perm(jagged_culens)
    lengths = new_culens[1:] - new_culens[:-1]
    combined_max_seqlen = int(lengths.max().item()) if lengths.numel() > 0 else 0
    combined_num_pairs = int((lengths * (lengths + 1) // 2).sum().item())

    sizes = torch.tensor([int(c[-1].item()) for c in jagged_culens], dtype=torch.int64)  # type: ignore[index]
    src_modality = torch.repeat_interleave(torch.arange(len(jagged_culens), dtype=torch.int32), sizes)
    combined_modality_ids = src_modality[perm]

    layout: LayoutDict = {
        "combined_cu_seqlens": new_culens,
        "combined_perm": perm,
        "combined_max_seqlen": combined_max_seqlen,
        "combined_num_pairs": combined_num_pairs,
        "combined_modality_ids": combined_modality_ids,
        "combined_modality_names": modality_names,  # type: ignore[dict-item]
    }

    return {}, layout, {}


def _shuffle_events(modalities: ModalitiesDict, perm: torch.Tensor) -> ModalitiesDict:
    """Reorder the events of every modality with `perm`."""
    shuffled: ModalitiesDict = {}

    for name, (columns, layout, metadata) in modalities.items():
        if name == "metadata":
            continue

        kind = _modality_kind(layout)

        if kind == "varlen":
            cu = layout["cu_seqlens"]
            lengths = cu[1:] - cu[:-1]  # type: ignore[operator, index]

            new_lengths = lengths[perm]
            new_cu = torch.zeros_like(cu)
            new_cu[1:] = torch.cumsum(new_lengths, dim=0)

            # token j of the shuffled batch belongs to event e, and it sits at
            # `cu[perm[e]] + (j - new_cu[e])` of the packed input tensor
            starts = cu[:-1][perm].to(torch.int64)  # type: ignore[index, union-attr]
            token_perm = torch.repeat_interleave(starts - new_cu[:-1].to(torch.int64), new_lengths.to(torch.int64))
            token_perm = token_perm + torch.arange(int(new_cu[-1].item()), device=token_perm.device)

            columns = {key: tensor[token_perm] for key, tensor in columns.items()}
            layout = dict(layout) | {"cu_seqlens": new_cu}
        else:
            columns = {key: tensor[perm] for key, tensor in columns.items()}
            if kind == "padded":
                layout = dict(layout) | {"valid": layout["valid"][perm]}  # type: ignore[index]

        metadata = {key: tensor[perm] for key, tensor in metadata.items()}
        shuffled[name] = (columns, layout, metadata)

    return shuffled


def merge_source_batches(
    sub_batches: dict[str, SourceBatchTuple | None],
    source_ids: dict[str, int],
    *,
    shuffle: bool = False,
) -> SourceBatchTuple:
    """Merge the sub-batches of the sources into one `(modalities, reports)` batch."""
    present = []
    for name, sub in sub_batches.items():
        if sub is not None:
            present.append((name, sub))

    if not present:
        raise RuntimeError("Cannot merge an all-empty batch, every source is exhausted.")

    reference = present[0][1][0]
    modality_names = list(reference.keys())

    for name, (modalities, _) in present[1:]:
        if list(modalities.keys()) != modality_names:
            raise RuntimeError(
                f"Cannot merge source {name!r}: its modalities {list(modalities.keys())} differ "
                f"from {modality_names} of source {present[0][0]!r}."
            )

    # the per-event source id, in the order of the concatenation
    id_parts = []
    for name, (modalities, _) in present:
        id_parts.append(torch.full((_n_events(modalities),), int(source_ids[name]), dtype=torch.int64))

    source_id = torch.cat(id_parts)

    merged: ModalitiesDict = {}
    for modality in modality_names:
        if modality == "metadata":
            continue

        subs = [modalities[modality] for _, (modalities, _) in present]

        kinds = {_modality_kind(layout) for _, layout, _ in subs}
        if len(kinds) > 1:
            raise RuntimeError(f"Cannot merge modality {modality!r}, the sources give different layouts: {kinds}.")

        kind = kinds.pop()
        if kind == "varlen":
            merged[modality] = _merge_varlen(subs)
        elif kind == "padded":
            merged[modality] = _merge_padded(subs)
        else:
            merged[modality] = _merge_flat(subs)

    if shuffle:
        perm = torch.randperm(int(source_id.shape[0]))
        merged = _shuffle_events(merged, perm)
        source_id = source_id[perm]

    # attach the source id to the metadata slot of the `events` modality
    if "events" in merged:
        columns, layout, metadata = merged["events"]
        if "source_id" not in columns and "source_id" not in metadata:
            merged["events"] = (columns, layout, metadata | {"source_id": source_id})
    else:
        merged = {"events": ({}, {}, {"source_id": source_id})} | merged

    if "metadata" in modality_names:
        combined_names = reference["metadata"][1].get("combined_modality_names")
        for name, (modalities, _) in present[1:]:
            other = modalities["metadata"][1].get("combined_modality_names")
            if other != combined_names:
                raise RuntimeError(
                    f"Cannot merge source {name!r}: its combined varlen modalities {other} differ "
                    f"from {combined_names}."
                )

        merged["metadata"] = _combined_metadata(merged, list(combined_names or []))  # type: ignore[arg-type]

    reports: ReportsDict = {name: sub[1] for name, sub in present}

    return merged, reports


class UnifiedCombinedLoader(DDPEqualizedCombinedLoader):
    """`DDPEqualizedCombinedLoader` that merges the sub-batches into one unified batch.

    Parameters
    ----------
    iterables : dict[str, DataLoader]
        The per-source dataloaders, keyed by source name.
    mode : str, optional
        The `CombinedLoader` mode: `min_size`, `max_size` or `max_size_cycle`.
        With `max_size` an exhausted source gives `None`, the merge leaves it out.
    source_ids : dict[str, int], optional
        The `source_id` of each source, for the per-event id tensor of the merged batch.
    shuffle : bool, optional
        Give the merged events a random order, not one block per source.
    equalize_ranks : bool, optional
        Stop every DDP rank at the shortest rank, which training needs. See `DDPEqualizedCombinedLoader`.
    """

    def __init__(
        self,
        iterables: Any,
        mode: str = "min_size",
        source_ids: dict[str, int] | None = None,
        shuffle: bool = False,
        equalize_ranks: bool = True,
    ) -> None:
        super().__init__(iterables, mode, equalize_ranks=equalize_ranks)

        self._source_ids = dict(source_ids or {})
        self._unified_shuffle = shuffle

    def __next__(self) -> Any:
        batch, batch_idx, dataloader_idx = super().__next__()
        merged = merge_source_batches(batch, self._source_ids, shuffle=self._unified_shuffle)

        return merged, batch_idx, dataloader_idx
