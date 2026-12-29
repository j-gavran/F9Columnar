from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any, Callable, Iterable, Literal, Mapping

import awkward as ak
import numpy as np
import torch
import torch.nn.functional as F

from f9columnar.ml.augmentation import AwkwardAugment, ModalityAugmentationSpec
from f9columnar.utils.array_utils import torch_compute_varlen_reorder_perm

FieldsDict = dict[str, torch.Tensor]
LayoutDict = dict[str, torch.Tensor | int]
ReportsDict = dict[str, Any]

ModalitiesDict = dict[str, tuple[FieldsDict, LayoutDict, FieldsDict]]
SourceBatchTuple = tuple[ModalitiesDict, ReportsDict]


class ModalityBatch:
    """Per-modality batch of named tensors.

    Three layouts are supported:
      - event (flat): 1D tensors keyed by column name, one entry per event.
        `cu_seqlens`, `max_seqlen`, `valid` are all None.
      - object, varlen (packed): 1D tensors of length `total_valid_objects`,
        plus `cu_seqlens` (shape `[B+1]`, int32) and `max_seqlen` (int).
      - object, dense (padded): 2D tensors of shape `[B, N, ...]`, plus
        `valid` (shape `[B, N]`, bool). `cu_seqlens`/`max_seqlen` are None.
    """

    __slots__ = ("columns", "cu_seqlens", "max_seqlen", "valid", "metadata")

    def __init__(
        self,
        columns: Mapping[str, np.ndarray | torch.Tensor],
        cu_seqlens: np.ndarray | torch.Tensor | None = None,
        max_seqlen: int | None = None,
        valid: np.ndarray | torch.Tensor | None = None,
        metadata: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    ) -> None:
        self.columns: FieldsDict = {k: self._as_tensor(v) for k, v in columns.items()}
        self.cu_seqlens: torch.Tensor | None = self._as_tensor(cu_seqlens) if cu_seqlens is not None else None
        self.valid: torch.Tensor | None = self._as_tensor(valid) if valid is not None else None
        self.metadata: FieldsDict = {k: self._as_tensor(v) for k, v in (metadata or {}).items()}

        if max_seqlen is None and self.cu_seqlens is not None and self.cu_seqlens.shape[0] > 1:
            lengths = self.cu_seqlens[1:] - self.cu_seqlens[:-1]
            max_seqlen = int(lengths.max().item()) if lengths.numel() > 0 else 0

        self.max_seqlen: int | None = max_seqlen

    @staticmethod
    def _as_tensor(val: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(val, np.ndarray):
            return torch.from_numpy(val)
        return val

    @property
    def is_varlen(self) -> bool:
        return self.cu_seqlens is not None

    @property
    def n_events(self) -> int:
        if self.cu_seqlens is not None:
            return int(self.cu_seqlens.shape[0]) - 1

        if self.valid is not None:
            return int(self.valid.shape[0])

        return next((int(t.shape[0]) for t in self.columns.values()), 0)

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.columns[key]

    def __setitem__(self, key: str, value: np.ndarray | torch.Tensor) -> None:
        self.columns[key] = self._as_tensor(value)

    def __contains__(self, key: str) -> bool:
        return key in self.columns

    def get(self, key: str, default: Any = None) -> Any:
        return self.columns.get(key, default)

    def keys(self) -> list[str]:
        return list(self.columns.keys())

    def items(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self.columns.items()

    def to_dict(self) -> tuple[FieldsDict, LayoutDict, FieldsDict]:
        layout: LayoutDict = {}

        if self.cu_seqlens is not None:
            layout["cu_seqlens"] = self.cu_seqlens
            layout["max_seqlen"] = self.max_seqlen if self.max_seqlen is not None else 0

        if self.valid is not None:
            layout["valid"] = self.valid

        return self.columns, layout, self.metadata

    def __repr__(self) -> str:
        layout = "varlen" if self.cu_seqlens is not None else ("dense" if self.valid is not None else "flat")
        return f"ModalityBatch({layout}, n_events={self.n_events}, columns={list(self.columns.keys())})"


class SourceBatch:
    """Representation of a source - collection of `ModalityBatch` items keyed by modality name."""

    __slots__ = ("_modalities", "metadata")

    def __init__(self, modalities: dict[str, ModalityBatch] | None = None) -> None:
        self._modalities: dict[str, ModalityBatch] = modalities if modalities is not None else {}
        self.metadata: dict[str, Any] | None = None

    def __setitem__(self, key: str, value: ModalityBatch) -> None:
        if not isinstance(value, ModalityBatch):
            raise TypeError(f"Value must be ModalityBatch, got {type(value)}!")

        self._modalities[key] = value

    def __getitem__(self, args: str) -> ModalityBatch:
        return self._modalities[args]

    def __contains__(self, key: str) -> bool:
        return key in self._modalities

    def __len__(self) -> int:
        return len(self._modalities)

    def keys(self) -> list[str]:
        return list(self._modalities.keys())

    def values(self) -> list[ModalityBatch]:
        return list(self._modalities.values())

    def items(self) -> Iterable[tuple[str, ModalityBatch]]:
        return self._modalities.items()

    @property
    def dim(self) -> int:
        return self.n_events

    @property
    def n_events(self) -> int:
        if not self._modalities:
            raise RuntimeError("No modalities in SourceBatch to determine dimension!")

        if "events" in self._modalities:
            return self._modalities["events"].n_events

        for m in self._modalities.values():
            if not m.is_varlen:
                return m.n_events

        first_modality = next(iter(self._modalities.values()))
        return first_modality.n_events

    def to_dict(self) -> ModalitiesDict:
        out: ModalitiesDict = {k: m.to_dict() for k, m in self._modalities.items()}

        if self.metadata is not None:
            out["metadata"] = ({}, dict(self.metadata), {})

        return out

    def __repr__(self) -> str:
        return f"SourceBatch({self.keys()})"

    def __str__(self) -> str:
        return f"SourceBatch with modalities: {self.keys()}"


class SharedSizes:
    """Sizes that the batches of all dataloader workers share. A size grows when a batch needs more."""

    def __init__(self, names: Iterable[str]) -> None:
        self._slots = {name: slot for slot, name in enumerate(names)}
        # every worker gets a copy of the collate function, but all copies read the same memory
        self._sizes = torch.full((len(self._slots),), -1, dtype=torch.int64).share_memory_()

    def at_least(self, name: str, count: int, room: bool = True) -> int:
        """The size of `name`, at least `count`. With `room`, a size that grows gets 5% more than the batch needs."""
        slot = self._slots[name]
        size = int(self._sizes[slot])

        if count > size:
            # never 0 or 1, `torch.compile` compiles these sizes on their own
            size = math.ceil(1.05 * count) + 8 if room else max(count, 1)
            self._sizes[slot] = size

        return size


class AwkwardCollate:
    """Collate callable: awkward batch to tuple `(ModalitiesDict, ReportsDict)`.

    The caller provides an explicit `modalities` mapping `name -> list of ak
    field names. Each entry becomes a `ModalityBatch`. Fields within a
    modality can be flat (event-level) or jagged (particle-level), but must be
    homogeneous within a single modality.

    Responsibilities (in order):
      - Optionally apply an `augmentator` to the input awkward array. This is a
        callable `ak.Array -> ak.Array` that can apply arbitrary augmentations to
        the input batch. If not provided, no augmentation is applied.
      - Optionally sort each jagged modality's lists in descending order by a
        named field (`sort_by_variable`).
      - Group awkward fields into the declared modalities, producing either
        packed varlen tensors + `cu_seqlens` or dense padded tensors + `valid`
        depending on `layout`.
      - Build per-modality metadata from `modalities_metadata`.
      - Keep at most `max_lengths` objects per event, the first ones after the sort.
      - With `fill`, add filler rows to the packed tensors of each modality, see `_fill_modalities`.
      - When `combine_varlen_objects` is set and the batch is varlen, attach a
        cross-modality reorder permutation under `SourceBatch.metadata`.
      - Return a `SourceBatchTuple` containing one `ModalityBatch` per modality,
        plus any reports passed through from the data loader. This is a per-source
        batch.
    """

    def __init__(
        self,
        modalities: dict[str, list[str]],
        sort_by_variable: dict[str, str | None] | None = None,
        modalities_metadata: dict[str, list[str] | None] | None = None,
        layout: Literal["padding", "varlen"] = "varlen",
        max_lengths: dict[str, int] | int | None = None,
        pad_values: dict[str, float] | float = 0.0,
        combine_varlen_objects: bool = True,
        augmentator: Callable[[ak.Array], ak.Array] | None = None,
        fill: bool = False,
    ) -> None:
        if layout not in ("padding", "varlen"):
            raise ValueError(f"Invalid layout {layout!r}; expected 'padding' or 'varlen'.")

        if fill and layout != "varlen":
            raise ValueError("`fill` adds filler rows to packed tensors, it needs `layout: varlen`.")

        self.modalities = modalities
        self.sort_by_variable = sort_by_variable or {}
        self.modalities_metadata = modalities_metadata or {}
        self.layout = layout
        self.max_lengths = max_lengths
        self.pad_values = pad_values
        self.combine_varlen_objects = combine_varlen_objects
        self.augmentator = augmentator
        self.sizes = SharedSizes([*modalities, "combined_max_seqlen", "combined_num_pairs"]) if fill else None

    def max_length_for(self, modality: str) -> int | None:
        if self.max_lengths is None:
            return None

        if isinstance(self.max_lengths, int):
            return self.max_lengths

        return self.max_lengths.get(modality)

    def _pad_value_for(self, modality: str) -> float:
        if isinstance(self.pad_values, (int, float)):
            return float(self.pad_values)
        return float(self.pad_values.get(modality, 0.0))

    @staticmethod
    def _ak_inner_dtype(field_array: ak.Array) -> np.dtype:
        layout = field_array.layout
        while not hasattr(layout, "dtype"):
            layout = layout.content
        return np.dtype(layout.dtype)

    def _sort_modalities(self, arrays: ak.Array) -> ak.Array:
        for modality, sort_field in self.sort_by_variable.items():
            if sort_field is None:
                continue

            if sort_field not in arrays.fields:
                raise RuntimeError(f"Sort field {sort_field!r} not found in arrays.")

            sort_indices = ak.argsort(arrays[sort_field], axis=-1, ascending=False, stable=True)

            metadata_fields = self.modalities_metadata.get(modality) or ()
            for field in (*self.modalities.get(modality, ()), *metadata_fields):
                if field in arrays.fields and arrays[field].ndim > 1:
                    arrays = ak.with_field(arrays, arrays[field][sort_indices], field)

        return arrays

    def _group_ak_fields_varlen(
        self, ak_array: ak.Array
    ) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray | None]]:
        """Group awkward fields per modality, packing jagged fields into 1D arrays + cu_seqlens."""
        arrays_dct: dict[str, dict[str, np.ndarray]] = {}
        culens_dct: dict[str, np.ndarray | None] = {}

        n_events = len(ak_array)

        for modality, fields in self.modalities.items():
            arrays_dct[modality] = {}
            culens_dct[modality] = None

            for field in fields:
                if field not in ak_array.fields:
                    continue

                field_array = ak_array[field]

                if field_array.ndim > 1:
                    layout = field_array.layout

                    # the reader hands the packed buffer straight through, unwrap it without a copy
                    if (
                        isinstance(layout, ak.contents.ListOffsetArray)
                        and isinstance(layout.content, ak.contents.NumpyArray)
                        and layout.content.data.ndim == 1
                        and layout.offsets.data.shape[0] == n_events + 1
                    ):
                        offsets = np.asarray(layout.offsets.data)
                        if culens_dct[modality] is None:
                            culens_dct[modality] = (offsets - offsets[0]).astype(np.int32)

                        flat = np.asarray(layout.content.data)[offsets[0] : offsets[-1]]
                        arrays_dct[modality][field] = np.ascontiguousarray(flat)
                        continue

                    if culens_dct[modality] is None:
                        counts = ak.to_numpy(ak.num(field_array, axis=1))
                        cu = np.empty(n_events + 1, dtype=np.int32)
                        cu[0] = 0
                        np.cumsum(counts, out=cu[1:], dtype=np.int32)
                        culens_dct[modality] = cu

                    flat = np.ascontiguousarray(ak.to_numpy(ak.flatten(field_array, axis=1)))
                    arrays_dct[modality][field] = flat
                else:
                    arrays_dct[modality][field] = np.ascontiguousarray(ak.to_numpy(field_array))

        return arrays_dct, culens_dct

    def _group_ak_fields_padding(
        self, ak_array: ak.Array
    ) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray | None]]:
        """Group awkward fields per modality, padding jagged fields directly to dense [B, N, ...]."""
        arrays_dct: dict[str, dict[str, np.ndarray]] = {}
        valid_dct: dict[str, np.ndarray | None] = {}

        for modality, fields in self.modalities.items():
            arrays_dct[modality] = {}
            valid_dct[modality] = None

            target_n: int | None = None
            pad_value = self._pad_value_for(modality)

            for field in fields:
                if field not in ak_array.fields:
                    continue

                field_array = ak_array[field]

                if field_array.ndim > 1:
                    if valid_dct[modality] is None:
                        counts = ak.to_numpy(ak.num(field_array, axis=1))
                        max_length = self.max_length_for(modality)

                        if max_length is not None:
                            target_n = max_length
                        elif counts.size > 0:
                            target_n = int(counts.max())
                        else:
                            target_n = 0

                        valid_dct[modality] = np.arange(target_n)[None, :] < counts[:, None]

                    src_dtype = self._ak_inner_dtype(field_array)
                    typed_pad = src_dtype.type(pad_value)

                    padded = ak.pad_none(field_array, target_n, axis=1, clip=True)
                    filled = ak.fill_none(padded, typed_pad)

                    arr = np.ascontiguousarray(ak.to_numpy(filled))

                    if arr.dtype != src_dtype:
                        arr = arr.astype(src_dtype, copy=False)

                    arrays_dct[modality][field] = arr
                else:
                    arrays_dct[modality][field] = np.ascontiguousarray(ak.to_numpy(field_array))

        return arrays_dct, valid_dct

    def _extract_column(self, arrays: ak.Array, col: str | None) -> np.ndarray | None:
        if col is None or col not in arrays.fields:
            return None

        field_array = arrays[col]
        if field_array.ndim > 1:
            field_array = ak.flatten(field_array, axis=1)

        return ak.to_numpy(field_array)

    def _cap_objects(
        self,
        arrays: ak.Array,
        arrays_dct: dict[str, dict[str, np.ndarray]],
        culens_dct: dict[str, np.ndarray | None],
        metadata_dct: dict[str, dict[str, np.ndarray]],
    ) -> None:
        """Keep the first `max_lengths` objects of each event, in the packed columns and in their metadata."""
        for modality, culens in culens_dct.items():
            max_length = self.max_length_for(modality)
            if culens is None or max_length is None:
                continue

            counts = np.diff(culens)
            if counts.max(initial=0) <= max_length:
                continue

            keep = np.arange(culens[-1]) - np.repeat(culens[:-1], counts) < max_length

            for columns in (arrays_dct[modality], metadata_dct.get(modality, {})):
                for field in columns:
                    if arrays[field].ndim > 1:
                        columns[field] = columns[field][keep]

            culens[1:] = np.cumsum(np.minimum(counts, max_length))

    def _build_dataset_batch(self, arrays: ak.Array) -> SourceBatch | None:
        if self.sort_by_variable:
            arrays = self._sort_modalities(arrays)

        if self.layout == "varlen":
            arrays_dct, culens_dct = self._group_ak_fields_varlen(arrays)
            valid_dct: dict[str, np.ndarray | None] = {}
        else:
            arrays_dct, valid_dct = self._group_ak_fields_padding(arrays)
            culens_dct = {}

        metadata_dct: dict[str, dict[str, np.ndarray]] = {}
        for modality, fields in self.modalities_metadata.items():
            if not fields:
                continue

            md: dict[str, np.ndarray] = {}
            for field in fields:
                value = self._extract_column(arrays, field)
                if value is not None:
                    md[field] = value

            if md:
                metadata_dct[modality] = md

        self._cap_objects(arrays, arrays_dct, culens_dct, metadata_dct)

        dataset_batch = SourceBatch()

        modality_names = list(arrays_dct.keys())
        for modality in metadata_dct:
            if modality not in arrays_dct:
                modality_names.append(modality)

        for modality in modality_names:
            columns = arrays_dct.get(modality, {})
            metadata = metadata_dct.get(modality)
            if not columns and not metadata:
                continue

            dataset_batch[modality] = ModalityBatch(
                columns,
                cu_seqlens=culens_dct.get(modality),
                valid=valid_dct.get(modality),
                metadata=metadata,
            )

        if len(dataset_batch) == 0:
            return None

        return dataset_batch

    @staticmethod
    def _fill_modalities(batch: SourceBatch, sizes: SharedSizes) -> None:
        """Add filler rows to the packed columns, so that a modality has as many rows in every batch.

        The filler comes after the last event, in the rows from `cu_seqlens[-1]` on. It repeats the last object,
        because every transform of a column takes the values of a real object.
        """
        for name, modality in batch.items():
            if modality.cu_seqlens is None:
                continue

            n_objects = int(modality.cu_seqlens[-1])
            n_rows = sizes.at_least(name, n_objects)

            for field, column in modality.items():
                filled = column.new_zeros((n_rows, *column.shape[1:]))
                filled[:n_objects] = column
                if n_objects > 0:
                    filled[n_objects:] = column[-1]

                modality[field] = filled

    def _apply_combine_varlen_objects(self, batch: SourceBatch) -> None:
        """Compute a reorder permutation across varlen object modalities and attach it to metadata.

        Let T be the number of varlen modalities, B the batch size,
        and `total` the sum of tokens across all modalities. "Source
        order" is modality-major (all of modality 0, then modality 1,
        ...); "combined order" is batch-major (all modalities for
        batch element 0, then for batch element 1, ...).

        Metadata fields:

        * `combined_cu_seqlens` (1D int32 tensor, shape (B+1,)) -
          cumulative sequence lengths of the merged varlen sequence in
          combined order. Equals the elementwise sum of the per-modality
          `cu_seqlens`. Use as the `cu_seqlens` argument to flash
          attention varlen kernels operating on the combined tensor.

        * `combined_perm` (1D int64 tensor, shape (total,)) -
          permutation indices that map source order to combined order:
          `combined[i] = source[combined_perm[i]]`. Apply with
          `tensor.index_select(0, combined_perm)` (or `tensor[perm]`)
          to a source-order token tensor to produce the combined-order
          tensor expected by the varlen attention kernels.

        * `combined_max_seqlen` (Python int) - max per-batch-element
          sequence length in the combined sequence, i.e. the max of
          `combined_cu_seqlens[1:] - combined_cu_seqlens[:-1]`. Used
          as the `max_seqlen_q/k` argument to flash attention varlen
          kernels. 0 if `total == 0`.

        * `combined_num_pairs` (Python int) - number of unordered token
          pairs within a batch element, diagonal included, summed over
          the batch: `sum_b L_b (L_b + 1) / 2` for combined lengths
          `L_b`. Lets a model's pairwise-feature path allocate its
          per-pair tensors with static shapes instead of counting the
          pairs on the device. 0 if `total == 0`.

        * `combined_modality_names` (list[str], length T) - the
          modality name corresponding to each modality index used in
          the combined ordering; T equals the number of varlen
          modalities ingested by the perm.

        * `combined_modality_ids` (1D int32 tensor, length total) -
          modality index at each *post-permutation* (combined-order)
          position. Allows downstream consumers (e.g. backbones with
          partial particle-attention participation) to derive a
          participating-only sub-perm without re-doing the original
          permutation arithmetic.

        With `fill`, the filler rows of all modalities come after the last
        event, and `total` counts them too. `combined_max_seqlen` and
        `combined_num_pairs` are then sizes that all batches share, which
        can be larger than the values of this batch.
        """
        jagged_culens: list[torch.Tensor] = []
        modality_names: list[str] = []
        for ds_name in batch.keys():
            mod = batch[ds_name]
            if mod.cu_seqlens is not None:
                # the filler rows are one more event, so they come after the events of all modalities
                first_column = mod.keys()[0]
                n_rows = len(mod[first_column])
                jagged_culens.append(F.pad(mod.cu_seqlens, (0, 1), value=n_rows))
                modality_names.append(ds_name)

        if len(jagged_culens) == 0:
            return

        perm, new_culens = torch_compute_varlen_reorder_perm(jagged_culens)
        new_culens = new_culens[:-1]

        lengths = new_culens[1:] - new_culens[:-1]
        combined_max_seqlen = int(lengths.max().item()) if lengths.numel() > 0 else 0
        combined_num_pairs = int((lengths * (lengths + 1) // 2).sum().item())

        if self.sizes is not None:
            # no room for the longest event, because a pair bias grows with the square of it
            combined_max_seqlen = self.sizes.at_least("combined_max_seqlen", combined_max_seqlen, room=False)
            combined_num_pairs = self.sizes.at_least("combined_num_pairs", combined_num_pairs)

        sizes: list[int] = []
        for c in jagged_culens:
            sizes.append(int(c[-1].item()))

        sizes_t = torch.tensor(sizes, dtype=torch.int64)
        src_modality = torch.repeat_interleave(torch.arange(len(jagged_culens), dtype=torch.int32), sizes_t)
        combined_modality_ids = src_modality[perm]

        batch.metadata = {
            "combined_cu_seqlens": new_culens,
            "combined_perm": perm,
            "combined_max_seqlen": combined_max_seqlen,
            "combined_num_pairs": combined_num_pairs,
            "combined_modality_ids": combined_modality_ids,
            "combined_modality_names": modality_names,
        }

    def __call__(self, batch: tuple[ak.Array, ReportsDict]) -> SourceBatchTuple:
        arrays, reports = batch

        if self.augmentator is not None:
            arrays = self.augmentator(arrays)

        dataset_batch = self._build_dataset_batch(arrays)

        if dataset_batch is None:
            return {}, reports

        if self.sizes is not None:
            self._fill_modalities(dataset_batch, self.sizes)

        if self.combine_varlen_objects:
            self._apply_combine_varlen_objects(dataset_batch)

        return dataset_batch.to_dict(), reports


class CollateBranchFilter:
    def __init__(self, branches: set[str]) -> None:
        self.branches: set[str] = set(branches)

    def attach_branch(self, branch: str) -> CollateBranchFilter:
        self.branches.add(branch)
        return self

    def __call__(self, branch: str) -> bool:
        return branch in self.branches


@dataclass
class CollateConfig:
    modalities: dict[str, list[str]] = dataclass_field(default_factory=dict)
    sort_by_variable: dict[str, str | None] | None = None
    modalities_metadata: dict[str, list[str] | None] | None = None
    layout: Literal["padding", "varlen"] = "varlen"
    max_lengths: dict[str, int] | int | None = None
    pad_values: dict[str, float] | float = 0.0
    combine_varlen_objects: bool = True
    fill: bool = False
    augmentations: dict[str, dict[str, Any]] | None = None
    augmentation_strength: float = 1.0

    collate_fn: Callable[[tuple[ak.Array, ReportsDict]], Any] | None = None

    def _resolved_augmentator(self) -> Callable[[ak.Array], ak.Array] | None:
        if not self.augmentations:
            return None

        per_modality_specs: dict[str, ModalityAugmentationSpec] = {}
        for modality, cfg in self.augmentations.items():
            per_modality_specs[modality] = ModalityAugmentationSpec.from_dict(cfg)

        metadata = self.modalities_metadata or {}
        modality_fields = {m: list(self.modalities.get(m, [])) + list(metadata.get(m) or []) for m in self.modalities}

        augmentator = AwkwardAugment(
            per_modality_specs=per_modality_specs,
            modality_fields=modality_fields,
            strength=self.augmentation_strength,
        )

        lines: list[str] = []
        modality_entries: list[tuple[str, str]] = []

        global_phi = augmentator._global_phi_spec
        if global_phi is not None:
            lines.append(f"  global phi_rotation over {global_phi.fields}")

        global_beam_flip = augmentator._global_beam_flip_spec
        if global_beam_flip is not None:
            lines.append(
                f"  global per-event beam_flip (prob={global_beam_flip.prob}) over "
                f"eta {global_beam_flip.eta_fields} + phi {global_beam_flip.phi_fields}"
            )

        for modality, spec in per_modality_specs.items():
            enabled: list[str] = []
            if spec.pt_smearing is not None:
                pt_smearing = spec.pt_smearing
                enabled.append(
                    f"pt_smearing({', '.join(pt_smearing.fields)}; "
                    f"a={pt_smearing.a}, b={pt_smearing.b}, unit_factor={pt_smearing.unit_factor})"
                )

            if spec.scale_smearing is not None:
                scale_smearing = spec.scale_smearing
                propagate = (
                    f", propagate_met -> {scale_smearing.propagate_met.magnitude_field}"
                    if scale_smearing.propagate_met is not None
                    else ""
                )
                enabled.append(
                    f"scale_smearing({', '.join(scale_smearing.fields)}; "
                    f"a={scale_smearing.a}, b={scale_smearing.b}, unit_factor={scale_smearing.unit_factor}{propagate})"
                )

            if spec.vector_smearing is not None:
                vector_smearing = spec.vector_smearing
                enabled.append(
                    f"vector_smearing({vector_smearing.magnitude_field}, {vector_smearing.phi_field}; "
                    f"sigma={vector_smearing.sigma})"
                )

            if spec.angular_smearing is not None:
                angular_smearing = spec.angular_smearing
                enabled.append(
                    f"angular_smearing({', '.join(angular_smearing.fields)}; sigma={angular_smearing.sigma})"
                )

            if spec.bin_migration is not None:
                bin_migration = spec.bin_migration
                enabled.append(
                    f"bin_migration({', '.join(bin_migration.fields)}; "
                    f"prob={bin_migration.prob}, bins=[{bin_migration.min_bin}, {bin_migration.max_bin}])"
                )

            if spec.flip_sign is not None:
                flip_sign = spec.flip_sign
                enabled.append(f"flip_sign({', '.join(flip_sign.fields)}; prob={flip_sign.prob}, per-element)")

            if spec.constituent_dropout is not None:
                constituent_dropout = spec.constituent_dropout
                enabled.append(f"constituent_dropout(p={constituent_dropout.p})")

            # phi_rotation and beam_flip are folded into the global summaries above
            if enabled:
                modality_entries.append((modality, "; ".join(enabled)))

        width = max((len(modality) for modality, _ in modality_entries), default=0)
        for modality, joined in modality_entries:
            lines.append(f"  [{modality:<{width}}] {joined}")

        logging.info("\n".join([f"Input augmentation enabled (strength={self.augmentation_strength}):"] + lines))

        return augmentator

    def resolved_collate_fn(self) -> Callable[[tuple[ak.Array, ReportsDict]], Any]:
        """Return `collate_fn` if provided, else build a `AwkwardCollate` from the modality fields."""
        if self.collate_fn is not None:
            return self.collate_fn

        return AwkwardCollate(
            modalities=self.modalities,
            sort_by_variable=self.sort_by_variable,
            modalities_metadata=self.modalities_metadata,
            layout=self.layout,
            max_lengths=self.max_lengths,
            pad_values=self.pad_values,
            combine_varlen_objects=self.combine_varlen_objects,
            augmentator=self._resolved_augmentator(),
            fill=self.fill,
        )

    def make_filter_fn(self) -> CollateBranchFilter | None:
        """Make a filter for filtering only branches that are needed."""
        filt = CollateBranchFilter(branches=set())

        for fields in self.modalities.values():
            for branch in fields:
                filt.attach_branch(branch)

        if self.modalities_metadata is not None:
            for meta_fields in self.modalities_metadata.values():
                if not meta_fields:
                    continue

                for branch in meta_fields:
                    filt.attach_branch(branch)

        if not filt.branches:
            return None

        return filt
