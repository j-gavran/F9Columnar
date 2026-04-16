from __future__ import annotations

from typing import Any

import awkward as ak
import numpy as np

from f9columnar.processors import Processor
from f9columnar.utils.data_containers import ColumnSelection, WeightedBatch, WeightedDatasetBatch


class WeightedDatasetBatchToAwkward(Processor):
    """Compatibility processor that converts a `WeightedDatasetBatch` yielded by
    the HDF5 dataloader into an `ak.Array` compatible with downstream processors
    that expect awkward input.

    The processor is configured with a `ColumnSelection` and supports both
    `varlen: True` and `varlen: False` datasets:

    - Event-level batches (`culens is None` and the dataset is not varlen /
    padded) are emitted as flat top-level fields named after the dataset's
    `offset_used_columns`.

    - Varlen object batches (`culens is not None`) have their packed `X`
    split into a jagged per-event list of records using `culens`.

    - Padded object batches (`X` shape `(N, L, F)`) are stripped of pad
    slots using the dataset's `pad_value` and emitted as a jagged per-event
    list of records.

    Per-event labels (`y`) and weights (`w`) from the `events` batch are
    attached under `label_field` and `weight_field`. Original column
    names should be ignored in `ignore_columns` to avoid conflicts.

    If `arrays` is already an `ak.Array` (e.g. when running with ROOT
    preselection), the processor is a no-op.
    """

    def __init__(
        self,
        selection: ColumnSelection,
        selected_columns: list[str],
        weight_field: str = "eventWeight",
        label_field: str = "label",
        ignore_columns: list[str] | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(name=f"{prefix}weightedDatasetBatchToAwkward")
        self.selection = selection
        self.weight_field = weight_field
        self.label_field = label_field

        if ignore_columns is None:
            ignore_columns = []

        selected_set = set(selected_columns)
        ignore_set = set(ignore_columns)

        self.events_columns: list[str] = [
            col for col in selection["events"].offset_used_columns if col not in ignore_set and col in selected_set
        ]

        self.object_columns: dict[str, list[str]] = {}

        for ds_name, ds_selection in selection.items():
            if ds_name == "events":
                continue

            self.object_columns[ds_name] = [
                col for col in ds_selection.offset_used_columns if col not in ignore_set and col in selected_set
            ]

    def _columns_for(self, ds_name: str) -> list[str]:
        if ds_name == "events":
            return self.events_columns

        return self.object_columns[ds_name]

    def _pad_value(self, ds_name: str) -> float | None:
        return self.selection[ds_name].pad_value

    @staticmethod
    def _to_numpy(t: Any) -> np.ndarray:
        return t.numpy()

    def _event_level_fields(self, ds_name: str, wb: WeightedBatch) -> dict[str, ak.Array]:
        X = self._to_numpy(wb.X)

        cols = self._columns_for(ds_name)
        return {col: ak.Array(X[:, i]) for i, col in enumerate(cols)}

    def _varlen_to_ak(self, ds_name: str, wb: WeightedBatch) -> ak.Array | None:
        X = self._to_numpy(wb.X)

        cols = self._columns_for(ds_name)

        culens = self._to_numpy(wb.culens).astype(np.int64)
        counts = np.diff(culens)

        fields = {col: ak.unflatten(X[:, i], counts) for i, col in enumerate(cols)}

        if wb.y_aux is not None:
            y_aux = self._to_numpy(wb.y_aux).astype(np.bool_)
            fields[f"_valid_{ds_name}"] = ak.unflatten(y_aux, counts)

        return ak.zip(fields)

    def _padded_to_ak(self, ds_name: str, wb: WeightedBatch) -> ak.Array | None:
        X = self._to_numpy(wb.X)

        n_events, max_len, _ = X.shape
        cols = self._columns_for(ds_name)

        pad = self._pad_value(ds_name)
        if pad is not None:
            valid_mask = np.any(X != pad, axis=-1)
        else:
            valid_mask = np.ones((n_events, max_len), dtype=bool)

        counts = valid_mask.sum(axis=1).astype(np.int64)
        flat = X[valid_mask]  # (sum(counts), F)

        fields = {col: ak.unflatten(flat[:, i], counts) for i, col in enumerate(cols)}

        if wb.y_aux is not None:
            y_aux = self._to_numpy(wb.y_aux).astype(np.bool_)
            fields[f"_valid_{ds_name}"] = ak.unflatten(y_aux[valid_mask], counts)

        return ak.zip(fields)

    def run(self, arrays: Any) -> dict[str, Any]:
        if isinstance(arrays, ak.Array):
            return {"arrays": arrays}

        if not isinstance(arrays, WeightedDatasetBatch):
            raise TypeError(
                f"{type(self).__name__} expected WeightedDatasetBatch or ak.Array, got {type(arrays).__name__}."
            )

        wdb = arrays
        out: dict[str, Any] = {}

        for ds_name in wdb.keys():
            wb = wdb[ds_name]

            is_per_object = (wb.culens is not None) or (wb.X.ndim >= 3)

            if not is_per_object:
                out.update(self._event_level_fields(ds_name, wb))
                continue

            arr = self._varlen_to_ak(ds_name, wb) if wb.culens is not None else self._padded_to_ak(ds_name, wb)
            if arr is not None:
                out[ds_name] = arr

        events_wb: WeightedBatch | None = None
        if "events" in wdb.keys():
            events_wb = wdb["events"]
        else:
            events_wb = None

        if events_wb is not None:
            if events_wb.y is not None and self.label_field not in out:
                out[self.label_field] = ak.Array(self._to_numpy(events_wb.y))
            if events_wb.w is not None and self.weight_field not in out:
                out[self.weight_field] = ak.Array(self._to_numpy(events_wb.w))

        arrays_ak = ak.zip(out, depth_limit=1)
        return {"arrays": arrays_ak}
