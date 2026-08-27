from dataclasses import dataclass, field
from typing import Any

import awkward as ak
import numpy as np
import torch

from f9columnar.ml.discriminants import DiscriminantConfig, LabelParser, MLDiscriminants, PriorWeightsParser
from f9columnar.ml.inference_server import InferenceServer
from f9columnar.pipeline.processors import Processor


@dataclass(frozen=True)
class FlatModalityLayout:
    """One flat modality slot inside the concatenated `X` tensor.

    The tensor `X` is the column-wise concatenation of every
    `FlatModalityLayout` listed under `ModelInputSpec.flat`.

    Parameters
    ----------
    modality : str
        Awkward field this modality reads from (e.g. `"events"`).
    columns : list[str]
        Column names within `modality` to read, in declaration order.
        Their values are stacked column-wise into `X` in this order.
    """

    modality: str
    columns: list[str]


@dataclass(frozen=True)
class JaggedModalityLayout:
    """One jagged modality, packed into `Xs[i]` with shape `(B, max_length, len(columns) + 1)`.

    Parameters
    ----------
    modality : str
        Awkward field this modality reads from (e.g. `"jet"`, `"el"`).
    columns : list[str]
        Feature column names within `modality`, in declaration order.
        Become the leading `len(columns)` channels of the per-event
        `(N, F+1)` tensor.
    max_length : int
        Per-event slot budget. The post-filter, post-sort awkward array
        is padded with `pad_value` (or clipped) to this length.
    valid_type_field : str | None
        Optional integer-valued column that the wrapper converts to a
        boolean valid mask. When set, this field's value populates the
        trailing column of `Xs[i]`. When `None`, the trailing column is
        a pre-computed boolean mask built from `ak.num`.
    valid_type_values : list[int] | None
        Set of values on `valid_type_field` that count as "valid". When
        both `valid_type_field` and `valid_type_values` are set, the
        processor filters the awkward array down to particles whose
        type is in this set before sort/pad — so invalid particles
        never consume `max_length` slots. Should match the wrapper's
        `valid_type_values` exactly.
    sort_by_variable : str | None
        Column name to sort each event's particle list by, descending,
        after the valid-type filter and *before* padding. Mirrors the
        training collator's `sort_by_variable` so closure inference
        sees the same top-N selection training did. `None` keeps ROOT
        order.
    pad_value : float
        Fill value used by `ak.fill_none` for both feature columns and
        the trailing column on padded slots. Choose a value that is
        NOT in `valid_type_values` so the wrapper marks padded slots
        invalid.
    """

    modality: str
    columns: list[str]
    max_length: int
    valid_type_field: str | None = None
    valid_type_values: list[int] | None = None
    sort_by_variable: str | None = None
    pad_value: float = 0.0


@dataclass(frozen=True)
class ModelInputSpec:
    """Per-modality flat / jagged layout consumed by `MLScoreProcessor`."""

    flat: list[FlatModalityLayout] = field(default_factory=list)
    jagged: list[JaggedModalityLayout] = field(default_factory=list)


class MLScoreProcessor(Processor):
    def __init__(
        self,
        input_spec: ModelInputSpec,
        discriminants: list[DiscriminantConfig] | None = None,
        labels: dict[str, int] | None = None,
        mc_class_weights: dict[str, dict[str, Any]] | None = None,
        stage: str | None = None,
        model_key: str = "model",
        is_multiclass: bool = True,
    ) -> None:
        """Pack an awkward batch into `(X, *Xs)` tensors, run inference, compute discriminants.

        Input layout: drives how MLScoreProcessor packs an awkward batch into
        the (X, *Xs) tensor signature served by InferenceWrapper.forward.

        Inference runs through the `InferenceServer` set on the graph's
        `global_attributes` (`{"inference_server": server}`). The server's model
        must accept `forward(X, *Xs)` where `X` is the concatenated flat tensor
        and `Xs[i]` is the `(B, max_length, len(cols)+1)` tensor for jagged
        modality `i`.

        Parameters
        ----------
        input_spec : ModelInputSpec
            Per-modality flat / jagged layout. Drives how each event's
            awkward array is filtered (`valid_type_values`), sorted
            (`sort_by_variable`), padded (`max_length`, `pad_value`) and
            stacked into the `(X, *Xs)` tensor tuple consumed by the
            served model.
        discriminants : list[DiscriminantConfig] | None
            Public `DiscriminantConfig` list naming which discriminants
            to compute from the model's logits (e.g. `groups_log_ratio`,
            `entropy`, `top1_probability`). `None` skips discriminant
            computation; `MLScoreProcessor` then only emits the raw
            inference call.
        labels : dict[str, int] | None
            `{class_name: class_idx}` map used by `LabelParser` to
            resolve `class_name` / `signal_classes` /
            `background_classes` strings on each `DiscriminantConfig`.
            Required whenever any discriminant references classes by
            name.
        mc_class_weights : dict[str, dict[str, Any]] | None
            Per-stage MC class-weight pickle in the shape produced by
            `seesawml weights` (`{stage: {"sum_w": {label_idx: weight}}}`).
            Drives the prior-correction factors for
            `prior_corrected_*` discriminants. `None` disables prior
            correction.
        stage : str | None
            Which stage of `mc_class_weights` to read (e.g. `"train"`,
            `"closure"`). Required iff `mc_class_weights` is set.
        model_key : str
            Key into the `InferenceServer.models` dict for the model
            that should serve this processor's inference requests.
        is_multiclass : bool
            `True` when the served model returns one logit per class
            (softmax-style head); `False` for a binary head returning
            a single column. Drives the multiclass / binary branch in
            `MLDiscriminants` and the trailing-dim handling on the
            received logits.
        """
        super().__init__(name="MLScoreProcessor")
        self.input_spec = input_spec
        self.model_key = model_key
        self.is_multiclass = is_multiclass

        label_parser = LabelParser(labels) if labels is not None else None
        weights_parser = PriorWeightsParser(mc_class_weights, stage=stage) if mc_class_weights is not None else None

        self.ml_discriminants = MLDiscriminants(
            discriminants=discriminants,
            label_parser=label_parser,
            weights_parser=weights_parser,
        )

        self.inference_server: InferenceServer | None = None

    @staticmethod
    def _read_column(arrays: ak.Array, modality: str, col: str) -> ak.Array:
        """Read `col` from `arrays`. Supports flat top-level layout (`arrays[col]`)
        and the nested record layout (`arrays[modality][col]`) so the same
        processor works on both ROOT-side flat awkward arrays and HDF5-side
        nested records.
        """
        if modality in arrays.fields and col in ak.fields(arrays[modality]):
            return arrays[modality][col]
        return arrays[col]

    def _build_flat_tensor(self, arrays: ak.Array) -> torch.Tensor | None:
        if not self.input_spec.flat:
            return None

        cols: list[np.ndarray] = []
        for fm in self.input_spec.flat:
            for col in fm.columns:
                cols.append(np.asarray(ak.to_numpy(self._read_column(arrays, fm.modality, col)), dtype=np.float32))

        return torch.from_numpy(np.stack(cols, axis=-1))

    @staticmethod
    def _prepare_column(
        arrays: ak.Array,
        modality: str,
        col_name: str,
        keep_mask: ak.Array | None,
        sort_indices: ak.Array | None,
    ) -> ak.Array:
        """Read a single column and apply (optional) valid-type filter + sort."""
        raw = MLScoreProcessor._read_column(arrays, modality, col_name)
        if keep_mask is not None:
            raw = raw[keep_mask]
        if sort_indices is not None:
            raw = raw[sort_indices]
        return raw

    def _build_jagged_tensor(self, arrays: ak.Array, jm: JaggedModalityLayout) -> torch.Tensor:
        # filter by `valid_type_field
        keep_mask: ak.Array | None = None
        if jm.valid_type_field is not None and jm.valid_type_values:
            type_raw = self._read_column(arrays, jm.modality, jm.valid_type_field)
            keep_mask = type_raw == jm.valid_type_values[0]
            for v in jm.valid_type_values[1:]:
                keep_mask = keep_mask | (type_raw == v)

        # sort by `sort_by_variable` descending so the top-N particles fill the slot budget
        sort_indices: ak.Array | None = None
        if jm.sort_by_variable is not None:
            sort_field = self._read_column(arrays, jm.modality, jm.sort_by_variable)
            if keep_mask is not None:
                sort_field = sort_field[keep_mask]
            sort_indices = ak.argsort(sort_field, axis=-1, ascending=False, stable=True)

        feature_blocks: list[np.ndarray] = []
        for col in jm.columns:
            raw = self._prepare_column(arrays, jm.modality, col, keep_mask, sort_indices)
            padded = ak.fill_none(ak.pad_none(raw, jm.max_length, clip=True), jm.pad_value)
            feature_blocks.append(np.asarray(ak.to_numpy(padded), dtype=np.float32))

        if jm.valid_type_field is not None:
            type_raw = self._prepare_column(arrays, jm.modality, jm.valid_type_field, keep_mask, sort_indices)
            type_pad = ak.fill_none(ak.pad_none(type_raw, jm.max_length, clip=True), jm.pad_value)
            feature_blocks.append(np.asarray(ak.to_numpy(type_pad), dtype=np.float32))
        else:
            ref = self._read_column(arrays, jm.modality, jm.columns[0])
            counts = np.asarray(ak.to_numpy(ak.num(ref, axis=1)), dtype=np.int64)
            valid = counts[:, None] > np.arange(jm.max_length)[None, :]
            feature_blocks.append(valid.astype(np.float32, copy=False))

        return torch.from_numpy(np.stack(feature_blocks, axis=-1))

    def run(self, arrays: ak.Array) -> dict[str, Any]:
        if self.inference_server is None:
            raise RuntimeError("inference_server is not set on MLScoreProcessor.")

        X = self._build_flat_tensor(arrays)
        Xs = [self._build_jagged_tensor(arrays, jm) for jm in self.input_spec.jagged]

        if X is None and not Xs:
            raise RuntimeError("MLScoreProcessor: input_spec has neither flat nor jagged modalities.")

        if X is None:
            result = self.inference_server.infer(*Xs, model_key=self.model_key)
        else:
            result = self.inference_server.infer(X, *Xs, model_key=self.model_key)

        if isinstance(result, torch.Tensor):
            logits = result.to(torch.float32)
        else:
            logits = torch.as_tensor(np.asarray(result), dtype=torch.float32)

        if logits.ndim == 1:
            logits = logits.unsqueeze(-1)

        if logits.shape[-1] == 1 and self.is_multiclass:
            raise RuntimeError(
                "MLScoreProcessor: is_multiclass=True but model returned a single-column tensor; "
                "set is_multiclass=False for binary heads."
            )

        if not self.is_multiclass:
            logits = logits.squeeze(-1)

        discr_dct = self.ml_discriminants.get(logits, is_multiclass=self.is_multiclass)
        return {"discriminants": discr_dct, "arrays": arrays}


class DiscriminantArraysSaver(Processor):
    def __init__(self, output_key: str = "discriminants") -> None:
        super().__init__(name="discriminantArraysSaver")
        self.output_key = output_key

    def run(self, arrays: ak.Array, discriminants: dict[str, np.ndarray] | None = None) -> dict[str, ak.Array]:
        if discriminants is None:
            return {"arrays": arrays}

        for key, value in discriminants.items():
            arrays[key] = value

        return {"arrays": arrays}
