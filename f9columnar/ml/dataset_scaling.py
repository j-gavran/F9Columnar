from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from f9columnar.ml.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from f9columnar.ml.sources import SourcesConfig, StaticCombinedSourcesBuilder
from f9columnar.utils.loggers import get_batch_progress


def _classify_fields(cols: dict[str, torch.Tensor]) -> tuple[list[str], list[str]]:
    """Split field names into (numerical, categorical) using tensor dtype as the classifier."""
    numer_fields: list[str] = []
    categ_fields: list[str] = []

    for name, tensor in cols.items():
        if not torch.is_tensor(tensor):
            continue  # type: ignore[unreachable]

        if tensor.is_floating_point():
            numer_fields.append(name)
        elif not tensor.is_complex() and tensor.dtype != torch.bool:
            categ_fields.append(name)

    return sorted(numer_fields), sorted(categ_fields)


def _flatten_modality_fields(
    cols: dict[str, torch.Tensor],
    layout: dict[str, Any],
    fields: list[str],
) -> np.ndarray:
    """Stack `fields` from `cols` into a single `(N, F)` numpy array.

    Handles three layouts:
      - flat (1D event scalars): straight stack along axis=-1.
      - varlen (1D packed objects, `cu_seqlens` in layout): straight
        stack — already packed, no padding to drop.
      - padded (2D objects `[B, N]`, `valid` mask in layout): drop
        pad slots via the `valid` mask, then stack to `[N_valid, F]`.
    """
    if not fields:
        return np.empty((0, 0), dtype=np.float32)

    arrays = [cols[f].numpy() for f in fields]

    if arrays[0].ndim == 1:
        shapes = [a.shape for a in arrays]
        if len(set(shapes)) != 1:
            shape_dct = {f: s for f, s in zip(fields, shapes)}
            raise RuntimeError(
                f"_flatten_modality_fields: 1D fields have mismatched shapes: {shape_dct}. "
                "Are you mixing fields with different jagged structures (e.g. el_* and mu_* "
                "in the same modality) or putting modalities_metadata fields in `modalities`?"
            )
        return np.stack(arrays, axis=-1)

    valid = layout.get("valid")
    if valid is not None:
        valid_np = valid.numpy().astype(bool)
        return np.stack([a[valid_np] for a in arrays], axis=-1)

    return np.stack([a.reshape(-1) for a in arrays], axis=-1)


class DatasetScaler:
    """Single-loader scaler-fitting driver.

    Iterates an awkward-collate `DataLoader` and fits one
    `NumericalFeatureScaler` + one `CategoricalFeatureScaler` per modality,
    classifying fields by tensor dtype.

    `field_kinds` is `{modality: (numerical_fields, categorical_fields)}`, the fields that a model
    reads. A listed modality fits those of them that `modalities` declares, instead of every declared
    field classified by dtype, so the saved column list matches what the model loads.

    `asinh_scales` is `{modality: {field: asinh_scale}}` for the scaler type `asinh_standard`. Fields that
    it does not list have 1.
    """

    def __init__(
        self,
        dataloader: DataLoader,
        modalities: dict[str, list[str]],
        numer_scaler_type: str | None,
        categ_scaler_type: str | None = "categorical",
        scaler_save_path: str | None = None,
        n_max: int | float | None = None,
        extra_hash: str = "",
        postfix_prefix: str = "",
        scaler_kwargs: dict[str, Any] | None = None,
        modalities_metadata: dict[str, list[str] | None] | None = None,
        field_kinds: dict[str, tuple[list[str], list[str]]] | None = None,
        asinh_scales: dict[str, dict[str, float]] | None = None,
    ) -> None:
        if numer_scaler_type is None and categ_scaler_type is None:
            raise ValueError("Numerical and categorical scaler types cannot both be None!")

        self.dataloader = dataloader
        self.modalities = {k: list(v) for k, v in modalities.items()}
        self.modalities_metadata = {k: set(v or []) for k, v in (modalities_metadata or {}).items()}
        self.numer_scaler_type = numer_scaler_type
        self.categ_scaler_type = categ_scaler_type
        self.disable_numer_scaling = numer_scaler_type is None
        self.disable_categ_scaling = categ_scaler_type is None
        self.n_max = n_max
        self.extra_hash = extra_hash
        self.postfix_prefix = postfix_prefix
        self.scaler_kwargs = dict(scaler_kwargs) if scaler_kwargs else {}
        self.asinh_scales = asinh_scales

        if scaler_save_path is None:
            scaler_save_path = os.path.join(os.environ["ANALYSIS_ML_RESULTS_DIR"], "scalers")

        os.makedirs(scaler_save_path, exist_ok=True)
        self.scaler_save_path = scaler_save_path

        self.numer_fields: dict[str, list[str]] = {}
        self.categ_fields: dict[str, list[str]] = {}
        self.numer_scalers: dict[str, NumericalFeatureScaler | None] = {}
        self.categ_scalers: dict[str, CategoricalFeatureScaler | None] = {}

        width = max((len(repr(modality)) for modality in (field_kinds or {})), default=0)
        lines = [f"DatasetScaler: saving scalers to {self.scaler_save_path}."]

        for modality, (numer, categ) in (field_kinds or {}).items():
            if modality not in self.modalities:
                continue

            declared = set(self.modalities[modality])
            numer_fields = sorted(declared.intersection(numer))
            categ_fields = sorted(declared.intersection(categ))

            self.numer_fields[modality] = numer_fields
            self.categ_fields[modality] = categ_fields
            lines.append(f"  {modality!r:<{width}}  numerical={numer_fields}, categorical={categ_fields}")

        logging.info("\n".join(lines))

    def _classify_modality(self, modality: str, cols: dict[str, torch.Tensor]) -> tuple[list[str], list[str]]:
        if modality in self.numer_fields:
            return self.numer_fields[modality], self.categ_fields[modality]

        metadata_fields = self.modalities_metadata.get(modality, set())
        declared = self.modalities.get(modality, list(cols.keys()))
        present = [f for f in declared if f in cols and f not in metadata_fields]
        numer_all, categ_all = _classify_fields({f: cols[f] for f in present})

        self.numer_fields[modality] = numer_all
        self.categ_fields[modality] = categ_all

        return numer_all, categ_all

    def _ensure_modality_state(self, modality: str, cols: dict[str, torch.Tensor]) -> None:
        if modality in self.numer_scalers:
            return None

        numer_all, categ_all = self._classify_modality(modality, cols)

        numer_scaler: NumericalFeatureScaler | None = None
        categ_scaler: CategoricalFeatureScaler | None = None

        if numer_all and not self.disable_numer_scaling:
            scaler_kwargs = dict(self.scaler_kwargs)
            if self.numer_scaler_type == "asinh_standard" and self.asinh_scales is not None:
                asinh_scales = self.asinh_scales.get(modality, {})
                scaler_kwargs["asinh_scale"] = [asinh_scales.get(name, 1.0) for name in numer_all]

            # `n_max` is enforced per-modality (in event units) by `feature_scale`,
            # so the scaler itself runs uncapped here
            numer_scaler = NumericalFeatureScaler(
                self.numer_scaler_type,
                n_max=None,
                save_path=self.scaler_save_path,
                **scaler_kwargs,
            )

        if categ_all and not self.disable_categ_scaling:
            categ_scaler = CategoricalFeatureScaler(
                self.categ_scaler_type,
                self.scaler_save_path,
            )

        self.numer_scalers[modality] = numer_scaler
        self.categ_scalers[modality] = categ_scaler

    @staticmethod
    def _layout_n_events(cols: dict[str, torch.Tensor], layout: dict[str, Any]) -> int:
        """Number of events represented by this modality batch."""
        valid = layout.get("valid")
        if valid is not None:
            return int(valid.shape[0])

        cu_seqlens = layout.get("cu_seqlens")
        if cu_seqlens is not None:
            return max(0, int(cu_seqlens.shape[0]) - 1)

        for tensor in cols.values():
            return int(tensor.shape[0])

        return 0

    def _fit_modality(
        self,
        modality: str,
        cols: dict[str, torch.Tensor],
        layout: dict[str, Any],
        n_events: int,
    ) -> None:
        """Feed one batch of a modality into its scalers.

        The `n_max` cap is owned by `feature_scale` (which counts events per
        modality), so this method only feeds data. `n_events` is forwarded to
        the numerical scaler so its internal `n_total` is event-based rather
        than object-based.
        """
        self._ensure_modality_state(modality, cols)

        numer = self.numer_scalers[modality]
        if numer is not None:
            X = _flatten_modality_fields(cols, layout, self.numer_fields[modality])
            if X.shape[0] > 0:
                numer.fit(X, n_events=n_events)

        categ = self.categ_scalers[modality]
        if categ is not None:
            X = _flatten_modality_fields(cols, layout, self.categ_fields[modality])
            if X.shape[0] > 0:
                categ.fit(X)

    def _finalize_modality(self, modality: str) -> None:
        """Finalize a modality's scalers once it reaches `n_max`."""
        numer = self.numer_scalers.get(modality)
        if numer is not None and not numer.is_fitted and numer.cat_X is not None:
            numer.force_fit()

    def _modality_postfix(self, modality: str) -> str:
        return f"{self.postfix_prefix}_{modality}" if self.postfix_prefix else modality

    def feature_scale(self) -> None:
        progress = get_batch_progress()
        progress.start()
        bar = progress.add_task(
            f"Fitting scalers ({self.postfix_prefix})" if self.postfix_prefix else "Fitting scalers",
            total=None,
        )

        n_max = float(self.n_max) if self.n_max is not None else float("inf")
        targets = list(self.modalities.keys())
        n_seen: dict[str, int] = {modality: 0 for modality in targets}
        done: set[str] = set()

        for batch in self.dataloader:
            if not isinstance(batch, tuple) or len(batch) != 2:
                raise RuntimeError(
                    "DatasetScaler expects (ModalitiesDict, reports) yields from AwkwardCollate. "
                    f"Got {type(batch)} instead."
                )

            mods_dict, _ = batch

            for modality in targets:
                if modality in done or modality not in mods_dict:
                    continue

                cols, layout, _ = mods_dict[modality]
                n_events = self._layout_n_events(cols, layout)

                self._fit_modality(modality, cols, layout, n_events)
                n_seen[modality] += n_events

                if n_seen[modality] >= n_max:
                    self._finalize_modality(modality)
                    done.add(modality)
                    logging.info(f"Modality {modality!r}: reached n_max ({n_seen[modality]}/{self.n_max} events).")

            progress.update(bar, advance=1)

            if targets and len(done) == len(targets):
                logging.info("All modalities reached n_max, stopping scaler fit early.")
                break

        progress.stop()

        self._save_all()

    def _require_objects(self) -> None:
        """Raise if a modality had no objects in the events that were read, so there was nothing to fit."""
        for modality in self.numer_scalers:
            numer = self.numer_scalers[modality]
            categ = self.categ_scalers[modality]

            no_numer = numer is not None and numer.n_total == 0
            no_categ = categ is not None and not categ.is_fitted
            if no_numer or no_categ:
                raise RuntimeError(
                    f"{self.postfix_prefix or 'DatasetScaler'}: the events that were read have no {modality!r}. If the "
                    "source has none at all, remove the modality from its `collate`."
                )

    def _save_all(self) -> None:
        self._require_objects()

        lines: list[str] = []

        for modality in self.numer_scalers:
            postfix = self._modality_postfix(modality)
            numer = self.numer_scalers[modality]
            categ = self.categ_scalers[modality]

            if numer is not None:
                if not numer.is_fitted:
                    numer.force_fit()
                numer_columns = self.numer_fields[modality]
                lines.append(f"  [{postfix}] numerical: {numer_columns}")
                numer.save(numer_columns, postfix=postfix, extra_hash=self.extra_hash)

            if categ is not None:
                categ_columns = self.categ_fields[modality]
                lines.append(f"  [{postfix}] categorical: {categ_columns}")
                categ.save(categ_columns, postfix=postfix, extra_hash=self.extra_hash)

        logging.info("\n".join([f"Done with feature scaling, saved {len(lines)} scaler(s):"] + lines))


class MultiSourceDatasetScaler(StaticCombinedSourcesBuilder):
    """Fit per-source scalers from a `SourcesConfig`."""

    def __init__(
        self,
        config: SourcesConfig | dict[str, Any] | str,
        extra_hash: str = "",
        extra_processors: list[type] | None = None,
        field_kinds: dict[str, tuple[list[str], list[str]]] | None = None,
        asinh_scales: dict[str, dict[str, float]] | None = None,
    ) -> None:
        super().__init__(
            config=config,
            extra_hash=extra_hash,
            extra_processors=extra_processors,
            disable_augmentations=True,
        )
        self.field_kinds = field_kinds
        self.asinh_scales = asinh_scales

        for src in self.sources_config.sources:
            if src.feature_scaling is None:
                raise ValueError(
                    f"Source {src.name!r}: missing `feature_scaling` block - required for MultiSourceDatasetScaler."
                )

    def feature_scale(self) -> None:
        for source in self.sources_config.sources:
            logging.info(f"MultiSourceDatasetScaler: fitting source {source.name!r}.")

            if source.collate_config is None:
                raise ValueError(f"Source {source.name!r}: missing `collate` block!")

            if source.feature_scaling is None:
                raise ValueError(f"Source {source.name!r}: missing `feature_scaling` block!")

            dl = self.build_source_dataloader(source)

            scaler = DatasetScaler(
                dataloader=dl,
                modalities=source.collate_config.modalities,
                numer_scaler_type=source.feature_scaling.numer_scaler_type,
                categ_scaler_type=source.feature_scaling.categ_scaler_type,
                scaler_save_path=source.feature_scaling.save_path,
                n_max=source.feature_scaling.n_max,
                extra_hash=self.extra_hash,
                postfix_prefix=source.name,
                scaler_kwargs=source.feature_scaling.scaler_params,
                modalities_metadata=source.collate_config.modalities_metadata,
                field_kinds=self.field_kinds,
                asinh_scales=self.asinh_scales,
            )
            scaler.feature_scale()

        logging.info("MultiSourceDatasetScaler: done.")
