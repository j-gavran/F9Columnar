import dataclasses
from typing import Any

import awkward as ak
import numpy as np
import torch

from f9columnar.ml.collate import CollateConfig
from f9columnar.ml.discriminants import DiscriminantConfig, LabelParser, MLDiscriminants, PriorWeightsParser
from f9columnar.ml.inference_server import InferenceServer
from f9columnar.pipeline.processors import Processor


class MLScoreProcessor(Processor):
    def __init__(
        self,
        collate_config: CollateConfig,
        labels: dict[str, int],
        outputs: list[str],
        discriminants: dict[str, list[DiscriminantConfig]] | None = None,
        mc_class_weights: dict[str, dict[str, Any]] | None = None,
        stage: str | None = None,
        model_key: str = "model",
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Score the events with a served model that takes the batches of the training loader.

        The processor collates each chunk with the collate config of the training source. So the model gets
        the same layout as in training, varlen or padding. The augmentations are off.

        The inference runs on the `InferenceServer` of the graph's `global_attributes`
        (`{"inference_server": server}`). The served model takes the collated `ModalitiesDict` and returns a
        dict with the class logits of each output, `[B, K]`, or `[B, 1]` for a binary head. One forward pass
        gives all the outputs.

        For each output, the processor writes the softmax probability of each class into the field
        `{output}_{class}`, and each discriminant of the output into the field `{output}_{name}`.

        Parameters
        ----------
        collate_config : CollateConfig
            The collate config of the training source.
        labels : dict[str, int]
            The logit column of each class, `{class_name: column}`. All the outputs share it.
        outputs : list[str]
            The names of the logits in the dict that the model returns.
        discriminants : dict[str, list[DiscriminantConfig]] | None
            The discriminants of each output. Only the multiclass kinds apply: a binary head gives the
            two class form `[0, x]`.
        mc_class_weights : dict[str, dict[str, Any]] | None
            The MC class weights of the `prior_corrected_*` discriminants, `{stage: {"sum_w": {column: weight}}}`.
        stage : str | None
            The stage of `mc_class_weights` to read.
        model_key : str
            The model of the inference server.
        model_kwargs : dict[str, Any] | None
            Extra keyword arguments of the served model, for example the source name.
        """
        super().__init__(name="MLScoreProcessor")

        if not labels:
            raise ValueError("MLScoreProcessor needs the class name of each logit column in `labels`.")

        if not outputs:
            raise ValueError("MLScoreProcessor needs the names of the model outputs in `outputs`.")

        discriminants = discriminants or {}
        for output, configs in discriminants.items():
            if output not in outputs:
                raise ValueError(f"MLScoreProcessor has discriminants for {output!r}, the outputs are {outputs}.")

            for config in configs:
                kind = config.kind or config.name
                discriminant = MLDiscriminants.DISCRIMINANTS.get(kind)
                if discriminant is not None and discriminant.is_binary:
                    raise ValueError(
                        f"Discriminant {config.name!r} has the binary kind {kind!r}, but MLScoreProcessor gives "
                        "class probabilities. Use a multiclass kind, for example one_vs_rest_log_ratio."
                    )

        # the evaluation takes the events as they are
        self.collate = dataclasses.replace(collate_config, augmentations=None, fill=False).resolved_collate_fn()

        self.labels = dict(labels)
        self.outputs = [str(output) for output in outputs]
        self.model_key = str(model_key)
        self.model_kwargs = dict(model_kwargs or {})

        label_parser = LabelParser(self.labels)
        weights_parser = PriorWeightsParser(mc_class_weights, stage=stage) if mc_class_weights is not None else None

        self.ml_discriminants: dict[str, MLDiscriminants] = {}
        self.discriminant_names: dict[str, list[str]] = {}
        for output, configs in discriminants.items():
            self.ml_discriminants[output] = MLDiscriminants(
                discriminants=configs,
                label_parser=label_parser,
                weights_parser=weights_parser,
            )
            self.discriminant_names[output] = [config.name for config in configs]

        # the graph fills this from `global_attributes`, the attribute must exist
        self.inference_server: InferenceServer | None = None

    def _logits(self, output: str, result: Any, n_events: int) -> torch.Tensor:
        if output not in result:
            raise RuntimeError(f"MLScoreProcessor: the model gave the outputs {sorted(result)}, not {output!r}.")

        values = result[output]
        if isinstance(values, torch.Tensor):
            logits = values.to(torch.float32)
        else:
            logits = torch.as_tensor(np.asarray(values), dtype=torch.float32)

        if logits.ndim != 2 or logits.shape[0] != n_events:
            raise RuntimeError(
                f"MLScoreProcessor: output {output!r} has logits of shape {tuple(logits.shape)} for {n_events} "
                "events. It must give one row per event, [B, K] or [B, 1]."
            )

        # a binary head gives one logit x, the two class form [0, x] has softmax [1 - sigmoid(x), sigmoid(x)]
        if logits.shape[1] == 1:
            logits = torch.cat([torch.zeros_like(logits), logits], dim=1)

        if logits.shape[1] != len(self.labels):
            raise RuntimeError(
                f"MLScoreProcessor: output {output!r} has {logits.shape[1]} logit columns, but `labels` names "
                f"{len(self.labels)} classes: {sorted(self.labels)}."
            )

        return logits

    def score(self, arrays: ak.Array, server: InferenceServer) -> dict[str, np.ndarray]:
        """The model fields of the events, `{field: values}` with one value per event."""
        fields: dict[str, np.ndarray] = {}

        # a chunk can be empty after a selection, the model never sees an empty batch in training
        if len(arrays) == 0:
            for output in self.outputs:
                for class_name in self.labels:
                    fields[f"{output}_{class_name}"] = np.zeros(0, dtype=np.float32)

                for name in self.discriminant_names.get(output, []):
                    fields[f"{output}_{name}"] = np.zeros(0, dtype=np.float32)

            return fields

        modalities, _ = self.collate((arrays, {}))
        if not modalities:
            raise RuntimeError("MLScoreProcessor: the arrays hold none of the fields of the collate config.")

        result = server.infer(modalities, model_key=self.model_key, **self.model_kwargs)
        if not isinstance(result, dict):
            raise RuntimeError(f"MLScoreProcessor: the model must return a dict of logits, it gave {type(result)}.")

        for output in self.outputs:
            logits = self._logits(output, result, len(arrays))

            probabilities = torch.softmax(logits, dim=1).numpy()
            for class_name, column in self.labels.items():
                fields[f"{output}_{class_name}"] = probabilities[:, column]

            if output not in self.ml_discriminants:
                continue

            discriminants = self.ml_discriminants[output].get(logits, is_multiclass=True)
            if discriminants is not None:
                for name, values in discriminants.items():
                    fields[f"{output}_{name}"] = values

        return fields

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        server = self.inference_server
        if server is None:
            raise RuntimeError("MLScoreProcessor needs the `inference_server` global attribute.")

        for name, values in self.score(arrays, server).items():
            arrays[name] = values

        return {"arrays": arrays}


class KFoldModelProcessor(Processor):
    def __init__(
        self,
        collate_config: CollateConfig,
        labels: dict[str, int],
        outputs: list[str],
        model_keys: list[str],
        branch: str = "eventNumber",
        discriminants: dict[str, list[DiscriminantConfig]] | None = None,
        mc_class_weights: list[dict[str, dict[str, Any]]] | None = None,
        stage: str | None = None,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Score each event with the model of a k-fold cross validation that did not train on it.

        The fold of an event is `branch % n_folds`, with one model per fold: `model_keys[k]` is the model that
        held fold `k` out of its training. This is the rule of `StageSplitProcessor` with `divisor = n_folds`,
        and of the `fold_{k}` directories of `PileWriterProcessor`. So every event of the files gets a score
        from a model that never saw it, and the processor writes the same fields as `MLScoreProcessor`.

        A chunk can hold events of any folds. The processor gives the events of each fold to its model, and
        writes the fields back in the order of the events.

        Parameters
        ----------
        model_keys : list[str]
            The model of the inference server for each fold, in the order of the folds. Two or more.
        branch : str
            The integer field that gives the fold, the `branch` of `StageSplitProcessor`.
        mc_class_weights : list[dict[str, dict[str, Any]]] | None
            The MC class weights of each fold, in the format of `MLScoreProcessor`. The training events of each
            fold differ, so the `prior_corrected_*` discriminants use the weights of their own fold.

        The other parameters are those of `MLScoreProcessor`, shared by all the folds.
        """
        super().__init__(name="KFoldModelProcessor")

        if len(model_keys) < 2:
            raise ValueError(
                f"KFoldModelProcessor needs one model per fold and two or more folds, `model_keys` is {model_keys}. "
                "Use MLScoreProcessor for one model."
            )

        if mc_class_weights is not None and len(mc_class_weights) != len(model_keys):
            raise ValueError(
                f"KFoldModelProcessor has {len(mc_class_weights)} sets of MC class weights for {len(model_keys)} "
                "folds. Give the weights of every fold."
            )

        self.branch = str(branch)
        self.n_folds = len(model_keys)

        # one scorer per fold, they share the collate and the fields and differ in the model and its weights
        self.fold_scorers: list[MLScoreProcessor] = []
        for fold, model_key in enumerate(model_keys):
            fold_weights = None if mc_class_weights is None else mc_class_weights[fold]
            scorer = MLScoreProcessor(
                collate_config,
                labels,
                outputs,
                discriminants=discriminants,
                mc_class_weights=fold_weights,
                stage=stage,
                model_key=str(model_key),
                model_kwargs=model_kwargs,
            )
            self.fold_scorers.append(scorer)

        # the graph fills this from `global_attributes`, the attribute must exist
        self.inference_server: InferenceServer | None = None

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        server = self.inference_server
        if server is None:
            raise RuntimeError("KFoldModelProcessor needs the `inference_server` global attribute.")

        if self.branch not in arrays.fields:
            raise RuntimeError(
                f"KFoldModelProcessor: the fold field {self.branch!r} is not in the arrays. Read it with the inputs."
            )

        folds = ak.to_numpy(arrays[self.branch]) % self.n_folds

        fields: dict[str, np.ndarray] = {}
        for fold, scorer in enumerate(self.fold_scorers):
            selected = folds == fold

            # a fold with no events in the chunk gives empty fields and no model call
            for name, values in scorer.score(arrays[selected], server).items():
                if name not in fields:
                    fields[name] = np.zeros(len(arrays), dtype=values.dtype)

                fields[name][selected] = values

        for name, values in fields.items():
            arrays[name] = values

        return {"arrays": arrays}
