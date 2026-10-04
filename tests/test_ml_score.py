from typing import Any

import awkward as ak
import numpy as np
import pytest
import torch
from f9columnar.ml.collate import CollateConfig
from f9columnar.ml.discriminants import DiscriminantConfig
from f9columnar.ml.ml_score import KFoldModelProcessor, MLScoreProcessor

LABELS = {"signal": 0, "background": 1}


class StubServer:
    """Record the batches and give two outputs from the `met` column: `clf` = met and `clf_double` = 2 met."""

    def __init__(self, n_columns: int) -> None:
        self.n_columns = n_columns
        self.batches: list[Any] = []
        self.kwargs: list[dict[str, Any]] = []

    def infer(self, batch: Any, model_key: str, **kwargs: Any) -> dict[str, np.ndarray]:
        self.batches.append(batch)
        self.kwargs.append(kwargs)

        met = batch["events"][0]["met"].numpy().astype(np.float32)
        columns = []
        for i in range(self.n_columns):
            columns.append(met * (i + 1))

        logits = np.stack(columns, axis=1)
        return {"clf": logits, "clf_double": 2.0 * logits}


def _arrays() -> ak.Array:
    # the second event has no electrons, the electrons are not sorted by pt
    return ak.Array(
        {
            "el_pt": [[10.0, 30.0], [], [20.0]],
            "el_phi": [[0.1, 0.2], [], [0.3]],
            "met": np.array([0.5, -1.0, 2.0], dtype=np.float32),
            "source_id": np.array([3, 3, 3], dtype=np.int64),
        }
    )


def _collate(layout: str, augmentations: dict[str, Any] | None = None) -> CollateConfig:
    return CollateConfig(
        modalities={"el": ["el_pt", "el_phi"], "events": ["met"]},
        sort_by_variable={"el": "el_pt"},
        modalities_metadata={"events": ["source_id"]},
        layout=layout,  # type: ignore[arg-type]
        max_lengths={"el": 3},
        augmentations=augmentations,
    )


def _processor(
    layout: str,
    n_columns: int = 1,
    labels: dict[str, int] | None = None,
    outputs: list[str] | None = None,
    **kwargs: Any,
) -> tuple[MLScoreProcessor, StubServer]:
    processor = MLScoreProcessor(
        _collate(layout),
        labels if labels is not None else LABELS,
        outputs if outputs is not None else ["clf"],
        **kwargs,
    )
    server = StubServer(n_columns)
    processor.inference_server = server  # type: ignore[assignment]
    return processor, server


def _assert_same_batch(received: Any, expected: Any) -> None:
    if isinstance(expected, torch.Tensor):
        assert torch.equal(received, expected)
    elif isinstance(expected, dict):
        assert set(received) == set(expected)
        for key in expected:
            _assert_same_batch(received[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(received) == len(expected)
        for received_item, expected_item in zip(received, expected):
            _assert_same_batch(received_item, expected_item)
    else:
        assert received == expected


@pytest.mark.parametrize("layout", ["varlen", "padding"])
def test_the_model_gets_the_batch_of_the_training_collate(layout: str) -> None:
    arrays = _arrays()
    processor, server = _processor(layout, model_kwargs={"source_name": "run2"})

    processor.run(arrays)

    expected, _ = _collate(layout).resolved_collate_fn()((arrays, {}))
    _assert_same_batch(server.batches[0], expected)
    assert server.kwargs[0] == {"source_name": "run2"}


def test_the_collate_never_augments() -> None:
    config = _collate("varlen", augmentations={"el": {"phi_rotation": {"fields": ["el_phi"]}}})
    assert config.resolved_collate_fn().augmentator is not None  # type: ignore[attr-defined]

    processor = MLScoreProcessor(config, LABELS, ["clf"])

    assert processor.collate.augmentator is None  # type: ignore[attr-defined]


def test_a_binary_logit_gives_two_class_probabilities_in_event_order() -> None:
    arrays = _arrays()
    processor, _ = _processor("varlen")

    out = processor.run(arrays)["arrays"]

    # the stub logit is `met`, the binary form is [0, x], so p(background) = sigmoid(met)
    sigmoid = 1.0 / (1.0 + np.exp(-arrays["met"].to_numpy()))
    np.testing.assert_allclose(out["clf_background"].to_numpy(), sigmoid, rtol=1e-6)
    np.testing.assert_allclose(out["clf_signal"].to_numpy(), 1.0 - sigmoid, rtol=1e-6)


def test_one_forward_pass_gives_every_output() -> None:
    arrays = _arrays()
    processor, server = _processor("varlen", outputs=["clf", "clf_double"])

    out = processor.run(arrays)["arrays"]

    assert len(server.batches) == 1
    sigmoid_double = 1.0 / (1.0 + np.exp(-2.0 * arrays["met"].to_numpy()))
    np.testing.assert_allclose(out["clf_double_background"].to_numpy(), sigmoid_double, rtol=1e-6)


def test_multiclass_logits_give_softmax_fields() -> None:
    arrays = _arrays()
    labels = {"a": 0, "b": 1, "c": 2}
    processor, _ = _processor("padding", n_columns=3, labels=labels)

    out = processor.run(arrays)["arrays"]

    met = arrays["met"].to_numpy()
    logits = np.stack([met, 2.0 * met, 3.0 * met], axis=1)
    expected = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    for name, column in labels.items():
        np.testing.assert_allclose(out[f"clf_{name}"].to_numpy(), expected[:, column], rtol=1e-5)


def test_discriminants_are_written_per_output() -> None:
    arrays = _arrays()
    ratio = DiscriminantConfig(name="ratio", kind="one_vs_rest_log_ratio", class_name="signal")
    prior_ratio = DiscriminantConfig(
        name="prior_ratio",
        kind="prior_corrected_groups_log_ratio",
        signal_classes=["signal"],
        background_classes=["background"],
    )
    weights = {"plot": {"sum_w": {"0": 2.0, "1": 8.0}}}
    processor, _ = _processor(
        "varlen",
        outputs=["clf", "clf_double"],
        discriminants={"clf": [ratio, prior_ratio], "clf_double": [ratio]},
        mc_class_weights=weights,
        stage="plot",
    )

    out = processor.run(arrays)["arrays"]

    # with logits [0, x]: log p(signal) / p(background) = -x
    met = arrays["met"].to_numpy()
    np.testing.assert_allclose(out["clf_ratio"].to_numpy(), -met, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out["clf_prior_ratio"].to_numpy(), -met + np.log(2.0 / 8.0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out["clf_double_ratio"].to_numpy(), -2.0 * met, rtol=1e-5, atol=1e-6)
    assert "clf_double_prior_ratio" not in out.fields


def test_an_empty_chunk_skips_the_model() -> None:
    arrays = _arrays()[:0]
    discriminants = {"clf": [DiscriminantConfig(name="ratio", kind="one_vs_rest_log_ratio", class_name="signal")]}
    processor, server = _processor("varlen", discriminants=discriminants)

    out = processor.run(arrays)["arrays"]

    assert server.batches == []
    for field in ("clf_signal", "clf_background", "clf_ratio"):
        assert len(out[field]) == 0


def test_a_binary_discriminant_kind_is_refused() -> None:
    discriminants = {"clf": [DiscriminantConfig(name="binary_probability")]}

    with pytest.raises(ValueError, match="binary kind"):
        MLScoreProcessor(_collate("varlen"), LABELS, ["clf"], discriminants=discriminants)


def test_discriminants_need_a_known_output() -> None:
    discriminants = {"other": [DiscriminantConfig(name="entropy")]}

    with pytest.raises(ValueError, match="the outputs are"):
        MLScoreProcessor(_collate("varlen"), LABELS, ["clf"], discriminants=discriminants)


def test_a_missing_output_is_named() -> None:
    processor, _ = _processor("varlen", outputs=["clf", "clf_corrected"])

    with pytest.raises(RuntimeError, match="not 'clf_corrected'"):
        processor.run(_arrays())


def test_the_logit_columns_must_match_the_labels() -> None:
    processor, _ = _processor("varlen", n_columns=3)

    with pytest.raises(RuntimeError, match="3 logit columns"):
        processor.run(_arrays())


def test_the_model_must_give_one_row_per_event() -> None:
    processor, server = _processor("varlen")
    server.infer = lambda batch, model_key, **kwargs: {"clf": np.zeros((1, 2), dtype=np.float32)}  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="one row per event"):
        processor.run(_arrays())


def test_the_server_is_required() -> None:
    processor = MLScoreProcessor(_collate("varlen"), LABELS, ["clf"])

    with pytest.raises(RuntimeError, match="inference_server"):
        processor.run(_arrays())


class FoldStubServer:
    """Record the batches per model and give the logit `(k + 1) * met` from the model `fold_k`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def infer(self, batch: Any, model_key: str, **kwargs: Any) -> dict[str, np.ndarray]:
        self.calls.append((model_key, batch))

        fold = int(model_key.removeprefix("fold_"))
        met = batch["events"][0]["met"].numpy().astype(np.float32)
        return {"clf": ((fold + 1) * met)[:, None]}


def _fold_arrays() -> ak.Array:
    # the folds of the six events are 0, 1, 2, 0, 1, 2 with three folds
    return ak.Array(
        {
            "el_pt": [[10.0, 30.0], [], [20.0], [15.0], [25.0, 5.0], []],
            "el_phi": [[0.1, 0.2], [], [0.3], [0.4], [0.5, 0.6], []],
            "met": np.array([0.5, -1.0, 2.0, 1.5, -0.5, 0.25], dtype=np.float32),
            "source_id": np.zeros(6, dtype=np.int64),
            "eventNumber": np.array([30, 31, 32, 33, 34, 35], dtype=np.int64),
        }
    )


def _fold_processor(layout: str = "varlen", **kwargs: Any) -> tuple[KFoldModelProcessor, FoldStubServer]:
    processor = KFoldModelProcessor(_collate(layout), LABELS, ["clf"], ["fold_0", "fold_1", "fold_2"], **kwargs)
    server = FoldStubServer()
    processor.inference_server = server  # type: ignore[assignment]
    return processor, server


@pytest.mark.parametrize("layout", ["varlen", "padding"])
def test_k_fold_scores_each_event_with_the_model_of_its_fold(layout: str) -> None:
    arrays = _fold_arrays()
    processor, server = _fold_processor(layout)

    out = processor.run(arrays)["arrays"]

    # p(background) = sigmoid((k + 1) met) with k = eventNumber % 3, in the order of the events
    folds = arrays["eventNumber"].to_numpy() % 3
    logits = (folds + 1) * arrays["met"].to_numpy()
    np.testing.assert_allclose(out["clf_background"].to_numpy(), 1.0 / (1.0 + np.exp(-logits)), rtol=1e-6)

    # each model gets the training batch of the events of its fold only
    assert [model_key for model_key, _ in server.calls] == ["fold_0", "fold_1", "fold_2"]
    for fold, (_, batch) in enumerate(server.calls):
        expected, _ = _collate(layout).resolved_collate_fn()((arrays[folds == fold], {}))
        _assert_same_batch(batch, expected)


def test_a_chunk_of_one_fold_calls_one_model() -> None:
    # after StageSplitProcessor with the test fold 1, or from the piles of fold_1
    arrays = _fold_arrays()
    arrays = arrays[arrays["eventNumber"] % 3 == 1]
    processor, server = _fold_processor()

    out = processor.run(arrays)["arrays"]

    assert [model_key for model_key, _ in server.calls] == ["fold_1"]
    logits = 2.0 * arrays["met"].to_numpy()
    np.testing.assert_allclose(out["clf_background"].to_numpy(), 1.0 / (1.0 + np.exp(-logits)), rtol=1e-6)


def test_k_fold_discriminants_use_the_class_weights_of_their_fold() -> None:
    arrays = _fold_arrays()
    prior_ratio = DiscriminantConfig(
        name="prior_ratio",
        kind="prior_corrected_groups_log_ratio",
        signal_classes=["signal"],
        background_classes=["background"],
    )
    weights = []
    for signal_weight in (1.0, 2.0, 4.0):
        weights.append({"plot": {"sum_w": {"0": signal_weight, "1": 8.0}}})

    processor, _ = _fold_processor(discriminants={"clf": [prior_ratio]}, mc_class_weights=weights, stage="plot")

    out = processor.run(arrays)["arrays"]

    # with logits [0, x]: the ratio is -x + log(sum_w signal / sum_w background) of the fold
    folds = arrays["eventNumber"].to_numpy() % 3
    logits = (folds + 1) * arrays["met"].to_numpy()
    expected = -logits + np.log(np.array([1.0, 2.0, 4.0])[folds] / 8.0)
    np.testing.assert_allclose(out["clf_prior_ratio"].to_numpy(), expected, rtol=1e-5, atol=1e-6)


def test_k_fold_skips_the_model_on_an_empty_chunk() -> None:
    processor, server = _fold_processor()

    out = processor.run(_fold_arrays()[:0])["arrays"]

    assert server.calls == []
    assert len(out["clf_signal"]) == 0


def test_k_fold_names_a_missing_fold_field() -> None:
    processor, _ = _fold_processor(branch="runNumber")

    with pytest.raises(RuntimeError, match="'runNumber' is not in the arrays"):
        processor.run(_fold_arrays())


@pytest.mark.parametrize(
    ("model_keys", "kwargs", "message"),
    [
        (["fold_0"], {}, "two or more folds"),
        (["fold_0", "fold_1"], {"mc_class_weights": [{"plot": {"sum_w": {"0": 1.0, "1": 1.0}}}]}, "1 sets of MC"),
    ],
)
def test_k_fold_refuses_bad_settings(model_keys: list[str], kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        KFoldModelProcessor(_collate("varlen"), LABELS, ["clf"], model_keys, **kwargs)


def test_k_fold_needs_the_server() -> None:
    processor = KFoldModelProcessor(_collate("varlen"), LABELS, ["clf"], ["fold_0", "fold_1"])

    with pytest.raises(RuntimeError, match="inference_server"):
        processor.run(_fold_arrays())
