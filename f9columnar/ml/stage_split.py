import logging
from typing import ClassVar

import awkward as ak
import numpy as np

from f9columnar.analysis.analysis_builder import register_processor
from f9columnar.pipeline.processors import Processor


@register_processor
class StageSplitProcessor(Processor):
    """Filter `arrays` to events that belong to a given train/val/test split.

    Default scheme (`branch="eventNumber"`, `divisor=10`):
        train: eventNumber % 10 in {2,3,4,5,6,7,8,9}   (i.e. >= 2)
        val:   eventNumber % 10 == 0
        test:  eventNumber % 10 == 1

    Parameters
    ----------
    stage : str
        Which key of `splits` to apply at run-time (typically `"train"`/`"val"`/`"test"`).
    branch : str
        Integer-valued branch used for the modulo split.
    divisor : int
        Modulo divisor (must be positive).
    splits : dict[str, list[int]] or None
        Mapping `{stage: residues}`. Residues across stages must be
        disjoint and together cover `range(divisor)` (the constructor
        validates this). When `None`, the default 10-modulo train/val/test
        split shown above is used.
    name : str
        Processor instance name (override only for graph-naming reasons).
    """

    _DEFAULT_STAGE_SPLITS: ClassVar[dict[str, list[int]]] = {
        "train": [2, 3, 4, 5, 6, 7, 8, 9],
        "val": [0],
        "test": [1],
    }

    def __init__(
        self,
        stage: str = "none",
        branch: str = "eventNumber",
        divisor: int = 10,
        splits: dict[str, list[int]] | None = None,
        name: str = "stageSplitProcessor",
    ) -> None:
        super().__init__(name=name)

        self._split = True
        if stage == "none":
            self._split = False
            return

        if divisor <= 0:
            raise ValueError(f"StageSplitProcessor: divisor must be positive, got {divisor}.")

        if splits is None:
            source_splits = self._DEFAULT_STAGE_SPLITS
        else:
            source_splits = splits

        resolved_splits: dict[str, list[int]] = {}
        for stage_name, residues in source_splits.items():
            resolved_splits[stage_name] = list(residues)

        if stage not in resolved_splits:
            raise ValueError(
                f"StageSplitProcessor: stage {stage!r} not declared in splits "
                f"(known stages: {sorted(resolved_splits)})."
            )

        all_residues: list[int] = []
        for stage_name, residues in resolved_splits.items():
            for r in residues:
                if not 0 <= r < divisor:
                    raise ValueError(
                        f"StageSplitProcessor: residue {r} for stage {stage_name!r} out of range [0, {divisor})."
                    )
            all_residues.extend(residues)

        if len(set(all_residues)) != len(all_residues):
            raise ValueError(f"StageSplitProcessor: residues overlap across stages: {resolved_splits}.")

        if set(all_residues) != set(range(divisor)):
            missing = sorted(set(range(divisor)) - set(all_residues))
            raise ValueError(
                f"StageSplitProcessor: residues must cover range(0, {divisor}); "
                f"missing {missing} (have {sorted(all_residues)})."
            )

        self.stage = stage
        self.branch = branch
        self.divisor = int(divisor)
        self.splits = resolved_splits

        self.stage_residues = np.asarray(sorted(resolved_splits[stage]), dtype=np.int64)

        # precomputed bool LUT indexed by `branch % divisor` - turns the per-event
        # filter into a single modulo + gather
        self._residue_lookup = np.zeros(self.divisor, dtype=bool)
        self._residue_lookup[self.stage_residues] = True

        logging.info(
            f"[StageSplitProcessor] Keeping events for {stage} where {branch} % {divisor} "
            f"in {self.stage_residues.tolist()}."
        )

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        if not self._split:
            return {"arrays": arrays}

        if self.branch not in arrays.fields:
            raise RuntimeError(
                f"StageSplitProcessor: branch {self.branch!r} not in arrays (available: {sorted(arrays.fields)})."
            )

        residue = np.asarray(ak.to_numpy(arrays[self.branch])) % self.divisor
        mask = self._residue_lookup[residue]

        return {"arrays": arrays[mask]}


@register_processor
class SourceIdProcessor(Processor):
    """Attach a constant per-event integer `source_id` field to `arrays`.

    `CombinedSourcesBuilder` appends this processor to the chain of every source
    automatically, with the `id` of the source, so a model can tell the events
    of its sources apart. Do not declare it in a `processors` block yourself.
    """

    def __init__(self, source_id: int, name: str = "sourceIdProcessor") -> None:
        super().__init__(name=name)

        self.source_id = int(source_id)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        arrays["source_id"] = np.int64(self.source_id)
        return {"arrays": arrays}
