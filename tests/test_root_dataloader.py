# pytest -s --log-cli-level=INFO tests/test_root_dataloader.py
import logging

import pytest
from tqdm import tqdm

from f9columnar.dataset_builder import ROOTPhysicsDataset
from f9columnar.object_collections import ObjectCollection
from f9columnar.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.root_dataloader import get_root_dataloader
from f9columnar.run import ColumnarEventLoop
from f9columnar.utils.loggers import setup_logger
from tests.test_data import DATASETS


@pytest.mark.parametrize("dataset_items", DATASETS.items())
@pytest.mark.parametrize("step_size", [2**15, 2**19])
@pytest.mark.parametrize("num_workers", [1, -1])
def test_get_root_dataloader(dataset_items, step_size, num_workers):
    setup_logger()

    dataset_name, dataset_files = dataset_items

    logging.info(f"Testing dataset: {dataset_name} with step_size: {step_size} and num_workers: {num_workers}")

    if "seesaw" in dataset_name:
        key = "physics"
        name_func = lambda x: x in ["el_pt_NOSYS"]
    elif "adl" in dataset_name:
        key = "Events"
        name_func = lambda x: x in ["Electron_pt"]
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    dl, total = get_root_dataloader(
        dataset_name,
        files=dataset_files,
        key=key,
        step_size=step_size,
        num_workers=num_workers,
        processors=None,
        filter_name=name_func,
    )

    bar = tqdm(total=total, desc="iterating", leave=False)

    total_dl = 0
    for batch in dl:
        arrays, _ = batch
        bar.update(len(arrays))
        total_dl += len(arrays)

    bar.close()

    assert total == total_dl


class DummyPtProcessor(Processor):
    branch_name = ["Electron_pt", "el_pt_NOSYS"]

    def __init__(self):
        super().__init__(name="electronPt")

    def run(self, arrays):
        return {"arrays": arrays}


@pytest.mark.parametrize("dataset_items", DATASETS.items())
@pytest.mark.parametrize("step_size", [2**15, 2**19])
@pytest.mark.parametrize("num_workers", [1, -1])
def test_pipeline(dataset_items, step_size, num_workers):
    setup_logger()

    dataset_name, dataset_files = dataset_items

    logging.info(f"Testing dataset: {dataset_name} with step_size: {step_size} and num_workers: {num_workers}")

    if "seesaw" in dataset_name:
        key = "physics"
    elif "adl" in dataset_name:
        key = "Events"
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    analysis_collection = ObjectCollection("analysisCollection", init=False)

    analysis_collection += DummyPtProcessor()

    analysis_graph = ProcessorsGraph()
    analysis_graph.add(
        CheckpointProcessor("input"),
        *analysis_collection.as_list(),
        CheckpointProcessor("output"),
    )
    analysis_graph.chain()

    analysis_graph.draw(file_path="tests/data/graph.pdf")

    if "seesaw" in dataset_name:
        data_only, mc_only = False, False

        data_files = [f for f in dataset_files if "physics_Main" in f]
        data_datasets = [ROOTPhysicsDataset(name=dataset_name, root_files=data_files, is_data=True)]

        mc_files = [f for f in dataset_files if "physics_Main" not in f]
        mc_datasets = [ROOTPhysicsDataset(name=dataset_name, root_files=mc_files, is_data=False)]
    elif "adl" in dataset_name:
        data_only, mc_only = True, False

        data_datasets = [ROOTPhysicsDataset(name=dataset_name, root_files=dataset_files, is_data=True)]
        mc_datasets = None
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    dataloader_config = {
        "step_size": step_size,
        "key": key,
        "num_workers": num_workers,
        "filter_name": analysis_collection.branch_name_filter,
    }

    if data_datasets is not None:
        for root_dataset in data_datasets:
            root_dataset.setup_dataloader(**dataloader_config)
            root_dataset.init_dataloader(processors=analysis_graph)

    if mc_datasets is not None:
        for root_dataset in mc_datasets:
            root_dataset.setup_dataloader(**dataloader_config)
            root_dataset.init_dataloader(processors=analysis_graph)

    event_loop = ColumnarEventLoop(
        mc_datasets=mc_datasets,
        data_datasets=data_datasets,
        postprocessors_graph=None,
        fit_postprocessors=False,
        cut_flow=False,
    )
    event_loop.run(data_only=data_only, mc_only=mc_only)
