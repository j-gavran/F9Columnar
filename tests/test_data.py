import glob
import os

import pytest

SEESAW_FAKES_TEST_INPUTS = glob.glob("/data0/jang/columnar-seesaw/data/seesawR21.v1.seesawFakes/test/*.root")

ADL_BENCHMARK = [
    "benchmark/data/Run2012B_SingleMu.root",
]

DATASETS = {
    "seesaw_fakes_mc16a_test": SEESAW_FAKES_TEST_INPUTS,
    "adl_benchmark": ADL_BENCHMARK,
}


@pytest.mark.parametrize("dataset_items", DATASETS.items())
def test_exists(dataset_items):
    dataset_name, dataset_files = dataset_items
    for file in dataset_files:
        assert os.path.exists(file), f"File {file} does not exist for dataset {dataset_name}"
