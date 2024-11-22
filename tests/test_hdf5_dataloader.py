import os

import pytest

from f9columnar.dataset_builder import ROOTPhysicsDataset
from f9columnar.hdf5_dataloader import get_hdf5_dataloader
from f9columnar.run import ColumnarEventLoop
from tests.test_hdf5_writer import get_dummy_pipeline, get_hdf5_pipeline


def make_test_hdf5_files(write_mode, split_files, seesaw_fakes_mc16a_dataset):
    analysis_graph, analysis_collection = get_dummy_pipeline()

    data_files = [f for f in seesaw_fakes_mc16a_dataset.files if "physics_Main" in f]
    mc_files = [f for f in seesaw_fakes_mc16a_dataset.files if "physics_Main" not in f]

    dataloader_config = {
        "step_size": 2**17,
        "key": seesaw_fakes_mc16a_dataset.key,
        "num_workers": 1,
        "filter_name": analysis_collection.branch_name_filter,
    }

    if not split_files:
        data_datasets = [ROOTPhysicsDataset(name=seesaw_fakes_mc16a_dataset.name, root_files=data_files, is_data=True)]
        mc_datasets = [ROOTPhysicsDataset(name=seesaw_fakes_mc16a_dataset.name, root_files=mc_files, is_data=False)]

        data_datasets[0].setup_dataloader(**dataloader_config).init_dataloader(analysis_graph)
        mc_datasets[0].setup_dataloader(**dataloader_config).init_dataloader(analysis_graph)

        f_name = f"tests/data/test_{write_mode}.h5"

        if not os.path.exists(f_name):
            postprocessors_graph = get_hdf5_pipeline(write_mode)

            event_loop = ColumnarEventLoop(
                mc_datasets=mc_datasets,
                data_datasets=data_datasets,
                postprocessors_graph=postprocessors_graph,
                fit_postprocessors=True,
                cut_flow=False,
            )
            event_loop.run()
    else:
        data_datasets, mc_datasets, is_data_lst = [], [], []

        for data_file in data_files:
            data_datasets.append(
                ROOTPhysicsDataset(name=seesaw_fakes_mc16a_dataset.name, root_files=[data_file], is_data=True)
            )
            data_datasets[-1].setup_dataloader(**dataloader_config).init_dataloader(analysis_graph)
            is_data_lst.append(True)

        for mc_file in mc_files:
            mc_datasets.append(
                ROOTPhysicsDataset(name=seesaw_fakes_mc16a_dataset.name, root_files=[mc_file], is_data=False)
            )
            mc_datasets[-1].setup_dataloader(**dataloader_config).init_dataloader(analysis_graph)
            is_data_lst.append(False)

        test_datasets = data_datasets + mc_datasets

        for i, test_dataset in enumerate(test_datasets):
            f_name = f"tests/data/test_{write_mode}{i}.h5"

            if not os.path.exists(f_name):
                is_data = is_data_lst[i]

                postprocessors_graph = get_hdf5_pipeline(
                    write_mode,
                    write_data=is_data,
                    write_mc=not is_data,
                    postfix=i,
                )

                event_loop = ColumnarEventLoop(
                    mc_datasets=[test_dataset] if not is_data else None,
                    data_datasets=[test_dataset] if is_data else None,
                    postprocessors_graph=postprocessors_graph,
                    fit_postprocessors=True,
                    cut_flow=False,
                )
                event_loop.run(data_only=is_data, mc_only=not is_data)


@pytest.mark.parametrize("write_mode", ["dataset", "dataset_piles", "ntuple", "ntuple_piles"])
@pytest.mark.parametrize("split_files", [True, False])
def test_get_hdf5_dataloader(write_mode, split_files, seesaw_fakes_mc16a_dataset):
    make_test_hdf5_files(write_mode, split_files, seesaw_fakes_mc16a_dataset)

    if split_files:
        files = [f"tests/data/test_{write_mode}{i}.h5" for i in range(5)]
    else:
        files = [f"tests/data/test_{write_mode}.h5"]

    if write_mode in ["dataset", "dataset_piles"]:
        dataset_names = ["test"]
    else:
        dataset_names = ["mc", "data"]

    if "piles" in write_mode:
        use_piles, chunk_size = True, None
    else:
        use_piles, chunk_size = False, 10000

    dl, total = get_hdf5_dataloader(
        seesaw_fakes_mc16a_dataset.name,
        files=files,
        dataset_names=dataset_names,
        chunk_size=chunk_size,
        use_piles=use_piles,
        num_workers=5,
        processors=None,
    )

    total_dl = 0
    for batch in dl:
        arrays, _ = batch
        total_dl += len(arrays)

    assert total == total_dl
