import argparse
import glob
import logging
import os
import pickle

from columnar.utils.loggers import setup_logger


def load_pickle(name):
    with open(name, "rb") as f:
        data = pickle.load(f)
    return data


def dump_pickle(name, data):
    with open(name, "wb") as f:
        pickle.dump(data, f)
    return True


def arc_merge(run_name, save=True):
    out_dir = f"batch/{run_name}/out"

    dirs = [f.path for f in os.scandir(out_dir) if f.is_dir()]

    output_pickles, dataset_pickles = [], []
    for d in dirs:
        p_files = glob.glob(f"{d}/*.p")

        output_pickles.append([])

        for p_file in p_files:
            if "_dataset" in p_file:
                dataset_pickles.append(p_file)
            else:
                output_pickles[-1].append(p_file)

    merged_outputs, merged_datasets = dict(), dict()

    for output_pickles_lst, dataset_pickle in zip(output_pickles, dataset_pickles):
        for f_name in output_pickles_lst:
            key = os.path.basename(f_name)[:-2]
            if key not in merged_outputs:
                merged_outputs[key] = []
            merged_outputs[key].append(load_pickle(f_name))

        key = os.path.basename(dataset_pickle)[:-2]
        if key not in merged_datasets:
            merged_datasets[key] = []

        merged_datasets[key].append(load_pickle(dataset_pickle))

    if save:
        logging.info(f"Saving merged outputs to {out_dir}/merged_outputs.p.")
        dump_pickle(f"{out_dir}/merged_outputs.p", {"outputs": merged_outputs, "datasets": merged_datasets})

    return merged_outputs, merged_datasets


if __name__ == "__main__":
    setup_logger()

    parser = argparse.ArgumentParser(description="Batch merger.")

    parser.add_argument(
        "-n",
        "--run_name",
        default="run_0",
        type=str,
        help="Run name.",
    )
    args = parser.parse_args()

    arc_merge(args.run_name)
