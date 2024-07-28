import argparse
import logging
import os
import re

from columnar.utils.loggers import setup_logger


def arc_get(run_name):
    os.system("act get -a")

    dirs = [f.path[2:] for f in os.scandir(".") if f.is_dir()]

    output_dirs = []
    for d in dirs:
        match = re.search(r"^(?=.*[a-zA-Z])(?=.*\d)[a-zA-Z\d]+$", d)
        if match:
            output_dirs.append(d)

    logging.info(f"Found {len(output_dirs)} output directories.")

    if len(output_dirs) == 0:
        logging.warning("No output directories found! Exiting.")
        return False

    os.makedirs(f"batch/{run_name}/out", exist_ok=True)
    for d in output_dirs:
        os.system(f"mv {d} batch/{run_name}/out/{d}")

    logging.info(f"Moved output directories to batch/{run_name}/out.")

    return True


if __name__ == "__main__":
    setup_logger()

    parser = argparse.ArgumentParser(description="Batch getter.")

    parser.add_argument(
        "-n",
        "--run_name",
        default="run_0",
        type=str,
        help="Run name.",
    )
    args = parser.parse_args()

    arc_get(args.run_name)
