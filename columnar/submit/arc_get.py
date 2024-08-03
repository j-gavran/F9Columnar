import argparse
import os
import re

from columnar.submit.arc_submit import ArcBatchSubmitter


class ArcBatchGetter:
    def __init__(self, jobs_dir, retry_empty=False):
        self.jobs_dir = jobs_dir

        if retry_empty:
            self.submitter = ArcBatchSubmitter(jobs_dir, retry_empty=retry_empty)
        else:
            self.submitter = None

    def get(self):
        os.system("act get -a")

        dirs = [f.path[2:] for f in os.scandir(".") if f.is_dir()]

        output_dirs = []
        for d in dirs:
            match = re.search(r"^(?=.*[a-zA-Z])(?=.*\d)[a-zA-Z\d]+$", d)
            if match:
                output_dirs.append(d)

        print(f"Found {len(output_dirs)} output directories.")

        if len(output_dirs) == 0:
            print("No output directories found!")

        os.makedirs(f"{self.jobs_dir}/out", exist_ok=True)
        for d in output_dirs:
            os.system(f"mv {d} {self.jobs_dir}/out/{d}")

        if len(output_dirs) != 0:
            print(f"Moved output directories to {self.jobs_dir}/out.")

        if self.submitter:
            self.submitter.submit()

        return self


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch getter.")

    parser.add_argument(
        "--jobs_dir",
        type=str,
        help="Directory containing .xrsl files.",
        default="batch/run_0",
    )
    parser.add_argument(
        "--retry_empty",
        type=bool,
        help="Retry empty jobs.",
        default=True,
    )
    args = parser.parse_args()

    arc_getter = ArcBatchGetter(args.jobs_dir, args.retry_empty)
    arc_getter.get()
