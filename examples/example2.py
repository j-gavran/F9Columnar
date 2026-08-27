"""Example 2: basic data loading and histogramming with awkward arrays

This example reads the dummy ROOT files from Example 1. It finds the electron with the highest pT in each event.
Then it fills a histogram with this pT.

A reader opens the files and gets the branches from a tree. The `RootChunkReader` reads ROOT files. It
gets only the branches in the `fields` list, it does not read unnecessary data into the memory.

A dataloader divides the files into small chunks of events. The `get_chunk_dataloader` function makes this
dataloader. It also returns the total number of events and a plan. The plan is a table, it shows the file
and the event range for each worker.

The dataloader gives one chunk for each iteration. A chunk contains two items:

- The arrays, which hold the branch data of the events in the chunk.
- The reports, which hold information about the chunk and the worker.

The arrays are awkward arrays. An awkward array can hold a different number of particles in each event.
Therefore an event with no electron is possible. The code removes these events before it fills the
histogram. The histogram uses the weight storage. This storage keeps the sum of the weights and the sum
of the squared weights. Thus the histogram also gives the statistical error.

This example does the calculations in the loop body. Example 3 does the same calculations in a processor
graph.

"""

import glob
import logging
import os

import awkward as ak
import hist
from f9columnar.pipeline.dataloader import get_chunk_dataloader
from f9columnar.pipeline.readers import RootChunkReader
from f9columnar.utils.loggers import setup_logger

# setup library default logger
setup_logger(min_level="info")

# get the list of root files in the data directory generated in Example 1
data_path = os.path.join(os.path.dirname(__file__), "data/*.root")
root_files = glob.glob(data_path)


if __name__ == "__main__":
    # initialize the root reader (there are other readers for different file formats as well!)
    root_reader = RootChunkReader(
        key="physics",  # root file tree name
        filter_name=None,  # can also filter branch names with a function, e.g. lambda name: name.startswith("el_")
        fields=["el_pt", "weight"],  # branch names to read from the tree
    )

    num_workers = 4  # number of workers for parallel processing (single threaded if 0)

    # root_dataloader is an instance of a torch DataLoader that uses an IterableDataset
    dataloader_result = get_chunk_dataloader(
        name="awkwardEvents",  # name identifier
        files=root_files,  # root files
        reader=root_reader,  # reader instance
        step_size=128,  # number of events per array batch to read into memory
        num_workers=num_workers,
        processors=None,  # arbitrary calculations on arrays
        # see: https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader for more options
        dataloader_kwargs={"multiprocessing_context": "forkserver"},
    )
    # the function gives None if the files have no entries
    if dataloader_result is None:
        raise RuntimeError("No input files found. Run example1.py first to make the dummy ROOT files.")

    root_dataloader, total, plan = dataloader_result

    logging.info(f"Total events: {total}")
    logging.info(f"Plan:\n{plan}")

    # see how many events each worker will process according to the plan
    for w in range(num_workers):
        w_start = plan[plan["worker_id"] == w]["start"]
        w_stop = plan[plan["worker_id"] == w]["stop"]
        logging.info(f"Worker {w} will process {(w_stop.values - w_start.values).sum()}/{total} events.")

    # let's fill leading electron pT histogram with 50 bins from 20 to 150 GeV
    # weight storage keeps the sum of weights and the sum of squared weights, so it also gives errors
    h_el_pt = hist.Hist(hist.axis.Regular(50, 20.0, 150.0, name="el_pt"), storage=hist.storage.Weight())

    n_events = 0
    for i, events in enumerate(root_dataloader):
        arrays, reports = events  # reports includes useful information about the batch
        el_pt = arrays["el_pt"]  # awkward array of electron pT
        weights = arrays["weight"]  # awkward array of event weights

        # leading index with no Nones
        leading_el_idx = ak.drop_none(ak.argmax(el_pt, axis=1, keepdims=True))
        # leading electron pT in GeV, one value for each event that has an electron
        leading_el_pt = ak.flatten(el_pt[leading_el_idx]) * 1.0e-3
        # the weights of the same events, an event with no electron fills nothing
        event_weight = weights[ak.num(el_pt, axis=1) > 0]
        # histogram the leading electron pT with the event weights
        h_el_pt.fill(el_pt=leading_el_pt, weight=event_weight)

        # keep track of how many events have been processed
        n_events += len(el_pt)
        if i % 100 == 0 or n_events == total:
            logging.info(f"Iteration {i}, events: {n_events}.")

    logging.info(f"Electron pT histogram:\n{h_el_pt}")
    logging.info(f"Sum of weights: {h_el_pt.sum().value:.1f} +/- {h_el_pt.sum().variance ** 0.5:.1f}.")
