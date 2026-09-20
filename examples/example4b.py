"""Example 4b: writing the HDF5 piles in k folds for a cross validation

This example writes the same piles as Example 4a, but it divides them into k folds. A cross validation
trains one model on each fold and tests it on the other folds. Each event must always fall into the same
fold, therefore the writer cannot divide the events at random.

The `kfolds_field` parameter names a flat field that identifies the event, for example the event number.
The `kfolds_modulo` parameter gives the number of folds. An event goes into the fold
`arrays[kfolds_field] % kfolds_modulo`. The number of the event does not change between two runs, so the
fold of an event does not change either.

The writer makes one `fold_{k}` subdirectory for each fold. Each subdirectory holds a full set of piles:

    data/hdf5_kfolds/fold_0/p0.hdf5, p1.hdf5, ...
    data/hdf5_kfolds/fold_1/p0.hdf5, p1.hdf5, ...

Give one of these subdirectories to the pile reader of Example 5 or Example 6b to train on one fold.

The dummy ROOT files of Example 1 hold no event number. The `EventNumber` processor below makes one from
the position of the event in its file. A real ntuple holds the number of the event in a branch, read that
branch instead.

"""

import glob
import logging
import os

import awkward as ak
import h5py
import numpy as np
from example3 import CutLeptons, LeadingInvMass, LeadingLeptons
from f9columnar.analysis.dataset_builder import ReaderPhysicsDataset
from f9columnar.analysis.run import ColumnarEventLoop
from f9columnar.pipeline.pile_writer import PileWriterProcessor
from f9columnar.pipeline.processors import CheckpointProcessor, Processor, ProcessorsGraph
from f9columnar.pipeline.readers import RootChunkReader
from f9columnar.utils.loggers import setup_logger

# setup library default logger
setup_logger(min_level="info")

# get the list of root files in the data directory generated in Example 1
data_path = os.path.join(os.path.dirname(__file__), "data")
root_files = glob.glob(os.path.join(data_path, "*.root"))

num_workers = 4  # number of workers for parallel processing (single threaded if 0)

n_folds = 2  # number of folds, 2 gives the usual even and odd split


class EventNumber(Processor):
    """Processor to add a flat event_number field that the pile writer folds on."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._file_offsets: dict[str, int] = {}

    def _file_offset(self, file_name: str) -> int:
        # each file gets its own block of numbers, so two files never share an event number
        if file_name not in self._file_offsets:
            self._file_offsets[file_name] = len(self._file_offsets) * 1_000_000

        return self._file_offsets[file_name]

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        # the reports of the "input" checkpoint hold the file and the entry range of this chunk
        file_name = self.reports["file"]
        chunk_start = int(self.reports["start"])

        offset = self._file_offset(file_name) + chunk_start
        arrays["event_number"] = np.arange(offset, offset + len(arrays), dtype=np.int64)

        return {"arrays": arrays}


if __name__ == "__main__":
    # define the processor graph
    analysis_graph = ProcessorsGraph()

    # HDF5 pile writer processor, it will write the events to disk
    pile_writer = PileWriterProcessor(
        output_files_path=os.path.join(data_path, "hdf5_kfolds"),
        # one value for each event, LeadingInvMass adds the mll field
        # event_number is also written, a reader can check the fold of an event with it
        flat_column_names=["mll", "weight", "event_number"],
        # one list for each event, these fields hold all the leptons that pass the pT cut
        jagged_column_names={
            "electrons": ["el_pt", "el_eta", "el_phi"],
            "muons": ["mu_pt", "mu_eta", "mu_phi"],
        },
        default_chunk_shape=32,
        max_lengths={"electrons": 5, "muons": 5},  # Example 1 makes a maximum of 5 leptons for each event
        pad_values={"electrons": 0.0, "muons": 0.0},
        sort_by_variable={"electrons": "el_pt", "muons": "mu_pt"},  # descending sort before truncation
        n_piles=12,  # this many piles inside each fold
        pile_assignment="random",
        max_workers=max(num_workers, 1),  # must not be less than the number of dataloader workers
        varlen=False,  # fixed length storage, the writer pads each list to the maximum length
        valid=True,  # per-slot valid mask, False marks a padded slot
        extra_metadata={"scale": {"el_pt": 1.0e-3, "mu_pt": 1.0e-3}},  # pT is in MeV, GeV is more usual
        append=False,
        # k folds, the writer sends an event to fold event_number % n_folds and makes a fold_{k} directory
        kfolds_modulo=n_folds,
        kfolds_field="event_number",
        compression="lzf",  # forwarded to h5py.create_dataset
    )

    # build a linear chain of processors, the three physics processors come from Example 3
    analysis_graph.add(
        CheckpointProcessor("input"),
        # the number must come before the cuts, then a cut cannot change the fold of an event
        EventNumber(name="eventNumber"),
        CutLeptons(name="cutLeptons", pt_cut=30.0),
        LeadingLeptons(name="leadingLeptons"),
        LeadingInvMass(name="leadingInvMass"),
        pile_writer,
    )

    # if the graph is a linear chain we can use chain() to connect the nodes
    # for more complex graphs use connect() method that defines edges explicitly
    analysis_graph.chain()

    # draw the graph with pygraphviz
    analysis_graph.draw(f"{data_path}/analysis_graph_kfolds.pdf")

    # initialize the root reader (there are other readers for different file formats as well!)
    root_reader = RootChunkReader(
        key="physics",  # root file tree name
        filter_name=None,  # can also filter branch names with a function, e.g. lambda name: name.startswith("el_")
        # branch names to read from the tree
        fields=["el_pt", "el_eta", "el_phi", "mu_pt", "mu_eta", "mu_phi", "weight"],
    )

    # make a dataset from the root files and the reader, which will be used to create a dataloader
    dataset = ReaderPhysicsDataset(
        name="analysisDataset",
        files=root_files,
        is_data=False,
        reader=root_reader,
    )
    # setup the dataloader
    dataset.setup_dataloader(
        step_size=1024,
        step_size_split=True,
        num_workers=num_workers,
        multiprocessing_context="forkserver",
    )
    # initialize the dataloader with the analysis graph
    dataset.init_dataloader(processors=analysis_graph)

    # define the event loop that will run the dataloader and the analysis graph
    event_loop = ColumnarEventLoop(
        mc_datasets=[dataset],
        cut_flow=False,
        save_path=data_path,
    )
    # run it!
    event_loop.run(mc_only=True)

    # check the result, every event of fold k must have event_number % n_folds == k
    n_fold_events = []

    for fold_idx in range(n_folds):
        fold_path = os.path.join(data_path, "hdf5_kfolds", f"fold_{fold_idx}")

        n_events = 0
        for pile_file in sorted(glob.glob(os.path.join(fold_path, "*.hdf5"))):
            with h5py.File(pile_file, "r") as f:
                event_numbers = f["events"]["event_number"][:]

            if not np.all(event_numbers % n_folds == fold_idx):
                raise RuntimeError(f"Pile {pile_file} holds an event of another fold!")

            n_events += len(event_numbers)

        n_fold_events.append(n_events)
        logging.info(f"Fold {fold_idx}: {n_events} events in {fold_path}")

    # the sum is the number of events that the chain kept, the cuts removed the others
    logging.info(f"The {n_folds} folds hold {sum(n_fold_events)} events of the chain in total")

    logging.info(f"Done! The HDF5 folds are in {data_path}/hdf5_kfolds")
