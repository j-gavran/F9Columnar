"""Example 4a: converting ROOT files into HDF5 piles used for ML training

A ROOT file is not a good input for the training of a machine learning model. The model reads the events
many times and in a random order. This example reads the dummy ROOT files from Example 1 and writes the
events again as HDF5 piles.

A pile is one HDF5 file. The writer divides the events between the piles. Each worker writes to its own
piles, the workers do not lock each other. The `n_piles` parameter gives the number of piles. The
`max_workers` parameter must not be less than the number of dataloader workers.

The `PileWriterProcessor` writes two types of column:

- A flat column holds one value for each event, for example `mll` and `weight`.
- A jagged column holds a list for each event, for example all the electrons of the event.

An HDF5 dataset must have a fixed shape, but the number of leptons is different in each event. The writer
solves this problem with these parameters:

- `sort_by_variable` puts the lepton with the highest pT first in each list.
- `max_lengths` removes the leptons after the given number of slots.
- `pad_values` fills the empty slots of the short lists.
- `valid` adds a boolean column. It is False for a padded slot, the model can ignore this slot.

Set `varlen` to True if you do not want the padding. Then the writer keeps the lists in a packed dataset
and saves the length of each list.

Example 4b writes the same piles, but it divides them into k folds for a cross validation.

"""

import glob
import logging
import os

from example3 import CutLeptons, LeadingInvMass, LeadingLeptons
from f9columnar.analysis.dataset_builder import ReaderPhysicsDataset
from f9columnar.analysis.run import ColumnarEventLoop
from f9columnar.pipeline.pile_writer import PileWriterProcessor
from f9columnar.pipeline.processors import CheckpointProcessor, ProcessorsGraph
from f9columnar.pipeline.readers import RootChunkReader
from f9columnar.utils.loggers import setup_logger

# setup library default logger
setup_logger(min_level="info")

# get the list of root files in the data directory generated in Example 1
data_path = os.path.join(os.path.dirname(__file__), "data")
root_files = glob.glob(os.path.join(data_path, "*.root"))

num_workers = 4  # number of workers for parallel processing (single threaded if 0)

if __name__ == "__main__":
    # define the processor graph
    analysis_graph = ProcessorsGraph()

    # HDF5 pile writer processor, it will write the events to disk
    pile_writer = PileWriterProcessor(
        output_files_path=os.path.join(data_path, "hdf5"),
        # one value for each event, LeadingInvMass adds the mll field
        flat_column_names=["mll", "weight"],
        # one list for each event, these fields hold all the leptons that pass the pT cut
        jagged_column_names={
            "electrons": ["el_pt", "el_eta", "el_phi"],
            "muons": ["mu_pt", "mu_eta", "mu_phi"],
        },
        default_chunk_shape=32,
        max_lengths={"electrons": 5, "muons": 5},  # Example 1 makes a maximum of 5 leptons for each event
        pad_values={"electrons": 0.0, "muons": 0.0},
        sort_by_variable={"electrons": "el_pt", "muons": "mu_pt"},  # descending sort before truncation
        n_piles=12,
        pile_assignment="random",
        max_workers=max(num_workers, 1),  # must not be less than the number of dataloader workers
        varlen=False,  # fixed length storage, the writer pads each list to the maximum length
        valid=True,  # per-slot valid mask, False marks a padded slot
        extra_metadata={"scale": {"el_pt": 1.0e-3, "mu_pt": 1.0e-3}},  # pT is in MeV, GeV is more usual
        append=False,
        compression="lzf",  # forwarded to h5py.create_dataset
    )

    # build a linear chain of processors, the three physics processors come from Example 3
    analysis_graph.add(
        CheckpointProcessor("input"),
        CutLeptons(name="cutLeptons", pt_cut=30.0),
        LeadingLeptons(name="leadingLeptons"),
        LeadingInvMass(name="leadingInvMass"),
        pile_writer,
    )

    # if the graph is a linear chain we can use chain() to connect the nodes
    # for more complex graphs use connect() method that defines edges explicitly
    analysis_graph.chain()

    # draw the graph with pygraphviz
    analysis_graph.draw(f"{data_path}/analysis_graph.pdf")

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

    logging.info(f"Done! The HDF5 piles are in {data_path}/hdf5")
