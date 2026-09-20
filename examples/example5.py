"""Example 5: one ML training loader from two sources

This example reads the ROOT files from Example 1 and the HDF5 piles from Example 4a as two
sources of one loader. Run those two examples first (they make the files).

A source is one dataset. It has its own files, reader and batch layout. The `SourcesConfigBuilder`
makes a `SourcesConfig` from code (a YAML file can also be used). Give each block of `add_source`
as a dict with the YAML keys. The `set_mixing` method sets how the sources share a batch.

The `collate` block makes torch tensors from the arrays of a chunk:

- A modality is a group of fields that go into one tensor, for example the electron columns.
- The `events` modality holds the flat fields, one value for each event.
- The `varlen` layout keeps a different number of particles in each event. The batch carries
  the lengths. The pile reader removes the padding of Example 4a and gives the same layout.

The `CombinedSourcesBuilder` builds one dataloader for each source and combines them into one
loader. Each batch holds one sub-batch from each source, with the name of the source as its key.
The builder also adds a `SourceIdProcessor` to each source. This processor writes the `id` of
the source into its events.

The two sources hold the same events. Example 4a wrote the piles after the processor chain of
Example 3. Thus the `ntuples` source runs the same chain through its `processors` block, and the
classes register with `extra_processors`. The piles store `mll` as a column. The ntuples compute
it in the chain. The example fills one `mll` histogram for each source, over one full epoch.
At the end it shows that the two histograms agree.

The last section shows `batch_mode="unified"`. There the loader concatenates the sub-batches
into one batch with the shape of a single source. A per-event `source_id` tensor in the metadata
slot of the `events` modality tells the sources apart. Use this mode when the training loop does
not need source-specific computation.

"""

import logging
import os

import hist
import numpy as np
from example3 import CutLeptons, LeadingInvMass, LeadingLeptons
from f9columnar.ml.sources import CombinedSourcesBuilder, SourcesConfigBuilder
from f9columnar.utils.array_utils import unpack_to_ak
from f9columnar.utils.loggers import setup_logger

# setup library default logger
setup_logger(min_level="info")

data_path = os.path.join(os.path.dirname(__file__), "data")

if __name__ == "__main__":
    # build the sources config from code, block by block
    config = (
        SourcesConfigBuilder()
        .add_source(
            "ntuples",  # the name of the source, its sub-batch has this key
            # the ROOT files from Example 1, `paths` takes glob patterns
            data={
                "reader": "root",
                "paths": [os.path.join(data_path, "*.root")],
                "key": "physics",  # the tree name
                "step_size": 1024,  # events in one read step
                "num_workers": 0,  # 0 reads in the main process
                "shuffle": True,  # read the chunks and the events of a batch in a random order
            },
            # only the fields declared here go into the batch. `mll` is not a branch of the
            # files - the `LeadingInvMass` processor below adds it before the collate runs
            collate={
                "modalities": {
                    "events": ["mll", "weight"],
                    "electrons": ["el_pt", "el_eta", "el_phi"],
                    "muons": ["mu_pt", "mu_eta", "mu_phi"],
                },
                "layout": "varlen",
            },
            # the chain the piles of Example 4a were written with, so both sources hold the same events
            processors={
                "start_graph": {
                    "chain": ["CheckpointProcessor", "CutLeptons", "LeadingLeptons", "LeadingInvMass"],
                    "CheckpointProcessor": {"name": "input"},
                    "CutLeptons": {"name": "cutLeptons", "pt_cut": 30.0},
                    "LeadingLeptons": {"name": "leadingLeptons"},
                    "LeadingInvMass": {"name": "leadingInvMass"},
                }
            },
            sampling={"batch_size": 256},  # its events in one combined batch
        )
        .add_source(
            "piles",
            # the HDF5 piles from Example 4a, a pile reader needs no `step_size` (it reads one pile at a time)
            data={
                "reader": "piles",
                "paths": [os.path.join(data_path, "hdf5", "p*.hdf5")],
                "num_workers": 0,
            },
            # the datasets of the pile: `events` holds the flat columns, the jagged
            # groups keep the names from the `PileWriterProcessor` of Example 4a
            collate={
                "modalities": {
                    "events": ["mll", "weight"],
                    "electrons": ["el_pt", "el_eta", "el_phi"],
                    "muons": ["mu_pt", "mu_eta", "mu_phi"],
                },
                "layout": "varlen",
            },
            sampling={"batch_size": 128},  # the ntuples source will finish first
        )
        # `max_size` reads every source exactly once: an exhausted source yields `None`
        .set_mixing(weight_strategy="user_specified", combined_mode="max_size")
        .build()
    )

    # the user processors of the `processors` block above register through `extra_processors`
    loader = CombinedSourcesBuilder(config, extra_processors=[CutLeptons, LeadingLeptons, LeadingInvMass]).build()

    # one weighted invariant mass histogram per source
    hists = {
        "ntuples": hist.Hist(hist.axis.Regular(50, 0.0, 300.0, name="mll"), storage=hist.storage.Weight()),
        "piles": hist.Hist(hist.axis.Regular(50, 0.0, 300.0, name="mll"), storage=hist.storage.Weight()),
    }

    for batch in loader:
        sub_batches, _, _ = batch  # sub-batch, batch index, dataloader index

        for source_name, h in hists.items():
            sub = sub_batches[source_name]
            if sub is None:  # this source is exhausted, the other one is still going
                logging.info(f"Source {source_name!r} is exhausted, skipping its sub-batch.")
                continue

            # modalities declared in the config, and the graph payload saved in the leaf processor node
            modalities, graph_payload = sub

            # each modality is a (columns, layout, metadata) tuple
            events = modalities["events"][0]  # flat tensors, one value per event
            el_columns, el_layout, _ = modalities["electrons"]  # varlen modality, jagged tensor with offsets

            # the electrons of the whole batch in one packed tensor, `cu_seqlens` (shape B+1)
            # holds the offsets: the electrons of event `j` are `el_pt[cu[j] : cu[j + 1]]`
            el_pt, cu = el_columns["el_pt"], el_layout["cu_seqlens"]
            # back to a jagged awkward array, one list per event
            el_pt_ak = unpack_to_ak(cu, el_pt)[0]

            h.fill(mll=events["mll"].numpy(), weight=events["weight"].numpy())

    # both sources hold the same events, so the two histograms must agree
    for name, h in hists.items():
        logging.info(f"{name}: sum of weights = {h.sum().value:.3f} +/- {h.sum().variance ** 0.5:.3f}")

    diff = hists["ntuples"].values() - hists["piles"].values()
    logging.info(f"Histogram diff: max |ntuples - piles| = {np.abs(diff).max():.3g}")

    if not np.allclose(hists["ntuples"].values(), hists["piles"].values()):
        raise RuntimeError("The two sources hold the same events, their histograms must agree!")

    logging.info("The ROOT ntuples and the HDF5 piles gave the same mll histogram.")

    # the unified mode merges the sub-batches into one batch with the shape of a single source
    unified_loader = CombinedSourcesBuilder(
        config, extra_processors=[CutLeptons, LeadingLeptons, LeadingInvMass], batch_mode="unified"
    ).build()

    for batch in unified_loader:
        modalities, _ = batch[0]  # one merged batch, no source keys

        mll = modalities["events"][0]["mll"]
        # a `source_id` tensor in the metadata slot of `events` tells the sources apart
        source_id = modalities["events"][2]["source_id"]

        n_ntuples = int((source_id == 0).sum())
        n_piles = int((source_id == 1).sum())
        logging.info(f"Unified batch: events={mll.shape[0]}, ntuples={n_ntuples}, piles={n_piles}")
        break

    logging.info("Done!")
