"""Example 8: feature scaling with fitted scalers as torch modules

This example fits feature scalers on the ROOT files of Example 1.

Feature scaling puts every input into a similar range. The scaling has two stages:

1. Before the training, the `MultiSourceDatasetScaler` fits the scalers of every source of a
   `SourcesConfig`. It fits one numerical and one categorical scaler per modality and saves
   them to disk.
2. In the training, the `nn_scalers` module wraps a loaded scaler into a torch `nn.Module`.
   The scaler parameters are buffers: they move to the device with the model and a checkpoint
   saves them in the state dict. A model applies the scalers in its forward. The `forward_batch`
   method scales the declared columns of a modality dict and passes the other columns through.
   The `inverse_batch` method restores the raw values, for example to plot a generated
   distribution. The `forward` and `inverse` methods do the same for a dense stacked tensor.

The dtype of a field selects its scaler:

- A floating field is numerical. The `numer_scaler_type` names the sklearn scaler. The types
  with a NN wrapper are `standard`, `minmax`, `logit` and `standard_logit`.
- An integer field is categorical. The `CategoricalFeatureScaler` maps each value to a
  sequential index, the input of an embedding table. The `LeptonCounts` processor below adds
  two such fields.

The example applies the loaded scalers to the val events, checks that the scaled distributions
are close to a standard normal and that the inverse transform restores the raw values, and
plots `el_pt` and `mll` before and after the scaling.

"""

import logging
import os

import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
import torch
from example3 import CutLeptons, LeadingInvMass, LeadingLeptons
from f9columnar.ml.dataset_scaling import MultiSourceDatasetScaler
from f9columnar.ml.nn_scalers import NNCategoricalScaler, NNStandardScaler
from f9columnar.ml.scalers import CategoricalFeatureScaler, NumericalFeatureScaler
from f9columnar.ml.sources import SourcesConfigBuilder, StaticCombinedSourcesBuilder
from f9columnar.pipeline.processors import Processor
from f9columnar.utils.loggers import setup_logger

# setup library default logger
setup_logger(min_level="info")

data_path = os.path.join(os.path.dirname(__file__), "data")
scaler_path = os.path.join(data_path, "example8_scalers")


class LeptonCounts(Processor):
    """Add the number of electrons and muons of each event as integer fields."""

    def __init__(self, name: str = "leptonCounts") -> None:
        super().__init__(name)

    def run(self, arrays: ak.Array) -> dict[str, ak.Array]:
        # an integer dtype makes a field categorical for the scalers
        arrays["n_el"] = ak.num(arrays["el_pt"], axis=1)
        arrays["n_mu"] = ak.num(arrays["mu_pt"], axis=1)
        return {"arrays": arrays}


if __name__ == "__main__":
    extra_processors = [CutLeptons, LeadingLeptons, LeadingInvMass, LeptonCounts]

    config = (
        SourcesConfigBuilder()
        .add_source(
            "ntuples",
            # the same stage split as Example 6a, the scalers fit on the train files only
            data={
                "reader": "root",
                "stage_paths": {
                    "train": [os.path.join(data_path, "simpleNTuple_part[0-3].root")],
                    "val": [os.path.join(data_path, "simpleNTuple_part4.root")],
                },
                "key": "physics",
                "step_size": 1024,
                "num_workers": 0,
            },
            collate={
                "modalities": {
                    # `mll` is a float field and `n_el`/`n_mu` are integer fields, so the
                    # events modality gets one numerical and one categorical scaler
                    "events": ["mll", "n_el", "n_mu"],
                    "electrons": ["el_pt", "el_eta", "el_phi"],
                    "muons": ["mu_pt", "mu_eta", "mu_phi"],
                },
                # metadata fields go to the metadata slot of the modality, without scaling
                "modalities_metadata": {"events": ["weight"]},
                "layout": "varlen",
            },
            # the chain of Example 3 plus the integer counts of this example
            processors={
                "start_graph": {
                    "chain": ["CheckpointProcessor", "CutLeptons", "LeadingLeptons", "LeadingInvMass", "LeptonCounts"],
                    "CheckpointProcessor": {"name": "input"},
                    "CutLeptons": {"name": "cutLeptons", "pt_cut": 30.0},
                    "LeadingLeptons": {"name": "leadingLeptons"},
                    "LeadingInvMass": {"name": "leadingInvMass"},
                    "LeptonCounts": {"name": "leptonCounts"},
                }
            },
            sampling={"batch_size": 1024},
            # the block of the offline fit: the scaler types, the save path and the fit size
            feature_scaling={
                "numer_scaler_type": "standard",
                "categ_scaler_type": "categorical",
                "save_path": scaler_path,
                "n_max": 20000,  # stop the fit of a modality after this many train events
            },
        )
        .build()
    )

    # stage 1: fit the scalers of every source and save them to disk

    scaler_fitter = MultiSourceDatasetScaler(config, extra_processors=extra_processors)
    scaler_fitter.feature_scale()

    # stage 2: load the fitted scalers and wrap them into torch modules

    # the fitted columns of each modality: its declared float fields, in sorted order
    numer_columns = {
        "events": ["mll"],
        "electrons": ["el_eta", "el_phi", "el_pt"],
        "muons": ["mu_eta", "mu_phi", "mu_pt"],
    }

    numer_nn: dict[str, NNStandardScaler] = {}
    for modality, columns in numer_columns.items():
        scaler = NumericalFeatureScaler("standard", save_path=scaler_path)
        if scaler.load(columns, postfix=f"ntuples_{modality}") is None:
            raise RuntimeError(f"No numerical scaler for {modality!r}, the fit above must run first!")

        numer_nn[modality] = NNStandardScaler(scaler, column_names=columns)

    # the fitted columns of categorical features
    categ_columns = ["n_el", "n_mu"]

    categ_scaler = CategoricalFeatureScaler("categorical", save_path=scaler_path)
    if categ_scaler.load(categ_columns, postfix="ntuples_events") is None:
        raise RuntimeError("No categorical scaler for the events, the fit above must run first!")

    categ_nn = NNCategoricalScaler(categ_scaler, column_names=categ_columns)

    # each column holds a map from a raw value to its index, the input of an embedding table
    for column, categories in zip(categ_columns, categ_scaler.categories):
        logging.info(f"Categories of {column}: {categories}")

    # the scaler parameters are torch buffers, a model checkpoint saves them in its state dict
    logging.info(f"Electron scaler buffers: {dict(numer_nn['electrons'].state_dict())}")

    # stage 3: apply the scalers to the val events

    # a deterministic loader over the val stage, these events never entered the fit
    builder = StaticCombinedSourcesBuilder(config, extra_processors=extra_processors, stage="val")
    val_loader = builder.build_source_dataloader(builder.sources_config.sources[0])

    raw_values: dict[str, list[np.ndarray]] = {"el_pt": [], "mll": []}
    scaled_values: dict[str, list[np.ndarray]] = {"el_pt": [], "mu_pt": [], "mll": []}

    for batch in val_loader:
        mods_dict, _ = batch  # the same (modalities, reports) yields as the sub-batches of Example 5

        el_columns, _, _ = mods_dict["electrons"]
        mu_columns, _, _ = mods_dict["muons"]
        event_columns, _, event_metadata = mods_dict["events"]

        # a new dict with the declared columns scaled, every other key passes through
        el_scaled = numer_nn["electrons"].forward_batch(el_columns)
        mu_scaled = numer_nn["muons"].forward_batch(mu_columns)

        # chain the two scalers of the events: `mll` first, then the integer counts
        event_scaled = numer_nn["events"].forward_batch(event_columns)
        event_scaled = categ_nn.forward_batch(event_scaled)

        # the inverse transform restores the raw values
        el_restored = numer_nn["electrons"].inverse_batch(el_scaled)
        if not torch.allclose(el_restored["el_pt"], el_columns["el_pt"], rtol=1.0e-4, atol=1.0):
            raise RuntimeError("The inverse transform must restore the raw el_pt values!")

        raw_values["el_pt"].append(el_columns["el_pt"].numpy() * 1.0e-3)  # GeV for the plot
        raw_values["mll"].append(event_columns["mll"].numpy())

        scaled_values["el_pt"].append(el_scaled["el_pt"].numpy())
        scaled_values["mu_pt"].append(mu_scaled["mu_pt"].numpy())
        scaled_values["mll"].append(event_scaled["mll"].numpy())

    # plot el_pt and mll before and after the scaling
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    plot_fields = [("el_pt", "el_pt [GeV]", "electrons"), ("mll", "mll [GeV]", "events")]
    for row, (field, raw_label, y_label) in enumerate(plot_fields):
        axes[row, 0].hist(np.concatenate(raw_values[field]), bins=50)
        axes[row, 0].set_xlabel(raw_label)
        axes[row, 0].set_ylabel(y_label)

        axes[row, 1].hist(np.concatenate(scaled_values[field]), bins=50)
        axes[row, 1].set_xlabel(f"standard scaled {field}")

    fig.tight_layout()

    plot_path = os.path.join(data_path, "example8_scaling.pdf")
    fig.savefig(plot_path)

    logging.info(f"Done! The scaling plot is in {plot_path}")
