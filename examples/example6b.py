"""Example 6b: the Lightning training of Example 6a, over HDF5 piles

This example trains the same model as Example 6a, but it reads the HDF5 piles from Example 4a
instead of the ROOT files. Run examples 1, 4 and 3 first (the files, the piles, the processors).

The piles are the better training input:

- Example 4a already ran the processor chain, so the piles store `mll` and the filtered events.
  No processors run here, the `processors` block is only the graph entry point.
- The pile writer sorted the leptons by pT, so the leading lepton is the first slot of each
  event. The model takes it with the `cu_seqlens` offsets, no `LeadingLeptons` processor needed.
- The events of a pile are already shuffled across the files, no read shuffle is needed.

The source splits its events by pile index: `stage_split_piles` gives nine piles to train and
three to val. A `partitioned` block does not apply, a pile already holds a mix of everything.
The model, the loss and the trainer are the same as in Example 6a.

"""

import logging
import os
import time

import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import torch
from example6a import LossHistory, MllRegressor
from f9columnar.ml.callbacks import DataModuleEpochHooks
from f9columnar.ml.lightning_data_module import LightningCombinedSourcesDataModule
from f9columnar.ml.sources import SourcesConfigBuilder
from f9columnar.utils.loggers import setup_logger

# setup library default logger
setup_logger(min_level="info")

data_path = os.path.join(os.path.dirname(__file__), "data")


class PileMllRegressor(MllRegressor):
    """The model of Example 6a, with the leading leptons taken from the sorted pile lists."""

    def _step(self, batch: dict) -> torch.Tensor:
        # one sub-batch per source, this config has one source
        modalities, _ = batch["piles"]

        events = modalities["events"][0]

        # the pile writer sorted each list by pT, so the leading lepton is the first
        # token of each event: the packed tensor at the `cu_seqlens` start offsets
        leading: dict[str, torch.Tensor] = {}
        for modality, prefix in (("electrons", "el"), ("muons", "mu")):
            columns, layout, _ = modalities[modality]
            first = layout["cu_seqlens"][:-1].long()

            for field in ("pt", "eta", "phi"):
                leading[f"leading_{prefix}_{field}"] = columns[f"{prefix}_{field}"][first]

        prediction = self.net(self.features(leading)).squeeze(-1)

        mll = events["mll"].float()
        weight = events["weight"].float()

        # weighted mean squared error
        return (weight * (prediction - mll) ** 2).sum() / weight.sum()


if __name__ == "__main__":
    config = (
        SourcesConfigBuilder()
        .add_source(
            "piles",
            # the piles of each stage: nine piles train, three piles val
            data={
                "reader": "piles",
                "paths": [os.path.join(data_path, "hdf5", "p*.hdf5")],
                "stage_split_piles": {"train": 9, "val": 3},
                "num_workers": 4,
            },
            # the datasets of the pile, with the names of the `PileWriterProcessor` of Example 4a
            collate={
                "modalities": {
                    "events": ["mll", "weight"],
                    "electrons": ["el_pt", "el_eta", "el_phi"],
                    "muons": ["mu_pt", "mu_eta", "mu_phi"],
                },
                "layout": "varlen",
            },
            # the piles already hold the output of the chain, this is only the graph entry point
            processors={
                "start_graph": {
                    "chain": ["CheckpointProcessor"],
                    "CheckpointProcessor": {"name": "input"},
                }
            },
            sampling={"batch_size": 128},
        )
        .set_mixing(weight_strategy="user_specified", combined_mode="max_size_cycle")
        .build()
    )

    datamodule = LightningCombinedSourcesDataModule("example6b", config)

    history = LossHistory()

    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=100,
        logger=False,
        enable_checkpointing=False,
        num_sanity_val_steps=0,  # keep the loss lists aligned, no val batches before epoch 0
        callbacks=[DataModuleEpochHooks(), history],
    )
    start_time = time.time()
    trainer.fit(PileMllRegressor(), datamodule=datamodule)
    logging.info(f"Training finished in {time.time() - start_time:.1f} seconds")

    # save the model of the last epoch as a Lightning checkpoint
    checkpoint_path = os.path.join(data_path, "example6b_model.ckpt")
    trainer.save_checkpoint(checkpoint_path)
    # the piles loader is 3x faster since it does not run all the processors!
    logging.info(f"Saved the final model to {checkpoint_path}")

    # plot the loss of every epoch
    epochs = np.arange(len(history.train_loss))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(epochs, history.train_loss, label="train")
    ax.plot(epochs, history.val_loss, label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("weighted MSE loss")
    ax.legend()
    fig.tight_layout()

    plot_path = os.path.join(data_path, "example6b_loss.pdf")
    fig.savefig(plot_path)

    logging.info(f"Done! The loss plot is in {plot_path}")
