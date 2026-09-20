"""Example 6a: a Lightning training loop over partitioned ROOT files

This example trains a small model on the ROOT files from Example 1. Run examples 1 and 3 first
(Example 1 makes the files, Example 3 defines the processors). Example 5 shows the same reading
without Lightning.

The `LightningCombinedSourcesDataModule` builds one combined loader for each stage. The module
sets the stage itself: `train_dataloader()` builds the train loader, `val_dataloader()` the val
loader. Outside training it also turns off the shuffles and forces the `max_size` modes, so
every event is evaluated exactly once. The source here splits its events by path: `stage_paths`
gives four file parts to train and one part to val. A source without such a split must reference
a `StageSplitProcessor` in its `processors` block instead.

The `partitioned` block reads groups of files in parallel:

- `partitions` gives the groups: a dict of regex patterns on the file names, or a number that
  divides the files into that many groups.
- Each batch takes events from every partition. This is the only way to give all the classes
  to each batch when each file holds one class, and DDP needs it for the same reason.
- The partitions shuffle with `shuffle_partitions` and `shuffle_batch_partitions`, not with
  `data.shuffle` (the config validation warns if both are set).

The model regresses `mll` from the kinematics of the two leading leptons: their pT, their
pseudorapidity difference, and the cosine of their azimuthal difference. `mll` is a function
of exactly these quantities, so the predicted distribution comes close to the true one.

The `DataModuleEpochHooks` callback forwards the trainer epoch to the datamodule, which keeps
the shuffle seed of each epoch aligned with `trainer.current_epoch`.

"""

import logging
import os
import time

import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import torch
from example3 import CutLeptons, LeadingInvMass, LeadingLeptons
from f9columnar.ml.callbacks import DataModuleEpochHooks
from f9columnar.ml.lightning_data_module import LightningCombinedSourcesDataModule
from f9columnar.ml.sources import SourcesConfigBuilder
from f9columnar.utils.loggers import setup_logger
from torch import nn

# setup library default logger
setup_logger(min_level="info")

data_path = os.path.join(os.path.dirname(__file__), "data")


class LossHistory(L.Callback):
    """Collect the train and val loss of every epoch, for the plot at the end."""

    def __init__(self) -> None:
        self.train_loss: list[float] = []
        self.val_loss: list[float] = []

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.train_loss.append(float(trainer.callback_metrics["train_loss"]))

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.val_loss.append(float(trainer.callback_metrics["val_loss"]))


class MllRegressor(L.LightningModule):
    """Regress `mll` from the kinematics of the two leading leptons."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    @staticmethod
    def features(leading: dict[str, torch.Tensor]) -> torch.Tensor:
        """The feature rows from the `leading` modality columns, one row per event.

        After `LeadingInvMass` every event holds exactly one leading electron and one
        leading muon, so the packed varlen columns align with the events one to one.
        """
        pt_el = leading["leading_el_pt"].float() * 1.0e-3
        pt_mu = leading["leading_mu_pt"].float() * 1.0e-3

        delta_eta = (leading["leading_el_eta"] - leading["leading_mu_eta"]).float()
        cos_delta_phi = torch.cos((leading["leading_el_phi"] - leading["leading_mu_phi"]).float())

        return torch.stack([pt_el, pt_mu, delta_eta, cos_delta_phi], dim=1)

    def _step(self, batch: dict) -> torch.Tensor:
        # one sub-batch per source, this config has one source
        modalities, _ = batch["ntuples"]

        events = modalities["events"][0]
        leading = modalities["leading"][0]

        prediction = self.net(self.features(leading)).squeeze(-1)

        mll = events["mll"].float()
        weight = events["weight"].float()

        # weighted mean squared error
        return (weight * (prediction - mll) ** 2).sum() / weight.sum()

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss = self._step(batch)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True, batch_size=1)
        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss = self._step(batch)
        self.log("val_loss", loss, prog_bar=True, on_epoch=True, batch_size=1)
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.parameters(), lr=1.0e-3)


if __name__ == "__main__":
    # note that we could also use the hdf5 piles dataset of Example 4a, the model and training loop are the same
    # hdf5 piles would be more optimial since they are already shuffled, packed and have mll saved, but this example
    # shows how to read ROOT files directly, see example6b
    config = (
        SourcesConfigBuilder()
        .add_source(
            "ntuples",
            # the files of each stage: four parts train, one part val
            data={
                "reader": "root",
                "stage_paths": {
                    "train": [os.path.join(data_path, "simpleNTuple_part[0-3].root")],
                    "val": [os.path.join(data_path, "simpleNTuple_part4.root")],
                },
                "key": "physics",
                "step_size": 1024,
                "num_workers": 4,
            },
            collate={
                # the modalities also select the branches to read
                "modalities": {
                    "events": ["mll", "weight"],  # mll is not a branch of the files, it is calculated by the processors
                    "electrons": ["el_pt", "el_eta", "el_phi"],
                    "muons": ["mu_pt", "mu_eta", "mu_phi"],
                    "leading": [  # was calculated by processors, not in the files
                        "leading_el_pt",
                        "leading_el_eta",
                        "leading_el_phi",
                        "leading_mu_pt",
                        "leading_mu_eta",
                        "leading_mu_phi",
                    ],
                },
                "layout": "varlen",
            },
            # read the files in parallel, each batch takes events from every file,
            # with one class per file, name the groups with regex patterns instead, e.g.:
            # partitions: {sig: ['^signal_.*\\.root$'], bkg: ['^background_.*\\.root$']}
            partitioned={
                "partitions": None,  # `None` makes one partition per file,
                "partition_mode": "max_size_cycle",
                "shuffle_partitions": True,  # read the partitions in a random order
                "shuffle_batch_partitions": True,  # mix the events of the partitions inside a batch
            },
            # the chain of Example 3, it computes `mll` and filters the events
            processors={
                "start_graph": {
                    "chain": ["CheckpointProcessor", "CutLeptons", "LeadingLeptons", "LeadingInvMass"],
                    "CheckpointProcessor": {"name": "input"},
                    "CutLeptons": {"name": "cutLeptons", "pt_cut": 30.0},
                    "LeadingLeptons": {"name": "leadingLeptons"},
                    "LeadingInvMass": {"name": "leadingInvMass"},
                }
            },
            sampling={"batch_size": 128},  # the partitions fill this batch size together
        )
        .set_mixing(weight_strategy="user_specified", combined_mode="max_size_cycle")
        .build()
    )

    datamodule = LightningCombinedSourcesDataModule(
        "example6a",
        config,
        extra_processors=[CutLeptons, LeadingLeptons, LeadingInvMass],
    )

    history = LossHistory()

    trainer = L.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        max_epochs=100,
        logger=False,
        enable_checkpointing=False,
        num_sanity_val_steps=0,  # keep the loss lists aligned, no val batches before epoch 0
        callbacks=[DataModuleEpochHooks(), history],
    )
    start_time = time.time()
    trainer.fit(MllRegressor(), datamodule=datamodule)
    logging.info(f"Training finished in {time.time() - start_time:.1f} seconds")

    # save the model of the last epoch as a Lightning checkpoint (a torch file with the
    # state dict and the hyperparameters, load it with `MllRegressor.load_from_checkpoint`)
    checkpoint_path = os.path.join(data_path, "example6a_model.ckpt")
    trainer.save_checkpoint(checkpoint_path)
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

    plot_path = os.path.join(data_path, "example6a_loss.pdf")
    fig.savefig(plot_path)

    logging.info(f"Done! The loss plot is in {plot_path}")
