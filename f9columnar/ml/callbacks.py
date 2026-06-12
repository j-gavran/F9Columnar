import lightning as L


class DataModuleEpochHooks(L.Callback):
    """Forward epoch-start hooks from the Trainer to the LightningDataModule.

    The F9Columnar datamodules implement these hooks to push the
    trainer epoch into their datasets (`RootIterableDataset.set_epoch` /
    `Hdf5IterableDataset.set_epoch`), which pins the per-epoch shuffle seed inside
    persistent dataloader workers and keeps the shuffle sequence aligned with
    `trainer.current_epoch` across checkpoint resumes.

    Without this callback those datamodule hooks are dead code and the datasets fall
    back to a worker-local epoch counter that restarts at 0 on every resume.
    """

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._forward_to_datamodule(trainer, "on_train_epoch_start")

    def on_validation_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._forward_to_datamodule(trainer, "on_validation_epoch_start")

    @staticmethod
    def _forward_to_datamodule(trainer: L.Trainer, hook_name: str) -> None:
        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is None:
            return None

        hook = getattr(datamodule, hook_name, None)
        if callable(hook):
            hook()
