from __future__ import annotations

import logging
import os
from typing import TypeVar

from torch.utils.data import DataLoader

from f9columnar.dataset_builder import PhysicsDataset
from f9columnar.processors import PostprocessorsGraph, Processor, ProcessorsGraph
from f9columnar.utils.cut_flow import CutFlow, TimeFlow
from f9columnar.utils.loggers import Progress, get_progress, timeit

PhysicsDatasetType = TypeVar("PhysicsDatasetType", bound=PhysicsDataset, covariant=True)


class ColumnarEventLoop:
    def __init__(
        self,
        mc_datasets: list[PhysicsDatasetType] | None = None,
        data_datasets: list[PhysicsDatasetType] | None = None,
        postprocessors_graph: PostprocessorsGraph | None = None,
        fit_postprocessors: bool = True,
        cut_flow: bool = False,
        disable_rich: bool = False,
        save_path: str | None = None,
    ) -> None:
        """Loop over MC and data datasets using root dataloader and run postprocessors.

        Parameters
        ----------
        mc_datasets : list[PhysicsDataset]
            List of MC datasets.
        data_datasets : list[PhysicsDataset]
            List of data datasets.
        postprocessors_graph : PostprocessorsGraph
            Graph of postprocessors to run.
        fit_postprocessors : bool
            Fit postprocessors flag.
        cut_flow : bool
            Cut flow flag. If True will log cut (only for Cut type) and time (all) flow of processors.
        disable_rich : bool
            Disable rich progress bar if True.
        save_path : str
            Path to save fitted postprocessors, if None will not save.

        """
        self.mc_datasets = mc_datasets
        self.data_datasets = data_datasets
        self.postprocessors_graph = postprocessors_graph
        self.fit_postprocessors = fit_postprocessors
        self.save_path = save_path

        if cut_flow and not os.environ.get("COLUMNAR_DISABLE_CUT_FLOW", "0") == "1":
            logging.info("[yellow]Cut flow enabled![/yellow]")
            self.use_cut_flow = True
            self.cut_flow, self.time_flow = CutFlow(save_path), TimeFlow(save_path)
        else:
            self.use_cut_flow = False

        self.disable_rich = disable_rich

    def _fit_postprocessors(self, fitted_processors: dict[str, Processor], is_data: bool) -> None:
        if self.postprocessors_graph is None:
            return None

        self.postprocessors_graph.fit(fitted_processors, is_data=is_data)

    def _run_on_completed(
        self, fitted_processors: dict[str, Processor], is_data: bool, dataset_name: str, worker_id: int
    ) -> None:
        for proc in fitted_processors.values():
            proc.finalize()

        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)

            if is_data:
                save_name = f"{dataset_name}_data_{worker_id}"
            else:
                save_name = f"{dataset_name}_mc_{worker_id}"

            for proc in fitted_processors.values():
                proc.save(save_path=self.save_path, save_name=save_name)

    def _iterate_processors(
        self,
        dataloader: DataLoader,
        num_entries: int,
        is_data: bool,
        dataset_name: str,
        progress: Progress | None = None,
    ) -> int:
        if progress is not None:
            dl_bar = progress.add_task(f"Iterating dataloader for {dataset_name}", total=num_entries)

        total = 0
        fitted_graphs: dict[int, ProcessorsGraph] = {}

        for fitted_graph in dataloader:
            fitted_processors = fitted_graph.processors

            fitted_graphs[fitted_graph.worker_id] = fitted_graph

            if self.fit_postprocessors:
                self._fit_postprocessors(fitted_processors, is_data)

            if "input" in fitted_processors:
                n_events = fitted_processors["input"].n_events

                if progress is not None:
                    progress.update(dl_bar, advance=n_events)

                total += n_events

        for worker_id, completed_graph in fitted_graphs.items():
            completed_processors = completed_graph.processors
            self._run_on_completed(completed_processors, is_data, dataset_name, worker_id)

            if self.use_cut_flow:
                self.cut_flow.update(completed_processors, is_data)
                self.time_flow.update(completed_processors, is_data)

        if progress is not None:
            progress.remove_task(dl_bar)

        return total

    def _iterate_dataloaders(self, datasets: list[PhysicsDatasetType], is_data: bool) -> ColumnarEventLoop:
        if not self.disable_rich:
            progress = get_progress()
            progress.start()
            ds_bar = progress.add_task("Iterating datasets", total=len(datasets))
        else:
            progress = None

        iter_total = 0

        for dataset in datasets:
            total = self._iterate_processors(dataset.dataloader, dataset.num_entries, is_data, dataset.name, progress)
            iter_total += total

            if progress is not None:
                progress.update(ds_bar, advance=1)

            if self.use_cut_flow:
                self.cut_flow.plot(is_data, dataset.name).reset()
                self.time_flow.plot(is_data, dataset.name).reset(update_only=True)

        if progress is not None:
            progress.stop()

        logging.info(f"Total number of events processed: {iter_total}")

        return self

    @timeit(unit="s")
    def run(
        self, mc_only: bool = False, data_only: bool = False
    ) -> ColumnarEventLoop | dict[str, ColumnarEventLoop | None]:
        if mc_only and data_only:
            raise ValueError("Cannot run both MC and data only!")

        if not self.fit_postprocessors:
            logging.info("[yellow]Not fitting postprocessors! Will return fitted processors for MC and data.[/yellow]")

        logging.info("[red][bold]Running columnar event loop![/bold][red]")

        results: dict[str, ColumnarEventLoop | None] = {}

        if mc_only:
            if self.mc_datasets is None:
                raise ValueError("No MC datasets found!")

            results["mc"] = self._iterate_dataloaders(self.mc_datasets, is_data=False)
            results["data"] = None
        elif data_only:
            if self.data_datasets is None:
                raise ValueError("No data datasets found!")

            results["data"] = self._iterate_dataloaders(self.data_datasets, is_data=True)
            results["mc"] = None
        else:
            if self.mc_datasets is None or self.data_datasets is None:
                raise ValueError("No MC or data datasets found!")

            results["mc"] = self._iterate_dataloaders(self.mc_datasets, is_data=False)
            results["data"] = self._iterate_dataloaders(self.data_datasets, is_data=True)

        logging.info("[red][bold]Done running columnar event loop![/bold][red]")

        if self.fit_postprocessors:
            if self.postprocessors_graph is None:
                raise ValueError("No postprocessors found!")

            for postprocessor in self.postprocessors_graph.processors.values():
                if self.save_path is not None:
                    postprocessor.save(save_path=self.save_path, save_name="postprocessor_result")

            return self
        else:
            return results
