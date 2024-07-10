import gc
import logging

from tqdm import tqdm

from columnar.utils.loggers import timeit


class EventTensorLoop:
    def __init__(self, mc_datasets=None, data_datasets=None, postprocessors_graph=None, fit_postprocessors=True):
        """Loop over MC and data datasets using root_dataloader and run postprocessors.

        Parameters
        ----------
        mc_datasets : list or None, optional
            List of MCDataset objects, by default None.
        data_datasets : list or None, optional
            List of DataDataset objects, by default None.
        postprocessors_graph : object or None, optional
            PostprocessorsGraph instance, by default None.
        fit_postprocessors : bool, optional
            Flag to fit postprocessors, by default True.
        """
        self.mc_datasets = mc_datasets
        self.data_datasets = data_datasets
        self.postprocessors_graph = postprocessors_graph
        self.fit_postprocessors = fit_postprocessors

    @property
    def postprocessors(self):
        return self.postprocessors_graph.processors

    def _fit_postprocessors(self, fitted_processors, is_data):
        if self.postprocessors_graph is None:
            return None

        if type(fitted_processors) is not list:
            fitted_processors = [fitted_processors]

        for processors in fitted_processors:
            self.postprocessors_graph.fit(processors, is_data=is_data)

        return self

    def _iterate_dataloaders(self, datasets, is_data):
        desc_ds = "Iterating over data datasets" if is_data else "Iterating over MC datasets"
        desc_dl = "Iterating over data dataloader" if is_data else "Iterating over MC dataloader"

        save_fitted_processors, total = [], 0
        for dataset in tqdm(datasets, total=len(datasets), desc=desc_ds, leave=True):
            dataloader, num_entries = dataset.dataloader, dataset.num_entries

            bar = tqdm(total=num_entries, desc=f"{desc_dl} for {dataset.name}", leave=False)

            if dataloader is not None:
                for fitted_processors in dataloader:
                    if self.fit_postprocessors:
                        self._fit_postprocessors(fitted_processors, is_data)
                    else:
                        save_fitted_processors.append(fitted_processors)

                    if "input" in fitted_processors:
                        n_events = fitted_processors["input"].n_events
                        bar.update(n_events)
                        total += n_events

                    if self.fit_postprocessors:
                        for k in fitted_processors.keys():
                            fitted_processors[k] = None

                        gc.collect()
            else:
                logging.warning(f"[yellow]No dataloader found for {dataset.name}![/yellow]")

        bar.close()
        logging.info(f"Total number of events processed: {total}")

        if self.fit_postprocessors:
            return self
        else:
            return save_fitted_processors

    @timeit(unit="min")
    def run(self, mc_only=False, data_only=False):
        assert not (mc_only and data_only), "Cannot run both MC and data only!"

        if not self.fit_postprocessors:
            logging.info("[yellow]Not fitting postprocessors! Will return fitted processors for MC and data.[/yellow]")

        logging.info("[red][bold]Running event tensor loop![/bold][red]")

        results = {"mc": None, "data": None}

        if mc_only:
            results["mc"] = self._iterate_dataloaders(self.mc_datasets, is_data=False)
        elif data_only:
            results["data"] = self._iterate_dataloaders(self.data_datasets, is_data=True)
        else:
            results["mc"] = self._iterate_dataloaders(self.mc_datasets, is_data=False)
            results["data"] = self._iterate_dataloaders(self.data_datasets, is_data=True)

        logging.info("[red][bold]Done running event tensor loop![/bold][red]")

        if self.fit_postprocessors:
            for postprocessor in self.postprocessors_graph.processors.values():
                postprocessor.save()
            return self
        else:
            return results
