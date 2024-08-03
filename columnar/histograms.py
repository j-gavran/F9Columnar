import logging
import pickle
from abc import abstractmethod

import awkward as ak
import hist
import matplotlib.pyplot as plt
import mplhep as hep

from columnar.plotting import add_atlas_label, make_subplots_grid
from columnar.processors import Postprocessor, Processor
from columnar.utils.helpers import get_dsid_config


class HistogramProcessor(Processor):
    def __init__(self, name, as_data=None, weights_field=None, auto_fill=True):
        """Histogram processor for making and filling histograms.

        Parameters
        ----------
        name : str
            Name of the processor.
        as_data : bool, optional
            Data flag, by default None.
        weights_field : str, optional
            Weights array field name (e.g. "weight_mc_total"), by default None.
        auto_fill : bool, optional
            Auto fill histograms assuming array field names match histogram names, by default True.

        References
        ----------
        [1] - https://hist.readthedocs.io/en/latest/user-guide/quickstart.html
        [2] - https://mplhep.readthedocs.io/en/latest/api.html
        [3] - https://hsf-training.github.io/analysis-essentials/advanced-python/40Histograms.html

        """
        super().__init__(name)
        self.as_data = as_data
        self.weights_field = weights_field
        self.auto_fill = auto_fill

        self.hists, self.hists_metadata = dict(), dict()

    def get_regular_binning(self, hist_name, nbins, lower, upper):
        return hist.axis.Regular(nbins, lower, upper, name=hist_name)

    def get_variable_binning(self, hist_name, bins):
        return hist.axis.Variable(bins, name=hist_name)

    def make_hist1d(self, hist_name, *args, binning_type="regular", storage_type=None):
        if storage_type is None and self.as_data is not None:
            storage_type = "weight"  # need to add unity weights for data!
        elif storage_type is None and self.as_data is None:
            storage_type = "double"
        else:
            pass

        if storage_type.lower() == "double":
            storage = hist.storage.Double()
        elif storage_type.lower() == "weight":
            storage = hist.storage.Weight()
        else:
            raise NotImplementedError(f"Storage type {storage_type} not implemented.")

        if binning_type == "regular":
            hist_obj = hist.Hist(self.get_regular_binning(hist_name, *args), storage=storage)
        elif binning_type == "variable":
            hist_obj = hist.Hist(self.get_variable_binning(hist_name, *args), storage=storage)
        else:
            raise NotImplementedError(f"Binning type {binning_type} not implemented.")

        self.hists[hist_name] = hist_obj

        return self

    def make_hist2d(self, *args, **kwargs):
        raise NotImplementedError("2D histograms not implemented yet.")

    def fill_hist1d(self, hist_name, data, weight=None, metadata=None):
        self.hists[hist_name].fill(data, weight=weight)
        self.hists_metadata[hist_name] = metadata
        return self

    def fill_hist2d(self, *args, **kwargs):
        raise NotImplementedError("2D histograms not implemented yet.")

    def get_hist(self, hist_name):
        return self.hists[hist_name]

    def get_hist_names(self):
        return list(self.hists.keys())

    def get_hist_info(self, hist_name):
        return {
            "egdes": self.hists[hist_name].axes[hist_name].edges,
            "centers": self.hists[hist_name].axes[hist_name].centers,
            "widths": self.hists[hist_name].axes[hist_name].widths,
        }

    def get_hist_values(self, hist_name):
        return {
            "values": self.hists[hist_name].values(),
            "variances": self.hists[hist_name].variances(),
        }

    def plot_hist1d(self, hist_name, ax=None, fig=None, save=None, add_logo=True, **kwargs):
        if ax is None and fig is None:
            fig, ax = plt.subplots()

        hep.histplot(self.hists[hist_name], ax=ax, **kwargs)

        if add_logo:
            add_atlas_label(llabel="Work in progress")

        if save:
            fig.tight_layout()
            fig.savefig(save)

        return ax, fig

    def plot_all_hist1d(self, ax=None, fig=None, save=None, add_logo=True, **kwargs):
        n_hists = len(self.hists)

        if ax is None and fig is None:
            fig, axs = plt.subplots(*make_subplots_grid(n_hists))
            axs = axs.flatten()

        for i, hist_name in enumerate(self.hists.keys()):
            if i == n_hists and save is not None:
                _save = save
            else:
                _save = None

            self.plot_hist1d(
                hist_name,
                ax=axs[i],
                fig=fig,
                add_logo=True if i == 0 and add_logo else False,
                save=_save,
                **kwargs,
            )

        return axs, fig

    def __getitem__(self, hist_name):
        return self.get_hist(hist_name)

    def __str__(self):
        s = ""
        for k, v in self.hists.items():
            s += f"{k}\n{v.__str__()}\n"
        return s

    def auto_fill_hist(self, arrays, weight):
        for hist_name in self.hists.keys():
            if hist_name in arrays.fields:
                self.fill_hist1d(hist_name, arrays[hist_name], weight=weight, metadata=self.reports)
        return None

    def init_run(self, arrays):
        if self.as_data != self.is_data:
            pass_run = True
        else:
            pass_run = False

        if not self.is_data:
            weight = arrays[self.weights_field]
        else:
            weight = ak.ones_like(arrays[arrays.fields[-1]])
            if len(weight) != 0:
                weight = ak.firsts(weight)

        return pass_run, weight

    @abstractmethod
    def run(self, arrays):
        pass_run, weight = self.init_run(arrays)

        if pass_run:
            return {"arrays": arrays}

        if self.auto_fill:
            self.auto_fill_hist(arrays, weight)

        return {"arrays": arrays}


class HistogramMergerPostprocessor(Postprocessor):
    def __init__(
        self,
        name="histogram_merger",
        save_path=None,
        sample_config_path=None,
        sample_config=None,
        mc_hist_name=None,
        data_hist_name=None,
    ):
        """Merges histograms for each MC sample and data.

        Parameters
        ----------
        sample_config_path : str, optional
            Path to the sample config yaml file, by default None.
        sample_config : dict, optional
            Sample config dict if no yaml file, by default None.
        mc_hist_name : str, optional
            Name of the MC histogram processor, by default None.
        data_hist_name : _type_, optional
            Name of the data histogram processor, by default None.
        """
        super().__init__(name, save_path)
        self.sample_config_path = sample_config_path

        if sample_config_path is not None:
            self.sample_config = get_dsid_config(self.sample_config_path)
        else:
            self.sample_config = sample_config

        self.mc_hist_name, self.data_hist_name = mc_hist_name, data_hist_name

        self.mc_dsids_dct = self._build_mc_dsids_dct()
        self.merged_hists = dict()

    def _build_mc_dsids_dct(self):
        """Build a dictionary of MC sample names and their corresponding DSIDs.

        Returns
        -------
        dict
            {mc_name1: [dsid1, dsid2, ...], mc_name2: [dsid1, dsid2, ...], ...}
        """
        mc_dsids_dct = dict()

        for name, dsids_lst in self.sample_config["samples"].items():
            mc_dsids_dct[name] = dsids_lst

        return mc_dsids_dct

    def _search_dsid(self, dsid):
        """For a given DSID, search for the corresponding MC sample name.

        Parameters
        ----------
        dsid : int
            DSID of the MC sample.

        Returns
        -------
        str
            MC sample name corresponding to the DSID.
        """
        for k, v in self.mc_dsids_dct.items():
            if dsid in v:
                return k
        return None

    def _build_merged_hists_dct(self, hists_processor):
        """Build a dictionary of merged histograms for each MC sample.

        Parameters
        ----------
        hists_processor : HistogramProcessor
            Histogram processor object.

        Raises
        ------
        AssertionError
            If more than one MC sample name or DSID is found.

        Returns
        -------
        dict
            {mc_name1: [hist1, hist2, ...], mc_name2: [hist1, hist2, ...], ...}
        """
        merged_hists_dct = {k: [] for k in self.mc_dsids_dct.keys()}

        hists = hists_processor.hists
        metadata = hists_processor.hists_metadata

        for hist_name, hist_obj in hists.items():

            mc_names, dsids = [], []
            for metadata_dct in metadata[hist_name]:
                mc_names.append(metadata_dct["name"])
                dsids.append(metadata_dct["dsid"])

            assert len(set(mc_names)) == 1 and len(set(dsids)) == 1
            dsid = dsids[0]

            key_name = self._search_dsid(dsid)

            merged_hists_dct[key_name].append(hist_obj)

        return merged_hists_dct

    def _group_hists(self, merged_hists_dct):
        """Group histograms by their name for each MC sample and histogram name (e.g. variable in histogram).

        Parameters
        ----------
        merged_hists_dct : dict
            Dictionary from _build_merged_hists_dct method.

        Returns
        -------
        dict
            {mc_name1: {hist_name1: [hist1, hist2, ...], hist_name2: [hist1, hist2, ...], ...}, mc_name2: {...}, ...}
        """
        group_merged_hists_dct = {k: dict() for k in merged_hists_dct.keys()}

        for mc_name, hists_lst in merged_hists_dct.items():
            for hist_obj in hists_lst:
                hist_name = hist_obj.axes.name[0]

                if hist_name not in group_merged_hists_dct[mc_name]:
                    group_merged_hists_dct[mc_name][hist_name] = []

                group_merged_hists_dct[mc_name][hist_name].append(hist_obj)

        return group_merged_hists_dct

    def _merge_existing_mc_hists(self, merged_final_hists):
        """Merges the final histograms with the existing merged histograms.

        Parameters
        ----------
        merged_final_hists : dict
            Dictionary of final merged histograms from merge method.

        Returns
        -------
        self

        """
        if len(self.merged_hists) == 0:
            self.merged_hists = merged_final_hists
            return self

        for mc_name_new, hists_dct_new in merged_final_hists.items():
            if mc_name_new in self.merged_hists:
                hists_dct_self = self.merged_hists[mc_name_new]

                for hist_name_new, hist_new in hists_dct_new.items():
                    if hist_name_new in hists_dct_self:
                        self.merged_hists[mc_name_new][hist_name_new] += hist_new
                    else:
                        self.merged_hists[mc_name_new][hist_name_new] = hist_new

            else:
                self.merged_hists[mc_name_new] = hists_dct_new

        return self

    def _merge_mc(self, hists_processor):
        merged_hists_dct = self._build_merged_hists_dct(hists_processor)
        group_merged_hists_dct = self._group_hists(merged_hists_dct)

        merged_final_hists = {k: dict() for k in merged_hists_dct.keys()}

        for mc_name, hists_dct in group_merged_hists_dct.items():
            for hist_name, hist_lst in hists_dct.items():
                merged_final_hists[mc_name][hist_name] = sum(hist_lst)

        self._merge_existing_mc_hists(merged_final_hists)

        return self

    def _merge_data(self, hists_processor):
        hists = hists_processor.hists

        if "data" not in self.merged_hists:
            self.merged_hists["data"] = hists
            return self

        for hist_name, hist_obj in hists.items():
            self.merged_hists["data"][hist_name] += hist_obj

        return self

    def run(self, processors):
        """Merge histograms for each MC sample from a histogram processor.

        Parameters
        ----------
        hists_processor : HistogramProcessor
            Histogram processor object.

        Builds a dictionary: {mc_name1: {hist_name1: hist1, hist_name2: hist2, ...}, mc_name2: {...}, ...}

        Returns
        -------
        self

        """
        if not self.is_data:
            if self.mc_hist_name:
                hists_processor = processors[self.mc_hist_name]
                self._merge_mc(hists_processor)
        else:
            if self.data_hist_name:
                hists_processor = processors[self.data_hist_name]
                self._merge_data(hists_processor)

        return {"processors": processors}

    def save(self):
        assert ".p" in self.save_path, "Please provide a .p file extension for saving histograms."

        with open(self.save_path, "wb") as f:
            pickle.dump(self.merged_hists, f)

        logging.info(f"[green]Saved merged histograms to {self.save_path}![/green]")
        return self


def merge_batch_histograms(merged_pickle, output_key, return_data=True):
    """Merge output histograms from arc_merge.

    Parameters
    ----------
    merged_pickle : str
        Path to the merged pickle file.
    output_key : str
        Key of the output histograms (i.e. "el_histograms").
    return_data : bool, optional
        If True pop data key from merged and return it, by default True.

    Returns
    -------
    dict or (dict, dict)
        Merged (summed) histograms for each variable in each histogram name.
    """

    with open(merged_pickle, "rb") as f:
        merged = pickle.load(f)

    outputs = merged["outputs"]
    hists = outputs[output_key]

    merge_hist_dct = dict()
    for el_hist in hists:
        for hist_name, hist_dct in el_hist.items():
            if len(hist_dct) == 0:
                continue

            if hist_name not in merge_hist_dct:
                merge_hist_dct[hist_name] = dict()

            for var_name, var_hist in hist_dct.items():
                if var_name not in merge_hist_dct[hist_name]:
                    merge_hist_dct[hist_name][var_name] = []

                merge_hist_dct[hist_name][var_name].append(var_hist)

    for hist_name, var_dct in merge_hist_dct.items():
        for var_name, var_hist_lst in var_dct.items():
            merge_hist_dct[hist_name][var_name] = sum(var_hist_lst)

    if return_data:
        data = merge_hist_dct.pop("data")
        return merge_hist_dct, data
    else:
        return merge_hist_dct
