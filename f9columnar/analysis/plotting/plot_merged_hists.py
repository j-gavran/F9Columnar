import copy
import os
import re
from dataclasses import dataclass

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from plothist import plot_data_model_comparison, plot_hist, plot_model

from f9columnar.analysis.config.samples import DatasetHandler
from f9columnar.analysis.plotting.labels import switch_on_label
from f9columnar.analysis.plotting.variables import switch_on_variable
from f9columnar.analysis.utils import get_luminosity
from f9columnar.utils.helpers import load_pickle
from f9columnar.utils.loggers import get_progress


@dataclass
class PlotConfig:
    yscale: str = "log"
    xscale: str = "lin"
    use_atlas_style: bool = True
    atlas_label: str | None = "Internal"
    figsize_inch: tuple[float, float] = (7, 7)
    auto_ylim: bool = True
    ylim: tuple[float | None, float | None] | None = None
    xlim: tuple[float | None, float | None] | None = None
    comparison_ylim: tuple[float, float] = (0.5, 1.5)
    comparison_hline_space: float | None = 0.2
    com: float | None = 13.0
    hist_bins: int | None = None
    hist_range: tuple[float, float] | None = None
    hist_edges: list[float] | np.ndarray | None = None
    xlabel: str | None = None
    mc_only: bool = False
    data_only: bool = False

    def __post_init__(self):
        if self.hist_bins is not None and self.hist_edges is not None:
            raise ValueError("Cannot specify both hist_bins and hist_edges in PlotConfig!")

        if self.mc_only and self.data_only:
            raise ValueError("Cannot set both mc_only and data_only in PlotConfig!")

        env_atlas_label = os.environ.get("COLUMNAR_ATLAS_LABEL", None)
        self.atlas_label = self.atlas_label if self.atlas_label is not None else env_atlas_label


class MergedHistsPlotter:
    def __init__(
        self,
        saved_hists_path: str,
        sample_datasets: dict[str, list[str]] | None = None,
    ) -> None:
        if not saved_hists_path.endswith(".p"):
            raise ValueError("The saved_hists_path must point to a .p file.")

        self.merged_hists = load_pickle(saved_hists_path)
        self.datasets = list(self.merged_hists.keys())

        self.ds_handler = DatasetHandler(sample_datasets=sample_datasets)

    @staticmethod
    def _transform_hist(
        h: hist.Hist,
        hist_range: tuple[float, float] | None = None,
        hist_bins: int | None = None,
        hist_edges: list[float] | np.ndarray | None = None,
    ) -> hist.Hist:
        # adjust plotting range
        if hist_range is not None:
            h = h[hist.loc(hist_range[0]) : hist.loc(hist_range[1])]

        # rebin to N bins (uniform)
        if hist_bins is not None:
            axis_edges = h.axes[0].edges
            hist_range_width = axis_edges[-1] - axis_edges[0]
            new_bin_width = hist_range_width / hist_bins
            rebin = int(new_bin_width / h.axes[0].widths[0])
            h = h[hist.rebin(rebin)]

        # rebin to custom edges
        if hist_edges is not None:
            edges = np.asarray(hist_edges)
            old_edges = h.axes[0].edges
            old_values = h.values()
            old_variances = h.variances()

            # create new histogram with custom edges and appropriate storage
            if old_variances is not None:
                new_hist = hist.Hist(hist.axis.Variable(edges), storage=hist.storage.Weight())
            else:
                new_hist = hist.Hist(hist.axis.Variable(edges))

            # rebin by finding which old bins correspond to which new bins
            for i in range(len(edges) - 1):
                new_low, new_high = edges[i], edges[i + 1]
                # find old bins that overlap with this new bin
                mask = (old_edges[:-1] >= new_low) & (old_edges[1:] <= new_high)

                if old_variances is not None:
                    new_hist.view().value[i] = np.sum(old_values[mask])
                    new_hist.view().variance[i] = np.sum(old_variances[mask])
                else:
                    new_hist.view()[i] = np.sum(old_values[mask])

            h = new_hist

        return h

    @staticmethod
    def _apply_hist_transformations(
        data_hists: dict[str, hist.Hist],
        mc_hists: list[hist.Hist],
        signals_hists: dict[str, hist.Hist],
        hist_range: tuple[float, float] | None = None,
        hist_bins: int | None = None,
        hist_edges: list[float] | np.ndarray | None = None,
    ) -> None:
        # apply transformations to all histogram collections
        for hists_dict in [data_hists, signals_hists]:
            for key in hists_dict:
                hists_dict[key] = MergedHistsPlotter._transform_hist(hists_dict[key], hist_range, hist_bins, hist_edges)

        for i in range(len(mc_hists)):
            mc_hists[i] = MergedHistsPlotter._transform_hist(mc_hists[i], hist_range, hist_bins, hist_edges)

    def _get_dataset_hists(
        self,
        variable: str,
        datasets: list[str] | None,
        years: list[int] | None,
        campaigns: list[str] | None,
        variation: str,
    ) -> dict[str, hist.Hist]:
        if datasets is None:
            plot_datasets = self.datasets
        else:
            plot_datasets = []
            for pattern in datasets:
                regex = re.compile(pattern)
                plot_datasets.extend([ds for ds in self.datasets if regex.search(ds)])

            plot_datasets = list(set(plot_datasets))

        filtered_datasets = []
        for ds in plot_datasets:
            if ds.lower().startswith("data"):
                if years is not None:
                    ds_year = int(ds.split("_")[1])
                    if ds_year in years:
                        filtered_datasets.append(ds)
            else:
                filtered_datasets.append(ds)

        plot_datasets = filtered_datasets

        filtered_datasets = []
        for ds in plot_datasets:
            if ds.lower().startswith("data") or ds.lower().startswith("signal_"):
                filtered_datasets.append(ds)
            else:
                if campaigns is not None:
                    ds_campaign = ds.split("_")[-1]
                    if ds_campaign in campaigns:
                        filtered_datasets.append(ds)

        plot_datasets = filtered_datasets

        if len(plot_datasets) == 0:
            raise ValueError("No valid datasets found to plot.")

        dataset_hists: dict[str, hist.Hist] = {}
        for dataset in plot_datasets:
            if variation not in self.merged_hists[dataset]:
                raise ValueError(f"Variation '{variation}' not found for variable '{variable}' in dataset '{dataset}'.")

            if variable not in self.merged_hists[dataset][variation]:
                raise ValueError(f"Variable '{variable}' not found in dataset '{dataset}'.")

            dataset_hists[dataset] = self.merged_hists[dataset][variation][variable]

        return dataset_hists

    @staticmethod
    def _merge_requested_hists(
        dataset_hists: dict[str, hist.Hist],
        plot_signals: list[str] | None = None,
    ) -> tuple[dict[str, hist.Hist], dict[str, hist.Hist], dict[str, hist.Hist]]:
        grouped_data_hists: dict[str, hist.Hist] = {}
        grouped_samples_hists: dict[str, hist.Hist] = {}
        grouped_signals_hists: dict[str, hist.Hist] = {}

        for ds_name, ds_hist in dataset_hists.items():
            if ds_name.lower().startswith("signal_"):
                is_signal = True
            else:
                is_signal = False

            if plot_signals is None and is_signal:
                continue

            if ds_name.lower().startswith("data"):
                is_data = True
            else:
                is_data = False

            if plot_signals is not None and is_signal:
                signal_name = ds_name.split("_MC")[0]

                if signal_name not in plot_signals:
                    continue

                if signal_name not in grouped_signals_hists:
                    grouped_signals_hists[signal_name] = copy.deepcopy(ds_hist)
                else:
                    grouped_signals_hists[signal_name] += ds_hist

            elif is_data:
                if "data" not in grouped_data_hists:
                    grouped_data_hists["data"] = copy.deepcopy(ds_hist)
                else:
                    grouped_data_hists["data"] += ds_hist

            else:
                ds_mc_name = ds_name.split("_MC")[0]

                if ds_mc_name not in grouped_samples_hists:
                    grouped_samples_hists[ds_mc_name] = copy.deepcopy(ds_hist)
                else:
                    grouped_samples_hists[ds_mc_name] += ds_hist

        return grouped_data_hists, grouped_samples_hists, grouped_signals_hists

    def _group_hists_by_dataset(self, samples_hists: dict[str, hist.Hist]) -> dict[str, hist.Hist]:
        # first, build a mapping of dataset -> required samples
        dataset_to_samples: dict[str, set[str]] = {}
        for sample_name in samples_hists.keys():
            datasets = self.ds_handler.dataset_from_sample(sample_name)
            for dataset in datasets:
                if dataset.dataset_name not in dataset_to_samples:
                    dataset_to_samples[dataset.dataset_name] = set(dataset.samples)

        # check which datasets have all their required samples present
        valid_datasets: set[str] = set()
        for dataset_name, required_samples in dataset_to_samples.items():
            if required_samples.issubset(samples_hists.keys()):
                valid_datasets.add(dataset_name)

        # now group only the valid datasets
        grouped_hists: dict[str, hist.Hist] = {}
        for sample_name, sample_hist in samples_hists.items():
            datasets = self.ds_handler.dataset_from_sample(sample_name)

            for dataset in datasets:
                if dataset.dataset_name in valid_datasets:
                    if dataset.dataset_name not in grouped_hists:
                        grouped_hists[dataset.dataset_name] = copy.deepcopy(sample_hist)
                    else:
                        grouped_hists[dataset.dataset_name] += sample_hist

        return grouped_hists

    @staticmethod
    def _get_total_luminosity_from_mc(campaigns: list[str]) -> float:
        total_luminosity = 0.0

        for campaign in campaigns:
            total_luminosity += get_luminosity(campaign=campaign)

        return total_luminosity / 1000.0  # convert from pb^-1 to fb^-1

    @staticmethod
    def _get_total_luminosity_from_data(years: list[int]) -> float:
        total_luminosity = 0.0

        for year in years:
            total_luminosity += get_luminosity(year=year)

        return total_luminosity / 1000.0  # convert from pb^-1 to fb^-1

    def plot(
        self,
        variable: str,
        datasets: list[str] | None = None,
        years: list[int] | None = None,
        campaigns: list[str] | None = None,
        plot_signals: list[str] | None = None,
        plot_config: PlotConfig | None = None,
        variation: str = "nominal",
        save_path: str | None = None,
    ) -> tuple[plt.Figure, plt.Axes, plt.Axes | None]:
        if plot_config is None:
            plot_config = PlotConfig()

        dataset_hists = self._get_dataset_hists(variable, datasets, years, campaigns, variation)

        data_hists, samples_hists, signals_hists = self._merge_requested_hists(dataset_hists, plot_signals=plot_signals)
        grouped_samples_hists = self._group_hists_by_dataset(samples_hists)

        mc_names, mc_hists = list(grouped_samples_hists.keys()), list(grouped_samples_hists.values())

        mc_hists_sums = np.array([h.sum().value for h in mc_hists])  # type: ignore[union-attr]
        sorted_idx = np.argsort(mc_hists_sums)

        mc_names, mc_hists = [mc_names[i] for i in sorted_idx], [mc_hists[i] for i in sorted_idx]

        self._apply_hist_transformations(
            data_hists,
            mc_hists,
            signals_hists,
            hist_range=plot_config.hist_range,
            hist_bins=plot_config.hist_bins,
            hist_edges=plot_config.hist_edges,
        )

        if plot_config.mc_only:
            data_hists.clear()

        if plot_config.data_only:
            mc_names, mc_hists = [], []
            signals_hists.clear()

        has_data = True if "data" in data_hists else False
        has_mc = True if len(mc_hists) > 0 else False
        has_signal = True if len(signals_hists) > 0 else False

        if not has_data and not has_mc and not has_signal:
            raise ValueError("No data, MC, or signal histograms to plot!")

        if not has_mc and has_data and has_signal:
            raise ValueError("Cannot plot data and signal without MC samples!")

        if plot_config.use_atlas_style:
            plt.style.use(hep.style.ATLAS)

        xlabel = plot_config.xlabel if plot_config.xlabel is not None else switch_on_variable(variable).latex_name

        if has_mc:
            mc_labels, mc_colors = [], []
            for name in mc_names:
                label = switch_on_label(name)
                mc_labels.append(label.latex_name)
                mc_colors.append(label.color)

        if has_data and has_mc:
            fig, ax, ax_comparison = plot_data_model_comparison(
                data_hist=data_hists["data"],
                stacked_components=mc_hists,
                stacked_labels=mc_labels,
                stacked_colors=mc_colors,
                xlabel=xlabel,
                ylabel="Events",
                data_uncertainty_type="symmetrical",
            )

            ax_comparison.set_ylabel("Data / Pred.")

            if plot_config.xscale == "log":
                ax.set_xscale("log")

            ax.set_xlabel("")
            ax.xaxis.set_ticklabels([])
            ax.xaxis.set_ticks([])

            ax_comparison.set_ylim(*plot_config.comparison_ylim)

            if plot_config.comparison_hline_space is not None:
                low, high = plot_config.comparison_ylim
                step = plot_config.comparison_hline_space
                start = 1.0 - int((1.0 - low) / step) * step
                for y in np.arange(start, high + step / 2, step):
                    ax_comparison.axhline(y, color="black", linestyle=":", linewidth=0.8, alpha=0.7)

        else:
            ax_comparison = None

        if not has_data and has_mc:
            fig, ax = plot_model(
                stacked_components=mc_hists,
                stacked_labels=mc_labels,
                stacked_colors=mc_colors,
                xlabel=xlabel,
                ylabel="Events",
                model_sum_kwargs={"show": False},
            )

        if has_data and not has_mc:
            fig, ax = plt.subplots()
            hep.histplot(
                data_hists["data"],
                ax=ax,
                color="black",
                label="Data",
                histtype="errorbar",
            )
            ax.set_xlabel(plot_config.xlabel if plot_config.xlabel is not None else "Data")
            ax.set_ylabel("Events")

        if has_signal:
            if not has_mc:
                fig, ax = plt.subplots()

            for signal_name, signal_hist in signals_hists.items():
                signal_label = switch_on_label(signal_name)

                signal_name = signal_label.latex_name
                signal_color = signal_label.color

                plot_hist(
                    signal_hist,
                    ax=ax,
                    color=signal_color,
                    label=signal_name,
                    histtype="step",
                    xlabel=xlabel,
                    ylabel="Events",
                )

        ax.legend(loc="upper right", fontsize=8, ncol=2)

        w, h = plot_config.figsize_inch
        if ax_comparison is None:
            h *= 0.7
        fig.set_size_inches(w, h)

        if plot_config.xscale == "log":
            if ax_comparison is not None:
                ax_comparison.set_xscale("log")
            else:
                ax.set_xscale("log")

        if plot_config.yscale == "log":
            ax.set_yscale("log")

        if plot_config.xlim is not None:
            ax.set_xlim(*plot_config.xlim)

            if ax_comparison is not None:
                ax_comparison.set_xlim(*plot_config.xlim)

        if plot_config.auto_ylim:
            _, ymax = ax.get_ylim()
            if plot_config.yscale == "log":
                ax.set_ylim(0.01, ymax * 10)
            else:
                ax.set_ylim(0, ymax * 1.2)

        if plot_config.ylim is not None:
            ax.set_ylim(*plot_config.ylim)

        if campaigns is not None:
            total_luminosity = self._get_total_luminosity_from_mc(campaigns)
        elif years is not None:
            total_luminosity = self._get_total_luminosity_from_data(years)
        else:
            total_luminosity = None

        if plot_config.atlas_label is not None:
            hep.atlas.label(
                plot_config.atlas_label,
                data=True,
                lumi=f"{total_luminosity:.1f}" if total_luminosity is not None else None,
                com=plot_config.com,
                fontsize=11,
                ax=ax,
            )

        if save_path is not None:
            fig.tight_layout()
            fig.savefig(save_path)

        return fig, ax, ax_comparison

    def multi_plot(
        self,
        plot_configs: dict[str, PlotConfig] | None = None,
        datasets: list[str] | None = None,
        years: list[int] | None = None,
        campaigns: list[str] | None = None,
        plot_signals: list[str] | None = None,
        variation: str = "nominal",
        save_path: str | None = None,
    ) -> None:
        """Plot multiple variables with their respective configurations.

        Parameters
        ----------
        plot_configs : dict[str, PlotConfig] | None, optional
            Dictionary mapping variable names to their PlotConfig.
        datasets : list[str] | None, optional
            List of dataset patterns to include.
        years : list[int] | None, optional
            List of years to include for data.
        campaigns : list[str] | None, optional
            List of campaigns to include for MC.
        plot_signals : list[str] | None, optional
            List of signal names to plot.
        variation : str, default="nominal"
            Systematic variation to plot.
        save_path : str | None, optional
            Path to save PDF file with all plots. If None, plots are not saved.
        """
        if save_path is None:
            raise ValueError("save_path must be provided for multi_plot!")

        if not save_path.endswith(".pdf"):
            raise ValueError("save_path must end with .pdf!")

        if plot_configs is None:
            plot_configs = {}

        default_plot_config = PlotConfig()

        variables = list(plot_configs.keys())

        progress = get_progress()
        progress.start()
        task = progress.add_task("Creating plots", total=len(variables))

        with PdfPages(save_path) as pdf:
            for variable in variables:
                config = plot_configs.get(variable, default_plot_config)

                fig, _, _ = self.plot(
                    variable=variable,
                    datasets=datasets,
                    years=years,
                    campaigns=campaigns,
                    plot_signals=plot_signals,
                    plot_config=config,
                    variation=variation,
                )

                pdf.savefig(fig)
                plt.close(fig)
                progress.advance(task)

        progress.stop()
