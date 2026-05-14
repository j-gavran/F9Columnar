import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.axes_grid1 import Divider, Size
from plothist import plot_data_model_comparison, plot_hist, plot_model

from f9columnar.analysis.config.analysis_config import PlotConfig, PlottingConfig
from f9columnar.analysis.merge_hists import MergedHistsBuilder
from f9columnar.analysis.plotting.labels import switch_on_label
from f9columnar.analysis.plotting.variables import switch_on_variable
from f9columnar.utils.loggers import get_progress


class MergedHistsPlotter:
    def __init__(self, builder: MergedHistsBuilder) -> None:
        self.builder = builder

    @staticmethod
    def _fix_main_panel_size(
        fig: plt.Figure,
        ax: plt.Axes,
        lower_axes: list[plt.Axes] | None = None,
        main_size_inch: tuple[float, float] = (4.4, 3.2),
        lower_panel_height_inch: float = 0.8,
        panel_gap_inch: float = 0.3,
        margins_inch: tuple[float, float, float, float] = (1.1, 0.5, 0.5, 0.8),
    ) -> None:
        """Enforce fixed absolute inch sizes for the main panel and any lower panels."""
        lower_axes = lower_axes or []
        main_w, main_h = main_size_inch
        left, right, top, bottom = margins_inch
        n_lower = len(lower_axes)
        n_gaps = n_lower

        fig_w = left + main_w + right
        fig_h = bottom + lower_panel_height_inch * n_lower + panel_gap_inch * n_gaps + main_h + top
        fig.set_size_inches(fig_w, fig_h)

        v_sizes = [Size.Fixed(bottom)]
        for _ in range(n_lower):
            v_sizes += [Size.Fixed(lower_panel_height_inch), Size.Fixed(panel_gap_inch)]

        v_sizes += [Size.Fixed(main_h), Size.Fixed(top)]
        h_sizes = [Size.Fixed(left), Size.Fixed(main_w), Size.Fixed(right)]

        divider = Divider(fig, (0, 0, 1, 1), h_sizes, v_sizes, aspect=False)

        for i, lax in enumerate(lower_axes):
            ax_ny = 1 + 2 * (n_lower - 1 - i)
            lax.set_axes_locator(divider.new_locator(nx=1, ny=ax_ny))

        ax.set_axes_locator(divider.new_locator(nx=1, ny=1 + 2 * n_lower))

    @staticmethod
    def _compute_significance(s: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
        """Asimov significance with integrated and per-bin outputs.

        Computes per-bin

            Z_bin = sqrt(2 * ((s+b) * ln(1 + s/b) - s))

        for bins with `s > 0` and `b > 0`, and 0 otherwise.

        Also returns the integrated significance

            Z = sqrt(sum(Z_bin^2)).

        Only bins with `s > 0` and `b > 0` contribute. Falls back gracefully if all bins are empty.

        """
        s = np.asarray(s, dtype=float)
        b = np.asarray(b, dtype=float)

        mask = (s > 0) & (b > 0)
        if not np.any(mask):
            return 0.0, np.zeros_like(s, dtype=float)

        s_m, b_m = s[mask], b[mask]
        terms = 2.0 * ((s_m + b_m) * np.log1p(s_m / b_m) - s_m)

        per_bin = np.zeros_like(s, dtype=float)
        per_bin[mask] = np.sqrt(np.clip(terms, 0.0, None))

        return float(np.sqrt(np.sum(np.clip(terms, 0.0, None)))), per_bin

    def plot(
        self,
        variable: str,
        datasets: list[str] | None = None,
        years: list[int] | None = None,
        campaigns: list[str] | None = None,
        plot_signals: list[str] | None = None,
        plot_config: PlotConfig | None = None,
        variation: str = "nominal",
        yields: bool = False,
        plot_sb: bool = False,
        plot_z: bool = False,
        sb_yscale: str = "log",
        z_yscale: str = "log",
        scale_z: float | None = None,
        save_path: str | None = None,
    ) -> tuple[plt.Figure, plt.Axes, plt.Axes | None, str | None]:
        if plot_config is None:
            plot_config = PlotConfig()

        dataset_hists = self.builder.get_dataset_hists(
            variable, datasets, years, campaigns, variation, group_key=plot_config.group_key
        )

        data_hists, samples_hists, signals_hists = self.builder.merge_requested_hists(
            dataset_hists, plot_signals=plot_signals
        )
        grouped_samples_hists = self.builder.group_hists_by_dataset(samples_hists)

        mc_names, mc_hists = list(grouped_samples_hists.keys()), list(grouped_samples_hists.values())

        mc_hists_sums = np.array([h.sum().value for h in mc_hists])  # type: ignore[attr-defined]
        sorted_idx = np.argsort(mc_hists_sums)

        mc_names, mc_hists = [mc_names[i] for i in sorted_idx], [mc_hists[i] for i in sorted_idx]

        if yields:
            yields_str = "Yields:\n\n"

            if not plot_config.mc_only:
                for h_name, h_obj in data_hists.items():
                    yields_str += f"{h_name}: \n"
                    yields_str += f"Variable: {h_obj.name}\n"
                    yields_str += f"Events: {h_obj.sum().value:.6f}\n"  # type: ignore[attr-defined]
                    yields_str += h_obj.__str__() + "\n\n"

            if not plot_config.data_only:
                for h_name, h_obj in zip(mc_names, mc_hists):
                    yields_str += f"{h_name}: \n"
                    yields_str += f"Variable: {h_obj.name}\n"
                    yields_str += f"Events: {h_obj.sum().value:.6f}\n"  # type: ignore[attr-defined]
                    yields_str += h_obj.__str__() + "\n\n"
        else:
            yields_str = None

        self.builder.apply_hist_transformations(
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
        ylabel = plot_config.ylabel if plot_config.ylabel is not None else "Events"

        if has_mc:
            mc_labels: list[str] = []
            mc_colors: list[str] = []
            for name in mc_names:
                label = switch_on_label(name)
                mc_labels.append(label.latex_name)

                color = label.color
                if color is None:
                    color = "C" + str(len(mc_colors))
                mc_colors.append(color)

        if has_data and has_mc:
            fig, ax, ax_comparison = plot_data_model_comparison(
                data_hist=data_hists["data"],
                stacked_components=mc_hists,
                stacked_labels=mc_labels,
                stacked_colors=mc_colors,
                xlabel=xlabel,
                ylabel=ylabel,
                data_uncertainty_type="symmetrical",
            )

            ax_comparison.set_ylabel("Data / Pred.", fontsize=ax.yaxis.label.get_size() * 0.8)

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
                ylabel=ylabel,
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
            ax.set_ylabel(ylabel)

        if has_signal:
            signal_colors: dict[str, str] = {}
            for i, signal_name in enumerate(signals_hists.keys()):
                color = switch_on_label(signal_name).color
                signal_colors[signal_name] = color if color is not None else f"C{i}"

            if not has_mc:
                fig, ax = plt.subplots()
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)

            for signal_key, signal_hist in signals_hists.items():
                signal_label = switch_on_label(signal_key)

                signal_name = signal_label.latex_name
                signal_color = signal_colors[signal_key]

                plot_hist(
                    signal_hist,
                    ax=ax,
                    color=signal_color,
                    label=signal_name,
                    histtype="step",
                )

        legend_fontsize = float(ax.yaxis.label.get_size()) * 0.39
        ax.legend(loc="upper right", ncol=2, fontsize=legend_fontsize)

        lower_axes: list[plt.Axes] = []
        if ax_comparison is not None:
            lower_axes.append(ax_comparison)

        # additional lower panels for signal vs. background diagnostics
        show_sb = plot_sb and plot_config.mc_only and has_mc and has_signal
        show_z = plot_z and plot_config.mc_only and has_mc and has_signal

        # meaningful in the mc-only case where a signal is overlaid on top of the MC stack.
        if show_sb or show_z:
            bkg_sum = mc_hists[0].copy()
            for h in mc_hists[1:]:
                bkg_sum += h

            bkg_values = np.asarray(bkg_sum.values(), dtype=float)
            edges = np.asarray(bkg_sum.axes[0].edges, dtype=float)

            # per-bin variance (sum of w^2) when the histogram uses Weight storage,
            # falls back to Poisson (variance = yield) when only counts are stored
            try:
                bkg_var = np.asarray(bkg_sum.variances(), dtype=float)
            except Exception:
                bkg_var = np.maximum(bkg_values, 0.0)

            main_label_size = ax.yaxis.label.get_size()
            main_tick_size: float | str

            if len(ax.xaxis.get_ticklabels()) > 0:
                main_tick_size = ax.xaxis.get_ticklabels()[0].get_size()
            else:
                main_tick_size = plt.rcParams["xtick.labelsize"]

            significance_lines: list[str] = []
            for signal_name, signal_hist in signals_hists.items():
                s_values = np.asarray(signal_hist.values(), dtype=float)
                z, _ = self._compute_significance(s_values, bkg_values)

                # per-bin variance for the signal hist, same fallback as background
                try:
                    s_var = np.asarray(signal_hist.variances(), dtype=float)
                except (AttributeError, TypeError):
                    s_var = np.maximum(s_values, 0.0)

                # delta-method uncertainty on Z. With Z^2 = sum_i 2*((s+b)ln(1+s/b) - s),
                # per-bin partials are dZ^2/ds = 2 ln(1+s/b), dZ^2/db = 2 (ln(1+s/b) - s/b),
                # so sigma(Z^2)^2 = sum_i ((dZ^2/ds)^2 sigma_s^2 + (dZ^2/db)^2 sigma_b^2)
                # and sigma(Z) = sigma(Z^2) / (2 Z) for Z > 0
                mask = (s_values > 0) & (bkg_values > 0)
                if not np.any(mask) or z <= 0.0:
                    z_unc = 0.0
                else:
                    s_m = s_values[mask]
                    b_m = bkg_values[mask]
                    sv_m = np.maximum(s_var[mask], 0.0)
                    bv_m = np.maximum(bkg_var[mask], 0.0)

                    ratio_m = s_m / b_m
                    log1p_m = np.log1p(ratio_m)
                    d_ds = 2.0 * log1p_m
                    d_db = 2.0 * (log1p_m - ratio_m)

                    z2_var = float(np.sum(d_ds**2 * sv_m + d_db**2 * bv_m))
                    z_unc = float(np.sqrt(max(z2_var, 0.0)) / (2.0 * z))

                if scale_z is None:
                    scale = 1.0
                else:
                    scale = scale_z

                z_disp = z / scale
                z_unc_disp = z_unc / scale

                s_label = switch_on_label(signal_name).latex_name
                significance_lines.append(rf"Z({s_label}) = {z_disp:.3f} $\pm$ {z_unc_disp:.3f}")

                if z <= 0.0:
                    significance_lines.append(rf"$\mu_{{95}}$({s_label}) $\approx \infty$")
                else:
                    mu_95 = scale * 2.0 / z
                    mu_95_unc = mu_95 * (z_unc / z) if z > 0.0 else 0.0
                    significance_lines.append(rf"$\mu_{{95}}$({s_label}) $\approx$ {mu_95:.3f} $\pm$ {mu_95_unc:.3f}")

            def _plot_signal_ratios(panel_ax: plt.Axes, ylabel_text: str, use_asimov_bin: bool) -> None:
                safe_b = np.where(bkg_values > 0, bkg_values, np.nan)
                for signal_name, signal_hist in signals_hists.items():
                    s_values = np.asarray(signal_hist.values(), dtype=float)

                    if use_asimov_bin:
                        _, ratio = self._compute_significance(s_values, bkg_values)
                    else:
                        ratio = s_values / safe_b

                    ratio = np.where(bkg_values >= 1e-3, ratio, np.nan)
                    ratio = np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)

                    panel_ax.stairs(
                        ratio,
                        edges,
                        color=signal_colors[signal_name],
                        linewidth=1.2,
                    )
                panel_ax.set_ylabel(ylabel_text, fontsize=main_label_size * 0.8)
                panel_ax.tick_params(axis="both", labelsize=main_tick_size)
                panel_ax.axhline(0.0, color="black", linestyle=":", linewidth=0.6, alpha=0.6)

            # insert new panels directly below the main panel
            # lower_axes is ordered top-to-bottom (matches _fix_main_panel_size contract)
            if show_sb:
                ax_sb = fig.add_axes((0, 0, 1, 1))
                _plot_signal_ratios(ax_sb, "S / B", use_asimov_bin=False)
                if sb_yscale == "log":
                    ax_sb.set_yscale("log")
                lower_axes.insert(0, ax_sb)

            if show_z:
                ax_ssqrtb = fig.add_axes((0, 0, 1, 1))
                _plot_signal_ratios(ax_ssqrtb, r"Asimov $Z_{\mathrm{bin}}$", use_asimov_bin=True)
                if z_yscale == "log":
                    ax_ssqrtb.set_yscale("log")
                if significance_lines:
                    ax_ssqrtb.text(
                        0.03,
                        0.95,
                        "\n".join(significance_lines),
                        transform=ax_ssqrtb.transAxes,
                        ha="left",
                        va="top",
                        fontsize=main_label_size * 0.5,
                    )
                # the bottom-most panel keeps the x-label.
                lower_axes.insert(1 if show_sb else 0, ax_ssqrtb)

            # only the bottom-most panel shows the x-label
            # all panels above it (including the main panel) should have their x ticks/labels hidden
            axes_top_to_bottom = [ax, *lower_axes]
            for upper_ax in axes_top_to_bottom[:-1]:
                upper_ax.set_xlabel("")
                upper_ax.xaxis.set_ticklabels([])

            axes_top_to_bottom[-1].set_xlabel(xlabel)

        self._fix_main_panel_size(fig, ax, lower_axes)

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

        main_xlim = ax.get_xlim()
        for la in lower_axes:
            la.set_xlim(*main_xlim)

        if plot_config.auto_ylim:
            _, ymax = ax.get_ylim()
            if plot_config.yscale == "log":
                ax.set_ylim(0.01, ymax * 100)
            else:
                ax.set_ylim(0, ymax * 1.2)

        if plot_config.ylim is not None:
            ax.set_ylim(*plot_config.ylim)

        if campaigns is not None:
            total_luminosity = self.builder.get_total_luminosity_from_mc(campaigns)
        elif years is not None:
            total_luminosity = self.builder.get_total_luminosity_from_data(years)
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

        if plot_config.title is not None:
            title_loc = plot_config.title_loc if plot_config.title_loc is not None else "center"
            ax.set_title(plot_config.title, loc=title_loc, fontsize=16)

        if save_path is not None:
            fig.tight_layout()
            fig.savefig(save_path)

        return fig, ax, ax_comparison, yields_str

    def multi_plot(
        self,
        plot_configs: dict[str, list[PlotConfig]] | PlottingConfig | None = None,
        datasets: list[str] | None = None,
        years: list[int] | None = None,
        campaigns: list[str] | None = None,
        plot_signals: list[str] | None = None,
        variation: str = "nominal",
        yields: bool = False,
        plot_sb: bool = True,
        plot_z: bool = True,
        sb_yscale: str = "log",
        z_yscale: str = "log",
        scale_z: float | None = None,
        save_path: str | None = None,
    ) -> str:
        """Plot multiple variables with their respective configurations.

        Parameters
        ----------
        plot_configs : dict[str, list[PlotConfig]] | None, optional
            Dictionary mapping variable names to a list of PlotConfigs.
            Each PlotConfig produces one page in the PDF.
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
        yields : bool, default=False
            Whether to include yield information in the output string.
        plot_sb : bool, default=True
            Whether to include the S/B ratio panel.
        plot_z : bool, default=True
            Whether to include the Asimov Z significance panel.
        save_path : str | None, optional
            Path to save PDF file with all plots. If None, plots are not saved.
        """
        if save_path is None:
            raise ValueError("save_path must be provided for multi_plot!")

        if not save_path.endswith(".pdf"):
            raise ValueError("save_path must end with .pdf!")

        if plot_configs is None:
            plot_configs = {}

        if isinstance(plot_configs, PlottingConfig):
            plot_configs = plot_configs.plotting_config

        default_plot_config = PlotConfig()

        variables = list(plot_configs.keys())

        if len(variables) == 0:
            raise ValueError("No variables defined in plotting config to plot!")

        progress = get_progress()
        progress.start()
        task = progress.add_task("Creating plots", total=len(variables))

        multi_yields_str = ""

        with PdfPages(save_path) as pdf:
            for variable in variables:
                configs = plot_configs.get(variable, [default_plot_config])

                for config in configs:
                    fig, _, _, yields_str = self.plot(
                        variable=variable,
                        datasets=datasets,
                        years=years,
                        campaigns=campaigns,
                        plot_signals=plot_signals,
                        plot_config=config,
                        variation=variation,
                        yields=yields,
                        plot_sb=plot_sb,
                        plot_z=plot_z,
                        sb_yscale=sb_yscale,
                        z_yscale=z_yscale,
                        scale_z=scale_z,
                    )

                    pdf.savefig(fig)
                    plt.close(fig)

                    if yields_str is not None:
                        multi_yields_str += f"config: {config}\n\n"
                        multi_yields_str += yields_str + "\n\n"

                progress.advance(task)

        progress.stop()

        return multi_yields_str
