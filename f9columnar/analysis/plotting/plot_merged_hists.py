from typing import Literal

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.axes_grid1 import Divider, Size
from plothist import plot_data_model_comparison, plot_hist, plot_model
from rich.progress import Progress

from f9columnar.analysis.config.analysis_config import PlotConfig, PlottingConfig
from f9columnar.analysis.merge_hists import MergedHistsBuilder
from f9columnar.analysis.plotting.colors import resolve_color
from f9columnar.analysis.plotting.labels import switch_on_label
from f9columnar.analysis.plotting.variables import switch_on_variable
from f9columnar.analysis.significance import Significance
from f9columnar.analysis.histograms import rebin_axis, rebin_min_stats
from f9columnar.utils.loggers import get_progress

ZMode = Literal["integrated", "per_bin"]


class MergedHistsPlotter:
    def __init__(
        self,
        builder: MergedHistsBuilder,
        labels: dict[str, str] | None = None,
        colors: dict[str, str] | None = None,
    ) -> None:
        """`labels` and `colors` are keyed by the stack, signal and data entries, and win over `switch_on_label`."""
        self.builder = builder
        self.labels = dict(labels or {})
        self.colors = dict(colors or {})

    def _label(self, name: str) -> str:
        """The legend name of an entry: the custom one, else the one of `switch_on_label`."""
        if name in self.labels:
            return self.labels[name]

        return switch_on_label(name).latex_name

    def _color(self, name: str) -> str | None:
        """The colour of an entry: the custom one, else the one of `switch_on_label`, which can be `None`. A custom
        colour can be a name of `get_color`."""
        if name in self.colors:
            return resolve_color(self.colors[name])

        return switch_on_label(name).color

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
    def _compute_significance(
        s: np.ndarray,
        b: np.ndarray,
        mode: ZMode = "per_bin",
    ) -> tuple[float, np.ndarray, int]:
        """Asimov Z curve in one of two modes.

        `mode="integrated"`: forward-cumulative — for each bin `i`, sums
        `s` and `b` over `j >= i` and applies the Log significance formula.
        Returns `(max Z, cumulative Z curve, argmax index)`. The max is
        the optimal single-cut Z.

        `mode="per_bin"`: per-bin local Z — applies the formula to each
        bin's own `(s_i, b_i)`. Returns `(total Z, per-bin Z curve, argmax
        index)` where `total Z = sqrt(sum_i Z_i^2)` is the combined
        significance under the independent-bins assumption.
        """
        if mode not in ("integrated", "per_bin"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'integrated' or 'per_bin'")

        s = np.asarray(s, dtype=float)
        b = np.asarray(b, dtype=float)

        if mode == "integrated":
            z_curve = Significance("Log", "IntegratedSignificance").compute(s, b).values
            b_eff = np.flip(np.cumsum(np.flip(b)))
        else:
            z_curve = Significance("Log", "Significance").compute(s, b).values
            b_eff = b

        argmax_mask = b_eff > 0
        argmax_pool = np.where(argmax_mask, z_curve, -np.inf)
        if not np.any(np.isfinite(argmax_pool)) or np.max(argmax_pool) == -np.inf:
            argmax_pool = z_curve.copy()

        i_star = int(np.argmax(argmax_pool))

        if mode == "integrated":
            return float(z_curve[i_star]), z_curve, i_star

        # per_bin: return the combined significance, not the local max
        z_tot = float(np.sqrt(np.sum(z_curve * z_curve)))
        return z_tot, z_curve, i_star

    @staticmethod
    def _rebin_hist_keep_flow(h: hist.Hist, new_edges: np.ndarray) -> hist.Hist:
        """Rebin a 1D `hist.Hist` to `new_edges` (a subset of its existing
        edges), preserving underflow/overflow content that `rebin_axis`
        otherwise drops.
        """
        axis = h.axes[0]
        new_h = rebin_axis(h, axis.name, new_edges)

        has_under = axis.traits.underflow
        has_over = axis.traits.overflow
        if not (has_under or has_over):
            return new_h

        old_flow = h.view(flow=True)
        new_flow = new_h.view(flow=True)
        is_structured = old_flow.dtype.names is not None

        positions: list[int] = []
        if has_under:
            positions.append(0)
        if has_over:
            positions.append(-1)

        for pos in positions:
            if is_structured:
                for field in old_flow.dtype.names:  # type: ignore[union-attr]
                    new_flow[field][pos] = old_flow[field][pos]
            else:
                new_flow[pos] = old_flow[pos]

        return new_h

    @staticmethod
    def _fold_flow_into_edges(h: hist.Hist, fold_under: bool, fold_over: bool) -> None:
        """Fold under/overflow content into the first/last visible bin in-place."""
        if not hasattr(h, "axes") or len(h.axes) != 1:
            return

        axis = h.axes[0]
        fold_under = fold_under and axis.traits.underflow
        fold_over = fold_over and axis.traits.overflow
        if not (fold_under or fold_over):
            return

        view = h.view(flow=True)
        if len(view) <= 2:
            return

        field_names = view.dtype.names

        def _add(src: int, dst: int) -> None:
            if field_names is None:
                view[dst] += view[src]
                view[src] = 0
            else:
                for field in field_names:
                    view[field][dst] += view[field][src]
                    view[field][src] = 0

        if fold_under:
            _add(0, 1)
        if fold_over:
            _add(-1, -2)

    @staticmethod
    def _format_yields(
        variable: str,
        data_hists: dict[str, hist.Hist],
        mc_names: list[str],
        mc_hists: list[hist.Hist],
        signals_hists: dict[str, hist.Hist],
        plot_config: PlotConfig,
    ) -> str:
        """Aligned text table of per-bin and total yields (value +- error) for
        every MC process, their sum, overlaid signals, and data, at the binning
        that is plotted. With `underflow`/`overflow` kept separate (flags true),
        the flow content gets its own columns, mirroring the plot overlay."""

        def _vals_vars(h: hist.Hist) -> tuple[np.ndarray, np.ndarray]:
            values = np.asarray(h.values(flow=True), dtype=float)
            try:
                variances = np.asarray(h.variances(flow=True), dtype=float)
            except (AttributeError, TypeError):
                variances = np.maximum(values, 0.0)

            return values, variances

        rows: list[tuple[str, np.ndarray, np.ndarray]] = []
        reference_hist: hist.Hist | None = None

        if not plot_config.data_only:
            mc_rows = [(name, *_vals_vars(h)) for name, h in zip(mc_names, mc_hists)]
            rows += mc_rows

            signal_rows = [(name, *_vals_vars(h)) for name, h in signals_hists.items()]
            rows += signal_rows

            # total over all simulated processes (MC stack + overlaid signals)
            process_rows = mc_rows + signal_rows
            if len(process_rows) > 1:
                total_values = np.sum([values for _, values, _ in process_rows], axis=0)
                total_variances = np.sum([variances for _, _, variances in process_rows], axis=0)
                rows.append(("Total MC", total_values, total_variances))

            if len(mc_hists) > 0:
                reference_hist = mc_hists[0]
            elif len(signals_hists) > 0:
                reference_hist = next(iter(signals_hists.values()))

        if not plot_config.mc_only:
            rows += [(name, *_vals_vars(h)) for name, h in data_hists.items()]
            if reference_hist is None and len(data_hists) > 0:
                reference_hist = next(iter(data_hists.values()))

        if reference_hist is None:
            return f"Yields for {variable}: no histograms."

        axis = reference_hist.axes[0]
        edges = np.asarray(axis.edges, dtype=float)

        # flow kept separate (flags true) is plotted outside the axis and gets its own
        # columns, otherwise it was already folded into the edge bins (zeroing the flow)
        show_under = plot_config.underflow and axis.traits.underflow
        show_over = plot_config.overflow and axis.traits.overflow

        # arrays from `values(flow=True)` carry flow entries only where the axis has
        # them, trim the ones that are not shown
        start = 1 if axis.traits.underflow and not show_under else 0
        stop = -1 if axis.traits.overflow and not show_over else None
        rows = [(name, values[start:stop], variances[start:stop]) for name, values, variances in rows]

        # the last bin is closed only when overflow content is actually folded into it
        fold_over = not plot_config.overflow and axis.traits.overflow
        last_bracket = "]" if fold_over else ")"

        bin_labels = [f"[{lo:g}, {hi:g})" for lo, hi in zip(edges[:-2], edges[1:-1])]
        bin_labels.append(f"[{edges[-2]:g}, {edges[-1]:g}{last_bracket}")

        if show_under:
            bin_labels.insert(0, f"(-inf, {edges[0]:g})")
        if show_over:
            bin_labels.append(f"[{edges[-1]:g}, inf)")

        header = ["process"] + bin_labels + ["total"]
        table = [header]
        for name, values, variances in rows:
            errors = np.sqrt(np.maximum(variances, 0.0))
            cells = [f"{v:.4g} +- {e:.4g}" for v, e in zip(values, errors)]
            total = f"{values.sum():.4g} +- {np.sqrt(max(variances.sum(), 0.0)):.4g}"
            table.append([name] + cells + [total])

        widths = [max(len(row[i]) for row in table) for i in range(len(header))]
        lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in table]

        return f"Yields for {variable}:\n\n" + "\n".join(lines)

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
        z_mode: ZMode = "per_bin",
        sb_yscale: str = "log",
        z_yscale: str = "log",
        scale_z: float | None = None,
        neff_threshold: float | None = None,
        sb_threshold: float | None = None,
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

        # fold out-of-range content into the first/last visible bin
        fold_under = not plot_config.underflow
        fold_over = not plot_config.overflow
        if fold_under or fold_over:
            for hists_dict in (data_hists, signals_hists):
                for key in hists_dict:
                    self._fold_flow_into_edges(hists_dict[key], fold_under, fold_over)

            for mc_hist in mc_hists:
                self._fold_flow_into_edges(mc_hist, fold_under, fold_over)

        # minimum-statistics rebinning: N_eff on the summed background and/or
        # a minimum signal+background yield per bin
        if (neff_threshold is not None or sb_threshold is not None) and len(mc_hists) > 0:
            bkg_sum = mc_hists[0].copy()
            for h in mc_hists[1:]:
                bkg_sum += h

            old_edges = np.asarray(bkg_sum.axes[0].edges, dtype=float)
            b_vals = np.asarray(bkg_sum.values(), dtype=float)

            try:
                b_vars = np.asarray(bkg_sum.variances(), dtype=float)
            except (AttributeError, TypeError):
                b_vars = np.maximum(b_vals, 0.0)

            sb_vals = None
            if sb_threshold is not None:
                sb_vals = b_vals.copy()
                for sh in signals_hists.values():
                    sb_vals = sb_vals + np.asarray(sh.values(), dtype=float)

            _, _, new_edges = rebin_min_stats(
                b_vals,
                b_vars,
                old_edges,
                sb_values=sb_vals,
                neff_threshold=neff_threshold,
                sb_threshold=sb_threshold,
            )

            if len(new_edges) != len(old_edges) or not np.allclose(new_edges, old_edges):
                for key in list(data_hists.keys()):
                    data_hists[key] = self._rebin_hist_keep_flow(data_hists[key], new_edges)

                for i in range(len(mc_hists)):
                    mc_hists[i] = self._rebin_hist_keep_flow(mc_hists[i], new_edges)

                for key in list(signals_hists.keys()):
                    signals_hists[key] = self._rebin_hist_keep_flow(signals_hists[key], new_edges)

        if yields:
            yields_str = self._format_yields(variable, data_hists, mc_names, mc_hists, signals_hists, plot_config)
        else:
            yields_str = None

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
                mc_labels.append(self._label(name))

                color = self._color(name)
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
                data_label=self.labels.get("data", "Data"),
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
                label=self.labels.get("data", "Data"),
                histtype="errorbar",
            )
            ax.set_xlabel(plot_config.xlabel if plot_config.xlabel is not None else "Data")
            ax.set_ylabel(ylabel)

        if has_signal:
            signal_colors: dict[str, str] = {}
            for i, signal_name in enumerate(signals_hists.keys()):
                color = self._color(signal_name)
                signal_colors[signal_name] = color if color is not None else f"C{i}"

            if not has_mc:
                fig, ax = plt.subplots()
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)

            for signal_key, signal_hist in signals_hists.items():
                signal_name = self._label(signal_key)
                signal_color = signal_colors[signal_key]

                plot_hist(
                    signal_hist,
                    ax=ax,
                    color=signal_color,
                    label=signal_name,
                    histtype="step",
                )

        # overlay the under/overflow as a separate bin just outside the axis
        ref_hist = mc_hists[0] if has_mc else (data_hists["data"] if has_data else None)
        ref_axis = ref_hist.axes[0] if ref_hist is not None else None

        show_under = plot_config.underflow and ref_axis is not None and ref_axis.traits.underflow
        show_over = plot_config.overflow and ref_axis is not None and ref_axis.traits.overflow

        if ref_axis is not None and (show_under or show_over):
            main_axis_edges = np.asarray(ref_axis.edges, dtype=float)
            main_left_extend = main_axis_edges[1] - main_axis_edges[0]
            main_right_extend = main_axis_edges[-1] - main_axis_edges[-2]
            main_under_x = main_axis_edges[0] - main_left_extend
            main_over_x = main_axis_edges[-1]

            if has_mc:
                cum_under, cum_over = 0.0, 0.0
                for h, color in zip(mc_hists, mc_colors):
                    vals_full = np.asarray(h.values(flow=True), dtype=float)
                    under_val = float(vals_full[0])
                    over_val = float(vals_full[-1])

                    if show_under and under_val != 0.0:
                        ax.bar(
                            main_under_x,
                            under_val,
                            width=main_left_extend,
                            bottom=cum_under,
                            align="edge",
                            color=color,
                            edgecolor="black",
                            linewidth=0.3,
                            zorder=2,
                        )
                    if show_over and over_val != 0.0:
                        ax.bar(
                            main_over_x,
                            over_val,
                            width=main_right_extend,
                            bottom=cum_over,
                            align="edge",
                            color=color,
                            edgecolor="black",
                            linewidth=0.3,
                            zorder=2,
                        )
                    cum_under += under_val
                    cum_over += over_val

            if has_signal:
                for sig_name, sig_hist in signals_hists.items():
                    sig_vals_full = np.asarray(sig_hist.values(flow=True), dtype=float)
                    sig_under = float(sig_vals_full[0])
                    sig_over = float(sig_vals_full[-1])
                    sig_col = signal_colors[sig_name]
                    if show_under and sig_under != 0.0:
                        ax.bar(
                            main_under_x,
                            sig_under,
                            width=main_left_extend,
                            align="edge",
                            facecolor="none",
                            edgecolor=sig_col,
                            linewidth=1.2,
                            zorder=3,
                        )
                    if show_over and sig_over != 0.0:
                        ax.bar(
                            main_over_x,
                            sig_over,
                            width=main_right_extend,
                            align="edge",
                            facecolor="none",
                            edgecolor=sig_col,
                            linewidth=1.2,
                            zorder=3,
                        )

            if has_data:
                data_hist = data_hists["data"]
                data_vals_full = np.asarray(data_hist.values(flow=True), dtype=float)
                try:
                    data_var_full = np.asarray(data_hist.variances(flow=True), dtype=float)
                except (AttributeError, TypeError):
                    data_var_full = np.maximum(data_vals_full, 0.0)

                flow_specs: list[tuple[int, float, float]] = []
                if show_under:
                    flow_specs.append((0, main_under_x, main_left_extend))
                if show_over:
                    flow_specs.append((-1, main_over_x, main_right_extend))

                for flow_idx, x_left, x_width in flow_specs:
                    val = float(data_vals_full[flow_idx])
                    if val == 0.0:
                        continue
                    ax.errorbar(
                        x_left + x_width / 2.0,
                        val,
                        yerr=float(np.sqrt(max(data_var_full[flow_idx], 0.0))),
                        fmt="o",
                        color="black",
                        markersize=3,
                        capsize=0,
                        zorder=4,
                    )

            # extend the main panel so the visible flow-bin overlays stay in view, only on
            # the sides actually drawn (user-supplied `plot_config.xlim` below still wins)
            left_xlim = main_under_x if show_under else main_axis_edges[0]
            right_xlim = (main_over_x + main_right_extend) if show_over else main_axis_edges[-1]
            ax.set_xlim(left_xlim, right_xlim)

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

            edges = np.asarray(bkg_sum.axes[0].edges, dtype=float)

            # include flow bins so out-of-range events contribute to the integrated Z and
            # are visible in the lower S/B and Z_bin panels
            bkg_values_full = np.asarray(bkg_sum.values(flow=True), dtype=float)
            left_extend = edges[1] - edges[0]
            right_extend = edges[-1] - edges[-2]
            edges_full = np.concatenate([[edges[0] - left_extend], edges, [edges[-1] + right_extend]])

            # per-bin variance (sum of w^2) when the histogram uses Weight storage,
            # falls back to Poisson (variance = yield) when only counts are stored
            try:
                bkg_var_full = np.asarray(bkg_sum.variances(flow=True), dtype=float)
            except Exception:
                bkg_var_full = np.maximum(bkg_values_full, 0.0)

            main_label_size = ax.yaxis.label.get_size()
            main_tick_size: float | str

            if len(ax.xaxis.get_ticklabels()) > 0:
                main_tick_size = ax.xaxis.get_ticklabels()[0].get_size()
            else:
                main_tick_size = plt.rcParams["xtick.labelsize"]

            significance_lines: list[str] = []
            for signal_name, signal_hist in signals_hists.items():
                s_values_full = np.asarray(signal_hist.values(flow=True), dtype=float)
                z, _, i_star = self._compute_significance(s_values_full, bkg_values_full, mode=z_mode)

                # per-bin variance for the signal hist, same fallback as background
                try:
                    s_var_full = np.asarray(signal_hist.variances(flow=True), dtype=float)
                except (AttributeError, TypeError):
                    s_var_full = np.maximum(s_values_full, 0.0)

                # delta-method uncertainty on Z. For "integrated" mode Z is the max of
                # the cumulative curve at i_star, so S, B and their sumw^2 are cumulated
                # from that bin onward. For "per_bin" mode Z is sqrt(sum_i Z_i^2), so
                # Var(Z^2) = sum_i Var(Z_i^2) (independent-bins assumption).
                if z <= 0.0:
                    z_unc = 0.0
                elif z_mode == "integrated":
                    s_cum = float(np.sum(s_values_full[i_star:]))
                    b_cum = float(np.sum(bkg_values_full[i_star:]))
                    sv_cum = float(np.sum(np.maximum(s_var_full[i_star:], 0.0)))
                    bv_cum = float(np.sum(np.maximum(bkg_var_full[i_star:], 0.0)))

                    if b_cum > 0.0:
                        ratio_c = s_cum / b_cum
                        log1p_c = np.log1p(ratio_c)
                        d_ds = 2.0 * log1p_c
                        d_db = 2.0 * (log1p_c - ratio_c)
                        z2_var = d_ds * d_ds * sv_cum + d_db * d_db * bv_cum
                        z_unc = float(np.sqrt(max(z2_var, 0.0)) / (2.0 * z))
                    else:
                        z_unc = 0.0
                else:
                    mask = bkg_values_full > 0
                    safe_b = np.where(mask, bkg_values_full, 1.0)
                    ratio_pb = np.where(mask, s_values_full / safe_b, 0.0)
                    log1p_pb = np.log1p(ratio_pb)
                    d_ds = 2.0 * log1p_pb
                    d_db = 2.0 * (log1p_pb - ratio_pb)
                    sv = np.maximum(s_var_full, 0.0)
                    bv = np.maximum(bkg_var_full, 0.0)
                    z2_var_per_bin = d_ds * d_ds * sv + d_db * d_db * bv
                    z2_var = float(np.sum(np.where(mask, z2_var_per_bin, 0.0)))
                    z_unc = float(np.sqrt(max(z2_var, 0.0)) / (2.0 * z))

                if scale_z is None:
                    scale = 1.0
                else:
                    scale = scale_z

                z_disp = z / scale
                z_unc_disp = z_unc / scale

                s_label = self._label(signal_name)
                significance_lines.append(rf"Z({s_label}) = {z_disp:.3f} $\pm$ {z_unc_disp:.3f}")

                if z <= 0.0:
                    significance_lines.append(rf"$\mu_{{95}}$({s_label}) $\approx \infty$")
                else:
                    mu_95 = scale * 2.0 / z
                    mu_95_unc = mu_95 * (z_unc / z) if z > 0.0 else 0.0
                    significance_lines.append(rf"$\mu_{{95}}$({s_label}) $\approx$ {mu_95:.3f} $\pm$ {mu_95_unc:.3f}")

            def _plot_signal_ratios(panel_ax: plt.Axes, ylabel_text: str, use_asimov_bin: bool) -> None:
                safe_b = np.where(bkg_values_full > 0, bkg_values_full, np.nan)
                for signal_name, signal_hist in signals_hists.items():
                    s_values_full = np.asarray(signal_hist.values(flow=True), dtype=float)

                    if use_asimov_bin:
                        _, ratio, _ = self._compute_significance(s_values_full, bkg_values_full, mode=z_mode)
                    else:
                        ratio = s_values_full / safe_b

                    ratio = np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)

                    panel_ax.stairs(
                        ratio,
                        edges_full,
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
                z_panel_label = r"Asimov $Z_{\mathrm{int}}$" if z_mode == "integrated" else r"Asimov $Z_{\mathrm{bin}}$"
                _plot_signal_ratios(ax_ssqrtb, z_panel_label, use_asimov_bin=True)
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
        z_mode: ZMode = "per_bin",
        sb_yscale: str = "log",
        z_yscale: str = "log",
        scale_z: float | None = None,
        neff_threshold: float | None = None,
        sb_threshold: float | None = None,
        save_path: str | None = None,
        progress: Progress | None = None,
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
        z_mode : {"per_bin", "integrated"}, default="per_bin"
            Asimov Z mode. "per_bin" reports sqrt(sum_i Z_i^2) over local per-bin
            Z, "integrated" reports the max of the forward-cumulative Z curve.
        sb_yscale : str, default="log"
            y-axis scale of the S/B panel.
        z_yscale : str, default="log"
            y-axis scale of the Asimov Z panel.
        scale_z : float | None, optional
            If not None, divide the displayed Z (and scale mu_95 accordingly) by
            this factor, e.g. to rescale to a different integrated luminosity.
        neff_threshold : float | None, default=None
            If not None, rebin histograms so every bin of the summed background
            has N_eff = (sum w)^2 / sum w^2 >= this threshold, to mitigate
            issues with low-stat bins.
        sb_threshold : float | None, default=None
            If not None, rebin histograms so every bin has a summed
            signal+background yield >= this threshold (e.g. 2 events/bin). When
            combined with neff_threshold, bins are merged until both hold.
        save_path : str | None, optional
            Path to save PDF file with all plots. If None, plots are not saved.
        progress : Progress | None, optional
            A running progress display of the caller. The bar of the plots goes below its bars and is removed
            at the end. If None, the plots get their own progress display.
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

        own_progress = progress is None
        if progress is None:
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
                        z_mode=z_mode,
                        sb_yscale=sb_yscale,
                        z_yscale=z_yscale,
                        scale_z=scale_z,
                        neff_threshold=neff_threshold,
                        sb_threshold=sb_threshold,
                    )

                    pdf.savefig(fig)
                    plt.close(fig)

                    if yields_str is not None:
                        multi_yields_str += f"config: {config}\n\n"
                        multi_yields_str += yields_str + "\n\n"

                progress.advance(task)

        if own_progress:
            progress.stop()
        else:
            progress.remove_task(task)

        # blocks are joined with "\n\n" separators, leave exactly one final newline
        return multi_yields_str.rstrip("\n") + "\n" if multi_yields_str else multi_yields_str
