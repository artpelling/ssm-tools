"""Plot run time, peak memory, impulse response error and singular value errors of the runs."""

import csv
from argparse import ArgumentParser
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from src.methods import METHODS
from src.plotting import PANEL_WIDTH_IN, TEXT_WIDTH_IN, golden_axes, method_label, method_style, style_axis
from src.utils import OK, PRESETS, OutputPaths

FIGURES = {
    "runtime": ("Run time (setup + reduce) in s", lambda r: r["setup_s"] + r["reduce_s"]),
    "memory": ("Peak memory in GB", lambda r: r["peak_rss_gb"]),
    "ir-error": ("Relative impulse response error", lambda r: r["ir_error"]),
}
NCOLS = 2


def read_summary(path):
    """Read the summary table, converting numbers."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key, value in r.items():
            if key in ("case", "dataset", "scenario", "method", "status", "reference"):
                continue
            r[key] = float(value) if value not in ("", "None") else np.nan
    return rows


def panels(cases):
    """Create a grid of axes, one per case."""
    nrows = ceil(len(cases) / NCOLS)
    ncols = min(NCOLS, len(cases))
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(TEXT_WIDTH_IN, nrows * PANEL_WIDTH_IN / 1.2 + 0.8),
        layout="constrained",
        squeeze=False,
    )
    if len(cases) == 1:
        figure.set_size_inches(TEXT_WIDTH_IN * 0.8, PANEL_WIDTH_IN)
    for axis in axes.flat[len(cases) :]:
        axis.set_visible(False)
    for axis, case in zip(axes.flat, cases, strict=False):
        golden_axes(axis)
        style_axis(axis)
        axis.set_title(case.replace("_", " "))
    return figure, axes.flat


def legend(figure, methods, n_panels):
    handles = [Line2D([], [], label=method_label(m), **method_style(m)) for m in methods]
    if n_panels == 1:
        figure.legend(handles=handles, loc="outside right center", frameon=False)
    else:
        figure.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)


def plot_metric(rows, ylabel, value, budget=None):
    """Plot a metric of the successful runs against the order, one panel per case."""
    cases = list(dict.fromkeys(r["case"] for r in rows))
    methods = [m for m in METHODS if any(r["method"] == m for r in rows)]
    figure, axes = panels(cases)
    for axis, case in zip(axes, cases, strict=False):
        values = []
        for method in methods:
            ok = [r for r in rows if r["case"] == case and r["method"] == method and r["status"] == OK]
            if ok:
                values += [value(r) for r in ok]
                axis.plot([r["order"] for r in ok], values[-len(ok) :], **method_style(method))
            failed = [r for r in rows if r["case"] == case and r["method"] == method and r["status"] != OK]
            for r in failed:  # mark the first failed order at the top of the axis
                axis.plot(
                    r["order"],
                    1,
                    transform=axis.get_xaxis_transform(),
                    clip_on=False,
                    marker="x",
                    color=method_style(method)["color"],
                )
        if budget is not None and values and np.nanmax(values) > budget / 10:
            axis.axhline(budget, color="tab:red", linewidth=0.8)
        orders = sorted({r["order"] for r in rows if r["case"] == case})
        axis.set(xscale="log", yscale="log", xlabel="Reduced order", ylabel=ylabel)
        axis.set_xticks(orders, [f"{o:g}" for o in orders])
        axis.minorticks_off()
    legend(figure, methods, len(cases))
    return figure


def plot_sv_errors(rows, sv_errors):
    """Plot relative singular value errors w.r.t. the reference, one panel per case."""
    cases = [c for c in dict.fromkeys(r["case"] for r in rows) if f"{c}__reference" in sv_errors]
    methods = [m for m in METHODS if any(f"{c}__{m}" in sv_errors for c in cases)]
    figure, axes = panels(cases)
    for axis, case in zip(axes, cases, strict=False):
        reference = str(sv_errors[f"{case}__reference"])
        for method in methods:
            key = f"{case}__{method}"
            if key not in sv_errors or reference.startswith(method + " "):
                continue
            errors = np.maximum(sv_errors[key], np.finfo(float).eps / 2)
            style = method_style(method) | {"marker": None}
            axis.plot(np.arange(1, len(errors) + 1), errors, **style)
        axis.set(
            xscale="log",
            yscale="log",
            xlabel="Index $i$",
            ylabel=r"$|\sigma_i - \sigma_i^{\mathrm{ref}}| / \sigma_i^{\mathrm{ref}}$",
        )
        axis.set_title(f"{case}\nreference: {reference}")
    legend(figure, methods, len(cases))
    return figure


def main():
    parser = ArgumentParser(description="Plot the ERA benchmark results.")
    parser.add_argument("--preset", choices=PRESETS, default="sanity", help="results to plot")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    paths = OutputPaths(args.preset)
    rows = read_summary(paths.summary)
    paths.figures.mkdir(parents=True, exist_ok=True)
    figures = {}
    budgets = [r["memory_budget_gb"] for r in rows if np.isfinite(r["memory_budget_gb"])]
    budget = max(budgets) if budgets else None
    for name, (ylabel, value) in FIGURES.items():
        figures[name] = plot_metric(rows, ylabel, value, budget if name == "memory" else None)
    with np.load(paths.sv_errors) as sv_errors:
        figures["sv-error"] = plot_sv_errors(rows, dict(sv_errors))
    for name, figure in figures.items():
        figure.savefig(paths.figures / f"{name}.pdf")
    if not args.no_show:
        plt.show()
    for figure in figures.values():
        plt.close(figure)


if __name__ == "__main__":
    main()
