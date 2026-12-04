"""Shared Matplotlib settings and method styles for the benchmark figures."""

import os
from math import sqrt

import matplotlib as mpl

from src.methods import METHODS

GOLDEN_RATIO = (1 + sqrt(5)) / 2
TEXT_WIDTH_IN = 170 / 25.4
PANEL_WIDTH_IN = TEXT_WIDTH_IN / 2
FONT_SIZE_PT = 9
DPI = 300
FAMILY_STYLES = {
    "era": ("k", "o"),
    "randomized": ("Blues", "s"),
    "gram": ("tab:orange", "D"),
    "lanczos": ("tab:green", "^"),
    "nystrom": ("Purples", "v"),
}
SHADES = (0.5, 0.7, 0.9)  # colormap positions for power iterations q = 0, 1, 2

mpl.rcParams.update(
    {
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "font.family": "serif",
        "font.size": FONT_SIZE_PT,
        "axes.labelsize": FONT_SIZE_PT,
        "axes.titlesize": FONT_SIZE_PT,
        "legend.fontsize": FONT_SIZE_PT - 1,
        "xtick.labelsize": FONT_SIZE_PT,
        "ytick.labelsize": FONT_SIZE_PT,
        "text.usetex": os.environ.get("BENCHMARK_USETEX") == "1",  # needs latex with cm-super
    }
)


def method_style(name):
    """Return the line style keywords of a method: color by family (and power iterations),
    marker by family, dashed lines with refinement and dotted lines with streaming refinement.
    """  # noqa: D205
    method = METHODS[name]
    color, marker = FAMILY_STYLES[method.family]
    if color in mpl.colormaps:
        color = mpl.colormaps[color](SHADES[method.power_iterations])
    linestyle = ":" if method.streaming else "--" if method.refine else "-"
    return {"color": color, "marker": marker, "linestyle": linestyle, "markerfacecolor": "none"}


def method_label(name):
    return METHODS[name].label


def golden_axes(axis):
    """Set the data area to the golden ratio, excluding decorations."""
    axis.set_box_aspect(1 / GOLDEN_RATIO)


def style_axis(axis):
    axis.grid(which="major", alpha=0.3)
    axis.grid(which="minor", alpha=0.15, linewidth=0.5)
