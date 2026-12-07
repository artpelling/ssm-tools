"""Live overview of a (running) benchmark sweep: a multi-page PDF read directly from the run files.

Page 1 shows the status of all configurations, then one page per case shows reduce time, peak
memory, impulse response error, singular value error, spectral radius and phase times against
the order. Missing, failed and partial results are tolerated, so this can be run at any time
during the sweep (e.g. after `make sync`). Planned configurations are read from `plan.log` (the
output of `make plan`) in the output root of the preset, if it exists.
"""

import re
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.methods import METHODS
from src.plotting import method_label, method_style, style_axis
from src.summary import PHASES, reference, sv_error
from src.utils import FAILED, GB, OK, OUTPUT_ROOTS, PRESETS, OutputPaths, read_json

STATUS_COLORS = {
    "ok": "tab:green",
    "oom": "tab:red",
    "timeout": "tab:orange",
    "killed": "tab:purple",
    "error": "tab:brown",
    "running": "tab:blue",
    "pending": "0.8",
    "skipped": "0.95",
}
PAGE_SIZE = (11.69, 8.27)  # A4 landscape
PLAN_LINE = re.compile(r"^(\S+)\s+(\S+)\s+(\d+)\s+([\d.]+)\s+(\S+)\s+(\S+)")


def load_results(runs_dir):
    """Return the run results and the configurations that are running (log without result)."""
    runs, running = [], set()
    for path in sorted(Path(runs_dir).glob("*/*/order-*.json")):
        try:
            run = read_json(path)
            run["order"] = int(run["order"])
            runs.append(run)
        except (OSError, ValueError, KeyError) as error:
            print(f"skipping {path}: {error}")
    done = {(r["case"], r["method"], r["order"]) for r in runs}
    for path in Path(runs_dir).glob("*/*/order-*.log"):
        key = (path.parent.parent.name, path.parent.name, int(path.stem.removeprefix("order-")))
        if key not in done:
            running.add(key)
    return runs, running


def load_plan(path):
    """Return {(case, method, order): (status, predicted GB, predicted s)} of `make plan`."""
    plan = {}
    if not path.exists():
        return plan
    for line in path.read_text(errors="replace").splitlines():
        match = PLAN_LINE.match(line)
        if match is None or match[1] == "case":
            continue
        case, method, order, memory, seconds, status = match.groups()
        try:
            plan[case, method, int(order)] = (
                "skipped" if status == "skipped" else "pending",
                float(memory),
                float(seconds),
            )
        except ValueError:
            continue
    return plan


def status_table(runs, running, plan):
    """Return {(case, method, order): status} of all known configurations.

    Planned configurations without a result are `pending` (or `running` if their log exists),
    and `skipped` if the plan skips them or a smaller order of the method failed.
    """
    status = {key: value[0] for key, value in plan.items()}
    status.update({key: "running" for key in running})
    status.update({(r["case"], r["method"], r["order"]): r["status"] for r in runs})
    for (case, method, order), value in list(status.items()):
        if value == "pending":
            smaller = [s for (c, m, o), s in status.items() if (c, m) == (case, method) and o < order]
            if any(s in FAILED for s in smaller):
                status[case, method, order] = "skipped"
    return status


def ordered_methods(names):
    return [m for m in METHODS if m in names] + sorted(set(names) - set(METHODS))


def progress(status):
    counts = Counter(status.values())
    failed = sum(counts[s] for s in FAILED)
    planned = len(status) - counts["skipped"]
    return (
        f"{counts['ok']} finished, {failed} failed, {counts['running']} running, "
        f"{counts['pending']} pending / {planned} planned ({counts['skipped']} skipped)"
    )


def plot_status(axis, case, status):
    """Draw the method x order status grid of a case."""
    keys = [key for key in status if key[0] == case]
    methods = ordered_methods({m for _, m, _ in keys})
    orders = sorted({o for _, _, o in keys})
    names = list(STATUS_COLORS)
    grid = np.full((len(methods), len(orders)), np.nan)
    for _, method, order in keys:
        grid[methods.index(method), orders.index(order)] = names.index(status[case, method, order])
    cmap = ListedColormap(list(STATUS_COLORS.values()))
    cmap.set_bad("white")
    axis.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5, aspect="auto")
    axis.set_xticks(range(len(orders)), [str(o) for o in orders])
    axis.set_yticks(range(len(methods)), methods)
    axis.set_xticks(np.arange(len(orders) + 1) - 0.5, minor=True)
    axis.set_yticks(np.arange(len(methods) + 1) - 0.5, minor=True)
    axis.grid(which="minor", color="white", linewidth=1.5)
    axis.tick_params(which="minor", length=0)
    axis.tick_params(labelsize=7)
    axis.set_xlabel("Reduced order")
    counts = Counter(status[key] for key in keys)
    axis.set_title(f"{case}: {counts['ok']}/{sum(v != 'skipped' for v in counts.elements())} finished", fontsize=8)


def status_legend(figure):
    handles = [Patch(color=color, label=name) for name, color in STATUS_COLORS.items()]
    figure.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)


def status_page(cases, status, header):
    ncols = min(2, len(cases)) or 1
    nrows = max(1, -(-len(cases) // ncols))
    figure, axes = plt.subplots(nrows, ncols, figsize=PAGE_SIZE, layout="constrained", squeeze=False)
    for axis in axes.flat[len(cases) :]:
        axis.set_visible(False)
    for axis, case in zip(axes.flat, cases, strict=False):
        plot_status(axis, case, status)
    figure.suptitle(header)
    status_legend(figure)
    return figure


def get(run, *keys):
    """Return a nested value of a run as float, or nan."""
    value = run
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return np.nan if value is None else float(value)


def plot_vs_order(axis, series, failed=()):
    """Plot {method: (orders, values)} and mark failed orders at the top of the axis."""
    for method, (orders, values, extra) in series.items():
        axis.plot(orders, values, **method_style(method) | extra)
    for method, order in failed:
        axis.plot(
            order, 1, "x", color=method_style(method)["color"], transform=axis.get_xaxis_transform(), clip_on=False
        )


def case_page(case, runs, status, plan, header):
    """Plot the metrics of one case against the order."""
    figure = plt.figure(figsize=PAGE_SIZE, layout="constrained")
    grid = figure.add_gridspec(2, 4)
    axes = [figure.add_subplot(grid[i, j]) for i in range(2) for j in range(3)]
    status_axis = figure.add_subplot(grid[:, 3])
    t_axis, m_axis, e_axis, s_axis, rho_axis, p_axis = axes

    methods = ordered_methods({m for c, m, _ in status if c == case})
    ok_runs = {
        m: sorted((r for r in runs if r["method"] == m and r["status"] == OK), key=lambda r: r["order"])
        for m in methods
    }
    failed = [(r["method"], r["order"]) for r in runs if r["status"] in FAILED]
    ref_name, ref = reference(runs)

    def series(value, **extra):
        out = {}
        for m, ok in ok_runs.items():
            values = [value(r) for r in ok]
            if ok and np.isfinite(values).any():
                out[m] = ([r["order"] for r in ok], values, extra)
        return out

    def predicted(index, scale):
        out = {}
        for m in methods:
            pred = {o: (p[1], p[2]) for (c, mm, o), p in plan.items() if (c, mm) == (case, m)}
            for r in runs:
                if r["method"] == m and "predicted" in r:
                    pred[r["order"]] = (get(r, "predicted", "memory") / GB, get(r, "predicted", "seconds"))
            if pred:
                orders = sorted(pred)
                out[m] = (
                    orders,
                    [pred[o][index] * scale for o in orders],
                    {"marker": None, "linestyle": "--", "alpha": 0.35},
                )
        return out

    plot_vs_order(t_axis, predicted(1, 1))
    plot_vs_order(t_axis, series(lambda r: get(r, "times", "reduce")), failed)
    t_axis.set(title="Reduce wall time (dashed: predicted)", ylabel="s", yscale="log")

    plot_vs_order(m_axis, predicted(0, 1), ())
    plot_vs_order(m_axis, series(lambda r: get(r, "peak_rss") / GB), failed)
    budgets = [get(r, "memory_budget") / GB for r in runs if "memory_budget" in r]
    if budgets:
        m_axis.axhline(max(budgets), color="tab:red", linewidth=0.8, label="budget")
    m_axis.set(title="Peak memory (dashed: predicted, red: budget)", ylabel="GB", yscale="log")

    plot_vs_order(e_axis, series(lambda r: get(r, "ir_error")), failed)
    e_axis.set(title="Relative impulse response error", yscale="log")

    def max_sv_error(r):
        if ref is None or ref_name.startswith(r["method"] + " ") or not r.get("sv"):
            return np.nan
        return max(sv_error(r["sv"][: r["order"]], ref).max(), np.finfo(float).eps / 2)

    plot_vs_order(s_axis, series(max_sv_error), failed)
    s_axis.set(title=f"Max. rel. singular value error\nreference: {ref_name}", yscale="log")

    plot_vs_order(rho_axis, series(lambda r: get(r, "spectral_radius")), failed)
    rho_axis.axhline(1, color="tab:red", linewidth=0.8)
    rho_axis.set(title="Spectral radius of A")

    for axis in (t_axis, m_axis, e_axis, s_axis, rho_axis):
        style_axis(axis)
        axis.set(xscale="log", xlabel="Reduced order")
        orders = sorted({o for c, _, o in status if c == case})
        if orders:
            axis.set_xticks(orders, [str(o) for o in orders])
            axis.minorticks_off()
        axis.title.set_fontsize(8)

    plot_phases(p_axis, ok_runs)
    plot_status(status_axis, case, status)
    status_axis.set_title("Status", fontsize=8)

    shape = next((r["shape"] for r in runs if "shape" in r), None)
    shape_text = f" ({shape[0]} inputs, {shape[1]} outputs, {shape[2]} samples)" if shape else ""
    figure.suptitle(f"{case}{shape_text}\n{header}")
    handles = [Line2D([], [], label=method_label(m), **method_style(m)) for m in methods if m in METHODS]
    handles += [Patch(color=c, label=s) for s, c in STATUS_COLORS.items()]
    figure.legend(handles=handles, loc="outside lower center", ncols=8, frameon=False, fontsize=7)
    return figure


def plot_phases(axis, ok_runs):
    """Stacked horizontal bars of the phase times of the largest finished order of each method."""
    colors = dict(zip(PHASES, plt.get_cmap("tab10").colors, strict=False))
    labels = []
    for m, ok in ok_runs.items():
        if not ok:
            continue
        run = ok[-1]
        left, y = 0.0, len(labels)
        phases = run.get("phases", {})
        for phase in PHASES:
            value = phases.get(phase) or 0.0
            axis.barh(y, value, left=left, color=colors[phase], height=0.7)
            left += value
        other = get(run, "times", "reduce") - left
        if other > 0:
            axis.barh(y, other, left=left, color="0.85", height=0.7)
        labels.append(f"{m} ({run['order']})")
    axis.set_yticks(range(len(labels)), labels, fontsize=7)
    axis.invert_yaxis()
    axis.set(title="Reduce phases (largest finished order)", xlabel="s")
    axis.title.set_fontsize(8)
    used = {p for ok in ok_runs.values() if ok for p, v in ok[-1].get("phases", {}).items() if v}
    handles = [Patch(color=colors[p], label=p) for p in PHASES if p in used] + [Patch(color="0.85", label="other")]
    axis.legend(handles=handles, fontsize=6, loc="lower right")
    axis.grid(axis="x", alpha=0.3)


def main():
    parser = ArgumentParser(description="Plot a live overview of the benchmark runs (multi-page PDF).")
    parser.add_argument("--preset", choices=PRESETS, default="sanity", help="results to plot")
    parser.add_argument("--plan", type=Path, help="output of `make plan` (default: plan.log in the output root)")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    paths = OutputPaths(args.preset)
    runs, running = load_results(paths.runs)
    plan = load_plan(args.plan or OUTPUT_ROOTS[args.preset] / "plan.log")
    status = status_table(runs, running, plan)
    cases = sorted({case for case, _, _ in status})
    header = f"{progress(status)}  |  {datetime.now():%Y-%m-%d %H:%M}"
    print(header)
    if not cases:
        print(f"no results in {paths.runs}")
        return

    by_case = defaultdict(list)
    for run in runs:
        by_case[run["case"]].append(run)
    figures = [status_page(cases, status, header)]
    figures += [case_page(case, by_case[case], status, plan, header) for case in cases]
    paths.figures.mkdir(parents=True, exist_ok=True)
    output = paths.figures / "overview.pdf"
    with PdfPages(output) as pdf:
        for figure in figures:
            pdf.savefig(figure)
    figures[0].savefig(output.with_suffix(".png"), dpi=100)
    print(f"Wrote {output} ({len(figures)} pages) and {output.with_suffix('.png')}.")
    if not args.no_show:
        plt.show()
    for figure in figures:
        plt.close(figure)


if __name__ == "__main__":
    main()
