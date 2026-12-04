"""Collect the run results into a table and compare singular values against a reference."""

import csv
from argparse import ArgumentParser
from collections import defaultdict

import numpy as np

from src.methods import METHODS, REFERENCE_METHODS
from src.utils import GB, OK, PRESETS, OutputPaths, load_runs

PHASES = (
    "svd",
    "range_finder",
    "projected_svd",
    "gramian_assembly",
    "eigensolver",
    "hankel_products",
    "refinement",
    "realization",
)
COLUMNS = (
    "case",
    "dataset",
    "scenario",
    "method",
    "order",
    "status",
    "n_inputs",
    "n_outputs",
    "n_samples",
    "threads",
    "load_s",
    "setup_s",
    "reduce_s",
    "error_s",
    "peak_rss_gb",
    "watchdog_peak_gb",
    "predicted_gb",
    "predicted_s",
    "memory_budget_gb",
    "ir_error",
    "spectral_radius",
    "sv_error_max",
    "sv_error_last",
    "reference",
    *(f"{phase}_s" for phase in PHASES),
)
TABLE_COLUMNS = (
    ("method", 18, "s"),
    ("order", 5, "d"),
    ("status", 7, "s"),
    ("setup_s", 9, ".3g"),
    ("reduce_s", 9, ".3g"),
    ("peak_rss_gb", 11, ".3g"),
    ("predicted_gb", 12, ".3g"),
    ("ir_error", 9, ".2e"),
    ("sv_error_max", 12, ".2e"),
)


def reference(runs):
    """Return the name and singular values of the most accurate successful run of a case.

    The reference is the first of `REFERENCE_METHODS` with a successful run, using its largest
    order.
    """
    for method in REFERENCE_METHODS:
        candidates = [run for run in runs if run["method"] == method and run["status"] == OK]
        if candidates:
            best = max(candidates, key=lambda run: (run["order"], len(run["sv"])))
            return f"{method} (order {best['order']})", np.asarray(best["sv"])
    return None, None


def sv_error(sv, ref):
    """Relative error of singular values per index."""
    k = min(len(sv), len(ref))
    return np.abs(np.asarray(sv[:k]) - ref[:k]) / ref[:k]


def row(run, ref_name, ref, shape):
    times = run.get("times", {})
    phases = run.get("phases", {})
    predicted = run.get("predicted", {})
    ok = run["status"] == OK
    errors = sv_error(run["sv"][: run["order"]], ref) if ok and ref is not None else None
    if errors is not None and ref_name.startswith(run["method"] + " "):
        errors = None
    return {
        "case": run["case"],
        "dataset": run["dataset"],
        "scenario": run["scenario"],
        "method": run["method"],
        "order": run["order"],
        "status": run["status"],
        "n_inputs": shape[0],
        "n_outputs": shape[1],
        "n_samples": shape[2],
        "threads": run.get("threads"),
        "load_s": times.get("load"),
        "setup_s": times.get("setup"),
        "reduce_s": times.get("reduce"),
        "error_s": times.get("error"),
        "peak_rss_gb": run["peak_rss"] / GB if ok else None,
        "watchdog_peak_gb": run.get("watchdog", {}).get("peak_rss", 0) / GB,
        "predicted_gb": predicted.get("memory", np.nan) / GB,
        "predicted_s": predicted.get("seconds"),
        "memory_budget_gb": run.get("memory_budget", np.nan) / GB,
        "ir_error": run.get("ir_error"),
        "spectral_radius": run.get("spectral_radius"),
        "sv_error_max": None if errors is None else errors.max(),
        "sv_error_last": None if errors is None else errors[-1],
        "reference": ref_name,
        **{f"{phase}_s": phases.get(phase) for phase in PHASES},
    }


def summarize(runs):
    """Return the table rows and the singular value errors of the largest successful orders."""
    by_case = defaultdict(list)
    for run in runs:
        by_case[run["case"]].append(run)
    rows, sv_errors = [], {}
    for case, case_runs in by_case.items():
        ref_name, ref = reference(case_runs)
        if ref is not None:
            sv_errors[f"{case}__reference"] = np.array(ref_name)
            sv_errors[f"{case}__reference_sv"] = ref
        order = {name: i for i, name in enumerate(METHODS)}
        case_runs.sort(key=lambda run: (order.get(run["method"], len(order)), run["order"]))
        shape = next((run["shape"] for run in case_runs if "shape" in run), (None, None, None))
        for run in case_runs:
            rows.append(row(run, ref_name, ref, shape))
        for method in {run["method"] for run in case_runs}:
            ok = [run for run in case_runs if run["method"] == method and run["status"] == OK]
            if ok and ref is not None:
                best = max(ok, key=lambda run: run["order"])
                sv_errors[f"{case}__{method}"] = sv_error(best["sv"][: best["order"]], ref)
    return rows, sv_errors


def cell(value, width, fmt):
    text = "-" if value is None or value != value else format(value, fmt)
    return text.ljust(width) if fmt == "s" else text.rjust(width)


def print_table(rows):
    """Print the summary table to the console."""
    header = " ".join(cell(name, width, "s" if fmt == "s" else ">") for name, width, fmt in TABLE_COLUMNS)
    case = None
    for r in rows:
        if r["case"] != case:
            case = r["case"]
            print(
                f"\n{case}: {r['n_inputs']} inputs, {r['n_outputs']} outputs, {r['n_samples']} samples, "
                f"singular values relative to {r['reference']}"
            )
            print(header)
        print(" ".join(cell(r[name], width, fmt) for name, width, fmt in TABLE_COLUMNS))


def main():
    parser = ArgumentParser(description="Summarize the ERA benchmark runs.")
    parser.add_argument("--preset", choices=PRESETS, default="sanity", help="results to summarize")
    args = parser.parse_args()

    paths = OutputPaths(args.preset)
    rows, sv_errors = summarize(load_runs(paths.runs))
    paths.summary.parent.mkdir(parents=True, exist_ok=True)
    with open(paths.summary, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    np.savez(paths.sv_errors, **sv_errors)
    print_table(rows)
    print(f"\nWrote {paths.summary} and {paths.sv_errors}.")


if __name__ == "__main__":
    main()
