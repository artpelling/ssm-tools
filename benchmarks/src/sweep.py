"""Sweep over data sets, ERA variants and reduced orders with one fresh worker process per run.

There are two presets, which write to separate output directories (see `src.utils.OUTPUT_ROOTS`):

- `sanity` (default): tiny subsets of MIRACLE D1 (16 sources, 8 receivers, 256 samples), orders
  5, 10, 20, 2 threads, 4 GB budget. Finishes in a few minutes on a laptop.
- `full`: all MIRACLE and SRIRACHA scenarios, orders up to 2000, 40 threads, 120 GB budget. Heavy;
  only for the benchmark machine.
- `sra1`: the SRIRACHA SRA1 full plane (4096 sources, 64 receivers) truncated to 12000 samples,
  five methods, orders up to 2000, 40 threads, 200 GB budget (for a 256 GB machine), 24 h per
  run. Writes to the output directory of `full` (its case `sriracha-SRA1-n12000` is distinct).

Options given explicitly override the values of the preset.

Each run is executed by :mod:`src.run` in a new process with the configured number of threads,
so that peak memory and run times are isolated. Runs are guarded in two ways:

1. Configurations whose memory predicted by :mod:`src.cost_model` exceeds the budget are skipped.
2. A watchdog samples the resident memory of the worker and kills it if the budget is exceeded,
   the available system memory falls below `MIN_AVAILABLE_GB` or the time limit is reached.

The result of each run is written to `<output root>/data/runs/<case>/<method>/order-<order>.json`.
Existing results are not recomputed, so an interrupted sweep can be resumed by restarting it.
After a failed run (out of memory, time out, error) the larger orders of the same method and case
are skipped. Use `--retry-failed` to run failed configurations again.
"""

import os
import signal
import subprocess
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import psutil

from src.cost_model import estimate, max_order
from src.data import DATASETS, DEFAULT_DATASETS, ImpulseResponseFile, resolve
from src.methods import DEFAULT_METHODS, FULL_METHODS, METHODS
from src.utils import (
    GB,
    OK,
    PRESETS,
    PROJECT_ROOT,
    OutputPaths,
    case_name,
    read_json,
    thread_environment,
    write_json,
)

PRESET_OPTIONS = {
    "sanity": {
        "datasets": ("miracle",),
        "scenarios": ("D1",),
        "methods": DEFAULT_METHODS,
        "orders": (5, 10, 20),
        "threads": 2,
        "memory_budget": 4,
        "timeout": 0.1,
        "max_sources": 16,
        "max_receivers": 8,
        "max_samples": 256,
    },
    "full": {
        "datasets": DEFAULT_DATASETS,
        "scenarios": ("D1", "A1", "SR1-D"),
        "methods": FULL_METHODS,  # no dense ERA reference; refinements last
        "orders": (10, 20, 50, 100, 200, 500, 1000, 2000),  # 10000 is opt-in via --orders
        "threads": 40,
        "memory_budget": 120,
        "timeout": 2,
        "max_sources": None,
        "max_receivers": None,
        "max_samples": None,
    },
    "sra1": {
        "datasets": ("sriracha",),
        "scenarios": ("SRA1",),
        "methods": ("nystrom-q0", "nystrom-q1", "rera-q1", "lanczos", "nystrom-q2"),
        "orders": (10, 20, 50, 100, 200, 500, 1000, 2000),
        "threads": 40,
        "memory_budget": 200,
        "timeout": 24,
        "max_sources": None,
        "max_receivers": None,
        "max_samples": 12000,
    },
}
MIN_AVAILABLE_GB = 2
POLL_SECONDS = 0.5


def parse_args(description):
    parser = ArgumentParser(description=description)
    parser.add_argument(
        "--preset",
        choices=PRESETS,
        default="sanity",
        help="'sanity' (default): tiny quick checks; 'full': heavy sweep for the benchmark machine; "
        "'sra1': SRIRACHA SRA1 full plane, 12000 samples (256 GB machine)",
    )
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS))
    parser.add_argument("--scenarios", nargs="+", help="scenarios to run (default: all of the data sets)")
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS))
    parser.add_argument("--orders", nargs="+", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--memory-budget", type=float, help="in GB (1e9 bytes)")
    parser.add_argument("--timeout", type=float, help="per run, in hours")
    parser.add_argument("--pad-zero", action="store_true", help="zero-pad the Markov parameters")
    parser.add_argument("--inputs", choices=("sources", "receivers"), default="sources")
    parser.add_argument("--max-sources", type=int)
    parser.add_argument("--max-receivers", type=int)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--dtype", choices=("float32", "float64"), help="Markov parameters (default: per method)")
    parser.add_argument("--cache-dir", help="irdl cache directory (default: IRDL_CACHE_DIR or irdl's default)")
    parser.add_argument("--h5", type=Path, help="read this HDF5/SOFA file instead of downloading with irdl")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    for key, value in PRESET_OPTIONS[args.preset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def cases(args):
    """Yield `(dataset, scenario, path)` of the selected data sets."""
    if args.h5 is not None:
        yield "file", args.h5.stem, args.h5
        return
    for dataset in args.datasets:
        for scenario in DATASETS[dataset]:
            if args.scenarios is None or scenario in args.scenarios:
                yield dataset, scenario, resolve(dataset, scenario, args.cache_dir)


def watch(process, budget, timeout):
    """Wait for `process`, kill it if it exceeds the memory budget or time limit.

    Returns
    -------
    status
        `None` or the reason for killing the process (`'oom'` or `'timeout'`).
    peak
        Largest sampled resident memory of the process and its children in bytes.
    """
    watched = psutil.Process(process.pid)
    start, peak, status = time.monotonic(), 0, None
    while process.poll() is None:
        try:
            rss = sum(p.memory_info().rss for p in (watched, *watched.children(recursive=True)))
        except psutil.Error:
            rss = 0
        peak = max(peak, rss)
        if rss > budget or psutil.virtual_memory().available < MIN_AVAILABLE_GB * GB:
            status = "oom"
        elif time.monotonic() - start > timeout:
            status = "timeout"
        if status is not None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            break
        time.sleep(POLL_SECONDS)
    return status, peak


def launch(config, args):
    """Run a configuration in a fresh worker process and return its result."""
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    config_file, log_file = output.with_suffix(".cfg"), output.with_suffix(".log")
    write_json(config_file, config)
    output.unlink(missing_ok=True)
    start = time.monotonic()
    with open(log_file, "w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "src.run", str(config_file.resolve())],
            cwd=PROJECT_ROOT,
            env=thread_environment(args.threads),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        status, peak = watch(process, args.memory_budget * GB, args.timeout * 3600)
    result = read_json(output) if output.exists() else {**config}
    if status is not None:
        result["status"] = status
    elif "status" not in result or result["status"] == "running":
        result["status"] = "killed" if process.returncode < 0 else "error"
    if result["status"] != OK and "message" not in result:
        result["message"] = "\n".join(log_file.read_text().splitlines()[-20:])
    result["watchdog"] = {"peak_rss": peak, "wall": time.monotonic() - start, "returncode": process.returncode}
    write_json(output, result)
    config_file.unlink()
    return result


def warm_up(threads):
    """Compile and cache the numba kernels once before the timed runs."""
    subprocess.run(
        [sys.executable, "-c", "from src.run import warm_up; warm_up()"],
        cwd=PROJECT_ROOT,
        env=thread_environment(threads),
        check=True,
    )


def sweep(args, dry_run=False):
    budget = args.memory_budget * GB
    paths = OutputPaths(args.preset)
    print(f"preset {args.preset}: results in {paths.runs}")
    orders = sorted(set(args.orders))
    dtype = None if args.dtype is None else np.dtype(args.dtype).type
    if not dry_run:
        warm_up(args.threads)
    print(f"{'case':<28} {'method':<18} {'order':>5} {'pred GB':>8} {'est s':>9}  status")
    selection = {
        "inputs": args.inputs,
        "max_sources": args.max_sources,
        "max_receivers": args.max_receivers,
        "max_samples": args.max_samples,
    }
    selected = []
    for dataset, scenario, path in cases(args):
        m, p, n_samples = ImpulseResponseFile(path, **selection).shape
        case = case_name(dataset, scenario, pad_zero=args.pad_zero, **selection)
        r_max = max_order(m, p, n_samples, args.pad_zero)
        print(f"# {case}: {path}, {m} inputs, {p} outputs, {n_samples} samples, max order {r_max}")
        selected.append((dataset, scenario, path, case, m, p, n_samples, r_max))
    # case-major (cases in the order of DATASETS), methods in the order of --methods
    for dataset, scenario, path, case, m, p, n_samples, r_max in selected:
        for method in args.methods:
            stop = None
            for order in orders:
                if order > r_max:
                    continue
                output = paths.run(case, method, order)
                cost = estimate(method, order, m, p, n_samples, args.pad_zero, dtype)
                line = f"{case:<28} {method:<18} {order:>5} {cost['memory'] / GB:>8.2f} {cost['seconds']:>9.3g}  "
                if stop is not None:
                    print(line + f"skipped ({stop})")
                    continue
                if output.exists():
                    result = read_json(output)
                    if result["status"] == OK or not args.retry_failed:
                        if result["status"] != OK:
                            stop = f"{result['status']} at order {order}"
                        print(line + f"exists ({result['status']})")
                        continue
                if cost["memory"] > budget:
                    stop = "predicted memory exceeds budget"
                    print(line + f"skipped ({stop})")
                    continue
                if dry_run:
                    print(line + "planned")
                    continue
                config = {
                    "preset": args.preset,
                    "case": case,
                    "dataset": dataset,
                    "scenario": scenario,
                    "path": str(Path(path).resolve()),
                    **selection,
                    "pad_zero": args.pad_zero,
                    "method": method,
                    "order": order,
                    "dtype": args.dtype,
                    "n_sv": max(orders),
                    "threads": args.threads,
                    "memory_budget": budget,
                    "predicted": cost,
                    "output": str(output.resolve()),
                }
                print(line, end="", flush=True)
                result = launch(config, args)
                if result["status"] == OK:
                    times = result["times"]
                    print(
                        f"ok: setup {times['setup']:.3g} s, reduce {times['reduce']:.3g} s, "
                        f"peak {result['peak_rss'] / GB:.2f} GB, error {result['ir_error']:.2e}"
                    )
                else:
                    stop = f"{result['status']} at order {order}"
                    print(result["status"])
    if not dry_run:
        paths.stamp.parent.mkdir(parents=True, exist_ok=True)
        paths.stamp.touch()


def main():
    sweep(parse_args("Run the ERA benchmarks (resumable)."))


def plan():
    sweep(parse_args("Print the benchmark configurations with predicted memory and run time."), dry_run=True)


if __name__ == "__main__":
    main()
