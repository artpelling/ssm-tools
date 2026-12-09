"""Paths, run identifiers and result file helpers shared by the benchmark scripts."""

import json
import os
from pathlib import Path

# output roots of the presets, kept apart so that sanity checks never mix with real results; the
# sra1 preset adds its (differently named) case to the results of the full preset
OUTPUT_ROOTS = {"full": Path("generated"), "sra1": Path("generated"), "sanity": Path("generated/sanity")}
PRESETS = tuple(OUTPUT_ROOTS)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

GB = 1e9
OK = "ok"
FAILED = ("oom", "timeout", "killed", "error")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def thread_environment(threads):
    """Return a copy of the environment with all thread pool sizes set to `threads`."""
    env = dict(os.environ)
    env.update({name: str(threads) for name in THREAD_VARIABLES})
    return env


def case_name(
    dataset, scenario, inputs="sources", pad_zero=False, max_sources=None, max_receivers=None, max_samples=None
):
    """Return the identifier of a data set selection, e.g. `miracle-D1-s16-r8-n256`."""
    parts = [dataset, scenario]
    for prefix, value in (("s", max_sources), ("r", max_receivers), ("n", max_samples)):
        if value is not None:
            parts.append(f"{prefix}{value}")
    if inputs != "sources":
        parts.append("receivers-in")
    if pad_zero:
        parts.append("pad")
    return "-".join(parts)


class OutputPaths:
    """Output files of a preset."""

    def __init__(self, preset):
        root = OUTPUT_ROOTS[preset]
        self.runs = root / "data" / "runs"
        # one completion stamp per preset (Makefile targets), also if presets share a directory
        self.stamp = self.runs / (".complete" if preset in ("full", "sanity") else f".complete-{preset}")
        self.summary = root / "data" / "summary.csv"
        self.sv_errors = root / "data" / "sv-errors.npz"
        self.figures = root / "figures"

    def run(self, case, method, order):
        """Return the result file of a single run."""
        return self.runs / case / method / f"order-{order:05d}.json"


def write_json(path, data):
    """Write `data` atomically to `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def load_runs(runs_dir):
    """Return all run results below `runs_dir`."""
    return [read_json(path) for path in sorted(Path(runs_dir).glob("*/*/order-*.json"))]
