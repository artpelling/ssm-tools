"""Single benchmark run, executed in a fresh process by `compute-benchmarks`.

The thread pool sizes have to be set in the environment before this module is imported (see
:func:`src.utils.thread_environment`).
"""

import gc
import os
import platform
import resource
import time
import traceback
from argparse import ArgumentParser
from collections import defaultdict
from functools import wraps
from importlib import import_module
from math import sqrt

import numpy as np

from src.cost_model import ERROR_CHUNK_BYTES
from src.data import ImpulseResponseFile
from src.methods import make_model
from src.utils import OK, THREAD_VARIABLES, read_json, write_json

# (module, class, method, phase): run times of these methods are recorded as phases of `reduce`
INSTRUMENTED = (
    ("pymor.reductors.era", "ERAReductor", "_sv_U_V", "svd"),
    ("pymor.reductors.era", "ERAReductorBase", "_construct_realization", "realization"),
    ("pymor.algorithms.rand_la", "RandomizedRangeFinder", "find_range", "range_finder"),
    ("pymor.algorithms.rand_la", "RandomizedSVD", "compute_svd", "projected_svd"),
    ("across.pymor.operators.hankel", "HankelGramianOperator", "gramian_matrix", "gramian_assembly"),
    ("across.pymor.reductors.era", "GramERAReductor", "_compute_gram_eigenpairs", "eigensolver"),
    ("across.pymor.reductors.era", "LanczosERAReductor", "_compute_gram_eigenpairs", "eigensolver"),
    ("across.pymor.reductors.era", "NystromERAReductor", "_compute_gram_eigenpairs", "eigensolver"),
    ("across.pymor.reductors.era", "GramERAReductorBase", "_refine", "refinement"),
    ("across.pymor.reductors.era", "GramERAReductorBase", "_construct_one_sided_realization", "realization"),
    ("across.fastoperators", "NumbaCirculantOperator", "_circular_matvec", "hankel_products"),
)


class PhaseTimer:
    """Accumulate exclusive run times of instrumented methods, i.e. without nested phases."""

    def __init__(self):
        self.seconds, self.calls, self._stack = defaultdict(float), defaultdict(int), []

    def instrument(self, owner, attr, phase):
        original = owner.__dict__[attr]

        @wraps(original)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            self._stack.append(0.0)
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - start
                nested = self._stack.pop()
                self.seconds[phase] += elapsed - nested
                self.calls[phase] += 1
                if self._stack:
                    self._stack[-1] += elapsed

        setattr(owner, attr, wrapper)

    def reset(self):
        self.seconds.clear()
        self.calls.clear()


def instrument(timer):
    for module, cls, attr, phase in INSTRUMENTED:
        timer.instrument(getattr(import_module(module), cls), attr, phase)


def peak_rss():
    """Peak resident set size of this process in bytes."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def hardware_info():
    """Describe the machine, library versions and thread settings."""
    import numba
    import psutil
    import scipy

    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    except Exception:  # noqa: BLE001
        blas = None
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "memory_total": psutil.virtual_memory().total,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "numba_threads": numba.config.NUMBA_NUM_THREADS,
        "blas": blas,
        "thread_environment": {name: os.environ.get(name) for name in THREAD_VARIABLES},
    }


def warm_up():
    """Load (or compile) the cached numba kernels outside of the timed sections."""
    from across.fastoperators import NumbaHankelOperator

    for dtype in (np.float32, np.float64):
        op = NumbaHankelOperator(np.ones((5, 2, 3), dtype=dtype))
        op.apply(op.source.ones(2))
        op.H.apply(op.range.ones(2))


def markov_parameters(A, B, C, n, outputs_first):
    """Markov parameters `C A^t` (`outputs_first`) or `A^t B` for `t < n`."""
    X = C if outputs_first else B
    S = np.empty((n, *X.shape))
    for t in range(n):
        S[t] = X
        X = X @ A if outputs_first else A @ X
    return S


def ir_error(A, B, C, D, irf, chunk_bytes=ERROR_CHUNK_BYTES):
    """Relative Frobenius error of the ROM impulse responses over all channels and samples.

    The data are read in chunks of outputs, the ROM's Markov parameters are stored on the
    smaller of the input and output side.
    """
    m, p, N = irf.shape
    A, B, C = (np.asarray(X, dtype=np.float64) for X in (A, B, C))
    D = np.zeros((p, m)) if D is None else np.asarray(D, dtype=np.float64)
    outputs_first = p <= m
    S = markov_parameters(A, B, C, N - 1, outputs_first)
    err2 = norm2 = 0.0
    step = max(1, chunk_bytes // (8 * m * N))
    for start in range(0, p, step):
        outputs = np.arange(start, min(start + step, p))
        h = irf.read(outputs, dtype=np.float64)  # (m, outputs, N)
        rom = S[:, outputs] @ B if outputs_first else C[outputs] @ S  # (N - 1, outputs, m)
        err2 += np.sum((D[outputs].T - h[:, :, 0]) ** 2) + np.sum((rom.transpose(2, 1, 0) - h[:, :, 1:]) ** 2)
        norm2 += np.sum(h**2)
        del h, rom
    return sqrt(err2 / norm2)


def run(config, result):
    """Reduce one data set with one method and order and store the results in `result`."""
    import pyfar as pf
    from pymor.core.logger import set_log_levels

    set_log_levels({"pymor": "INFO", "across": "INFO"})
    result.update(status="running", hardware=hardware_info(), times={})
    times = result["times"]
    timer = PhaseTimer()
    instrument(timer)

    start = time.perf_counter()
    irf = ImpulseResponseFile(
        config["path"],
        inputs=config["inputs"],
        max_sources=config["max_sources"],
        max_receivers=config["max_receivers"],
        max_samples=config["max_samples"],
    )
    result["shape"] = irf.shape
    ir = pf.Signal(irf.read(dtype=np.float64), irf.sampling_rate)
    assert ir.cshape == irf.shape[:2]
    times["load"] = time.perf_counter() - start

    start = time.perf_counter()
    warm_up()
    times["warm_up"] = time.perf_counter() - start
    timer.reset()

    start = time.perf_counter()
    model = make_model(config["method"], ir, pad_zero=config["pad_zero"], dtype=config["dtype"])
    times["setup"] = time.perf_counter() - start
    result["setup_phases"] = dict(timer.seconds)
    result["peak_rss_setup"] = peak_rss()
    del ir
    gc.collect()
    timer.reset()

    start = time.perf_counter()
    rom = model.reductor.reduce(config["order"])
    times["reduce"] = time.perf_counter() - start
    result["phases"] = dict(timer.seconds)
    result["phase_calls"] = dict(timer.calls)
    result["peak_rss_reduce"] = peak_rss()

    if config["method"] == "era":
        sv = model.reductor._sv_U_V(None, None)[0][: max(config["order"], config["n_sv"])]
    else:
        sv = rom.presets["hsv"]
    result["sv"] = np.asarray(sv, dtype=np.float64).tolist()
    A, B, C, D = rom.to_matrices()[:4]
    del model, rom
    gc.collect()

    start = time.perf_counter()
    result["ir_error"] = ir_error(A, B, C, D, irf)
    result["spectral_radius"] = float(np.abs(np.linalg.eigvals(np.asarray(A, dtype=np.float64))).max())
    times["error"] = time.perf_counter() - start
    result["peak_rss"] = peak_rss()
    result["status"] = OK


def main():
    parser = ArgumentParser(description="Run a single ERA benchmark (used by compute-benchmarks).")
    parser.add_argument("config", help="JSON file with the run configuration")
    args = parser.parse_args()

    config = read_json(args.config)
    result = dict(config)
    try:
        run(config, result)
    except MemoryError:
        result.update(status="oom", message=traceback.format_exc(), peak_rss=peak_rss())
    except Exception:  # noqa: BLE001
        result.update(status="error", message=traceback.format_exc(), peak_rss=peak_rss())
    write_json(config["output"], result)
    print(f"{result['status']}: {config['output']}", flush=True)


if __name__ == "__main__":
    main()
