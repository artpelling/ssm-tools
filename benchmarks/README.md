# ERA benchmarks

Benchmarks of the ERA variants of [`across`](../packages/across) on the MIRACLE and SRIRACHA data
sets (downloaded with [`irdl`](https://artpelling.github.io/irdl/)):

| Method | Variants |
|--------|----------|
| `era` | `ERA`, dense SVD of the Hankel matrix (only where it fits into memory) |
| `rera-q{0,1,2}` | `RandomizedERA` with `q` power iterations (float32 Markov parameters) |
| `gram`, `gram-ref` | `GramERA` without/with one refinement iteration |
| `lanczos`, `lanczos-ref` | `LanczosERA` (block size 16, the default) without/with refinement |
| `nystrom-q{0,1,2}[-ref]` | `NystromERA` with `q` power iterations, oversampling 20, without/with refinement |
| `gram-ref-stream`, `lanczos-ref-stream` | `refinement_method='streaming'` also for small problems (not run by default) |

The impulse responses of shape (sources, receivers, samples) are used with the **sources as
inputs and the receivers as outputs**, i.e. the pyfar signals passed to `across` have
`cshape == (n_sources, n_receivers)`. Use `--inputs receivers` for the transposed system.
The first sample is the feedthrough, the remaining `N - 1` samples are the Markov parameters.
Without zero padding (default, `--pad-zero` to change), the Hankel matrix of MIRACLE A1 has
`64 * 512 = 32768` rows and `4096 * 512 = 2097152` columns.

## Presets: sanity checks vs. full benchmarks

There are two presets with **separate output directories**, so that quick checks never mix with
real results:

| | `sanity` (default) | `full` |
|---|---|---|
| where | laptop/workstation, a few minutes | **only** the benchmark machine (40 cores, 120 GB) |
| data | MIRACLE D1, 16 sources x 8 receivers x 256 samples | MIRACLE D1, A1 and SRIRACHA SR1-D, complete |
| orders | 5, 10, 20 | 10, 20, 50, 100, 200, 500, 1000, 2000 |
| threads, budget, timeout | 2, 4 GB, 6 min per run | 40, 120 GB, 2 h per run; no dense ERA |
| output | `generated/sanity/{data,figures}` | `generated/{data,figures}` |
| make target | `make sanity` | `make plan`, `make results`, `make figures` |

All scripts default to the `sanity` preset; heavy configurations only run with an explicit
`--preset full` (which `make plan/results/figures` pass). Options given explicitly override the
values of the preset.

### Sanity check (laptop)

```sh
cd benchmarks
uv sync
make sanity     # downloads MIRACLE D1 with irdl, or use a local provider file:
make sanity SWEEP_ARGS="--h5 /path/to/MIRACLE/provider/D1.h5"
```

This runs all 14 methods at orders 5, 10, 20 on the tiny subset (42 runs of a few seconds each),
prints the summary table and writes `generated/sanity/figures/*.pdf`.

### Full benchmarks (benchmark machine only)

```sh
cd benchmarks
uv sync
export IRDL_CACHE_DIR=/path/to/large/disk/irdl   # or pass --cache-dir; SRIRACHA files are 4.5-8.9 GB each
make plan        # list all configurations with predicted memory and run time (downloads the data)
make results     # run the sweep (resumable) and write generated/data/summary.csv
make figures     # generated/figures/{runtime,memory,ir-error,sv-error}.pdf
```

`make results` calls `uv run compute-benchmarks --preset full` followed by
`uv run compute-summary --preset full`. Further arguments of the sweep are passed with
`SWEEP_ARGS`, e.g.

```sh
make results SWEEP_ARGS="--datasets miracle --scenarios D1 A1 --methods gram lanczos nystrom-q1 --orders 10 100 1000"
```

or run the scripts directly (the sweep touches `generated/data/runs/.complete`, so a following
`make figures` updates the summary):

```sh
uv run compute-benchmarks --preset full --datasets sriracha --scenarios SR1-D
uv run compute-summary --preset full
uv run figures --preset full --no-show
```

`make plan` also writes its output to `generated/plan.log`, which the live overview uses for the
planned configurations.

### SRIRACHA SRA1 full plane (`sra1` preset, 256 GB machine)

The `sra1` preset reduces the full SRA1 plane (4096 sources x 64 receivers, 32 kHz) truncated to
the first 12000 samples, with `nystrom-q0`, `nystrom-q1`, `rera-q1`, `lanczos`, `nystrom-q2` (in
this order) at orders 10 ... 2000, 40 threads, a 200 GB budget (for a 256 GB machine) and 24 h
per run. irdl provides full planes only as SOFA files merged from the four quadrant Splits
(`output_format="sofa"`, created once in `IRDL_CACHE_DIR`); only the leading 12000 samples are
read from it. The runs go into `generated/data/runs/sriracha-SRA1-n12000/`, next to the full
sweep, so `make figures`/`make overview` include them.

```sh
export IRDL_CACHE_DIR=/path/to/large/disk/irdl   # also holds the merged SRA1 SOFA file (float64, up to 34 GB)
make plan-sra1       # predicted memory/time, writes generated/plan-sra1.log (downloads and merges SRA1)
make results-sra1    # run (resumable), then summary and figures of generated/data
```

### Live overview on a laptop while the sweep runs remotely

```sh
cd benchmarks
make overview BIGBOX=myhost                       # = make sync + uv run overview --preset full --no-show
make overview BIGBOX=user@host REMOTE_DIR=/data/ssm-tools/benchmarks
```

`make sync` copies `$(REMOTE_DIR)/generated/data/runs/` (JSON results and `.log` files) from the
ssh host `$(BIGBOX)` (default `bigbox`, `REMOTE_DIR` defaults to `~/ssm-tools/benchmarks`) into the
local `generated/data/runs/` with `rsync -az` (incremental, local files are never deleted), and
`plan.log` (`$(REMOTE_DIR)/plan.log` or `$(REMOTE_DIR)/generated/plan.log`) if present.
`uv run overview [--preset {sanity,full,sra1}] [--plan FILE ...] [--no-show]` (default plans: all `plan*.log`) reads all run files directly
(no summary step needed; missing, failed and running configurations are fine) and writes
`generated/figures/overview.pdf` (and `overview.png` of page 1): page 1 is a method x order status
grid per case (ok/oom/timeout/killed/error, running = log without result, pending = planned in
`plan.log`, skipped), with the progress counts and a timestamp in the header; then one page per case
with the reduce wall time and peak memory (measured; predicted dashed; memory budget), the impulse
response error, the maximum relative singular value error w.r.t. the reference (as in
`compute-summary`), the spectral radius, the phase times of the largest finished order of each
method and the status grid.

Options (`uv run compute-benchmarks --help`):

- `--preset {sanity,full}`: see above.
- `--datasets`, `--scenarios`, `--methods`, `--orders`: selection; the full preset runs
  MIRACLE D1, A1 and SRIRACHA SR1-D in this order (others via `--scenarios`); within a scenario the
  methods run in the order rera, gram, lanczos, nystrom, then all refined variants, both presets
  run all methods except the streaming ones. `--datasets fabian` (FABIAN
  HRTFs, 11950 directions x 2 ears) is a small data set for a quick check.
- `--threads`: sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `NUMBA_NUM_THREADS`, ... in the environment of each worker process.
- `--memory-budget` (GB, 1e9 bytes), `--timeout` (hours per run).
- `--pad-zero`, `--inputs {sources,receivers}`, `--dtype {float32,float64}` (Markov parameters
  of the fast methods; default: float32 for `RandomizedERA`, float64 otherwise).
- `--max-sources`, `--max-receivers`, `--max-samples`: evenly spaced subsets of sources and
  receivers and leading samples, e.g. for smoke tests or for a problem size where dense ERA fits.
- `--h5 FILE`: read a local provider HDF5 (`data/impulse_response`) or SOFA file (`Data.IR`)
  instead of downloading with irdl.
- `--cache-dir`: irdl cache directory (default `IRDL_CACHE_DIR` or irdl's default).
- `--retry-failed`: run configurations again that failed before.

### Runner and guards

Every (case, method, order) runs in a fresh worker process (`src/run.py`), so that the peak memory
of each run is isolated, with the configured number of threads. Before the sweep, a worker
compiles the numba kernels into numba's cache, and each worker loads them before the timed parts.

1. **Cost model** (`src/cost_model.py`): configurations whose predicted peak memory exceeds the
   budget are skipped (and so are the larger orders of the method). The model and its
   assumptions are documented in the module. Dense ERA needs the full `ps x ms` Hankel matrix
   (and a copy, the singular vectors and the `gesdd` workspace), `RandomizedERA` stores `q + 2`
   bases of the long side, `GramERA` stores the dense `min(ms, ps)^2` Gramian, and Lanczos and
   Nyström store short-side vectors only. Each Hankel operator stores one FFT of its circulant
   embedding, which `apply` and `apply_adjoint` share (no adjoint operator is built). The Gram family applies the Hankel operators to blocks
   of at most 16 vectors, so that their temporaries on the long side stay small. The refinement
   (wrapper default `refinement_method='auto'`) stores a long-side basis only if it fits into
   `refinement_memory` (2 GiB), and otherwise streams over groups of output channels with about
   that much memory.
2. **Watchdog** (`src/sweep.py`): the resident memory of the worker is sampled every 0.5 s with
   psutil. The worker is killed if it exceeds the budget or if less than 2 GB of system memory
   remain available (status `oom`), or if it exceeds the time limit (status `timeout`). Workers
   killed by the kernel are recorded as `killed`, exceptions as `error` (with traceback).
   After a failure, the larger orders of the same method and case are skipped.

The prediction is stored with every result (`predicted`), so the model can be checked against
the measured peak memory (`peak_rss`, `watchdog.peak_rss`) in `summary.csv` (`predicted_gb`,
`peak_rss_gb`).

### Resuming

Each run writes `generated/data/runs/<case>/<method>/order-<order>.json` (and a `.log` with the
pyMOR log; `generated/sanity/data/runs/...` for the sanity preset). Existing results are not recomputed, so an interrupted sweep is resumed by starting it
again. Delete a result file (or the directory of a case or method) to recompute it, or use
`--retry-failed` to rerun failed configurations. `make clean` removes the full summary and
figures and all sanity outputs, but keeps the full run results; `make distclean` removes
everything.

### Expected memory and run times

`make plan` prints the prediction of the cost model for each configuration. For the full MIRACLE
scenarios (no zero padding, default dtypes) it predicts (memory, run time in minutes; the run
times are crude guesses assuming 300 GFLOP/s for dense linear algebra and 30 GFLOP/s for the FFT
based Hankel products):

| method | D1 (1089 x 64 x 1024), r = 100 | r = 1000 | r = 2000 | A1/A2/R2 (4096 x 64 x 1024), r = 100 | r = 1000 | r = 2000 |
|---|---|---|---|---|---|---|
| `era` | 485 GB (skipped) | | | 1.7 TB (skipped) | | |
| `rera-q2` | 5 GB, 1 min | 18 GB, 8 min | 32 GB, 18 min | 15 GB, 3 min | 61 GB, 32 min | 112 GB, 66 min |
| `gram` | 22 GB, 3 min | 22 GB, 3 min | 23 GB, 3 min | 30 GB, 3 min | 30 GB, 3 min | 31 GB, 3 min |
| `gram-ref` | 23 GB, 3 min | 23 GB, 8 min | 24 GB, 14 min | 33 GB, 5 min | 34 GB, 22 min | 34 GB, 43 min |
| `lanczos` | 5 GB, 1 min | 6 GB, 9 min | 8 GB, 19 min | 14 GB, 3 min | 15 GB, 35 min | 17 GB, 70 min |
| `lanczos-ref` | 6 GB, 1 min | 10 GB, 14 min | 11 GB, 29 min | 22 GB, 6 min | 23 GB, 54 min | 25 GB, 109 min |
| `nystrom-q2` | 5 GB, 1 min | 7 GB, 7 min | 10 GB, 14 min | 14 GB, 3 min | 16 GB, 27 min | 19 GB, 53 min |
| `nystrom-q2-ref` | 6 GB, 1 min | 10 GB, 12 min | 11 GB, 25 min | 22 GB, 5 min | 23 GB, 45 min | 25 GB, 93 min |

The dense Gramian eigensolver (`gram`, size 32768) is likely slower than predicted, since the
tridiagonal reduction is memory bound. The Lanczos run times assume the cost per vector of
single-vector products; blocks of 16 vectors are considerably cheaper per vector. For the
A1-sized cases, the refinement streams over groups of the 4096 sources (the long side of the
Hankel matrix), so its memory stays at about 2 GiB plus short-side vectors and the row block
operators. For an ERA reference
that fits into the budget, run a subset, e.g. `--scenarios D1 --max-sources 256 --max-receivers
32` (Hankel matrix 16384 x 131072). The SRIRACHA shapes are read from the files; check them with
`make plan`.

## Recorded quantities

Per run (JSON): status, wall times of loading, setup (wrapper construction), reduce and error
evaluation, exclusive times of the phases of `reduce` (dense SVD, range finder, projected SVD,
Gramian assembly, eigensolver, Hankel products, refinement, realization; measured by wrapping
the corresponding methods), peak RSS (after setup, after reduce, overall; and the watchdog's
sample), the computed Hankel singular values, the relative error
`||h - h_rom||_F / ||h||_F` over all channels and samples (computed in chunks of outputs, reading
the data again from the file), the spectral radius of `A`, the predicted cost, and hardware and
thread information.

`compute-summary` writes `generated/data/summary.csv` (one row per run) and
`generated/data/sv-errors.npz` and prints a table per case. Singular values are compared with
the reference of each case: `era` if it ran, otherwise `gram-ref`, `lanczos-ref`, `gram` or
`lanczos` (largest successful order).

## Figures

The figures use serif fonts without LaTeX by default; set `BENCHMARK_USETEX=1` to render text
with LaTeX (requires `cm-super`).
