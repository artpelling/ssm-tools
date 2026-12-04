r"""Rough memory and work model of the ERA variants.

Notation: `m` inputs, `p` outputs, `N` samples per impulse response, i.e. `n = N - 1` Markov
parameters. The Hankel matrix has `k` block rows and `l` block columns, `k = l = n` with
zero padding (`pad_zero=True`, pyMOR's `force_stability`) and `k = (n + 1) // 2`,
`l = n - k + 1` without. Its size is `p k x m l`; `short` and `long` denote the smaller and larger
dimension. The fast Hankel operators embed the Hankel matrix into a block circulant matrix of
`nfft = k + l - 1` blocks. `r` is the reduced order, `isz` the item size of the Markov parameters.

Memory (bytes, peak of the worker process):

- base: Python with pyMOR and numba (`BASELINE`), the float64 signal (`8 m p N`, freed after the
  setup but counted), the reductor's copy of the Markov parameters (`isz m p n`) and, for the fast
  operators, the circulant embeddings (`isz m p nfft` each, two for the Gram family: the Hankel
  operator and its adjoint) and, if matrix-vector products are used, their FFTs and a transposed
  copy (`2 * 2 isz m p (nfft / 2 + 1)` per operator).
- ERA: dense Hankel matrix and the copy made by `scipy.linalg.svd` (`2 * 8 p k m l`), the
  economic singular vectors (`8 (pk + ml) short`) and the `gesdd` workspace (`8 (4 short^2)`).
- RandomizedERA: the range finder stores `q + 1` bases and the samples on the long side, the
  projected matrix on the short side, plus temporaries of the Hankel products for all `R` vectors
  (`R = r` rounded up to the block size 50): `isz ((q + 4) long + short) R`.
- GramERA: the dense Gramian and the copy made by `scipy.linalg.eigh` (`2 * 8 short^2`), the
  eigenvectors (`8 short r`) and a float64 copy of the Markov parameters for the assembly.
- LanczosERA: Lanczos basis and its image (`2 * 8 short ncv`, `ncv = max(2 r + b, 20)`), plus
  Hankel product temporaries for one block (`4 * 8 long b`).
- NystromERA: test vectors, `q + 1` bases, sketch and factors on the short side
  (`8 (q + 6) short R`, `R = r + oversampling`), plus Hankel product temporaries, since the Gramian
  is applied to all `R` vectors at once (`4 * 8 long R`). The latter dominate for large orders.
- Refinement (`r' = r + 10` vectors): basis of the long side and Hankel product temporaries
  (`4 * 8 long r'`) and short side vectors (`3 * 8 short r'`). The streaming variant processes
  the long side in `refinement_blocks` row blocks.
- Error evaluation: Markov parameters of the ROM on the smaller of the input or output side
  (`8 n r min(m, p)`) plus chunks of at most `ERROR_CHUNK_BYTES` of the data and the ROM.

Work (flop) is counted separately for dense linear algebra (`BLAS_GFLOPS`) and the FFT based Hankel
products (`FFT_GFLOPS`, one product with `v` vectors costs about
`m p v nfft (2.5 log2(nfft) + 4)`). The Lanczos method is assumed to need `4 r` Gramian products.
The resulting run times are order-of-magnitude guesses only; use them to plan, not to compare.
"""

from math import ceil, log2

from src.methods import METHODS, default_dtype

BASELINE = 0.5e9
ERROR_CHUNK_BYTES = 2**30
REFINEMENT_OVERSAMPLING = 10
RANGE_FINDER_BLOCK_SIZE = 50
BLAS_GFLOPS = 300
FFT_GFLOPS = 30


def hankel_shape(m, p, n_samples, pad_zero=False):
    """Return the number of block rows `k`, block columns `l` and circulant blocks `nfft`."""
    n = n_samples - 1
    k = n if pad_zero else (n + 1) // 2
    l = n if pad_zero else n - k + 1
    nfft = k + l - 1
    return k, l, nfft + nfft % 2


def max_order(m, p, n_samples, pad_zero=False):
    """Maximum reduced order, i.e. the rank bound of the Hankel matrix."""
    k, l, _ = hankel_shape(m, p, n_samples, pad_zero)
    return min(p * k, m * l)


def estimate(name, order, m, p, n_samples, pad_zero=False, dtype=None):
    """Estimate peak memory (bytes) and run time (s) of a run.

    Returns
    -------
    dict
        `memory` (total bytes), `memory_base`, `memory_method` (bytes), `flop_blas`, `flop_fft` and
        `seconds`.
    """
    method = METHODS[name]
    isz = (dtype or default_dtype(method))().itemsize if method.wrapper != "ERA" else 8
    k, l, nfft = hankel_shape(m, p, n_samples, pad_zero)
    n = n_samples - 1
    rows, cols = p * k, m * l
    short, long = min(rows, cols), max(rows, cols)
    other = m if rows <= cols else p  # channels of the long side
    r = order
    circulant = isz * m * p * nfft
    fft = 2 * 2 * isz * m * p * (nfft // 2 + 1)

    def hankel_products(v):
        return m * p * v * nfft * (2.5 * log2(max(nfft, 2)) + 4)

    base = BASELINE + 8 * m * p * n_samples + isz * m * p * n
    flop_blas = flop_fft = 0.0
    family = method.family
    if family == "era":
        work = 2 * 8 * rows * cols + 8 * (rows + cols) * short + 8 * 4 * short**2
        base += circulant
        flop_blas = 4 * short**2 * long + 8 * short**3
    elif family == "randomized":
        q = method.power_iterations
        R = ceil(r / RANGE_FINDER_BLOCK_SIZE) * RANGE_FINDER_BLOCK_SIZE
        work = isz * ((q + 4) * long + short) * R
        base += circulant + fft
        flop_fft = hankel_products((2 * q + 3) * R)
        flop_blas = 4 * (q + 1) * long * R**2 + 4 * short * R**2
    else:
        base += 2 * circulant
        r_eig = r + REFINEMENT_OVERSAMPLING if method.refine else r
        if family == "gram":
            work = 2 * 8 * short**2 + 8 * short * r_eig + 8 * m * p * n
            flop_blas = 2 * short**2 * other + 4 / 3 * short**3 + 2 * short**2 * r_eig
        elif family == "lanczos":
            b = method.kwargs.get("block_size", 1)
            ncv = max(2 * r_eig + b, 20)
            work = 2 * 8 * short * ncv + 4 * 8 * long * b
            base += fft
            flop_fft = hankel_products(2 * 4 * r_eig)
            flop_blas = 4 * r_eig * 4 * short * ncv + 4 * ncv**3
        else:
            q = method.power_iterations
            R = r_eig + method.kwargs.get("oversampling", 20)
            work = 8 * (q + 6) * short * R + 4 * 8 * long * R
            base += fft
            flop_fft = hankel_products(2 * (q + 1) * R)
            flop_blas = 4 * (q + 2) * short * R**2
        if method.refine:
            if method.wrapper == "GramERA":
                base += fft
            blocks = method.reductor_kwargs.get("refinement_blocks", 1) if method.streaming else 1
            work = max(work, 4 * 8 * long * r_eig / blocks + 3 * 8 * short * r_eig)
            flop_fft += hankel_products((2 * method.refine + 1) * r_eig)
            flop_blas += 4 * (method.refine + 1) * (long + short) * r_eig**2
    work += 8 * n * r * min(m, p) + 3 * min(ERROR_CHUNK_BYTES, 8 * m * p * n_samples)
    flop_blas += 2 * n * (r**2 * min(m, p) + r * m * p)
    return {
        "memory": base + work,
        "memory_base": base,
        "memory_method": work,
        "flop_blas": flop_blas,
        "flop_fft": flop_fft,
        "seconds": flop_blas / (BLAS_GFLOPS * 1e9) + flop_fft / (FFT_GFLOPS * 1e9),
    }
