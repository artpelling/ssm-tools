r"""Rough memory and work model of the ERA variants.

Notation: `m` inputs, `p` outputs, `N` samples per impulse response, i.e. `n = N - 1` Markov
parameters. The Hankel matrix has `k` block rows and `l` block columns, `k = l = n` with
zero padding (`pad_zero=True`, pyMOR's `force_stability`) and `k = (n + 1) // 2`,
`l = n - k + 1` without. Its size is `p k x m l`; `short` and `long` denote the smaller and larger
dimension. The fast Hankel operators embed the Hankel matrix into a block circulant matrix of
`nfft = k + l - 1` blocks. `r` is the reduced order, `isz` the item size of the Markov parameters.

Memory (bytes, peak of the worker process):

- base: Python with pyMOR and numba (`BASELINE`), the float64 signal (`8 m p N`, freed after the
  setup but counted) and the reductor's copy of the Markov parameters (`isz m p n`).
- ERA: dense Hankel matrix and the copy made by `scipy.linalg.svd` (`2 * 8 p k m l`), the
  economic singular vectors (`8 (pk + ml) short`) and the `gesdd` workspace (`8 (4 short^2)`).
- RandomizedERA: circulant embedding and its FFTs, the range finder stores `q + 1` bases and the
  samples on the long side, the projected matrix on the short side, plus temporaries of the Hankel
  products for all `R` vectors (`R = r` rounded up to the block size 50):
  `isz ((q + 4) long + short) R`.
- Gram family, fast Hankel operators: the Hankel operator stores its circulant embedding
  (`isz m p nfft`) and, once it is applied, ONE cached transposed FFT of it
  (`16 m p (nfft / 2 + 1)`, complex double precision since the vectors are double precision),
  which is shared by `apply` and `apply_adjoint`; no adjoint Hankel operator is built. `GramERA`
  applies it only for refinement or the realization from the right Gramian. With float32 Markov
  parameters, refinement and the right realization use an additional double precision copy of
  the operator (circulant and FFT). The streaming refinement and the realization after refinement
  from the right Gramian apply row blocks of the (double precision) Hankel operator, which
  together store another circulant and FFT while they are used (the left side additionally
  builds `H^T`, i.e. another circulant, for its row blocks). The Gramian and all Hankel operators
  are applied to blocks of at most `BLOCK_SIZE` vectors (`across.pymor.tools.blocking`), so that
  the temporaries of the Hankel products are bounded by `4 * 8 long BLOCK_SIZE`.
- GramERA: the dense Gramian and the copy made by `scipy.linalg.eigh` (`2 * 8 short^2`), the
  eigenvectors (`8 short r`) and a float64 copy of the Markov parameters for the assembly.
- LanczosERA: Lanczos basis and its restarted copy (`2 * 8 short l`, `l = max(2 r + 4 b, 20)`,
  block size `b = 16`).
- NystromERA: test vectors, `q + 1` bases, sketch and factors on the short side
  (`8 (q + 6) short R`, `R = r + oversampling`; the refinement starts from all `R` vectors).
- Refinement (`r' = r + 10` vectors, `r + oversampling` for Nyström) with the wrappers' default
  `refinement_method='auto'`: the standard refinement stores a basis of the long side
  (`2 * 8 long r'` with the result of the last product) if it fits into `REFINEMENT_MEMORY`
  (2 GiB), otherwise the streaming refinement processes `b_r = ceil(3 * 8 long r' /
  REFINEMENT_MEMORY)` groups of output channels (at most the number of channels of the long side)
  one at a time, with up to three row blocks of vectors (`3 * 8 long r' / b_r`, i.e. about
  `REFINEMENT_MEMORY`). Both store `3 r'` short-side vectors. The realization after refinement
  from the right Gramian accumulates the shift equations from groups of outputs of `H V`
  (`2 * 8 long r / b`, about `REFINEMENT_MEMORY`), without refinement it stores `r` short-side
  vectors. The realization from the left Gramian needs no Hankel products.
- Error evaluation: Markov parameters of the ROM on the smaller of the input or output side
  (`8 n r min(m, p)`) plus chunks of at most `ERROR_CHUNK_BYTES` of the data and the ROM.

Work (flop) is counted separately for dense linear algebra (`BLAS_GFLOPS`) and the FFT based Hankel
products (`FFT_GFLOPS`, one product with `v` vectors costs about
`m p v nfft (2.5 log2(nfft) + 4)`). The Lanczos method is assumed to need `4 r` Gramian products.
Orthonormalizations use shifted CholeskyQR (three Gram/triangular passes, `12 n v^2` flop for `v`
vectors of length `n`). The streaming refinement needs one additional product with `H` per
iteration but replaces the long-side orthonormalization by a TSQR.
The resulting run times are order-of-magnitude guesses only; use them to plan, not to compare.
"""

from math import ceil, log2

from src.methods import METHODS, default_dtype

BASELINE = 0.5e9
ERROR_CHUNK_BYTES = 2**30
REFINEMENT_OVERSAMPLING = 10  # defaults of across.pymor.reductors.era.GramERAReductorBase
REFINEMENT_MEMORY = 2**31
BLOCK_SIZE = 16  # default of across.pymor.tools.blocking.block_slices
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
        refine = method.refine
        right = cols <= rows  # Gramian side, the realization of the right side applies H^T
        oversampling = method.kwargs.get("oversampling", 20) if family == "nystrom" else REFINEMENT_OVERSAMPLING
        r_eig = min(r + oversampling, short) if refine else r
        fft64 = 16 * m * p * (nfft // 2 + 1)
        # Hankel operator H (circulant built on construction) and one FFT shared by apply and
        # apply_adjoint if Hankel products are used, double precision copy for float32 data
        applied = family != "gram" or refine or right
        base += (circulant + fft64) if applied else circulant
        if isz < 8 and (refine or right):
            base += 8 * m * p * nfft + fft64
        # row block operators of the double precision H (circulants and FFTs) while in use
        row_blocks = 8 * m * p * nfft + fft64
        temporaries = 4 * 8 * long * BLOCK_SIZE if applied else 0
        if family == "gram":
            work = 2 * 8 * short**2 + 8 * short * r_eig + 8 * m * p * n
            flop_blas = 2 * short**2 * other + 4 / 3 * short**3 + 2 * short**2 * r_eig
        elif family == "lanczos":
            b = method.kwargs.get("block_size", 1)
            ncv = max(2 * r_eig + 4 * b, 20)
            work = 2 * 8 * short * ncv
            flop_fft = hankel_products(2 * 4 * r_eig)
            flop_blas = 4 * r_eig * 4 * short * ncv + 4 * ncv**3
        else:
            q = method.power_iterations
            R = min(r + method.kwargs.get("oversampling", 20), short)
            work = 8 * (q + 6) * short * R
            flop_fft = hankel_products(2 * (q + 1) * R)
            flop_blas = 12 * (q + 2) * short * R**2
        work += temporaries
        if refine:
            basis = 8 * long * r_eig
            if 2 * basis <= REFINEMENT_MEMORY and not method.streaming:
                refinement = 2 * basis
                flop_fft += hankel_products((2 * refine + 1) * r_eig)
                flop_blas += 12 * (refine + 1) * (long + short) * r_eig**2
            else:
                blocks = max(min(ceil(3 * basis / REFINEMENT_MEMORY), other), 1)
                refinement = 3 * basis / blocks + row_blocks + (0 if right else 8 * m * p * nfft)
                flop_fft += hankel_products((3 * refine + 1) * r_eig)
                flop_blas += (6 * refine + 4) * long * r_eig**2 + 12 * refine * short * r_eig**2
            work = max(work, refinement + 3 * 8 * short * r_eig + temporaries)
            if right:  # realization from groups of outputs of H V
                realization = 2 * 8 * long * r
                realization_blocks = max(min(ceil(realization / REFINEMENT_MEMORY), other), 1)
                realization /= realization_blocks
                realization += row_blocks if realization_blocks > 1 else 0
                work = max(work, realization + 8 * short * r_eig + temporaries)
                flop_fft += hankel_products(r)
                flop_blas += 4 * long * r**2
        elif right:
            work += 8 * short * r
            flop_fft += hankel_products(2 * r)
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
