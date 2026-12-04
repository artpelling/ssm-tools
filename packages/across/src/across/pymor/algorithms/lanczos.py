"""Thick-restart (block) Lanczos method for Hermitian |Operators|."""

import numpy as np
import scipy.linalg as spla
from pymor.algorithms.gram_schmidt import gram_schmidt
from pymor.core.defaults import defaults
from pymor.core.logger import getLogger
from pymor.operators.interface import Operator
from pymor.tools.random import new_rng


@defaults("block_size", "tol", "maxiter")
def lanczos(A, k=3, which="LM", b=None, ncv=None, block_size=1, tol=1e-12, maxiter=1000):
    r"""Approximate a few eigenvalues of a Hermitian linear |Operator| with the Lanczos method.

    Computes `k` eigenvalues `w` with corresponding orthonormal eigenvectors `v` of the
    Hermitian eigenvalue problem

    .. math::
        A v_i = w_i v_i

    with a thick-restart block Lanczos method :cite:`WS00` with full reorthogonalization.
    Only the |Operator| `A` is required, which is applied to blocks of `block_size` vectors at once.
    This is beneficial for operators with expensive applications that are cheaper per vector when
    applied to several vectors at once (e.g. FFT-based Hankel operators).

    In each restart cycle, the Lanczos basis is extended to (at most) `ncv` vectors, and the
    Ritz pairs are computed by a Rayleigh-Ritz procedure with the projected matrix
    :math:`V^H A V`, which is assembled from the inner products of the full reorthogonalization.
    The method restarts with the `k + (ncv - block_size - k) // 2` wanted Ritz vectors and the
    current residual block. The method stops when the residual norms
    :math:`\lVert A v_i - w_i v_i \rVert` of the wanted Ritz pairs are below `tol` times the
    magnitude of the largest Ritz value. Note that the tolerance is not relative to the respective
    eigenvalue, since small eigenvalues of Gramians are not more accurate than the rounding errors
    in the operator application, which are of the order of the largest eigenvalue.

    Parameters
    ----------
    A
        The Hermitian linear |Operator| for which the eigenvalues are to be computed. Hermiticity
        is not checked.
    k
        The number of eigenvalues and eigenvectors which are to be computed.
    which
        A string specifying which `k` eigenvalues and eigenvectors to compute:

        - `'LM'`: select eigenvalues with largest magnitude
        - `'LA'`: select algebraically largest eigenvalues
        - `'SA'`: select algebraically smallest eigenvalues

        For positive semi-definite operators, `'LM'` and `'LA'` are equivalent.
    b
        |VectorArray| of initial vectors for the Lanczos iteration. If not `None`, the block size is
        `len(b)`. Defaults to `block_size` random vectors.
    ncv
        Maximum size of the Lanczos basis. Has to satisfy
        `k + block_size <= ncv <= A.source.dim - block_size`.
        Default is `min(A.source.dim - block_size, max(2*k + block_size, 20))`.
        If no valid `ncv` exists (very small `A.source.dim`), the eigenvalue problem is solved
        densely.
    block_size
        Number of vectors to which `A` is applied at once. Ignored if `b` is given.
    tol
        Tolerance for the residual norms relative to the magnitude of the largest Ritz value.
        For operators with single precision data (e.g. a
        :class:`~across.fastoperators.NumbaHankelOperator` of `float32` Markov parameters), the
        residual norms stagnate at a higher level, so that a larger tolerance is required.
    maxiter
        The maximum number of restart cycles.

    Returns
    -------
    w
        A 1D |NumPy array| which contains the computed eigenvalues, ordered according to `which`.
    v
        A |VectorArray| which contains the computed eigenvectors.
    """
    logger = getLogger("across.pymor.algorithms.lanczos.lanczos")

    assert isinstance(A, Operator)
    assert A.linear
    assert not A.parametric
    assert A.source == A.range
    assert which in ("LM", "LA", "SA")
    assert 0 < k
    assert tol >= 0

    if b is None:
        assert block_size >= 1
        with new_rng(0):
            b = A.source.random(block_size, distribution="normal")
    else:
        assert b in A.source
        assert len(b) >= 1
        b = b.copy()
        block_size = len(b)

    n = A.source.dim
    assert k <= n
    if ncv is None:
        ncv = min(n - block_size, max(2 * k + block_size, 20))
    if ncv < k + block_size or n - block_size < ncv:
        logger.info(f"Problem too small for Lanczos (dim={n}, k={k}, block_size={block_size}). Solving it densely ...")
        return _dense_eigh(A, k, which)

    # Lanczos relation A V = V T + F Bres with V, F orthonormal and F orthogonal to V
    V = A.source.empty(reserve=ncv)
    F, _, _ = _orthonormalize(V, b)
    T = np.zeros((0, 0))
    Bres = np.zeros((block_size, 0))
    num_applications = 0
    nkeep = k + (ncv - block_size - k) // 2

    for i in range(1, maxiter + 1):
        # extend the Lanczos basis
        while len(V) + block_size <= ncv:
            nv = len(V)
            W = A.apply(F)
            num_applications += 1
            V.append(F)
            F, C, R = _orthonormalize(V, W)
            C_F = C[nv:]
            T_new = np.zeros((nv + block_size, nv + block_size), dtype=np.promote_types(T.dtype, C.dtype))
            T_new[:nv, :nv] = T
            T_new[:nv, nv:] = C[:nv]
            T_new[nv:, :nv] = C[:nv].conj().T
            T_new[nv:, nv:] = (C_F + C_F.conj().T) / 2
            T = T_new
            Bres = np.hstack([np.zeros((block_size, nv), dtype=R.dtype), R])

        # Rayleigh-Ritz
        ew, ev = spla.eigh(T)
        idx = _sort_ew(ew, which)
        ew, ev = ew[idx], ev[:, idx]
        res = spla.norm(Bres @ ev, axis=0)
        rres = res / max(np.abs(ew).max(), np.finfo(float).tiny)
        logger.info(f"Maximum of relative residual norms at step {i}: {rres[:k].max():.5e}")

        if np.all(rres[:k] <= tol):
            logger.info(f"Converged after {i} restarts ({num_applications} block applications of A).")
            break
        if i == maxiter:
            logger.warning(f"Lanczos method did not converge after {maxiter} restarts.")
            break

        # thick restart
        V = V.lincomb(ev[:, :nkeep])
        T = np.diag(ew[:nkeep])
        Bres = Bres @ ev[:, :nkeep]

    return ew[:k], V.lincomb(ev[:, :k])


def _orthonormalize(V, W, maxiter=4):
    r"""Orthonormalize the block `W` against the orthonormal `V` and itself.

    Returns `Q, C, R` such that `W = V C + Q R`, where `Q` is orthonormal and orthogonal to `V`.
    Block classical Gram-Schmidt with reorthogonalization is used for the projection onto `V`,
    :func:`~pymor.algorithms.gram_schmidt.gram_schmidt` for the orthonormalization within the
    block. Vectors in the span of `V` and `W` are replaced by random vectors.
    """
    Q = W.copy()
    nw = len(W)
    C = np.zeros((len(V), nw))
    R = np.eye(nw)
    refilled = False
    for i in range(maxiter):
        Ci = V.inner(Q)
        if i > 0 and not refilled and (Ci.size == 0 or np.abs(Ci).max() <= 100 * np.finfo(Ci.dtype).eps):
            break
        if len(V) > 0:
            Q -= V.lincomb(Ci)
        Q, Ri = gram_schmidt(Q, return_R=True, atol=0, rtol=0, check=False, copy=False)
        refilled = len(Q) < nw
        if refilled:  # exactly linearly dependent vectors have been removed
            Ri = np.vstack([Ri, np.zeros((nw - len(Q), Ri.shape[1]), dtype=Ri.dtype)])
            Q.append(Q.space.random(nw - len(Q), distribution="normal"))
        dtype = np.promote_types(np.promote_types(C.dtype, Ci.dtype), Ri.dtype)
        C = C.astype(dtype, copy=False) + Ci @ R
        R = Ri @ R
    return Q, C, R


def _dense_eigh(A, k, which):
    from pymor.algorithms.to_matrix import to_matrix

    ew, ev = spla.eigh(to_matrix(A, format="dense"))
    idx = _sort_ew(ew, which)[:k]
    return ew[idx], A.source.from_numpy(ev[:, idx])


def _sort_ew(ew, which):
    if which == "LM":
        return np.argsort(-np.abs(ew), kind="stable")
    elif which == "LA":
        return np.argsort(-ew, kind="stable")
    elif which == "SA":
        return np.argsort(ew, kind="stable")
    else:
        raise ValueError
