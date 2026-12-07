"""Thick-restart (block) Lanczos method for Hermitian |Operators|."""

import numpy as np
import scipy.linalg as spla
from pymor.algorithms.gram_schmidt import gram_schmidt
from pymor.core.defaults import defaults
from pymor.core.logger import getLogger
from pymor.operators.interface import Operator
from pymor.tools.random import new_rng

from across.pymor.tools.blocking import apply_blockwise


@defaults("block_size", "tol", "maxiter", "dense_warning_dim")
def lanczos(
    A,
    k=3,
    which="LM",
    b=None,
    l=None,
    maxiter=1000,
    tol=1e-12,
    block_size=1,
    state=None,
    return_state=False,
    dense_warning_dim=1000,
):
    r"""Approximate a few eigenvalues of a Hermitian linear |Operator| with the Lanczos method.

    Computes `k` eigenvalues `w` with corresponding orthonormal eigenvectors `v` of the
    Hermitian eigenvalue problem

    .. math::
        A v_i = w_i v_i

    with a thick-restart block Lanczos method :cite:`WS00` with full reorthogonalization.
    Only the |Operator| `A` is required, which is applied to blocks of `block_size` vectors at once.
    This is beneficial for operators with expensive applications that are cheaper per vector when
    applied to several vectors at once (e.g. FFT-based Hankel operators).

    In each restart cycle, the Lanczos basis is extended to (at most) `l` vectors, and the
    Ritz pairs are computed by a Rayleigh-Ritz procedure with the projected matrix
    :math:`V^H A V`, which is assembled from the inner products of the full reorthogonalization.
    The method restarts with the `k + (l - block_size - k) // 2` wanted Ritz vectors and the
    current residual block. The method stops when the residual norms
    :math:`\lVert A v_i - w_i v_i \rVert` of the wanted Ritz pairs are below `tol` times the
    magnitude of the largest Ritz value. Note that the tolerance is not relative to the respective
    eigenvalue, since small eigenvalues of Gramians are not more accurate than the rounding errors
    in the operator application, which are of the order of the largest eigenvalue.

    The Lanczos basis is preallocated for `l` vectors. The final Lanczos decomposition can be
    returned (`return_state=True`) and passed as `state` to a subsequent call with a larger `k`
    (and `l`), which then continues from it (warm start) instead of starting from scratch.

    If the problem is too small for the Lanczos method (i.e. `A.source.dim < k + 2 * block_size`),
    the eigenvalue problem is solved densely, where the dense matrix is obtained from
    :meth:`~pymor.operators.interface.Operator.as_range_array` if the operator implements it
    (e.g. :class:`~across.pymor.operators.hankel.HankelGramianOperator`) or by applying the
    operator to the identity blockwise otherwise. A warning is logged if the dimension is at
    least `dense_warning_dim`.

    The argument names follow :func:`~pymor.algorithms.eigs.eigs` (`l` and `maxiter`; `l`
    corresponds to `ncv` of :func:`scipy.sparse.linalg.eigsh`).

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
        `len(b)`. Defaults to `block_size` random vectors. Ignored if `state` is given.
    l
        Maximum size of the Lanczos basis. Default is `max(2*k + 4*block_size, 20)`, such that
        each restart cycle extends the basis by several blocks also for small `k`. If
        `l < k + block_size`, a warning is logged and `l` is increased to `k + block_size`.
        `l` is decreased to `A.source.dim - block_size` if necessary.
    maxiter
        The maximum number of restart cycles.
    tol
        Tolerance for the residual norms relative to the magnitude of the largest Ritz value.
    block_size
        Number of vectors to which `A` is applied at once. Ignored if `b` or `state` is given.
    state
        Lanczos decomposition returned by a previous call with `return_state=True` for the same
        operator to continue from.
    return_state
        If `True`, also return the final Lanczos decomposition.
    dense_warning_dim
        Minimum dimension for which a warning is logged if the problem is solved densely.

    Returns
    -------
    w
        A 1D |NumPy array| which contains the computed eigenvalues, ordered according to `which`.
    v
        A |VectorArray| which contains the computed eigenvectors.
    state
        The final Lanczos decomposition (only if `return_state` is `True`; `None` if the problem was
        solved densely).
    """
    logger = getLogger("across.pymor.algorithms.lanczos.lanczos")

    assert isinstance(A, Operator)
    assert A.linear
    assert not A.parametric
    assert A.source == A.range
    assert which in ("LM", "LA", "SA")
    assert 0 < k
    assert tol >= 0

    if state is not None:
        block_size = len(state["F"])
    elif b is not None:
        assert b in A.source
        assert len(b) >= 1
        block_size = len(b)
    assert block_size >= 1

    n = A.source.dim
    assert k <= n
    if l is None:
        l = max(2 * k + 4 * block_size, 20)
    elif l < k + block_size:
        logger.warning(f"Increasing l={l} to k + block_size = {k + block_size}.")
        l = k + block_size
    l = min(l, n - block_size)
    if l < k + block_size:
        log = logger.warning if n >= dense_warning_dim else logger.info
        log(f"Problem too small for Lanczos (dim={n}, k={k}, block_size={block_size}). Solving it densely ...")
        w, v = _dense_eigh(A, k, which)
        return (w, v, None) if return_state else (w, v)

    # Lanczos relation A V = V T + F Bres with V, F orthonormal and F orthogonal to V
    V = A.source.empty(reserve=l)
    T = np.zeros((l, l))
    Bres = np.zeros((block_size, l))
    if state is None:
        if b is None:
            with new_rng(0):
                b = A.source.random(block_size, distribution="normal")
        F, _, _ = _orthonormalize(V, b.copy())
    else:
        assert state["V"] in A.source
        nv = len(state["V"])
        T = T.astype(np.promote_types(T.dtype, state["T"].dtype))
        Bres = Bres.astype(np.promote_types(Bres.dtype, state["Bres"].dtype))
        if nv + block_size > l:  # thick restart of the previous decomposition
            nv = k + (l - block_size - k) // 2
            ew, ev = spla.eigh(state["T"])
            ev = ev[:, _sort_ew(ew, which)[:nv]]
            V.append(state["V"].lincomb(ev))
            T[:nv, :nv] = np.diag(ew[_sort_ew(ew, which)[:nv]])
            Bres[:, :nv] = state["Bres"] @ ev
        else:
            V.append(state["V"])
            T[:nv, :nv] = state["T"]
            Bres[:, :nv] = state["Bres"]
        F = state["F"].copy()
        logger.info(f"Continuing from a Lanczos decomposition of size {len(V)}.")

    num_applications = 0
    nkeep = k + (l - block_size - k) // 2

    for i in range(1, maxiter + 1):
        # extend the Lanczos basis
        while len(V) + block_size <= l:
            nv = len(V)
            W = A.apply(F)
            num_applications += 1
            V.append(F)
            F, C, R = _orthonormalize(V, W)
            del W
            dtype = np.promote_types(np.promote_types(T.dtype, C.dtype), R.dtype)
            if dtype != T.dtype:
                T, Bres = T.astype(dtype), Bres.astype(dtype)
            C_F = C[nv:]
            T[:nv, nv : nv + block_size] = C[:nv]
            T[nv : nv + block_size, :nv] = C[:nv].conj().T
            T[nv : nv + block_size, nv : nv + block_size] = (C_F + C_F.conj().T) / 2
            Bres[:, :nv] = 0
            Bres[:, nv : nv + block_size] = R

        # Rayleigh-Ritz
        nv = len(V)
        ew, ev = spla.eigh(T[:nv, :nv])
        idx = _sort_ew(ew, which)
        ew, ev = ew[idx], ev[:, idx]
        res = spla.norm(Bres[:, :nv] @ ev, axis=0)
        rres = res / max(np.abs(ew).max(), np.finfo(float).tiny)
        logger.info(f"Maximum of relative residual norms at step {i}: {rres[:k].max():.5e}")

        if np.all(rres[:k] <= tol):
            logger.info(f"Converged after {i} restarts ({num_applications} block applications of A).")
            break
        if i == maxiter:
            logger.warning(f"Lanczos method did not converge after {maxiter} restarts.")
            break

        # thick restart in the preallocated basis
        Vkeep = V.lincomb(ev[:, :nkeep])
        del V
        V = A.source.empty(reserve=l)
        V.append(Vkeep, remove_from_other=True)
        del Vkeep
        T[:] = 0
        T[:nkeep, :nkeep] = np.diag(ew[:nkeep])
        Bres[:, :nkeep] = Bres[:, :nv] @ ev[:, :nkeep]
        Bres[:, nkeep:] = 0

    X = V.lincomb(ev[:, :k])
    if return_state:
        return ew[:k], X, {"V": V, "T": T[:nv, :nv].copy(), "F": F, "Bres": Bres[:, :nv].copy()}
    return ew[:k], X


def _orthonormalize(V, W, maxiter=4):
    r"""Orthonormalize the block `W` against the orthonormal `V` and itself.

    Returns `Q, C, R` such that `W = V C + Q R`, where `Q` is orthonormal and orthogonal to `V`.
    Block classical Gram-Schmidt with reorthogonalization is used for the projection onto `V`,
    :func:`~pymor.algorithms.gram_schmidt.gram_schmidt` for the orthonormalization within the
    (small) block. Vectors in the span of `V` and `W` are replaced by random vectors.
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
    if type(A).as_range_array is not Operator.as_range_array:
        M = A.as_range_array().to_numpy()
    else:
        M = apply_blockwise(A, A.source.from_numpy(np.eye(A.source.dim))).to_numpy()
    ew, ev = spla.eigh(M, overwrite_a=True)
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
