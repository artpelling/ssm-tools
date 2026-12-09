r"""Refinement of approximate singular subspaces by subspace iteration.

Methods that compute singular values of an operator :math:`A` from the eigenvalues of its Gramian
:math:`A^H A` (e.g. dense eigendecomposition, Lanczos or Nyström methods) cannot resolve singular
values below roughly :math:`\sqrt{\varepsilon}\sigma_1`, since rounding errors of the order of
:math:`\varepsilon \sigma_1^2` are committed in the Gramian. The algorithms in this module refine
an approximate basis of right singular vectors by subspace iteration through :math:`A` itself
followed by a Rayleigh-Ritz procedure, which resolves singular values down to roughly
:math:`\varepsilon \sigma_1`.
"""

import numpy as np
import scipy.linalg as spla
from pymor.algorithms.chol_qr import shifted_chol_qr
from pymor.algorithms.gram_schmidt import gram_schmidt
from pymor.bindings.scipy import svd_lapack_driver
from pymor.core.defaults import defaults
from pymor.core.logger import getLogger
from pymor.operators.block import BlockColumnOperator, BlockRowOperator
from pymor.operators.constructions import AdjointOperator
from pymor.operators.interface import Operator
from pymor.vectorarrays.interface import VectorArray

from across.pymor.tools.blocking import apply_blockwise


@defaults("iterations", "qr_method")
def refine_svd(
    A, V, iterations=1, A_adj=None, return_left=False, qr_method="shifted_chol_qr", qr_opts=None, block_size=None
):
    r"""Refine approximate right singular vectors of an |Operator| by subspace iteration.

    Starting from :math:`Z_0 = \operatorname{orth}(V)`, `iterations` stabilized subspace iterations

    .. math::
        Q_j = \operatorname{orth}(A Z_{j-1}), \quad Z_j = \operatorname{orth}(A^H Q_j)

    are performed, followed by a Rayleigh-Ritz procedure: with the QR decomposition
    :math:`A Z = Q R` of the final iterate :math:`Z` and the SVD :math:`R = \tilde{U} \Sigma W^H`,
    the refined singular values are :math:`\Sigma`, the refined right singular vectors are
    :math:`Z W` and the refined left singular vectors are :math:`Q \tilde{U}`.

    The singular values of :math:`R` are accurate to about :math:`\varepsilon \sigma_1` when
    :math:`Z` spans an accurate right singular subspace. The subspace iteration improves the
    span of `V` (which may be inaccurate for singular values below
    :math:`\sqrt{\varepsilon}\sigma_1` if it was computed from the Gramian) and is essential for
    the improvement; the Rayleigh-Ritz procedure alone does not suffice. An oversampled `V`
    improves the convergence of the trailing singular vectors.

    With :math:`r` = `len(V)`, the algorithm requires `iterations + 1` applications of `A` and
    `iterations` applications of `A_adj` to blocks of :math:`r` vectors, and stores :math:`r`
    vectors in `A.range` and :math:`r` vectors in `A.source`. The operators are applied to blocks
    of at most `block_size` vectors (see :func:`~across.pymor.tools.blocking.apply_blockwise`), so
    that their temporaries are bounded. See :func:`refine_svd_streaming` for a variant that does
    not store a basis of `A.range`.

    Parameters
    ----------
    A
        The linear |Operator| :math:`A`.
    V
        |VectorArray| in `A.source` spanning the approximate right singular subspace, e.g. the
        eigenvectors of the Gramian :math:`A^H A`. Does not have to be orthonormal.
    iterations
        Number of subspace iterations.
    A_adj
        The adjoint |Operator| :math:`A^H`. If `None`, :math:`A^H` is applied via `A.apply_adjoint`
        (no adjoint operator is constructed).
    return_left
        If `True`, also return the left singular vectors.
    qr_method
        QR method used for orthonormalization. Either `'shifted_chol_qr'` (default, as in
        :class:`~pymor.reductors.era.RandomizedERAReductor`) or `'gram_schmidt'`.
    qr_opts
        Dict of additional arguments for the QR method.
    block_size
        Maximum number of vectors to which `A` and `A_adj` are applied at once. If `None`, the
        default of :func:`~across.pymor.tools.blocking.block_slices` is used.

    Returns
    -------
    U
        |VectorArray| in `A.range` containing the refined left singular vectors (only if
        `return_left` is `True`).
    s
        One-dimensional |NumPy array| of the refined singular values in descending order.
    Vr
        |VectorArray| in `A.source` containing the refined right singular vectors.
    """
    logger = getLogger("across.pymor.algorithms.svd_refinement.refine_svd")

    assert isinstance(A, Operator)
    assert A.linear
    assert not A.parametric
    assert isinstance(V, VectorArray)
    assert V in A.source
    assert iterations >= 0
    assert qr_method in ("gram_schmidt", "shifted_chol_qr")
    if A_adj is None:
        A_adj = AdjointOperator(A)
    else:
        assert A_adj.source == A.range and A_adj.range == A.source

    def orth(X, return_R=False):
        return _orth(X, qr_method, qr_opts, return_R=return_R)

    def apply(op, X):
        return apply_blockwise(op, X, block_size=block_size)

    Z = orth(V.copy())
    for i in range(iterations):
        with logger.block(f"Subspace iteration {i + 1} ..."):
            Q = orth(apply(A, Z))
            Z = orth(apply(A_adj, Q))
            del Q

    with logger.block("Rayleigh-Ritz procedure ..."):
        Q, R = orth(apply(A, Z), return_R=True)
        Ur, s, Wh = spla.svd(R, lapack_driver=svd_lapack_driver())
        Vr = Z.lincomb(Wh.conj().T)

    if return_left:
        return Q.lincomb(Ur), s, Vr
    else:
        return s, Vr


@defaults("iterations", "qr_method")
def refine_svd_streaming(A, V, iterations=1, A_adj=None, qr_method="shifted_chol_qr", qr_opts=None, block_size=None):
    r"""Refine approximate right singular vectors by subspace iteration streaming over row blocks.

    This is a memory-lean variant of :func:`refine_svd` for an |Operator| given by row blocks

    .. math::
        A = \begin{bmatrix} A_1 \\ \vdots \\ A_b \end{bmatrix},

    e.g. obtained from :func:`~across.pymor.operators.hankel.hankel_row_blocks`. It never stores a
    basis of the range of :math:`A`, but only one row block :math:`A_i Z` at a time.

    The R-factor of the QR decomposition :math:`A Z = Q R` is computed by a streaming TSQR, i.e.
    the R-factor is updated by a Householder QR decomposition of
    :math:`\begin{bmatrix} R \\ A_i Z\end{bmatrix}` for each row block. In each subspace iteration,
    the row blocks of :math:`Q = (A Z) R^{-1}` are recomputed on the fly while accumulating

    .. math::
        A^H Q = \sum_{i=1}^b A_i^H \big( (A_i Z) R^{-1} \big),

    which is then orthonormalized to obtain the next iterate :math:`Z`. The final Rayleigh-Ritz
    procedure only requires the R-factor of :math:`A Z`.

    With :math:`r` = `len(V)`, the algorithm requires `2 * iterations + 1` applications of the
    row blocks :math:`A_i` and `iterations` applications of their adjoints to blocks of :math:`r`
    vectors, as well as :math:`\mathcal{O}(r^2)` operations per row of :math:`A` and iteration.
    Only :math:`2r` vectors in `A.source`, (at most two copies of) one row block of :math:`r`
    vectors and :math:`r \times r` matrices are stored. The row blocks and their adjoints are
    applied to blocks of at most `block_size` vectors (see
    :func:`~across.pymor.tools.blocking.apply_blockwise`), so that their temporaries are bounded.
    For the row blocks of a Hankel operator, splitting the outputs (see
    :func:`~across.pymor.operators.hankel.hankel_row_blocks`) is more efficient than splitting the
    time shifts, since the adjoints of the row blocks are smaller Hankel operators then.

    Parameters
    ----------
    A
        The :class:`~pymor.operators.block.BlockColumnOperator` of row blocks of :math:`A`.
        The range of the row blocks must support `to_numpy`.
    V
        |VectorArray| in `A.source` spanning the approximate right singular subspace.
        Does not have to be orthonormal.
    iterations
        Number of subspace iterations.
    A_adj
        The :class:`~pymor.operators.block.BlockRowOperator` :math:`A^H`. If `None`, the adjoints
        of the blocks of `A` are applied via their `apply_adjoint` methods (no adjoint operators
        are constructed).
    qr_method
        QR method used for the orthonormalization in `A.source`. Either `'shifted_chol_qr'`
        (default) or `'gram_schmidt'`.
    qr_opts
        Dict of additional arguments for the QR method.
    block_size
        Maximum number of vectors to which the row blocks and their adjoints are applied at once.
        If `None`, the default of :func:`~across.pymor.tools.blocking.block_slices` is used.

    Returns
    -------
    s
        One-dimensional |NumPy array| of the refined singular values in descending order.
    Vr
        |VectorArray| in `A.source` containing the refined right singular vectors.
    """
    logger = getLogger("across.pymor.algorithms.svd_refinement.refine_svd_streaming")

    assert isinstance(A, BlockColumnOperator)
    assert A.linear
    assert not A.parametric
    assert isinstance(V, VectorArray)
    assert V in A.source
    assert iterations >= 0
    assert qr_method in ("gram_schmidt", "shifted_chol_qr")
    blocks = A.blocks[:, 0]
    if A_adj is None:
        adjoint_blocks = [AdjointOperator(op) for op in blocks]
    else:
        assert isinstance(A_adj, BlockRowOperator)
        assert A_adj.source == A.range and A_adj.range == A.source
        adjoint_blocks = A_adj.blocks[0, :]

    def apply(op, X):
        return apply_blockwise(op, X, block_size=block_size)

    def orth(X):
        return _orth(X, qr_method, qr_opts)

    def tsqr_r(Z):
        R = np.zeros((0, len(Z)))
        for op in blocks:
            Y = apply(op, Z).to_numpy()
            R = spla.qr(np.vstack([R, Y]), mode="r", overwrite_a=True)[0][: len(Z)]
            del Y
        if len(R) < len(Z):
            R = np.vstack([R, np.zeros((len(Z) - len(R), len(Z)), dtype=R.dtype)])
        return R

    Z = orth(V.copy())
    for i in range(iterations):
        with logger.block(f"Subspace iteration {i + 1} ..."):
            R = tsqr_r(Z)
            Rinv = _triangular_inverse(R)
            X = A.source.zeros(len(Z))
            for op, op_adj in zip(blocks, adjoint_blocks, strict=True):
                X += apply(op_adj, apply(op, Z).lincomb(Rinv))
            Z = orth(X)

    with logger.block("Rayleigh-Ritz procedure ..."):
        R = tsqr_r(Z)
        s, Wh = spla.svd(R, lapack_driver=svd_lapack_driver())[1:]
        Vr = Z.lincomb(Wh.conj().T)

    return s, Vr


def _orth(X, qr_method, qr_opts, return_R=False):
    if qr_method == "gram_schmidt":
        return gram_schmidt(X, return_R=return_R, atol=0, rtol=0, check=False, copy=False, **(qr_opts or {}))
    else:
        return shifted_chol_qr(X, return_R=return_R, copy=False, **(qr_opts or {}))


def _triangular_inverse(R):
    d = np.abs(np.diag(R))
    if np.any(d == 0):  # exactly singular R, e.g. for zero columns
        R = R.copy()
        R[np.diag_indices_from(R)] += np.where(d == 0, max(d.max(), 1) * np.finfo(R.dtype).eps, 0)
    return spla.solve_triangular(R, np.eye(len(R), dtype=R.dtype))
