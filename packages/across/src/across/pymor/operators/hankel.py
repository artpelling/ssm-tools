"""Gramian |Operators| of block Hankel operators and related helpers.

The block Hankel matrix :math:`H` of a sequence of Markov parameters is represented in pyMOR by
:class:`~pymor.operators.numpy.NumpyHankelOperator`. This module provides the |Operator| of its
Gramians :math:`H^H H` and :math:`H H^H` with matrix-free application via (fast) Hankel
matrix-vector products and with an exact dense assembly that never forms :math:`H`, as well as
helpers to construct Hankel operators from Markov parameters, to split them into row blocks and
to extract their first block row and column.
"""

import numpy as np
from pymor.core.cache import CacheableObject, cached
from pymor.operators.block import BlockColumnOperator
from pymor.operators.constructions import AdjointOperator, ConcatenationOperator
from pymor.operators.interface import Operator
from pymor.operators.numpy import NumpyHankelOperator

from across.pymor.tools.blocking import apply_blockwise


def markov_hankel_operator(data, force_stability=True, operator_class=None):
    r"""Construct the block Hankel |Operator| of Markov parameters as in pyMOR's ERA reductors.

    For `n` Markov parameters :math:`h_1, \dots, h_n`, two conventions are used by
    :class:`~pymor.reductors.era.ERAReductor`:

    - `force_stability=True`: the Markov parameters are zero-padded to obtain the square block
      Hankel matrix with :math:`s = n` block rows and columns, i.e.
      `NumpyHankelOperator(data)`.
    - `force_stability=False`: no padding is used and :math:`s = \lceil n/2 \rceil` block rows
      and :math:`n - s + 1` block columns, i.e. `NumpyHankelOperator(data[:s], r=data[s-1:])`.

    Parameters
    ----------
    data
        |NumPy array| of shape `(n,)` or `(n, p, m)` containing the Markov parameters.
    force_stability
        Whether to zero-pad the Markov parameters (see above).
    operator_class
        Subclass of :class:`~pymor.operators.numpy.NumpyHankelOperator` to instantiate,
        e.g. :class:`~across.fastoperators.NumbaHankelOperator`.
        Defaults to :class:`~pymor.operators.numpy.NumpyHankelOperator`.

    Returns
    -------
    H
        The Hankel |Operator|.
    """
    assert isinstance(data, np.ndarray)
    operator_class = operator_class or NumpyHankelOperator
    assert issubclass(operator_class, NumpyHankelOperator)
    if data.ndim == 1:
        data = data.reshape(-1, 1, 1)
    assert data.ndim == 3
    if force_stability:
        return operator_class(data)
    s = (data.shape[0] + 1) // 2
    return operator_class(data[:s], r=data[s - 1 :])


def hankel_sequence(hankel):
    r"""Return the sequence of blocks defining a block Hankel |Operator|.

    The block Hankel matrix :math:`H` with :math:`k` block rows and :math:`l` block columns is
    defined by a sequence :math:`g_0, \dots, g_{k+l-2}` of :math:`p \times m` blocks via
    :math:`H_{ij} = g_{i+j}`. For a |NumpyHankelOperator| with first block column `c` and last block
    row `r` it holds `g = concatenate((c, r[1:]))`.

    Parameters
    ----------
    hankel
        The |NumpyHankelOperator|.

    Returns
    -------
    g
        |NumPy array| of shape `(k + l - 1, p, m)`.
    """
    assert isinstance(hankel, NumpyHankelOperator)
    return np.concatenate((hankel.c, hankel.r[1:]), axis=0)


def hankel_row_blocks(hankel, num_blocks, split="time"):
    r"""Split a block Hankel |Operator| into row blocks.

    Each row block of a Hankel matrix is again a Hankel matrix. The row blocks are returned as a
    :class:`~pymor.operators.block.BlockColumnOperator`, whose blocks are of the same class as
    `hankel` (e.g. :class:`~across.fastoperators.NumbaHankelOperator`). The stacked row blocks
    are a row permutation of `hankel` (for `split='outputs'`) or equal to `hankel`
    (for `split='time'`). In particular, singular values and right singular vectors are the same.

    Parameters
    ----------
    hankel
        The |NumpyHankelOperator| to split.
    num_blocks
        Number of row blocks.
    split
        - `'time'`: split the block rows (time shifts) into `num_blocks` contiguous ranges.
          Each block is a Hankel operator with fewer block rows.
        - `'outputs'`: split the outputs (rows of the Markov parameters) into `num_blocks` groups.
          Each block is a Hankel operator of Markov parameters with fewer outputs.

    Returns
    -------
    The :class:`~pymor.operators.block.BlockColumnOperator` of row blocks.
    """
    assert isinstance(hankel, NumpyHankelOperator)
    assert split in ("time", "outputs")
    k, p, _ = hankel.c.shape
    l = hankel.r.shape[0]
    assert 0 < num_blocks <= (k if split == "time" else p)
    blocks = []
    if split == "time":
        g = hankel_sequence(hankel)
        for b, ind in enumerate(np.array_split(np.arange(k), num_blocks)):
            i0, i1 = ind[0], ind[-1] + 1
            blocks.append(
                hankel.with_(c=g[i0:i1], r=g[i1 - 1 : i1 - 1 + l], name=hankel.name and f"{hankel.name}_rows_{b}")
            )
    else:
        for b, ind in enumerate(np.array_split(np.arange(p), num_blocks)):
            o0, o1 = ind[0], ind[-1] + 1
            blocks.append(
                hankel.with_(
                    c=hankel.c[:, o0:o1], r=hankel.r[:, o0:o1], name=hankel.name and f"{hankel.name}_outputs_{b}"
                )
            )
    return BlockColumnOperator(blocks, name=hankel.name and f"{hankel.name}_row_blocks")


class HankelGramianOperator(Operator, CacheableObject):
    r"""Gramian of a block Hankel operator.

    For the block Hankel matrix

    .. math::
        H =
            \begin{bmatrix}
                g_0     & g_1    & \cdots & g_{l-1} \\
                g_1     & g_2    & \cdots & g_l \\
                \vdots  & \vdots &        & \vdots \\
                g_{k-1} & g_k    & \cdots & g_{k+l-2}
            \end{bmatrix} \in \mathbb{C}^{kp \times lm},
        \quad g_t \in \mathbb{C}^{p \times m},

    represented by a :class:`~pymor.operators.numpy.NumpyHankelOperator`, this |Operator|
    represents the right Gramian :math:`G = H^H H \in \mathbb{C}^{lm \times lm}` (`side='right'`)
    or the left Gramian :math:`G = H H^H \in \mathbb{C}^{kp \times kp}` (`side='left'`).
    Its eigenvalues are the squared singular values of :math:`H` and its eigenvectors are the right
    or left singular vectors of :math:`H`, respectively.

    The operator is applied matrix-free as :math:`H^H (H U)` or :math:`H (H^H U)` using the
    `apply` and `apply_adjoint` methods of `hankel` (FFT-based for |NumpyHankelOperator| and
    :class:`~across.fastoperators.NumbaHankelOperator`, which share one cached FFT between both).
    No adjoint Hankel operator (with its own FFT) is built (see :attr:`hankel_adjoint`). The
    operator is applied to blocks of at most `block_size` vectors at once (see
    :func:`~across.pymor.tools.blocking.apply_blockwise`), so that the temporaries of the FFT-based
    Hankel applications on the larger side are bounded by a few times `block_size` vectors.

    Additionally, the dense Gramian matrix can be assembled exactly (up to rounding) with
    :math:`\mathcal{O}(l^2 m^2 p)` operations and :math:`\mathcal{O}(l^2 m^2)` memory without
    forming :math:`H`, see :meth:`gramian_matrix`. It is used by :meth:`as_range_array` and
    :meth:`as_source_array`. Note that :meth:`~pymor.operators.interface.Operator.assemble` returns
    the operator itself to keep the matrix-free representation.

    Parameters
    ----------
    hankel
        The |NumpyHankelOperator| :math:`H` (or an instance of a subclass, such as
        :class:`~across.fastoperators.NumbaHankelOperator`). See :func:`markov_hankel_operator`
        for constructing the Hankel operators used by the ERA reductors.
    side
        - `'right'`: :math:`G = H^H H` acting on `hankel.source`,
        - `'left'`: :math:`G = H H^H` acting on `hankel.range`,
        - `'auto'`: the smaller of both Gramians (`'right'` if
          `hankel.source.dim <= hankel.range.dim`).
    block_size
        Maximum number of vectors to which the Hankel operators are applied at once. If `None`,
        the default of :func:`~across.pymor.tools.blocking.block_slices` is used.
    name
        Name of the operator.
    """

    cache_region = "memory"
    linear = True

    def __init__(self, hankel, side="right", block_size=None, name=None):
        assert isinstance(hankel, NumpyHankelOperator)
        assert side in ("right", "left", "auto")
        assert block_size is None or block_size >= 1
        if side == "auto":
            side = "right" if hankel.source.dim <= hankel.range.dim else "left"
        name = name or (hankel.name and f"{hankel.name}_gramian_{side}")
        self.hankel = hankel
        self.side = side
        self.block_size = block_size
        self.name = name
        self.source = self.range = hankel.source if side == "right" else hankel.range
        if side == "right":
            self._product = ConcatenationOperator((AdjointOperator(hankel), hankel))
        else:
            self._product = ConcatenationOperator((hankel, AdjointOperator(hankel)))

    @property
    def H(self):
        return self

    @property
    def hankel_adjoint(self):
        """The adjoint of `hankel`, applied via `hankel.apply_adjoint`.

        It is an :class:`~pymor.operators.constructions.AdjointOperator`. Unlike `hankel.H`, it
        does not store reordered data or compute a second FFT.
        """
        return self._product.operators[0 if self.side == "right" else 1]

    def apply(self, U, mu=None):
        assert U in self.source
        return apply_blockwise(self._product, U, block_size=self.block_size)

    def apply_adjoint(self, V, mu=None):
        return self.apply(V, mu=mu)

    def as_range_array(self, mu=None):
        """Return the dense Gramian as a |VectorArray| (see :meth:`gramian_matrix`)."""
        return self.range.make_array(self.gramian_matrix())

    def as_source_array(self, mu=None):
        """Return the dense Gramian as a |VectorArray| (see :meth:`gramian_matrix`)."""
        return self.source.make_array(self.gramian_matrix())

    def gramian_matrix(self):
        r"""Assemble the dense Gramian matrix without forming the Hankel matrix.

        For `side='right'`, the :math:`m \times m` block :math:`(a, b)` of :math:`G = H^H H` is

        .. math::
            G_{ab} = \sum_{i=0}^{k-1} g_{i+a}^H g_{i+b},
            \quad a, b = 0, \dots, l-1,

        which satisfies the sliding window recurrence

        .. math::
            G_{ab} = G_{a+1,b+1} + g_a^H g_b - g_{a+k}^H g_{b+k}.

        The last block row is computed directly and the remaining blocks of the upper block
        triangle are obtained by a backward sweep over the block rows. For zero-padded Markov
        parameters (`force_stability=True`), the subtracted term vanishes, so that the sweep
        computes tail sums along the block diagonals of :math:`\Theta^H \Theta`, where
        :math:`\Theta` is the first block column. The backward direction only accumulates
        contributions of decreasing magnitude for decaying Markov parameters. The left Gramian is
        the right Gramian of :math:`H^H`, which is the Hankel matrix of the blocks :math:`g_t^H`.

        The computation is performed in double precision with :math:`\mathcal{O}(l^2 m^2 p)`
        operations (:math:`\mathcal{O}(l k m^2 p)` for the last block row, if not zero-padded).
        The result is not cached, since it may be large.

        Returns
        -------
        G
            The Gramian as a |NumPy array| of shape `(self.source.dim, self.source.dim)`.
        """
        self.logger.info(f"Assembling dense {self.side} Hankel Gramian of size {self.source.dim} ...")
        g = hankel_sequence(self.hankel)
        k, l = self.hankel.c.shape[0], self.hankel.r.shape[0]
        if self.side == "left":
            g = g.conj().transpose(0, 2, 1)
            k, l = l, k
        return _hankel_gramian(g, k, l)

    @cached
    def first_block_row(self):
        r"""First block row of the Hankel matrix.

        Returns
        -------
        |VectorArray| of length :math:`p` in `self.hankel.source` containing the conjugated rows of
        :math:`\begin{bmatrix} g_0 & \cdots & g_{l-1} \end{bmatrix}`, i.e. `R` such that
        `R.inner(V)` is the first block row times `V`.
        """
        l, p, m = self.hankel.r.shape
        g = hankel_sequence(self.hankel)[:l]
        return self.hankel.source.make_array(g.conj().transpose(0, 2, 1).reshape(l * m, p))

    @cached
    def first_block_column(self):
        r"""First block column of the Hankel matrix.

        Returns
        -------
        |VectorArray| of length :math:`m` in `self.hankel.range` containing the columns of
        :math:`\begin{bmatrix} g_0^T & \cdots & g_{k-1}^T \end{bmatrix}^T`, i.e. `C` such that
        `U.inner(C)` is `U` times the first block column.
        """
        k, p, m = self.hankel.c.shape
        return self.hankel.range.make_array(self.hankel.c.reshape(k * p, m).copy())


def _hankel_gramian(g, k, l):
    r"""Compute :math:`\sum_{i<k} g_{i+a}^H g_{i+b}` for block indices `a, b < l` (see above)."""
    N, p, m = g.shape
    assert N == k + l - 1
    dtype = np.promote_types(g.dtype, np.float64)
    g = np.asarray(g, dtype=dtype)
    nonzero = np.flatnonzero(np.any(g.reshape(N, -1) != 0, axis=1))
    nnz = nonzero[-1] + 1 if len(nonzero) else 0  # all blocks g[t] with t >= nnz are zero
    gT = np.ascontiguousarray(g.transpose(1, 0, 2).reshape(p, N * m))  # block t in columns t*m:(t+1)*m
    gH = g.conj().transpose(0, 2, 1)
    n = l * m
    G = np.zeros((n, n), dtype=dtype)

    # last block row, G[l-1, b] = sum_{i<k} g[i+l-1]^H g[i+b]
    last = G[n - m :]
    for i in range(min(k, nnz - l + 1)):
        last += gH[i + l - 1] @ gT[:, i * m : (i + l) * m]

    # backward sweep over the upper block triangle:
    # G[a, b] = G[a+1, b+1] + g[a]^H g[b] - g[a+k]^H g[b+k]
    for a in range(l - 2, -1, -1):
        rows, cols = slice(a * m, (a + 1) * m), slice(a * m, n - m)
        Ga = G[rows, cols]
        Ga[...] = G[(a + 1) * m : (a + 2) * m, (a + 1) * m :]
        if a < nnz:
            Ga += gH[a] @ gT[:, a * m : n - m]
        if a + k < nnz:
            Ga -= gH[a + k] @ gT[:, (a + k) * m : (l - 1 + k) * m]
        G[rows, n - m :] = last[:, rows].conj().T

    # lower block triangle and Hermitian diagonal blocks
    for a in range(l):
        rows = slice(a * m, (a + 1) * m)
        G[(a + 1) * m :, rows] = G[rows, (a + 1) * m :].conj().T
        G[rows, rows] = (G[rows, rows] + G[rows, rows].conj().T) / 2
    return G
