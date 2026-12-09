r"""Eigensystem Realization Algorithm reductors based on Gramians of the Hankel matrix.

The reductors in this module compute the dominant singular values and singular vectors of the
block Hankel matrix :math:`H \in \mathbb{R}^{ps \times ms}` of Markov parameters from the
eigendecomposition of the smaller of the two Gramians :math:`H^T H \in \mathbb{R}^{ms \times ms}`
or :math:`H H^T \in \mathbb{R}^{ps \times ps}`, see
:class:`~across.pymor.operators.hankel.HankelGramianOperator`. The reduced realization is
constructed from the singular vectors of this side only, so that the singular vectors of the
larger side are never formed.

Eigenvalues of Gramians can only be computed up to rounding errors of the order of
:math:`\varepsilon \sigma_1^2`, so that singular values below roughly
:math:`\sqrt{\varepsilon} \sigma_1` and the corresponding singular vectors are inaccurate. This
can be remedied by subspace iterations through the Hankel matrix itself, see
:mod:`~across.pymor.algorithms.svd_refinement`.

Single precision Markov parameters (e.g. with
:class:`~across.fastoperators.NumbaHankelOperator`) reduce the memory of the Hankel operator,
but the FFT of the Markov parameters is then only accurate to single precision, so that the
Hankel operator is perturbed by about :math:`10^{-7} \lVert H \rVert`. The vectors of the
Lanczos and Nyström methods are double precision anyway, so that single precision Markov
parameters do not speed up these methods. The refinement and the construction of the
realization always use a double precision Hankel operator of the (rounded) Markov parameters.
"""

import numpy as np
import scipy.linalg as spla
from pymor.algorithms.projection import project
from pymor.core.defaults import defaults
from pymor.models.iosys import LTIModel
from pymor.operators.constructions import AdjointOperator
from pymor.operators.numpy import NumpyMatrixOperator
from pymor.reductors.era import ERAReductorBase

from across.pymor.algorithms.lanczos import lanczos
from across.pymor.algorithms.nystrom import RandomizedNystrom
from across.pymor.algorithms.svd_refinement import refine_svd, refine_svd_streaming
from across.pymor.operators.hankel import HankelGramianOperator, hankel_row_blocks, markov_hankel_operator
from across.pymor.tools.blocking import apply_blockwise, block_slices


class GramERAReductorBase(ERAReductorBase):
    r"""Base class for Eigensystem Realization Algorithm reductors based on Hankel Gramians.

    This class implements the construction of the (tangentially projected) Hankel operator and its
    Gramian, the optional refinement of the singular values and vectors, the caching of the
    computed singular values and vectors and the construction of the reduced realization from the
    singular vectors of one side only. Subclasses only implement the computation of the dominant
    eigenpairs of the Gramian in :meth:`_compute_gram_eigenpairs`.

    Let :math:`H = U \Sigma V^T` be the (truncated) SVD of the Hankel matrix with :math:`k` block
    rows and let :math:`\Theta_R` and :math:`\Theta_C` denote its first block row and column.

    - With the left Gramian :math:`H H^T = U \Sigma^2 U^T` (`side='left'`), the realization is
      constructed from the observability factor :math:`U \Sigma^{1/2}` as in
      :class:`~pymor.reductors.era.ERAReductor`, i.e. :math:`A` is the least squares solution of
      the shift equations :math:`U_\uparrow \Sigma^{1/2} A = U_\downarrow \Sigma^{1/2}`, where
      :math:`U_\uparrow` and :math:`U_\downarrow` are :math:`U` without its last and first block
      row, :math:`C` is the first block row of :math:`U \Sigma^{1/2}` and
      :math:`B = \Sigma^{-1/2} U^T \Theta_C`.
    - With the right Gramian :math:`H^T H = V \Sigma^2 V^T` (`side='right'`), :math:`B` contains
      the first :math:`m` columns of the controllability factor :math:`\Sigma^{1/2} V^T` and
      :math:`C = \Theta_R V \Sigma^{-1/2}`. For `realization='era'` (default), :math:`A` is the
      same least squares solution as with the left Gramian, which is computed without forming
      :math:`U = H V \Sigma^{-1}`: with :math:`U_\uparrow^T U_\uparrow = I - U_l^T U_l`, where
      :math:`U_l = H_l V \Sigma^{-1}` is the last block row of :math:`U` (:math:`H_l` is the
      last block row of :math:`H`), and
      :math:`U_\uparrow^T U_\downarrow = \Sigma^{-1} V^T H^T S H V \Sigma^{-1}`, where :math:`S`
      shifts the block rows up by one and zeros the last one, it holds

      .. math::
          A = \Sigma^{-1/2} (I - U_l^T U_l)^{-1} \Sigma^{-1} V^T H^T S H V \Sigma^{-1}
          \Sigma^{1/2}.

      Without refinement, this requires the application of :math:`H` and :math:`H^T` to
      :math:`r` vectors (the cost of one application of the Gramian). With refinement, a
      more accurate variant based on row blocks of :math:`H V` is used, see
      :meth:`_right_era_realization`. For `realization='shift'`, :math:`A` is the
      least squares solution of the shift equations of the block columns of the controllability
      factor instead, which does not require Hankel applications. This realization is equal to
      the transposed realization that :class:`~pymor.reductors.era.ERAReductor` computes from the
      transposed Markov parameters, which can be less accurate than the realization of
      :class:`~pymor.reductors.era.ERAReductor` for :math:`p > m`.

    For `realization='era'`, both sides result in the realization of
    :class:`~pymor.reductors.era.ERAReductor` up to the signs of the singular vectors (i.e. up to
    a diagonal state-space transformation with entries :math:`\pm 1`) and rounding errors of the
    singular vectors.

    The singular values and vectors are computed once for the largest requested order and are
    reused for smaller orders. Subclasses may reuse previous computations for larger orders.

    Singular values of at most `rank_tol` times the largest singular value are considered as
    numerically zero. If the requested order exceeds the number of numerically nonzero singular
    values (the numerical rank), a warning is logged and the order is reduced to the numerical
    rank. By default, `rank_tol` is :math:`\sqrt{N \varepsilon}` without refinement (where
    :math:`N` is the dimension of the Gramian, i.e. the tolerance of
    :func:`numpy.linalg.matrix_rank` for the Gramian) and :math:`\max(ps, ms) \varepsilon` with
    refinement (the tolerance of :func:`numpy.linalg.matrix_rank` for :math:`H`).

    With `refinement_iterations > 0`, the singular values and vectors obtained from the Gramian
    are refined by subspace iterations through the Hankel operator (or its adjoint for
    `side='left'`), resolving singular values down to about :math:`\varepsilon \sigma_1`. For
    reduced order :math:`r`, the refinement starts from the :math:`r` +
    `refinement_oversampling` dominant eigenvectors of the Gramian. Two methods are available:

    - `'standard'`: :func:`~across.pymor.algorithms.svd_refinement.refine_svd`, which stores an
      orthonormal basis of :math:`r` + `refinement_oversampling` vectors of the larger side.
    - `'streaming'`: :func:`~across.pymor.algorithms.svd_refinement.refine_svd_streaming`, which
      splits the outputs of the Hankel operator (inputs for `side='left'`) into
      `refinement_blocks` groups (see :func:`~across.pymor.operators.hankel.hankel_row_blocks`)
      and only stores one row block of vectors of the larger side at a time.
    - `'auto'` (default): `'standard'` if its basis of the larger side (and one copy) fits into
      `refinement_memory` bytes, `'streaming'` otherwise.

    If `refinement_blocks` is `None`, the number of row blocks is chosen such that about three
    row blocks of vectors fit into `refinement_memory` bytes (at most the number of outputs).
    All Hankel operators are applied blockwise to bounded numbers of vectors (see
    :func:`~across.pymor.tools.blocking.apply_blockwise`).

    Attributes
    ----------
    data
        |NumPy array| that contains the first :math:`n` Markov parameters of an LTI system.
        Has to be one- or three-dimensional with either::

            data.shape == (n,)

        for scalar-valued Markov parameters or::

            data.shape == (n, p, m)

        for matrix-valued Markov parameters of dimension :math:`p\times m`, where
        :math:`m` is the number of inputs and :math:`p` is the number of outputs of the system.
    sampling_time
        A number that denotes the sampling time of the system (in seconds).
    force_stability
        Whether the Markov parameters are zero-padded to double the length in order to enforce
        Kung's stability assumption. See :cite:`K78`. Defaults to `True`.
    feedthrough
        (Optional) |Operator| or |Numpy array| of shape `(p, m)`. The zeroth Markov parameter that
        defines the feedthrough of the realization. Defaults to `None`.
    side
        The Gramian whose eigendecomposition is computed: `'right'` for :math:`H^T H`, `'left'`
        for :math:`H H^T` or `'auto'` for the smaller one (`'right'` if :math:`ms \leq ps`).
        After initialization, the attribute contains the resolved side.
    num_left
        Number of left (output) directions for tangential projection.
    num_right
        Number of right (input) directions for tangential projection.
    hankel_operator_class
        Subclass of :class:`~pymor.operators.numpy.NumpyHankelOperator` used for the (projected)
        Hankel operator, e.g. :class:`~across.fastoperators.NumbaHankelOperator`. Defaults to
        :class:`~pymor.operators.numpy.NumpyHankelOperator`.
    realization
        `'era'` or `'shift'`, see above. Only relevant for `side='right'`.
    rank_tol
        Relative tolerance for numerically zero singular values. If `None`, the default described
        above is used.
    refinement_iterations
        Number of subspace iterations for the refinement. Defaults to `0` (no refinement).
    refinement_oversampling
        Number of additional eigenvectors of the Gramian used as starting basis for the
        refinement.
    refinement_method
        `'auto'`, `'standard'` or `'streaming'`, see above.
    refinement_blocks
        Number of row blocks for `refinement_method='streaming'`. If `None`, it is chosen
        according to `refinement_memory`.
    refinement_memory
        Memory budget in bytes for the vectors of the larger side in the refinement (see above).
    qr_method
        QR method for the refinement (and the Nyström approximation), `'shifted_chol_qr'` or
        `'gram_schmidt'`. If `None`, the defaults of the algorithms (`'shifted_chol_qr'`) are
        used.
    qr_opts
        Dict of additional arguments for the QR method.
    hankel
        The (tangentially projected) Hankel |Operator|.
    gramian
        The :class:`~across.pymor.operators.hankel.HankelGramianOperator` of `hankel`.
    """

    @defaults("refinement_memory")
    def __init__(
        self,
        data,
        sampling_time,
        force_stability=True,
        feedthrough=None,
        side="auto",
        num_left=None,
        num_right=None,
        hankel_operator_class=None,
        realization="era",
        rank_tol=None,
        refinement_iterations=0,
        refinement_oversampling=10,
        refinement_method="auto",
        refinement_blocks=None,
        refinement_memory=2**31,
        qr_method=None,
        qr_opts=None,
    ):
        super().__init__(data, sampling_time, force_stability=force_stability, feedthrough=feedthrough)
        _, p, m = self.data.shape
        assert side in ("auto", "right", "left")
        assert num_left is None or isinstance(num_left, int) and 0 < num_left <= p
        assert num_right is None or isinstance(num_right, int) and 0 < num_right <= m
        assert realization in ("era", "shift")
        assert rank_tol is None or rank_tol >= 0
        assert isinstance(refinement_iterations, int) and not isinstance(refinement_iterations, bool)
        assert refinement_iterations >= 0
        assert refinement_oversampling >= 0
        assert refinement_method in ("auto", "standard", "streaming")
        assert refinement_blocks is None or refinement_blocks >= 1
        assert refinement_memory > 0
        assert qr_method in (None, "shifted_chol_qr", "gram_schmidt")

        if num_left is not None or num_right is not None:
            self.logger.info("Computing the projected Markov parameters ...")
            h = self._project_markov_parameters(num_left, num_right)
        else:
            h = self.data
        self.hankel = markov_hankel_operator(
            h, force_stability=self.force_stability, operator_class=hankel_operator_class
        )
        self.gramian = HankelGramianOperator(self.hankel, side=side)
        self.side = self.gramian.side
        self.logger.info(f"Using the {self.side} Gramian of dimension {self.gramian.source.dim}.")
        self.num_left = num_left
        self.num_right = num_right
        self.hankel_operator_class = hankel_operator_class
        self.realization = realization
        self.rank_tol = rank_tol
        self.refinement_iterations = refinement_iterations
        self.refinement_oversampling = refinement_oversampling
        self.refinement_method = refinement_method
        self.refinement_blocks = refinement_blocks
        self.refinement_memory = refinement_memory
        self.qr_method = qr_method
        self.qr_opts = qr_opts
        self._sv, self._vectors = None, None
        self._double_hankel = None

    @property
    def max_order(self):
        """Maximum reduced order, i.e., the maximum rank of the (projected) Hankel matrix."""
        return min(self.hankel.source.dim, self.hankel.range.dim)

    def _compute_gram_eigenpairs(self, r, n):
        """Compute the `n` largest eigenvalues and eigenvectors of `self.gramian`.

        Parameters
        ----------
        r
            The requested reduced order.
        n
            The number of eigenpairs (`n >= r`, more if refinement is used).

        Returns
        -------
        w
            One-dimensional |NumPy array| of the eigenvalues in descending order.
        X
            |VectorArray| in `self.gramian.source` of the corresponding orthonormal eigenvectors.
        """
        raise NotImplementedError

    def _num_gram_eigenpairs(self, r):
        """Number of eigenpairs of the Gramian to compute for order `r`."""
        if not self.refinement_iterations:
            return r
        return min(r + self.refinement_oversampling, self.max_order)

    def _hankel_operator(self):
        """Double precision Hankel operator for refinement and realization.

        Its adjoint is applied via `apply_adjoint`, which reuses the cached FFT of the operator.
        """
        if self._double_hankel is None:
            H = self.hankel
            dtype = np.promote_types(H.c.dtype, np.float64)
            if dtype != H.c.dtype:
                self.logger.info("Building double precision Hankel operator ...")
                H = H.with_(c=H.c.astype(dtype), r=H.r.astype(dtype))
            self._double_hankel = H
        return self._double_hankel

    def _refine(self, X):
        H = self._hankel_operator()
        method = self.refinement_method
        itemsize = np.dtype(np.promote_types(H.c.dtype, np.float64)).itemsize
        # A^H is applied via apply_adjoint of H (no second FFT)
        A, A_adj = (H, AdjointOperator(H)) if self.side == "right" else (AdjointOperator(H), H)
        memory = A.range.dim * len(X) * itemsize
        if method == "auto":
            method = "standard" if 2 * memory <= self.refinement_memory else "streaming"
        with self.logger.block(f"Refining {len(X)} singular vectors ({method}) ..."):
            if method == "standard":
                return refine_svd(
                    A,
                    X,
                    iterations=self.refinement_iterations,
                    A_adj=A_adj,
                    qr_method=self.qr_method,
                    qr_opts=self.qr_opts,
                )
            # the row blocks of the left side are those of the Hankel operator H^H itself
            A = H if self.side == "right" else H.H
            num_outputs = A.c.shape[1]
            num_blocks = self.refinement_blocks or int(np.ceil(3 * memory / self.refinement_memory))
            if num_blocks > num_outputs:
                self.logger.info(f"Using the maximum number of {num_outputs} row blocks.")
                num_blocks = num_outputs
            self.logger.info(f"Using {num_blocks} row blocks of outputs.")
            blocks = hankel_row_blocks(A, num_blocks, split="outputs")
            return refine_svd_streaming(
                blocks, X, iterations=self.refinement_iterations, qr_method=self.qr_method, qr_opts=self.qr_opts
            )

    def _sv_vectors(self, r):
        """Return the `r` largest singular values and the singular vectors of the Gramian side.

        The results are computed for the largest requested order and reused for smaller orders.
        """
        assert 0 < r <= self.max_order
        if self._sv is None or len(self._sv) < r:
            n = self._num_gram_eigenpairs(r)
            with self.logger.block(f"Computing {n} eigenpairs of the {self.side} Gramian ..."):
                w, X = self._compute_gram_eigenpairs(r, n)
            assert len(w) == len(X) == n
            sv = np.sqrt(np.maximum(w, 0))
            if self.refinement_iterations:
                sv, X = self._refine(X)
            self._sv, self._vectors = sv[:r], X[:r]
        return self._sv[:r], self._vectors[:r]

    def singular_values(self, r):
        """Compute the `r` largest singular values of the (projected) Hankel matrix.

        The singular values are the square roots of the eigenvalues of the Gramian (negative
        eigenvalues are clipped) or the refined singular values, if refinement is enabled.

        Parameters
        ----------
        r
            Number of singular values.

        Returns
        -------
        sv
            One-dimensional |NumPy array| of singular values in descending order.
        """
        return self._sv_vectors(r)[0].copy()

    def _rank_tol(self):
        if self.rank_tol is not None:
            return self.rank_tol
        eps = np.finfo(np.float64).eps
        if self.refinement_iterations:
            return max(self.hankel.source.dim, self.hankel.range.dim) * eps
        return np.sqrt(self.gramian.source.dim * eps)

    def error_bounds(self):
        """Compute the error bounds for all possible reduction orders.

        Error bounds require all singular values of the Hankel matrix and are only available for
        :class:`GramERAReductor`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not provide error bounds, since not all singular "
            "values of the Hankel matrix are computed. Use GramERAReductor instead."
        )

    def _construct_one_sided_realization(self, sv, X):
        _, p, m = self.data.shape
        num_left, num_right = self.num_left, self.num_right
        sv = np.asarray(sv, dtype=np.float64)
        if self.side == "left":
            U = X.to_numpy()
            V_head = self.gramian.first_block_column().inner(X) / sv
            return self._construct_realization(sv, U, V_head, m, p, num_left, num_right)

        V = X.to_numpy()
        sqsv = np.sqrt(sv)
        if self.realization == "era":
            A, U_head = self._right_era_realization(sv, X)
        else:
            m_proj = num_right or m
            A, *_ = spla.lstsq(V[:-m_proj], V[m_proj:])
            A = A.T
            U_head = self.gramian.first_block_row().inner(X) / sv
        A = NumpyMatrixOperator(sqsv.reshape(-1, 1) * A / sqsv.reshape(1, -1))
        B = NumpyMatrixOperator((V[: num_right or m] * sqsv.reshape(1, -1)).T)
        C = NumpyMatrixOperator(U_head * sqsv.reshape(1, -1))
        if num_left:
            self.logger.info("Backprojecting tangential output directions ...")
            W1 = self.output_projector(num_left)
            C = project(C, source_basis=None, range_basis=C.range.from_numpy(W1.T))
        if num_right:
            self.logger.info("Backprojecting tangential input directions ...")
            W2 = self.input_projector(num_right)
            B = project(B, source_basis=B.source.from_numpy(W2.T), range_basis=None)

        return LTIModel(
            A,
            B,
            C,
            D=self.feedthrough,
            sampling_time=self.sampling_time,
            presets={"o_dense": np.diag(sv), "c_dense": np.diag(sv), "hsv": sv},
        )

    def _right_era_realization(self, sv, X):
        r"""Compute :math:`\Sigma^{-1} A_U \Sigma` and the first block row of :math:`U`.

        The matrix :math:`A_U = (U_\uparrow^T U_\uparrow)^{-1} U_\uparrow^T U_\downarrow` (see
        :class:`GramERAReductorBase`) is computed in one of two ways:

        - Without refinement, :math:`U_\uparrow^T U_\uparrow = I - U_l^T U_l` and
          :math:`U_\uparrow^T U_\downarrow = \Sigma^{-1} V^T H^T S H V \Sigma^{-1}` are assembled
          from :math:`H V` and :math:`H^T S H V`, which costs one application of the Gramian.
          The rounding errors of the application of :math:`H^T` are amplified by
          :math:`\sigma_1^2 / (\sigma_i \sigma_j)`, which is consistent with the accuracy of the
          singular vectors computed from the Gramian.
        - With refinement, :math:`U_\uparrow^T U_\uparrow` and :math:`U_\uparrow^T U_\downarrow` are
          accumulated from row blocks (groups of outputs, see
          :func:`~across.pymor.operators.hankel.hankel_row_blocks`) of
          :math:`U = H V \Sigma^{-1}`, which avoids this amplification at the cost of
          :math:`\mathcal{O}(p s r^2)` operations. The number of row blocks is chosen such that
          about two row blocks of :math:`r` vectors fit into `refinement_memory` bytes.

        All Hankel operators are applied blockwise to bounded numbers of vectors (see
        :func:`~across.pymor.tools.blocking.block_slices`).
        """
        H = self._hankel_operator()
        p = H.c.shape[1]
        r = len(X)
        U_head = np.zeros((p, r))
        if self.refinement_iterations:
            num_blocks = min(max(int(np.ceil(2 * H.range.dim * r * 8 / self.refinement_memory)), 1), p)
            ops = hankel_row_blocks(H, num_blocks, split="outputs").blocks[:, 0] if num_blocks > 1 else [H]
            M1, M2 = np.zeros((r, r)), np.zeros((r, r))
            offset = 0
            with self.logger.block(f"Computing the shift equations from {num_blocks} row blocks ..."):
                for op in ops:
                    pb = op.c.shape[1]
                    Y = apply_blockwise(op, X).to_numpy()
                    Y /= sv
                    U_head[offset : offset + pb] = Y[:pb]
                    offset += pb
                    M1 += Y[:-pb].T @ Y[:-pb]
                    M2 += Y[:-pb].T @ Y[pb:]
                    del Y
        else:
            U_last = np.zeros((p, r))
            MV = np.zeros((X.dim, r))
            with self.logger.block("Computing the shifted Gramian of the Hankel matrix ..."):
                for ind in block_slices(r):
                    Y = H.apply(X[ind]).to_numpy()
                    U_head[:, ind], U_last[:, ind] = Y[:p], Y[-p:]
                    Y[:-p] = Y[p:]
                    Y[-p:] = 0
                    MV[:, ind] = H.apply_adjoint(H.range.make_array(Y)).to_numpy()
                    del Y
            U_head /= sv
            U_last /= sv
            M1 = np.eye(r) - U_last.T @ U_last
            M2 = (X.to_numpy().T @ MV) / sv.reshape(-1, 1) / sv.reshape(1, -1)
        A_U = spla.solve(M1, M2, assume_a="sym")
        return A_U * sv.reshape(1, -1) / sv.reshape(-1, 1), U_head

    def reduce(self, r=None, tol=None):
        """Construct a minimal realization.

        Parameters
        ----------
        r
            Order of the reduced model if `tol` is `None`, maximum order if `tol` is specified.
            If `r` exceeds the numerical rank of the Hankel matrix, a warning is logged and the
            numerical rank is used (see :class:`GramERAReductorBase`).
        tol
            Tolerance for the error bound (see :meth:`error_bounds`). Only supported by reductors
            that provide error bounds.

        Returns
        -------
        rom
            Reduced-order |LTIModel|.
        """
        assert r is not None or tol is not None
        assert r is None or isinstance(r, int | np.integer) and 0 < r <= self.max_order

        if tol is not None:
            error_bounds = self.error_bounds()
            sv1 = self.gramian_singular_values()[0]
            if tol < np.sqrt(np.finfo(np.float64).eps) * sv1:
                self.logger.warning(
                    f"Tolerance {tol:.3e} is below the accuracy of the error bounds of about "
                    f"sqrt(eps) * sigma_1 = {np.sqrt(np.finfo(np.float64).eps) * sv1:.3e}."
                )
            if np.any(error_bounds <= tol):
                r_tol = int(np.argmax(error_bounds <= tol)) + 1
            else:
                self.logger.warning(f"Tolerance {tol:.3e} cannot be reached. Using maximum order.")
                r_tol = self.max_order
            r = r_tol if r is None else min(r, r_tol)

        sv, X = self._sv_vectors(r)
        rank_tol = self._rank_tol()
        rank = int(np.sum(sv > rank_tol * sv[0]))
        if rank == 0:
            raise ValueError("The Hankel matrix is (numerically) zero.")
        if rank < r:
            hint = "" if self.refinement_iterations else " Refinement may resolve smaller singular values."
            self.logger.warning(
                f"Only {rank} singular values are larger than {rank_tol:.3e} times the largest one. "
                f"Reducing the order from {r} to the numerical rank {rank}.{hint}"
            )
            r, sv, X = rank, sv[:rank], X[:rank]
        self.logger.info(f"Constructing reduced realization of order {r} ...")
        return self._construct_one_sided_realization(sv, X)


class GramERAReductor(GramERAReductorBase):
    r"""Eigensystem Realization Algorithm reductor based on the dense Gramian of the Hankel matrix.

    The dense Gramian :math:`H^T H` or :math:`H H^T` is assembled exactly without forming the
    Hankel matrix :math:`H`
    (see :meth:`~across.pymor.operators.hankel.HankelGramianOperator.gramian_matrix`)
    and its dominant eigenpairs are computed with :func:`scipy.linalg.eigh`. See
    :class:`GramERAReductorBase` for the construction of the realization and the refinement.
    Since all singular values are available, error bounds (see :meth:`error_bounds`) and the
    selection of the reduced order by a tolerance are supported as in
    :class:`~pymor.reductors.era.ERAReductor`.

    The Gramian is computed in double precision. Singular values below roughly
    :math:`\sqrt{\varepsilon} \sigma_1` are not accurate, unless refinement is used.

    The dense Gramian is not stored. Only the computed eigenpairs are stored: the `n` dominant
    ones (computed with `subset_by_index`), or all of them once all singular values are required
    (:meth:`gramian_singular_values`, :meth:`error_bounds` or :meth:`reduce` with `tol`), which
    then only requires a single dense eigendecomposition.

    Attributes
    ----------
    data
        |NumPy array| that contains the first :math:`n` Markov parameters of an LTI system.
        Has to be one- or three-dimensional with either::

            data.shape == (n,)

        for scalar-valued Markov parameters or::

            data.shape == (n, p, m)

        for matrix-valued Markov parameters of dimension :math:`p\times m`, where
        :math:`m` is the number of inputs and :math:`p` is the number of outputs of the system.
    sampling_time
        A number that denotes the sampling time of the system (in seconds).
    force_stability
        Whether the Markov parameters are zero-padded to double the length in order to enforce
        Kung's stability assumption. See :cite:`K78`. Defaults to `True`.
    feedthrough
        (Optional) |Operator| or |Numpy array| of shape `(p, m)`. The zeroth Markov parameter that
        defines the feedthrough of the realization. Defaults to `None`.
    side
        The Gramian to use (`'right'`, `'left'` or `'auto'`), see :class:`GramERAReductorBase`.
    num_left
        Number of left (output) directions for tangential projection.
    num_right
        Number of right (input) directions for tangential projection.
    hankel_operator_class
        Subclass of :class:`~pymor.operators.numpy.NumpyHankelOperator` used for the (projected)
        Hankel operator, e.g. :class:`~across.fastoperators.NumbaHankelOperator`.
        It is only applied for refinement and for the realization with `side='right'`.
    realization
        `'era'` or `'shift'`, see :class:`GramERAReductorBase`.
    rank_tol
        Relative tolerance for numerically zero singular values, see :class:`GramERAReductorBase`.
    refinement_iterations
        Number of subspace iterations for the refinement. Defaults to `0` (no refinement).
    refinement_oversampling
        Number of additional eigenvectors used as starting basis for the refinement.
    refinement_method
        `'auto'`, `'standard'` or `'streaming'`, see :class:`GramERAReductorBase`.
    refinement_blocks
        Number of row blocks for `refinement_method='streaming'`, see
        :class:`GramERAReductorBase`.
    refinement_memory
        Memory budget in bytes for the refinement, see :class:`GramERAReductorBase`.
    qr_method
        QR method for the refinement (`'shifted_chol_qr'` or `'gram_schmidt'`). If `None`, the
        defaults of the algorithms (`'shifted_chol_qr'`) are used.
    qr_opts
        Dict of additional arguments for the QR method.
    """

    def __init__(
        self,
        data,
        sampling_time,
        force_stability=True,
        feedthrough=None,
        side="auto",
        num_left=None,
        num_right=None,
        hankel_operator_class=None,
        realization="era",
        rank_tol=None,
        refinement_iterations=0,
        refinement_oversampling=10,
        refinement_method="auto",
        refinement_blocks=None,
        refinement_memory=None,
        qr_method=None,
        qr_opts=None,
    ):
        super().__init__(
            data,
            sampling_time,
            force_stability=force_stability,
            feedthrough=feedthrough,
            side=side,
            num_left=num_left,
            num_right=num_right,
            hankel_operator_class=hankel_operator_class,
            realization=realization,
            rank_tol=rank_tol,
            refinement_iterations=refinement_iterations,
            refinement_oversampling=refinement_oversampling,
            refinement_method=refinement_method,
            refinement_blocks=refinement_blocks,
            refinement_memory=refinement_memory,
            qr_method=qr_method,
            qr_opts=qr_opts,
        )
        self._evd = None
        self._full_evd = False

    def _eigh(self, n=None):
        """Compute and store the `n` (all if `None`) dominant eigenpairs of the dense Gramian."""
        G = self.gramian.gramian_matrix()
        N = len(G)
        subset = None if n is None or n == N else [N - n, N - 1]
        with self.logger.block(f"Computing {'all' if subset is None else n} eigenpairs of the dense Gramian ..."):
            w, X = spla.eigh(G, subset_by_index=subset, overwrite_a=True)
        del G
        self._evd = (w[::-1], self.gramian.source.from_numpy(X[:, ::-1]))
        self._full_evd = subset is None

    def gramian_singular_values(self):
        """Compute all singular values of the (projected) Hankel matrix from the Gramian.

        The singular values are the square roots of the eigenvalues of the Gramian (negative
        eigenvalues are clipped). They are not refined. All eigenpairs of the Gramian are computed
        and stored for subsequent calls of :meth:`reduce`.

        Returns
        -------
        sv
            One-dimensional |NumPy array| of all `self.gramian.source.dim` singular values in
            descending order.
        """
        if not self._full_evd:
            self._eigh()
        return np.sqrt(np.maximum(self._evd[0], 0))

    def _compute_gram_eigenpairs(self, r, n):
        if self._evd is None or len(self._evd[0]) < n:
            self._eigh(n)
        w, X = self._evd
        return w[:n].copy(), X[:n].copy()

    def error_bounds(self):
        r"""Compute the error bounds for all possible reduction orders.

        The bounds are the same as in :meth:`pymor.reductors.era.ERAReductor.error_bounds`, i.e.,
        without tangential projection

        .. math::
            \left(\sum_{i = 1}^{2 s - 1}
            \lVert C_r A_r^{i - 1} B_r - h_i \rVert_F^2\right)^{1/2}
            \leq
            \sigma_{r + 1}(\mathcal{H})
            \sqrt{r + p + m},

        and with tangential projection

        .. math::
            \left(\sum_{i = 1}^{2 s - 1}
            \lVert C_r A_r^{i - 1} B_r - h_i \rVert_F^2\right)^{1/2}
            \leq
            4 \left(
                \sum_{i = n_L + 1}^p \sigma_i^2(\Theta_L)
                + \sum_{i = n_R + 1}^m \sigma_i^2(\Theta_R)
            \right)
            + 2 \sigma_{r + 1}(\mathcal{H}) \sqrt{r + n_L + n_R}.

        The singular values :math:`\sigma_{r + 1}(\mathcal{H})` are computed from the eigenvalues
        of the Gramian (see :meth:`gramian_singular_values`) and are not refined. Hence, bounds
        below roughly :math:`\sqrt{\varepsilon} \sigma_1(\mathcal{H})` are not reliable.

        Returns
        -------
        bounds
            One-dimensional |NumPy array| of the error bounds for the reduced orders
            `1, ..., len(bounds)`.
        """
        _, p, m = self.data.shape
        num_left, num_right = self.num_left, self.num_right
        sv = self.gramian_singular_values()

        a = num_right or m
        b = num_left or p
        err = ((np.arange(len(sv)) + a + b) * sv**2)[1:]

        err = 2 * err if num_left or num_right else err
        if num_left:
            s1 = self._s1_W1()[0]
            err += 4 * np.linalg.norm(s1[num_left:]) ** 2
        if num_right:
            s2 = self._s2_W2()[0]
            err += 4 * np.linalg.norm(s2[num_right:]) ** 2

        return np.sqrt(err)


class LanczosERAReductor(GramERAReductorBase):
    r"""Eigensystem Realization Algorithm reductor based on the Lanczos method for Hankel Gramians.

    The dominant eigenpairs of the Gramian :math:`H^T H` or :math:`H H^T` are computed matrix-free
    with the thick-restart block Lanczos method :func:`~across.pymor.algorithms.lanczos.lanczos`,
    where the Gramian is applied by (fast) Hankel matrix-vector products. Only vectors of the
    Gramian side are stored. See :class:`GramERAReductorBase` for the construction of the
    realization and the refinement.

    If a larger order than before is requested, the Lanczos method continues from the stored
    final Lanczos decomposition of the previous call (warm start). The decomposition consists of
    (at most) `l` vectors of the Gramian side.

    Attributes
    ----------
    data
        |NumPy array| that contains the first :math:`n` Markov parameters of an LTI system.
        Has to be one- or three-dimensional with either::

            data.shape == (n,)

        for scalar-valued Markov parameters or::

            data.shape == (n, p, m)

        for matrix-valued Markov parameters of dimension :math:`p\times m`, where
        :math:`m` is the number of inputs and :math:`p` is the number of outputs of the system.
    sampling_time
        A number that denotes the sampling time of the system (in seconds).
    force_stability
        Whether the Markov parameters are zero-padded to double the length in order to enforce
        Kung's stability assumption. See :cite:`K78`. Defaults to `True`.
    feedthrough
        (Optional) |Operator| or |Numpy array| of shape `(p, m)`. The zeroth Markov parameter that
        defines the feedthrough of the realization. Defaults to `None`.
    side
        The Gramian to use (`'right'`, `'left'` or `'auto'`), see :class:`GramERAReductorBase`.
    num_left
        Number of left (output) directions for tangential projection.
    num_right
        Number of right (input) directions for tangential projection.
    hankel_operator_class
        Subclass of :class:`~pymor.operators.numpy.NumpyHankelOperator` used for the (projected)
        Hankel operator, e.g. :class:`~across.fastoperators.NumbaHankelOperator`.
    realization
        `'era'` or `'shift'`, see :class:`GramERAReductorBase`.
    rank_tol
        Relative tolerance for numerically zero singular values, see :class:`GramERAReductorBase`.
    refinement_iterations
        Number of subspace iterations for the refinement. Defaults to `0` (no refinement).
    refinement_oversampling
        Number of additional eigenvectors used as starting basis for the refinement.
    refinement_method
        `'auto'`, `'standard'` or `'streaming'`, see :class:`GramERAReductorBase`.
    refinement_blocks
        Number of row blocks for `refinement_method='streaming'`, see
        :class:`GramERAReductorBase`.
    refinement_memory
        Memory budget in bytes for the refinement, see :class:`GramERAReductorBase`.
    qr_method
        QR method for the refinement (`'shifted_chol_qr'` or `'gram_schmidt'`). If `None`, the
        defaults of the algorithms (`'shifted_chol_qr'`) are used.
    qr_opts
        Dict of additional arguments for the QR method.
    block_size
        Block size of the Lanczos method. The FFT-based Hankel operators are considerably cheaper
        per vector for blocks of 16 vectors than for single vectors.
    l
        Maximum size of the Lanczos basis (see :func:`~across.pymor.algorithms.lanczos.lanczos`).
        If `None`, the default of :func:`~across.pymor.algorithms.lanczos.lanczos` is used.
    lanczos_tol
        Tolerance of the Lanczos method for the residual norms relative to the largest eigenvalue.
        If `None`, the default of :func:`~across.pymor.algorithms.lanczos.lanczos` is used.
    maxiter
        Maximum number of restarts of the Lanczos method. If `None`, the default of
        :func:`~across.pymor.algorithms.lanczos.lanczos` is used.
    """

    @defaults("block_size")
    def __init__(
        self,
        data,
        sampling_time,
        force_stability=True,
        feedthrough=None,
        side="auto",
        num_left=None,
        num_right=None,
        hankel_operator_class=None,
        realization="era",
        rank_tol=None,
        refinement_iterations=0,
        refinement_oversampling=10,
        refinement_method="auto",
        refinement_blocks=None,
        refinement_memory=None,
        qr_method=None,
        qr_opts=None,
        block_size=16,
        l=None,
        lanczos_tol=None,
        maxiter=None,
    ):
        super().__init__(
            data,
            sampling_time,
            force_stability=force_stability,
            feedthrough=feedthrough,
            side=side,
            num_left=num_left,
            num_right=num_right,
            hankel_operator_class=hankel_operator_class,
            realization=realization,
            rank_tol=rank_tol,
            refinement_iterations=refinement_iterations,
            refinement_oversampling=refinement_oversampling,
            refinement_method=refinement_method,
            refinement_blocks=refinement_blocks,
            refinement_memory=refinement_memory,
            qr_method=qr_method,
            qr_opts=qr_opts,
        )
        assert block_size >= 1
        assert lanczos_tol is None or lanczos_tol >= 0
        self.block_size = block_size
        self.l = l
        self.lanczos_tol = lanczos_tol
        self.maxiter = maxiter
        self._lanczos_state = None

    def _compute_gram_eigenpairs(self, r, n):
        w, X, self._lanczos_state = lanczos(
            self.gramian,
            k=n,
            which="LA",
            l=self.l,
            block_size=self.block_size,
            tol=self.lanczos_tol,
            maxiter=self.maxiter,
            state=self._lanczos_state,
            return_state=True,
        )
        return w, X


class NystromERAReductor(GramERAReductorBase):
    r"""Eigensystem Realization Algorithm reductor based on the randomized Nyström approximation.

    The dominant eigenpairs of the Gramian :math:`H^T H` or :math:`H H^T` are computed with the
    randomized Nyström approximation :class:`~across.pymor.algorithms.nystrom.RandomizedNystrom`,
    where the Gramian is applied by (fast) Hankel matrix-vector products. Only vectors of the
    Gramian side are stored. In exact arithmetic, the result is equal to the randomized SVD of the
    Hankel matrix with the same number of power iterations as used by
    :class:`~pymor.reductors.era.RandomizedERAReductor` (see :cite:`MSKC21`). See
    :class:`GramERAReductorBase` for the construction of the realization and the refinement.

    For reduced order :math:`r`, :math:`r` + `oversampling` test vectors are used. With
    refinement, :math:`r` + `max(oversampling, refinement_oversampling)` test vectors are used
    and the refinement starts from all eigenvectors of the Nyström approximation, which are
    available at no additional cost.

    The state of the Nyström approximation (attribute `nystrom`) is kept, such that subsequent
    calls of :meth:`reduce` with larger orders only draw and process additional test vectors.

    Attributes
    ----------
    data
        |NumPy array| that contains the first :math:`n` Markov parameters of an LTI system.
        Has to be one- or three-dimensional with either::

            data.shape == (n,)

        for scalar-valued Markov parameters or::

            data.shape == (n, p, m)

        for matrix-valued Markov parameters of dimension :math:`p\times m`, where
        :math:`m` is the number of inputs and :math:`p` is the number of outputs of the system.
    sampling_time
        A number that denotes the sampling time of the system (in seconds).
    force_stability
        Whether the Markov parameters are zero-padded to double the length in order to enforce
        Kung's stability assumption. See :cite:`K78`. Defaults to `True`.
    feedthrough
        (Optional) |Operator| or |Numpy array| of shape `(p, m)`. The zeroth Markov parameter that
        defines the feedthrough of the realization. Defaults to `None`.
    side
        The Gramian to use (`'right'`, `'left'` or `'auto'`), see :class:`GramERAReductorBase`.
    num_left
        Number of left (output) directions for tangential projection.
    num_right
        Number of right (input) directions for tangential projection.
    hankel_operator_class
        Subclass of :class:`~pymor.operators.numpy.NumpyHankelOperator` used for the (projected)
        Hankel operator, e.g. :class:`~across.fastoperators.NumbaHankelOperator`.
    realization
        `'era'` or `'shift'`, see :class:`GramERAReductorBase`.
    rank_tol
        Relative tolerance for numerically zero singular values, see :class:`GramERAReductorBase`.
    refinement_iterations
        Number of subspace iterations for the refinement. Defaults to `0` (no refinement).
    refinement_oversampling
        Number of additional eigenvectors used as starting basis for the refinement.
    refinement_method
        `'auto'`, `'standard'` or `'streaming'`, see :class:`GramERAReductorBase`.
    refinement_blocks
        Number of row blocks for `refinement_method='streaming'`, see
        :class:`GramERAReductorBase`.
    refinement_memory
        Memory budget in bytes for the refinement, see :class:`GramERAReductorBase`.
    qr_method
        QR method for the refinement and the Nyström approximation (`'shifted_chol_qr'` or
        `'gram_schmidt'`). If `None`, the defaults of the algorithms (`'shifted_chol_qr'`) are
        used.
    qr_opts
        Dict of additional arguments for the QR method.
    power_iterations
        Number of power iterations of the Nyström approximation (default `2` as for
        :class:`~pymor.reductors.era.RandomizedERAReductor`).
    oversampling
        Number of additional test vectors of the Nyström approximation.
    shift_factor
        Factor of the shift of the Nyström approximation, see
        :meth:`~across.pymor.algorithms.nystrom.RandomizedNystrom.compute_evd`.
    nystrom
        The :class:`~across.pymor.algorithms.nystrom.RandomizedNystrom` object.
    """

    @defaults("power_iterations", "oversampling")
    def __init__(
        self,
        data,
        sampling_time,
        force_stability=True,
        feedthrough=None,
        side="auto",
        num_left=None,
        num_right=None,
        hankel_operator_class=None,
        realization="era",
        rank_tol=None,
        refinement_iterations=0,
        refinement_oversampling=10,
        refinement_method="auto",
        refinement_blocks=None,
        refinement_memory=None,
        qr_method=None,
        qr_opts=None,
        power_iterations=2,
        oversampling=20,
        shift_factor=1.0,
    ):
        super().__init__(
            data,
            sampling_time,
            force_stability=force_stability,
            feedthrough=feedthrough,
            side=side,
            num_left=num_left,
            num_right=num_right,
            hankel_operator_class=hankel_operator_class,
            realization=realization,
            rank_tol=rank_tol,
            refinement_iterations=refinement_iterations,
            refinement_oversampling=refinement_oversampling,
            refinement_method=refinement_method,
            refinement_blocks=refinement_blocks,
            refinement_memory=refinement_memory,
            qr_method=qr_method,
            qr_opts=qr_opts,
        )
        assert oversampling >= 0
        self.nystrom = RandomizedNystrom(
            self.gramian, power_iterations=power_iterations, qr_method=qr_method, qr_opts=qr_opts
        )
        self.power_iterations = power_iterations
        self.oversampling = oversampling
        self.shift_factor = shift_factor

    def _num_gram_eigenpairs(self, r):
        if not self.refinement_iterations:
            return r
        return min(r + max(self.oversampling, self.refinement_oversampling), self.max_order)

    def _compute_gram_eigenpairs(self, r, n):
        oversampling = max(min(r + self.oversampling, self.gramian.source.dim) - n, 0)
        return self.nystrom.compute_evd(n, oversampling=oversampling, shift_factor=self.shift_factor)
