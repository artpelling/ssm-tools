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
"""

import numpy as np
import scipy.linalg as spla
from pymor.algorithms.projection import project
from pymor.core.cache import cached
from pymor.core.defaults import defaults
from pymor.models.iosys import LTIModel
from pymor.operators.numpy import NumpyMatrixOperator
from pymor.reductors.era import ERAReductorBase

from across.pymor.algorithms.lanczos import lanczos
from across.pymor.algorithms.nystrom import RandomizedNystrom
from across.pymor.algorithms.svd_refinement import refine_svd, refine_svd_streaming
from across.pymor.operators.hankel import HankelGramianOperator, hankel_row_blocks, markov_hankel_operator


class GramERAReductorBase(ERAReductorBase):
    r"""Base class for Eigensystem Realization Algorithm reductors based on Hankel Gramians.

    This class implements the construction of the (tangentially projected) Hankel operator and its
    Gramian, the optional refinement of the singular values and vectors, the caching of the
    computed singular values and vectors and the construction of the reduced realization from the
    singular vectors of one side only. Subclasses only implement the computation of the dominant
    eigenpairs of the Gramian in :meth:`_compute_gram_eigenpairs`.

    Let :math:`H = U \Sigma V^T` be the (truncated) SVD of the Hankel matrix and let
    :math:`\Theta_R = \begin{bmatrix} h_1 & \cdots & h_s \end{bmatrix}` and
    :math:`\Theta_C = \begin{bmatrix} h_1^T & \cdots & h_s^T \end{bmatrix}^T` denote its first
    block row and column.

    - With the right Gramian :math:`H^T H = V \Sigma^2 V^T` (`side='right'`), the realization
      is constructed from the controllability factor :math:`\Sigma^{1/2} V^T`, i.e.
      :math:`B` contains its first :math:`m` columns, :math:`A` is the least squares solution of
      the shift equations of its block columns and :math:`C = \Theta_R V \Sigma^{-1/2}`.
    - With the left Gramian :math:`H H^T = U \Sigma^2 U^T` (`side='left'`), the realization is
      constructed from the observability factor :math:`U \Sigma^{1/2}` as in
      :class:`~pymor.reductors.era.ERAReductor` and with
      :math:`B = \Sigma^{-1/2} U^T \Theta_C`. The resulting realization is the same as the one
      of :class:`~pymor.reductors.era.ERAReductor`.

    Both realizations have the same :math:`B` and :math:`C` matrices and are equal if the Hankel
    matrix has rank :math:`r`. Otherwise, the :math:`A` matrices are different least squares
    solutions of the shift equations of the controllability or observability factor,
    respectively. The right realization is equal to the transpose of the realization that
    :class:`~pymor.reductors.era.ERAReductor` computes from the transposed Markov parameters.

    The singular values and vectors are computed once for the largest requested order and are
    reused for smaller orders. Subclasses may reuse previous computations for larger orders.

    With `refinement_iterations > 0`, the singular values and vectors obtained from the Gramian
    are refined by subspace iterations through the Hankel operator with
    :func:`~across.pymor.algorithms.svd_refinement.refine_svd` (`refinement_method='standard'`)
    or with the memory-lean
    :func:`~across.pymor.algorithms.svd_refinement.refine_svd_streaming`
    (`refinement_method='streaming'`). The latter splits the Hankel operator (or its adjoint for
    `side='left'`) into `refinement_blocks` row blocks of time shifts
    (see :func:`~across.pymor.operators.hankel.hankel_row_blocks`) and never stores a basis of
    the larger side. For reduced order :math:`r`, the refinement starts from the
    :math:`r` + `refinement_oversampling` dominant eigenvectors of the Gramian.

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
    refinement_iterations
        Number of subspace iterations for the refinement. Defaults to `0` (no refinement).
    refinement_oversampling
        Number of additional eigenvectors of the Gramian used as starting basis for the
        refinement.
    refinement_method
        `'standard'` or `'streaming'`, see above.
    refinement_blocks
        Number of row blocks for `refinement_method='streaming'`.
    hankel
        The (tangentially projected) Hankel |Operator|.
    gramian
        The :class:`~across.pymor.operators.hankel.HankelGramianOperator` of `hankel`.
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
        refinement_iterations=0,
        refinement_oversampling=10,
        refinement_method="standard",
        refinement_blocks=8,
    ):
        super().__init__(data, sampling_time, force_stability=force_stability, feedthrough=feedthrough)
        _, p, m = self.data.shape
        assert side in ("auto", "right", "left")
        assert num_left is None or isinstance(num_left, int) and 0 < num_left <= p
        assert num_right is None or isinstance(num_right, int) and 0 < num_right <= m
        assert isinstance(refinement_iterations, int) and refinement_iterations >= 0
        assert refinement_oversampling >= 0
        assert refinement_method in ("standard", "streaming")
        assert refinement_blocks >= 1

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
        self.__auto_init(locals())
        self._sv, self._vectors = None, None

    @property
    def max_order(self):
        """Maximum reduced order, i.e., the maximum rank of the (projected) Hankel matrix."""
        return min(self.hankel.source.dim, self.hankel.range.dim)

    def _compute_gram_eigenpairs(self, n):
        """Compute the `n` largest eigenvalues and eigenvectors of `self.gramian`.

        Returns
        -------
        w
            One-dimensional |NumPy array| of the eigenvalues in descending order.
        X
            |VectorArray| in `self.gramian.source` of the corresponding orthonormal eigenvectors.
        """
        raise NotImplementedError

    def _refine(self, X):
        if self.side == "right":
            A, A_adj = self.hankel, self.gramian._hankel_adjoint
        else:
            A, A_adj = self.gramian._hankel_adjoint, self.hankel
        with self.logger.block(f"Refining {len(X)} singular vectors ({self.refinement_method}) ..."):
            if self.refinement_method == "standard":
                return refine_svd(A, X, iterations=self.refinement_iterations, A_adj=A_adj)
            else:
                blocks = hankel_row_blocks(A, min(self.refinement_blocks, A.c.shape[0]), split="time")
                return refine_svd_streaming(blocks, X, iterations=self.refinement_iterations)

    def _sv_vectors(self, r):
        """Return the `r` largest singular values and the singular vectors of the Gramian side.

        The results are computed for the largest requested order and reused for smaller orders.
        """
        assert 0 < r <= self.max_order
        if self._sv is None or len(self._sv) < r:
            dim = self.gramian.source.dim
            n = min(r + self.refinement_oversampling, dim) if self.refinement_iterations else r
            with self.logger.block(f"Computing {n} eigenpairs of the {self.side} Gramian ..."):
                w, X = self._compute_gram_eigenpairs(n)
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
        Xn = X.to_numpy()
        dtype = np.promote_types(Xn.dtype, np.float64)
        sv = np.asarray(sv, dtype=np.float64)
        if np.any(sv == 0):
            raise ValueError("Zero singular values encountered. Choose a smaller reduced order.")
        if self.side == "left":
            U = np.asarray(Xn, dtype=dtype)
            V_head = np.asarray(self.gramian.first_block_column().inner(X), dtype=dtype) / sv
            return self._construct_realization(sv, U, V_head, m, p, num_left, num_right)

        m, p = num_right or m, num_left or p
        V = np.asarray(Xn, dtype=dtype)
        U_head = np.asarray(self.gramian.first_block_row().inner(X), dtype=dtype) / sv
        sqsv = np.sqrt(sv)
        A, *_ = spla.lstsq(V[:-m], V[m:])
        A = NumpyMatrixOperator(sqsv.reshape(-1, 1) * A.T / sqsv.reshape(1, -1))
        B = NumpyMatrixOperator((V[:m] * sqsv.reshape(1, -1)).T)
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

    def reduce(self, r=None, tol=None):
        """Construct a minimal realization.

        Parameters
        ----------
        r
            Order of the reduced model if `tol` is `None`, maximum order if `tol` is specified.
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
            if np.any(error_bounds <= tol):
                r_tol = int(np.argmax(error_bounds <= tol)) + 1
            else:
                self.logger.warning(f"Tolerance {tol:.3e} cannot be reached. Using maximum order.")
                r_tol = self.max_order
            r = r_tol if r is None else min(r, r_tol)

        sv, X = self._sv_vectors(r)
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
        Hankel operator. It is only applied for refinement.
    refinement_iterations
        Number of subspace iterations for the refinement. Defaults to `0` (no refinement).
    refinement_oversampling
        Number of additional eigenvectors used as starting basis for the refinement.
    refinement_method
        `'standard'` or `'streaming'`, see :class:`GramERAReductorBase`.
    refinement_blocks
        Number of row blocks for `refinement_method='streaming'`.
    """

    @cached
    def gramian_singular_values(self):
        """Compute all singular values of the (projected) Hankel matrix from the Gramian.

        The singular values are the square roots of the eigenvalues of the Gramian (negative
        eigenvalues are clipped). They are not refined.

        Returns
        -------
        sv
            One-dimensional |NumPy array| of all `self.gramian.source.dim` singular values in
            descending order.
        """
        self.logger.info("Computing all eigenvalues of the Gramian ...")
        w = spla.eigvalsh(self.gramian.gramian_matrix())
        return np.sqrt(np.maximum(w[::-1], 0))

    def _compute_gram_eigenpairs(self, n):
        G = self.gramian.gramian_matrix()
        N = len(G)
        w, X = spla.eigh(G, subset_by_index=[N - n, N - 1])
        return w[::-1], self.gramian.source.from_numpy(X[:, ::-1])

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

    The eigenpairs are recomputed if a larger order than before is requested.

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
    refinement_iterations
        Number of subspace iterations for the refinement. Defaults to `0` (no refinement).
    refinement_oversampling
        Number of additional eigenvectors used as starting basis for the refinement.
    refinement_method
        `'standard'` or `'streaming'`, see :class:`GramERAReductorBase`.
    refinement_blocks
        Number of row blocks for `refinement_method='streaming'`.
    block_size
        Block size of the Lanczos method.
    ncv
        Maximum size of the Lanczos basis. See :func:`~across.pymor.algorithms.lanczos.lanczos`.
    lanczos_tol
        Tolerance of the Lanczos method for the residual norms relative to the largest eigenvalue.
        For single precision Markov parameters, the tolerance is increased to at least
        `single_precision_tol`, since the residual norms stagnate at a higher level.
    maxiter
        Maximum number of restarts of the Lanczos method.
    single_precision_tol
        Minimum tolerance for single precision Markov parameters.
    """

    @defaults("block_size", "lanczos_tol", "maxiter", "single_precision_tol")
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
        refinement_iterations=0,
        refinement_oversampling=10,
        refinement_method="standard",
        refinement_blocks=8,
        block_size=1,
        ncv=None,
        lanczos_tol=1e-12,
        maxiter=1000,
        single_precision_tol=1e-9,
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
            refinement_iterations=refinement_iterations,
            refinement_oversampling=refinement_oversampling,
            refinement_method=refinement_method,
            refinement_blocks=refinement_blocks,
        )
        assert block_size >= 1
        assert lanczos_tol >= 0
        self.__auto_init(locals())

    def _compute_gram_eigenpairs(self, n):
        tol = self.lanczos_tol
        if np.finfo(self.hankel.c.dtype).eps > np.finfo(np.float64).eps and tol < self.single_precision_tol:
            self.logger.info(f"Increasing Lanczos tolerance to {self.single_precision_tol:.1e} for single precision.")
            tol = self.single_precision_tol
        w, X = lanczos(
            self.gramian, k=n, which="LA", ncv=self.ncv, block_size=self.block_size, tol=tol, maxiter=self.maxiter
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
    refinement_iterations
        Number of subspace iterations for the refinement. Defaults to `0` (no refinement).
    refinement_oversampling
        Number of additional eigenvectors used as starting basis for the refinement.
    refinement_method
        `'standard'` or `'streaming'`, see :class:`GramERAReductorBase`.
    refinement_blocks
        Number of row blocks for `refinement_method='streaming'`.
    power_iterations
        Number of power iterations of the Nyström approximation.
    oversampling
        Number of additional test vectors of the Nyström approximation.
    shift_factor
        Factor of the shift of the Nyström approximation, see
        :meth:`~across.pymor.algorithms.nystrom.RandomizedNystrom.compute_evd`.
    qr_method
        QR method of the Nyström approximation (`'gram_schmidt'` or `'shifted_chol_qr'`).
    qr_opts
        Dict of additional arguments for the QR method.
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
        refinement_iterations=0,
        refinement_oversampling=10,
        refinement_method="standard",
        refinement_blocks=8,
        power_iterations=2,
        oversampling=20,
        shift_factor=1.0,
        qr_method="gram_schmidt",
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
            refinement_iterations=refinement_iterations,
            refinement_oversampling=refinement_oversampling,
            refinement_method=refinement_method,
            refinement_blocks=refinement_blocks,
        )
        assert oversampling >= 0
        self.nystrom = RandomizedNystrom(
            self.gramian, power_iterations=power_iterations, qr_method=qr_method, qr_opts=qr_opts
        )
        self.__auto_init(locals())

    def _compute_gram_eigenpairs(self, n):
        return self.nystrom.compute_evd(n, oversampling=self.oversampling, shift_factor=self.shift_factor)
