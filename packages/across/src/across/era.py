import numpy as np
from pyfar.classes.filter import StateSpaceModel
from pymor.algorithms.rand_la import RandomizedSVD
from pymor.core.defaults import set_defaults
from pymor.reductors.era import ERAReductor
from pymor.reductors.era import RandomizedERAReductor as pyMORRandomizedERAReductor

from across.pymor.reductors.era import GramERAReductor, LanczosERAReductor, NystromERAReductor

set_defaults({"pymor.bindings.scipy.svd_lapack_driver.driver": "gesdd"})


class ERA:
    """Eigensystem Realization Algorithm (ERA).

    Wraps pymor's ERAReductor to provide a simple interface for reducing impulse responses in pyFAR
    format.

    Parameters
    ----------
    ir : pyfar.Signal
        The impulse response to be reduced. Must be a `pyfar.Signal` with `cdim=2`, where
        `ir.cshape=(n_inputs, n_outputs)`.
    pad_zero : bool
        Whether to pad the impulse response with zeros before constructing the Hankel operator.

    """

    def __init__(self, ir, pad_zero=False):
        self.reductor = ERAReductor(
            ir.time.T[1:],
            sampling_time=1 / ir.sampling_rate,
            feedthrough=ir.time[..., 0].T,
            force_stability=pad_zero,
        )

    def reduce(self, order, num_left=None, num_right=None):
        """Reduce the impulse response to a state-space model of given order.

        Parameters
        ----------
        order : int
            The desired order of the reduced model.

        Returns
        -------
        sys : pyfar.StateSpaceModel
            The reduced order state-space model.
        num_left : int or None
            Number of left (output) directions for tangential projection.
        num_right: int or None
            Number of right (input) directions for tangential projection.
        """
        return StateSpaceModel(
            *self.reductor.reduce(order, num_left=num_left, num_right=num_right).to_matrices()[:4],
            1 / self.reductor.sampling_time,
        )


class _NumbaRandomizedERAReductor(pyMORRandomizedERAReductor):
    def __init__(
        self,
        data,
        sampling_time,
        force_stability=True,
        feedthrough=None,
        allow_transpose=True,
        power_iterations=2,
        rrf_args=None,
        num_left=None,
        num_right=None,
    ):
        from across.fastoperators import NumbaHankelOperator

        super(pyMORRandomizedERAReductor, self).__init__(
            data, sampling_time, force_stability=force_stability, feedthrough=feedthrough
        )
        self.allow_transpose = allow_transpose
        self.power_iterations = power_iterations
        self.rrf_args = rrf_args
        self.num_left = num_left
        self.num_right = num_right
        if rrf_args is not None and "error_estimator" in rrf_args:
            assert rrf_args["error_estimator"] == "loo", "Only the leave-one-out error estimator is supported."
        if num_left is not None or num_right is not None:
            self.logger.info("Computing the projected Markov parameters ...")
            data = self._project_markov_parameters(num_left, num_right)
        s = data.shape[0] if self.force_stability else (data.shape[0] + 1) // 2
        self._transpose = (data.shape[1] < data.shape[2]) if allow_transpose else False
        self._H = NumbaHankelOperator(data) if self.force_stability else NumbaHankelOperator(data[:s], r=data[s - 1 :])
        if self._transpose:
            self.logger.info("Using transposed formulation.")
            self._H = self._H.H
        rrf_args = {"qr_method": "shifted_chol_qr", **(rrf_args or {}), "error_estimator": "loo"}
        self.randomized_svd = RandomizedSVD(
            self._H, power_iterations=power_iterations, low_rank_svd_method="scipy_svd", rrf_args=rrf_args
        )
        range_finder = self.randomized_svd.range_finder
        range_finder.Omega = self._H.range.make_array(np.empty((self._H.range.dim, 0), dtype=data.dtype, order="F"))
        range_finder.Q = [
            self._H.range.make_array(np.empty((self._H.range.dim, 0), dtype=data.dtype, order="F"))
            for _ in range(power_iterations + 1)
        ]
        range_finder.R = [np.empty((0, 0), dtype=data.dtype, order="F") for _ in range(power_iterations + 1)]
        self.randomized_svd.B = self._H.source.make_array(
            np.empty((self._H.source.dim, 0), dtype=data.dtype, order="F")
        )
        range_finder._draw_samples = self._draw_samples

    def _draw_samples(self, num):
        self.randomized_svd.range_finder.logger.info(f"Taking {num} samples ...")
        V = np.zeros((self._H._circulant.source.dim, num), dtype=self.data.dtype, order="F")
        V[: self._H.source.dim] = self._H.source.random(num, distribution="normal").to_numpy()
        return self._H.range.make_array(self._H._circulant._circular_matvec(V, self._H.range.dim))


class RandomizedERA(ERA):
    """Randomized Eigensystem Realization Algorithm (ERA).

    Wraps pymor's RandomizedERAReductor and adds numba acceleration to provide a
    simple interface for reducing impulse responses in pyFAR format.

    Parameters
    ----------
    ir : pyfar.Signal
        The impulse response to be reduced. Must be a `pyfar.Signal` with `cdim=2`, where
        `ir.cshape=(n_inputs, n_outputs)`.
    pad_zero : bool
        Whether to pad the impulse response with zeros before constructing the Hankel operator.
    dtype : numpy.dtype
        Data type of the Markov parameters for the fast Hankel operator.
    power_iterations : int
        Number of power iterations of the randomized SVD.

    """

    def __init__(self, ir, pad_zero=False, dtype=np.float32, power_iterations=2):
        self.reductor = _NumbaRandomizedERAReductor(
            ir.time.T[1:].astype(dtype),
            sampling_time=1 / ir.sampling_rate,
            feedthrough=ir.time[..., 0].T,
            force_stability=pad_zero,
            power_iterations=power_iterations,
            rrf_args={
                "block_size": 50,
                "qr_method": "shifted_chol_qr",
                "error_estimator": "loo",
                "qr_opts": {"orth_tol": 1e-6, "maxiter": 10},
            },
        )

    def reduce(self, order):
        """Reduce the impulse response to a state-space model of given order.

        Parameters
        ----------
        order : int
            The desired order of the reduced model.

        Returns
        -------
        sys : pyfar.StateSpaceModel
            The reduced order state-space model.
        """
        return StateSpaceModel(*self.reductor.reduce(order).to_matrices()[:4], 1 / self.reductor.sampling_time)


class GramERA(ERA):
    """Gramian-based Eigensystem Realization Algorithm (ERA).

    Wraps :class:`across.pymor.reductors.era.GramERAReductor`, which computes the singular values
    and vectors of the Hankel matrix from the dense eigendecomposition of the smaller of its
    Gramians and constructs the realization from one side only. Singular values below about 1e-8
    times the largest singular value are inaccurate, unless refinement is used.

    Parameters
    ----------
    ir : pyfar.Signal
        The impulse response to be reduced. Must be a `pyfar.Signal` with `cdim=2`, where
        `ir.cshape=(n_inputs, n_outputs)`.
    pad_zero : bool
        Whether to pad the impulse response with zeros before constructing the Hankel operator.
    refine : int
        Number of subspace iterations through the Hankel operator to refine the singular values
        and vectors. Defaults to 0 (no refinement).
    side : str
        Which Gramian to use, `'right'` (inputs), `'left'` (outputs) or `'auto'` (smaller one).
    num_left : int or None
        Number of left (output) directions for tangential projection.
    num_right: int or None
        Number of right (input) directions for tangential projection.
    dtype : numpy.dtype
        Data type of the Markov parameters for the fast Hankel operator. `numpy.float32` halves
        the memory of the Hankel operator, but perturbs it by about 1e-7 relative to its norm
        and does not speed up the computations. Refinement and realization always use double
        precision.
    realization : str
        `'era'` (default) for the realization of ERA (also with the right Gramian) or `'shift'`
        for the realization from the shift equations of the right singular vectors (only
        differs for `side='right'`).
    refinement_method : str
        `'auto'` (default), `'standard'` or `'streaming'`. `'streaming'` processes groups of
        outputs of the Hankel operator one at a time and never stores a basis of the larger side.
        `'auto'` uses `'standard'` if its basis fits into `refinement_memory`.
    refinement_blocks : int or None
        Number of output groups for `refinement_method='streaming'`. If `None`, chosen according to
        `refinement_memory`.
    refinement_memory : int or None
        Memory budget in bytes for vectors of the larger side in the refinement. If `None`, the
        default of :class:`across.pymor.reductors.era.GramERAReductorBase` (2 GiB) is used.

    """

    _reductor_class = GramERAReductor

    def __init__(
        self,
        ir,
        pad_zero=False,
        refine=0,
        side="auto",
        num_left=None,
        num_right=None,
        dtype=np.float64,
        realization="era",
        refinement_method="auto",
        refinement_blocks=None,
        refinement_memory=None,
    ):
        self._init_reductor(
            ir,
            pad_zero,
            refine,
            side,
            num_left,
            num_right,
            dtype,
            realization=realization,
            refinement_method=refinement_method,
            refinement_blocks=refinement_blocks,
            refinement_memory=refinement_memory,
        )

    def _init_reductor(self, ir, pad_zero, refine, side, num_left, num_right, dtype, **kwargs):
        from across.fastoperators import NumbaHankelOperator

        self.reductor = self._reductor_class(
            ir.time.T[1:].astype(dtype),
            sampling_time=1 / ir.sampling_rate,
            feedthrough=ir.time[..., 0].T,
            force_stability=pad_zero,
            side=side,
            num_left=num_left,
            num_right=num_right,
            hankel_operator_class=NumbaHankelOperator,
            refinement_iterations=refine,
            **kwargs,
        )

    def reduce(self, order=None, tol=None):
        """Reduce the impulse response to a state-space model of given order.

        Parameters
        ----------
        order : int or None
            The desired order of the reduced model (maximum order if `tol` is given). Orders
            beyond the numerical rank of the Hankel matrix are reduced with a warning.
        tol : float or None
            Tolerance for the error bound of the reduced model (only supported by `GramERA`).

        Returns
        -------
        sys : pyfar.StateSpaceModel
            The reduced order state-space model.
        """
        return StateSpaceModel(*self.reductor.reduce(order, tol=tol).to_matrices()[:4], 1 / self.reductor.sampling_time)


class LanczosERA(GramERA):
    """Lanczos-based Eigensystem Realization Algorithm (ERA).

    Wraps :class:`across.pymor.reductors.era.LanczosERAReductor`, which computes the dominant
    singular values and vectors of the Hankel matrix matrix-free with the Lanczos method for the
    smaller of its Gramians, using numba accelerated Hankel matrix-vector products.

    Parameters
    ----------
    ir : pyfar.Signal
        The impulse response to be reduced. Must be a `pyfar.Signal` with `cdim=2`, where
        `ir.cshape=(n_inputs, n_outputs)`.
    pad_zero : bool
        Whether to pad the impulse response with zeros before constructing the Hankel operator.
    refine : int
        Number of subspace iterations through the Hankel operator to refine the singular values
        and vectors. Defaults to 0 (no refinement).
    side : str
        Which Gramian to use, `'right'` (inputs), `'left'` (outputs) or `'auto'` (smaller one).
    num_left : int or None
        Number of left (output) directions for tangential projection.
    num_right: int or None
        Number of right (input) directions for tangential projection.
    dtype : numpy.dtype
        Data type of the Markov parameters for the fast Hankel operator. `numpy.float32` halves
        the memory of the Hankel operator, but perturbs it by about 1e-7 relative to its norm
        and does not speed up the computations. Refinement and realization always use double
        precision.
    realization : str
        `'era'` (default) for the realization of ERA (also with the right Gramian) or `'shift'`
        for the realization from the shift equations of the right singular vectors (only
        differs for `side='right'`).
    refinement_method : str
        `'auto'` (default), `'standard'` or `'streaming'`. `'streaming'` processes groups of
        outputs of the Hankel operator one at a time and never stores a basis of the larger side.
        `'auto'` uses `'standard'` if its basis fits into `refinement_memory`.
    refinement_blocks : int or None
        Number of output groups for `refinement_method='streaming'`. If `None`, chosen according to
        `refinement_memory`.
    refinement_memory : int or None
        Memory budget in bytes for vectors of the larger side in the refinement. If `None`, the
        default of :class:`across.pymor.reductors.era.GramERAReductorBase` (2 GiB) is used.
    block_size : int
        Number of vectors to which the Gramian is applied at once by the Lanczos method.

    """

    _reductor_class = LanczosERAReductor

    def __init__(
        self,
        ir,
        pad_zero=False,
        refine=0,
        side="auto",
        num_left=None,
        num_right=None,
        dtype=np.float64,
        realization="era",
        refinement_method="auto",
        refinement_blocks=None,
        refinement_memory=None,
        block_size=16,
    ):
        self._init_reductor(
            ir,
            pad_zero,
            refine,
            side,
            num_left,
            num_right,
            dtype,
            realization=realization,
            refinement_method=refinement_method,
            refinement_blocks=refinement_blocks,
            refinement_memory=refinement_memory,
            block_size=block_size,
        )


class NystromERA(GramERA):
    """Nyström-based randomized Eigensystem Realization Algorithm (ERA).

    Wraps :class:`across.pymor.reductors.era.NystromERAReductor`, which computes the dominant
    singular values and vectors of the Hankel matrix with the randomized Nyström approximation
    of the smaller of its Gramians, using numba accelerated Hankel matrix-vector products.

    Parameters
    ----------
    ir : pyfar.Signal
        The impulse response to be reduced. Must be a `pyfar.Signal` with `cdim=2`, where
        `ir.cshape=(n_inputs, n_outputs)`.
    pad_zero : bool
        Whether to pad the impulse response with zeros before constructing the Hankel operator.
    refine : int
        Number of subspace iterations through the Hankel operator to refine the singular values
        and vectors. Defaults to 0 (no refinement).
    side : str
        Which Gramian to use, `'right'` (inputs), `'left'` (outputs) or `'auto'` (smaller one).
    num_left : int or None
        Number of left (output) directions for tangential projection.
    num_right: int or None
        Number of right (input) directions for tangential projection.
    dtype : numpy.dtype
        Data type of the Markov parameters for the fast Hankel operator. `numpy.float32` halves
        the memory of the Hankel operator, but perturbs it by about 1e-7 relative to its norm
        and does not speed up the computations. Refinement and realization always use double
        precision.
    realization : str
        `'era'` (default) for the realization of ERA (also with the right Gramian) or `'shift'`
        for the realization from the shift equations of the right singular vectors (only
        differs for `side='right'`).
    refinement_method : str
        `'auto'` (default), `'standard'` or `'streaming'`. `'streaming'` processes groups of
        outputs of the Hankel operator one at a time and never stores a basis of the larger side.
        `'auto'` uses `'standard'` if its basis fits into `refinement_memory`.
    refinement_blocks : int or None
        Number of output groups for `refinement_method='streaming'`. If `None`, chosen according to
        `refinement_memory`.
    refinement_memory : int or None
        Memory budget in bytes for vectors of the larger side in the refinement. If `None`, the
        default of :class:`across.pymor.reductors.era.GramERAReductorBase` (2 GiB) is used.
    power_iterations : int
        Number of power iterations of the Nyström approximation.
    oversampling : int
        Number of additional random test vectors of the Nyström approximation.

    """

    _reductor_class = NystromERAReductor

    def __init__(
        self,
        ir,
        pad_zero=False,
        refine=0,
        side="auto",
        num_left=None,
        num_right=None,
        dtype=np.float64,
        realization="era",
        refinement_method="auto",
        refinement_blocks=None,
        refinement_memory=None,
        power_iterations=2,
        oversampling=20,
    ):
        self._init_reductor(
            ir,
            pad_zero,
            refine,
            side,
            num_left,
            num_right,
            dtype,
            realization=realization,
            refinement_method=refinement_method,
            refinement_blocks=refinement_blocks,
            refinement_memory=refinement_memory,
            power_iterations=power_iterations,
            oversampling=oversampling,
        )
