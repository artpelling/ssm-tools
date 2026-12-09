"""Randomized Nyström approximation of positive semi-definite |Operators|."""

import numpy as np
import scipy.linalg as spla
from pymor.algorithms.chol_qr import shifted_chol_qr
from pymor.algorithms.gram_schmidt import gram_schmidt
from pymor.bindings.scipy import svd_lapack_driver
from pymor.core.base import BasicObject
from pymor.core.defaults import defaults
from pymor.operators.interface import Operator


class RandomizedNystrom(BasicObject):
    r"""Randomized Nyström approximation of a Hermitian positive semi-definite |Operator|.

    Viewing the |Operator| :math:`A` as an :math:`n \times n` matrix, this class computes the
    eigendecomposition of the randomized Nyström approximation

    .. math::
        A \approx \hat{A} = (A \Omega) (\Omega^H A \Omega)^\dagger (A \Omega)^H = U \Lambda U^H

    for a test matrix :math:`\Omega \in \mathbb{R}^{n \times \ell}`, see :cite:`TYUC17`. With
    `power_iterations` :math:`q > 0`, the test matrix is replaced by an orthonormal basis of the
    span of :math:`A^q \Omega`, which is computed by subspace iteration with re-orthonormalization
    after every application of :math:`A`. The eigendecomposition is computed with the numerically
    stable shifted implementation of Algorithm 3 in :cite:`TYUC17`:

    .. math::
        Y = A \Omega_q, \quad
        \nu = \varepsilon \lVert Y \rVert_F, \quad
        Y_\nu = Y + \nu \Omega_q, \quad
        C^H C = \Omega_q^H Y_\nu, \quad
        Y_\nu C^{-1} = U \Sigma W^H, \quad
        \Lambda = \max(\Sigma^2 - \nu I, 0),

    where :math:`\Omega_q` is the orthonormalized test matrix and :math:`\varepsilon` the machine
    precision.

    For a Gramian :math:`A = H^H H`, the Nyström approximation is equal to the randomized SVD of
    :math:`H` with the same test matrix and number of power iterations (see
    :class:`~pymor.algorithms.rand_la.RandomizedSVD`) in exact arithmetic, i.e. :math:`\Lambda`
    contains the squared singular values and :math:`U` the right singular vectors, at the same
    number of applications of :math:`H` and :math:`H^H`.

    The test vectors, the orthonormal bases of the subspace iteration and the sketch
    :math:`Y` are stored, such that subsequent calls of :meth:`compute_evd` with a larger number of
    eigenpairs only draw and process the additional test vectors.

    Parameters
    ----------
    A
        The Hermitian positive semi-definite |Operator| :math:`A`. Hermiticity and definiteness
        are not checked.
    power_iterations
        The number :math:`q` of power (subspace) iterations.
    iscomplex
        If `True`, the random vectors are chosen complex.
    qr_method
        QR method used for the orthonormalization of the test vectors, the power iterations and
        the Nyström factor. Either `'shifted_chol_qr'` (default, as in
        :class:`~pymor.reductors.era.RandomizedERAReductor`) or `'gram_schmidt'`.
    qr_opts
        Dict of additional arguments for the QR method.
    """

    @defaults("power_iterations", "qr_method")
    def __init__(self, A, power_iterations=0, iscomplex=False, qr_method="shifted_chol_qr", qr_opts=None):
        assert isinstance(A, Operator)
        assert A.linear
        assert not A.parametric
        assert A.source == A.range
        assert power_iterations >= 0
        assert qr_method in ("gram_schmidt", "shifted_chol_qr")
        self.A = A
        self.power_iterations = power_iterations
        self.iscomplex = iscomplex
        self.qr_method = qr_method
        self.qr_opts = qr_opts
        self.Omega = A.source.empty()  # the drawn test vectors
        self.Q = [A.source.empty() for _ in range(power_iterations + 1)]  # orthonormal bases of A^i Omega
        self.Y = A.source.empty()  # the sketch A Q[-1]

    def _draw_test_vectors(self, num):
        """Draw `num` test vectors."""
        V = self.A.source.random(num, distribution="normal")
        if self.iscomplex:
            V += 1j * self.A.source.random(num, distribution="normal")
        return V

    def _orthonormalize(self, Q, offset=0, return_R=False):
        """Orthonormalize the vectors `Q[offset:]` in place."""
        if self.qr_method == "gram_schmidt":
            result = gram_schmidt(
                Q, atol=0, rtol=0, offset=offset, return_R=return_R, check=False, copy=False, **(self.qr_opts or {})
            )
        else:
            result = shifted_chol_qr(Q, offset=offset, return_R=return_R, copy=False, **(self.qr_opts or {}))
        if len(Q) == offset:
            raise ValueError("Orthonormalization broke down.")
        return result

    def _extend(self, num):
        """Draw `num` additional test vectors and extend the subspace iteration and sketch."""
        A, Q = self.A, self.Q
        self.logger.info(f"Drawing {num} test vectors ...")
        Omega = self._draw_test_vectors(num)
        self.Omega.append(Omega)
        offset = len(Q[0])
        Q[0].append(Omega)
        self._orthonormalize(Q[0], offset)
        for i in range(1, len(Q)):
            with self.logger.block(f"Power iteration {i} ..."):
                offset = len(Q[i])
                Q[i].append(A.apply(Q[i - 1][offset:]))
                self._orthonormalize(Q[i], offset)
        with self.logger.block("Computing sketch ..."):
            self.Y.append(A.apply(Q[-1][len(self.Y) :]))

    @defaults("oversampling", "shift_factor")
    def compute_evd(self, n, oversampling=20, shift_factor=1.0):
        r"""Compute the eigendecomposition of the Nyström approximation.

        Parameters
        ----------
        n
            The number of eigenvalues and eigenvectors which are to be computed.
        oversampling
            The number of test vectors that are drawn in addition to `n`.
        shift_factor
            The shift is `shift_factor` times :math:`\varepsilon \lVert Y \rVert_F`. Eigenvalues
            below the shift are not accurate.

        Returns
        -------
        w
            One-dimensional |NumPy array| of the `n` largest eigenvalues in descending order.
        V
            |VectorArray| containing the corresponding orthonormal eigenvectors.
        """
        A = self.A
        assert 0 <= n <= A.source.dim
        assert 0 <= oversampling
        assert shift_factor > 0
        if oversampling > A.source.dim - n:
            self.logger.warning("Oversampling parameter is too large!")
            oversampling = A.source.dim - n
            self.logger.info(f"Setting oversampling to {oversampling} and proceeding ...")
        if n == 0:
            return np.array([]), A.source.empty()

        num = n + oversampling
        if len(self.Y) < num:
            self._extend(num - len(self.Y))
        Q, Y = self.Q[-1][:num], self.Y[:num]

        with self.logger.block(f"Computing Nyström approximation of rank {num} ..."):
            M = Q.inner(Y)
            eps = np.finfo(M.dtype).eps
            nu = shift_factor * eps * np.sqrt(np.sum(Y.norm2()))
            M = (M + M.conj().T) / 2
            for _ in range(10):
                try:
                    C = spla.cholesky(M + nu * np.eye(num))
                    break
                except spla.LinAlgError:
                    nu *= 10
                    self.logger.warning(f"Cholesky factorization broke down! Increasing shift to {nu:.3e}.")
            else:
                raise spla.LinAlgError("Cholesky factorization failed.")
            self.logger.info(f"Shift: {nu:.3e}")
            Y_nu = Y.copy()
            Y_nu.axpy(nu, Q)
            E = Y_nu.lincomb(spla.solve_triangular(C, np.eye(num, dtype=C.dtype)))

        with self.logger.block("Computing SVD of the Nyström factor ..."):
            E, R = self._orthonormalize(E, return_R=True)
            if len(E) < num:  # linearly dependent vectors have been removed by Gram-Schmidt
                R = np.vstack([R, np.zeros((num - len(E), num), dtype=R.dtype)])
                E.append(E.space.zeros(num - len(E)))
            Ur, s, _ = spla.svd(R, lapack_driver=svd_lapack_driver())
            w = np.maximum(s[:n] ** 2 - nu, 0)
            V = E.lincomb(Ur[:, :n])

        return w, V


def randomized_nystrom(
    A, n, *, oversampling=None, power_iterations=None, shift_factor=None, iscomplex=False, qr_method=None, qr_opts=None
):
    r"""Randomized Nyström eigendecomposition of a positive semi-definite |Operator|.

    This is a wrapper for :class:`RandomizedNystrom`.
    """
    nystrom = RandomizedNystrom(
        A, power_iterations=power_iterations, iscomplex=iscomplex, qr_method=qr_method, qr_opts=qr_opts
    )
    return nystrom.compute_evd(n, oversampling=oversampling, shift_factor=shift_factor)
