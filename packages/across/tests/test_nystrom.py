import numpy as np
import pytest
import scipy.linalg as spla
from across.pymor.algorithms.nystrom import RandomizedNystrom, randomized_nystrom
from across.pymor.operators.hankel import HankelGramianOperator, markov_hankel_operator
from conftest import lti_markov_parameters
from pymor.algorithms.rand_la import RandomizedSVD
from pymor.operators.numpy import NumpyMatrixOperator
from pymor.tools.random import new_rng


def _psd_operator(n=150, decay=0.5, seed=0):
    rng = np.random.default_rng(seed)
    Q = spla.qr(rng.standard_normal((n, n)))[0]
    ew = decay ** np.arange(n)
    return NumpyMatrixOperator((Q * ew) @ Q.T), ew, Q


@pytest.mark.parametrize("power_iterations", [0, 1, 2])
@pytest.mark.parametrize("qr_method", ["gram_schmidt", "shifted_chol_qr"])
def test_fast_decay(power_iterations, qr_method):
    A, ew, Q = _psd_operator()
    with new_rng(0):
        w, V = randomized_nystrom(A, 10, oversampling=10, power_iterations=power_iterations, qr_method=qr_method)
    assert len(w) == len(V) == 10
    assert np.all(np.diff(w) <= 0)
    # error of the Nyström approximation is bounded by the tail of the spectrum
    assert np.abs(w - ew[:10]).max() <= 1e-4 * ew[0]
    Vn = V.to_numpy()
    assert np.abs(Vn.T @ Vn - np.eye(10)).max() <= 1e-12
    # leading eigenvectors are accurate
    assert np.all(np.abs(np.sum(Vn[:, :5] * Q[:, :5], axis=0)) >= 1 - 1e-8)


def test_exact_low_rank():
    _, _, Q = _psd_operator(n=80)
    A = NumpyMatrixOperator((Q[:, :6] * np.linspace(1, 0.5, 6)) @ Q[:, :6].T)
    with new_rng(0):
        w, V = randomized_nystrom(A, 6, oversampling=4)
    assert np.allclose(w, np.linspace(1, 0.5, 6), rtol=0, atol=1e-13)


@pytest.mark.parametrize("force_stability", [True, False])
@pytest.mark.parametrize("power_iterations", [0, 1, 2])
def test_equivalence_randomized_svd(force_stability, power_iterations):
    h = lti_markov_parameters(30, 3, 2, 60, decay=0.5)
    H = markov_hankel_operator(h, force_stability=force_stability)
    G = HankelGramianOperator(H)
    n, oversampling = 8, 10
    with new_rng(5):
        w, V = randomized_nystrom(G, n, oversampling=oversampling, power_iterations=power_iterations)
    with new_rng(5):
        _, s, Vs = RandomizedSVD(H, power_iterations=power_iterations).compute_svd(n, oversampling=oversampling, rtol=0)
    assert np.abs(w - s**2).max() <= 1e-13 * w[0]
    align = np.abs(np.sum(V.to_numpy() * Vs.to_numpy(), axis=0))
    assert np.all(align[w >= 1e-6 * w[0]] >= 1 - 1e-10)


def test_incremental():
    A, ew, _ = _psd_operator()
    nystrom = RandomizedNystrom(A, power_iterations=1)
    with new_rng(0):
        w1, V1 = nystrom.compute_evd(5, oversampling=5)
        assert len(nystrom.Y) == len(nystrom.Omega) == 10
        w2, V2 = nystrom.compute_evd(10, oversampling=10)
    assert len(nystrom.Y) == len(nystrom.Omega) == 20
    assert all(len(Q) == 20 for Q in nystrom.Q)
    assert np.abs(nystrom.Q[-1].gramian() - np.eye(20)).max() <= 1e-13
    assert np.abs(w2 - ew[:10]).max() <= 1e-6 * ew[0]
    w3, _ = nystrom.compute_evd(5, oversampling=5)  # reuses the first samples
    assert len(nystrom.Y) == 20
    assert np.allclose(w3, w1, rtol=1e-12)


def test_numba_hankel(numba_hankel):
    h = lti_markov_parameters(20, 3, 2, 40, decay=0.5)
    G = HankelGramianOperator(markov_hankel_operator(h, force_stability=False, operator_class=numba_hankel))
    ref = spla.eigh(G.gramian_matrix(), eigvals_only=True)[::-1]
    with new_rng(0):
        w, V = randomized_nystrom(G, 5, oversampling=10, power_iterations=2)
    assert np.abs(w - ref[:5]).max() <= 1e-12 * ref[0]
