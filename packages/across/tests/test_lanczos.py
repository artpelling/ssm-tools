import numpy as np
import pytest
import scipy.linalg as spla
from across.pymor.algorithms.lanczos import lanczos
from across.pymor.operators.hankel import HankelGramianOperator, markov_hankel_operator
from conftest import lti_markov_parameters
from pymor.operators.numpy import NumpyMatrixOperator


def _check(A_mat, w, V, ref, k, atol):
    Vn = V.to_numpy()
    assert len(w) == len(V) == k
    assert np.abs(w - ref[:k]).max() <= atol
    assert np.abs(Vn.conj().T @ Vn - np.eye(k)).max() <= 1e-12
    assert np.linalg.norm(A_mat @ Vn - Vn * w, axis=0).max() <= 1e3 * atol


@pytest.mark.parametrize("force_stability", [True, False])
@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("block_size", [1, 3])
@pytest.mark.parametrize("k", [1, 6])
def test_hankel_gramian(force_stability, side, block_size, k):
    h = lti_markov_parameters(30, 3, 2, 50, decay=0.7)
    G = HankelGramianOperator(markov_hankel_operator(h, force_stability=force_stability), side=side)
    Gd = G.gramian_matrix()
    ref = spla.eigh(Gd, eigvals_only=True)[::-1]
    w, V = lanczos(G, k=k, block_size=block_size)
    _check(Gd, w, V, ref, k, 1e-13 * ref[0])


@pytest.mark.parametrize("which", ["LM", "LA", "SA"])
def test_indefinite(which):
    rng = np.random.default_rng(0)
    A = rng.standard_normal((120, 120))
    A = A + A.T
    ew = spla.eigh(A, eigvals_only=True)
    ref = {"LM": ew[np.argsort(-np.abs(ew))], "LA": ew[::-1], "SA": ew}[which]
    w, V = lanczos(NumpyMatrixOperator(A), k=4, which=which, block_size=2, ncv=40)
    _check(A, w, V, ref, 4, 1e-10 * np.abs(ew).max())


def test_complex_hermitian():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((100, 100)) + 1j * rng.standard_normal((100, 100))
    A = A @ A.conj().T
    ref = spla.eigh(A, eigvals_only=True)[::-1]
    w, V = lanczos(NumpyMatrixOperator(A), k=5, block_size=2)
    _check(A, w, V, ref, 5, 1e-12 * ref[0])


@pytest.mark.parametrize("block_size", [1, 4])
def test_low_rank(block_size):
    # the Gramian of an order 4 system has rank 4 < k, so invariant subspaces are found
    h = lti_markov_parameters(4, 2, 3, 40)
    G = HankelGramianOperator(markov_hankel_operator(h, force_stability=False))
    Gd = G.gramian_matrix()
    ref = spla.eigh(Gd, eigvals_only=True)[::-1]
    w, V = lanczos(G, k=8, block_size=block_size, ncv=30)
    _check(Gd, w, V, ref, 8, 1e-13 * ref[0])
    assert np.all(np.abs(w[4:]) <= 1e-14 * ref[0])


def test_initial_block_and_restarts():
    h = lti_markov_parameters(40, 2, 2, 60, decay=0.8, seed=3)
    G = HankelGramianOperator(markov_hankel_operator(h))
    Gd = G.gramian_matrix()
    ref = spla.eigh(Gd, eigvals_only=True)[::-1]
    b = G.source.random(2, distribution="normal")
    b_copy = b.copy()
    # small ncv enforces several restarts
    w, V = lanczos(G, k=5, b=b, ncv=12)
    _check(Gd, w, V, ref, 5, 1e-13 * ref[0])
    assert np.array_equal(b.to_numpy(), b_copy.to_numpy())


def test_dense_fallback():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((6, 6))
    A = A @ A.T
    ref = spla.eigh(A, eigvals_only=True)[::-1]
    w, V = lanczos(NumpyMatrixOperator(A), k=3, block_size=2)
    _check(A, w, V, ref, 3, 1e-12 * ref[0])


def test_numba_hankel(numba_hankel):
    h = lti_markov_parameters(20, 3, 2, 40, decay=0.7)
    G = HankelGramianOperator(markov_hankel_operator(h, force_stability=False, operator_class=numba_hankel))
    Gd = G.gramian_matrix()
    ref = spla.eigh(Gd, eigvals_only=True)[::-1]
    w, V = lanczos(G, k=5, block_size=2)
    _check(Gd, w, V, ref, 5, 1e-13 * ref[0])
