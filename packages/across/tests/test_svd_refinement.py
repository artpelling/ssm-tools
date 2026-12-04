import numpy as np
import pytest
import scipy.linalg as spla
from across.pymor.algorithms.lanczos import lanczos
from across.pymor.algorithms.nystrom import randomized_nystrom
from across.pymor.algorithms.svd_refinement import refine_svd, refine_svd_streaming
from across.pymor.operators.hankel import HankelGramianOperator, hankel_row_blocks, markov_hankel_operator
from conftest import lti_markov_parameters
from pymor.algorithms.to_matrix import to_matrix
from pymor.operators.numpy import NumpyMatrixOperator

R, OVERSAMPLING = 14, 6


@pytest.fixture(scope="module")
def spread_hankel():
    """Hankel operator with Hankel singular values spread from 1 to below 1e-13 (relative)."""
    h = lti_markov_parameters(14, 3, 2, 41, decay=0.1, seed=3)
    H = markov_hankel_operator(h, force_stability=False)
    s = spla.svd(to_matrix(H), compute_uv=False)
    assert s[9] < 1e-11 * s[0]
    return H, s


def _gram_basis(H):
    G = HankelGramianOperator(H)
    ew, ev = spla.eigh(G.gramian_matrix())
    return np.sqrt(np.maximum(ew[::-1][:R], 0)), G.source.from_numpy(ev[:, ::-1][:, : R + OVERSAMPLING])


def _check_refined(s, s_ex):
    assert np.all(np.diff(s) <= 0)
    # absolute accuracy of the order of the machine precision relative to the largest singular value
    assert np.abs(s[:R] - s_ex[:R]).max() <= 1e-14 * s_ex[0]
    # small singular values far below sqrt(eps) * s[0] are resolved
    small = s_ex[:R] >= 1e-11 * s_ex[0]
    assert np.all(np.abs(s[:R] - s_ex[:R])[small] <= 1e-3 * s_ex[:R][small])


def test_gram_fails(spread_hankel):
    H, s_ex = spread_hankel
    s_gram, _ = _gram_basis(H)
    assert np.abs(s_gram - s_ex[:R]).max() > 1e-10 * s_ex[0]


@pytest.mark.parametrize("iterations", [1, 2])
@pytest.mark.parametrize("qr_method", ["gram_schmidt", "shifted_chol_qr"])
def test_refine_svd(spread_hankel, iterations, qr_method):
    H, s_ex = spread_hankel
    _, V0 = _gram_basis(H)
    V0_copy = V0.copy()
    U, s, V = refine_svd(H, V0, iterations=iterations, return_left=True, qr_method=qr_method)
    assert np.array_equal(V0.to_numpy(), V0_copy.to_numpy())
    assert len(U) == len(s) == len(V) == R + OVERSAMPLING
    _check_refined(s, s_ex)
    M = to_matrix(H)
    Un, Vn = U.to_numpy(), V.to_numpy()
    assert np.abs(Vn.T @ Vn - np.eye(len(V))).max() <= 1e-12
    assert np.abs(Un.T @ Un - np.eye(len(U))).max() <= 1e-12
    assert np.abs(M @ Vn - Un * s).max() <= 1e-14 * s_ex[0]


@pytest.mark.parametrize("split,num_blocks", [("time", 1), ("time", 4), ("outputs", 3)])
@pytest.mark.parametrize("iterations", [1, 2])
def test_refine_svd_streaming(spread_hankel, split, num_blocks, iterations):
    H, s_ex = spread_hankel
    _, V0 = _gram_basis(H)
    s, V = refine_svd_streaming(hankel_row_blocks(H, num_blocks, split=split), V0, iterations=iterations)
    _check_refined(s, s_ex)
    s_ref, V_ref = refine_svd(H, V0, iterations=iterations)
    assert np.abs(s - s_ref).max() <= 1e-14 * s_ex[0]
    align = np.abs(np.sum(V.to_numpy() * V_ref.to_numpy(), axis=0))
    assert np.all(align[:6] >= 1 - 1e-10)


def test_streaming_small_blocks(spread_hankel):
    # row blocks with fewer rows than len(V)
    H, s_ex = spread_hankel
    _, V0 = _gram_basis(H)
    s, _ = refine_svd_streaming(hankel_row_blocks(H, 10, split="time"), V0)
    _check_refined(s, s_ex)


def test_rayleigh_ritz_alone_insufficient(spread_hankel):
    H, s_ex = spread_hankel
    _, V0 = _gram_basis(H)
    s0, _ = refine_svd(H, V0, iterations=0)
    s1, _ = refine_svd(H, V0, iterations=1)
    err0, err1 = np.abs(s0[:R] - s_ex[:R]), np.abs(s1[:R] - s_ex[:R])
    assert err0.max() > 1e2 * err1.max()


@pytest.mark.parametrize("method", ["lanczos", "nystrom"])
def test_matrix_free_gram_methods(spread_hankel, method):
    H, s_ex = spread_hankel
    G = HankelGramianOperator(H)
    if method == "lanczos":
        _, V0 = lanczos(G, k=R + OVERSAMPLING, ncv=40)
    else:
        _, V0 = randomized_nystrom(G, R + OVERSAMPLING, oversampling=10, power_iterations=1)
    s, _ = refine_svd(H, V0)
    _check_refined(s, s_ex)


def test_generic_operator():
    rng = np.random.default_rng(0)
    n, r = 200, 12
    U = spla.qr(rng.standard_normal((n, n)))[0]
    V = spla.qr(rng.standard_normal((n, n)))[0]
    sv = np.concatenate([np.logspace(0, -11, r), np.logspace(-15, -16, n - r)])
    A = NumpyMatrixOperator((U * sv) @ V.T)
    ew, ev = spla.eigh(to_matrix(A.H @ A))
    V0 = A.source.from_numpy(ev[:, ::-1][:, : r + OVERSAMPLING])
    s_gram = np.sqrt(np.maximum(ew[::-1][:r], 0))
    assert np.abs(s_gram - sv[:r]).max() > 1e-9
    s, _ = refine_svd(A, V0, iterations=1)
    assert np.abs(s[:r] - sv[:r]).max() <= 1e-14
    assert np.all(np.abs(s[:r] - sv[:r]) <= 1e-3 * sv[:r])


def test_numba_hankel(numba_hankel):
    h = lti_markov_parameters(14, 3, 2, 41, decay=0.1, seed=3)
    H = markov_hankel_operator(h, force_stability=False, operator_class=numba_hankel)
    s_ex = spla.svd(to_matrix(markov_hankel_operator(h, force_stability=False)), compute_uv=False)
    _, V0 = _gram_basis(H)
    s, _ = refine_svd(H, V0)
    _check_refined(s, s_ex)
    s, _ = refine_svd_streaming(hankel_row_blocks(H, 2, split="outputs"), V0)
    _check_refined(s, s_ex)
