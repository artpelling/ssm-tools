import numpy as np
import pytest
from across.pymor.operators.hankel import (
    HankelGramianOperator,
    hankel_row_blocks,
    hankel_sequence,
    markov_hankel_operator,
)
from conftest import lti_markov_parameters
from pymor.algorithms.to_matrix import to_matrix
from pymor.operators.block import BlockColumnOperator
from pymor.operators.numpy import NumpyHankelOperator


def _data(n, p, m, iscomplex=False, seed=0):
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((n, p, m)) * 0.8 ** np.arange(n)[:, None, None]
    if iscomplex:
        h = h + 1j * rng.standard_normal((n, p, m)) * 0.8 ** np.arange(n)[:, None, None]
    return h


def _dense_gramian(H, side):
    M = to_matrix(H)
    return M.conj().T @ M if side == "right" else M @ M.conj().T


@pytest.mark.parametrize("n", [1, 2, 7, 10])
@pytest.mark.parametrize("pm", [(1, 1), (3, 2), (2, 3)])
@pytest.mark.parametrize("force_stability", [True, False])
@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("iscomplex", [False, True])
def test_gramian_matrix(n, pm, force_stability, side, iscomplex):
    h = _data(n, *pm, iscomplex=iscomplex)
    H = markov_hankel_operator(h, force_stability=force_stability)
    G = HankelGramianOperator(H, side=side)
    ref = _dense_gramian(H, side)
    Gd = G.gramian_matrix()
    assert Gd.shape == (G.source.dim, G.source.dim)
    assert np.abs(Gd - ref).max() <= 1e-14 * np.abs(ref).max()
    assert np.array_equal(Gd, Gd.conj().T)
    U = G.source.random(3)
    assert np.abs(G.apply(U).to_numpy() - ref @ U.to_numpy()).max() <= 1e-13 * np.abs(ref).max()
    assert np.allclose(G.apply_adjoint(U).to_numpy(), G.apply(U).to_numpy())


@pytest.mark.parametrize("force_stability", [True, False])
def test_markov_hankel_operator_conventions(force_stability):
    h = _data(9, 2, 3)
    H = markov_hankel_operator(h, force_stability=force_stability)
    M = to_matrix(H)
    s = 9 if force_stability else 5
    l = 9 if force_stability else 5
    assert M.shape == (s * 2, l * 3)
    g = np.concatenate([h, np.zeros((s + l - 1 - 9, 2, 3))])
    for i in range(s):
        for j in range(l):
            assert np.array_equal(M[i * 2 : (i + 1) * 2, j * 3 : (j + 1) * 3], g[i + j])
    assert np.array_equal(hankel_sequence(H), g)
    H_even = markov_hankel_operator(h[:8], force_stability=False)
    assert (H_even.range.dim, H_even.source.dim) == (4 * 2, 5 * 3)


def test_dense_representations():
    H = markov_hankel_operator(_data(8, 3, 2), force_stability=False)
    for side in ("right", "left"):
        G = HankelGramianOperator(H, side=side)
        ref = _dense_gramian(H, side)
        assert np.allclose(G.as_range_array().to_numpy(), ref, rtol=0, atol=1e-14 * np.abs(ref).max())
        assert np.allclose(G.as_source_array().to_numpy(), ref, rtol=0, atol=1e-14 * np.abs(ref).max())
        assert np.allclose(to_matrix(G), ref, rtol=0, atol=1e-14 * np.abs(ref).max())
        assert G.assemble() is G
        assert G.H is G


def test_side_auto():
    h = _data(6, 3, 2)
    H = markov_hankel_operator(h)
    assert HankelGramianOperator(H, side="auto").side == "right"
    assert HankelGramianOperator(H.H, side="auto").side == "left"
    G = HankelGramianOperator(H.H, side="auto")
    assert np.allclose(G.gramian_matrix(), HankelGramianOperator(H).gramian_matrix())


@pytest.mark.parametrize("force_stability", [True, False])
@pytest.mark.parametrize("iscomplex", [False, True])
def test_first_block_row_and_column(force_stability, iscomplex):
    p, m = 3, 2
    H = markov_hankel_operator(_data(7, p, m, iscomplex=iscomplex), force_stability=force_stability)
    G = HankelGramianOperator(H)
    M = to_matrix(H)
    row, col = G.first_block_row(), G.first_block_column()
    assert row in H.source and len(row) == p
    assert col in H.range and len(col) == m
    V = H.source.random(4)
    U = H.range.random(4)
    assert np.allclose(row.inner(V), M[:p] @ V.to_numpy())
    assert np.allclose(U.inner(col), U.to_numpy().T @ M[:, :m])


@pytest.mark.parametrize("force_stability", [True, False])
@pytest.mark.parametrize("split", ["time", "outputs"])
def test_hankel_row_blocks(force_stability, split):
    H = markov_hankel_operator(_data(9, 3, 2), force_stability=force_stability)
    B = hankel_row_blocks(H, 2 if split == "outputs" else 3, split=split)
    assert isinstance(B, BlockColumnOperator)
    assert all(isinstance(op, NumpyHankelOperator) for op in B.blocks[:, 0])
    M = to_matrix(H)
    Mb = np.vstack([to_matrix(op) for op in B.blocks[:, 0]])
    if split == "time":
        assert np.array_equal(Mb, M)
    else:
        assert np.allclose(np.sort(Mb, axis=0), np.sort(M, axis=0))
    V = H.source.random(2)
    assert np.allclose(B.apply(V).blocks[0].to_numpy(), Mb[: B.blocks[0, 0].range.dim] @ V.to_numpy())


def test_zero_padding_detection():
    h = _data(6, 2, 2)
    h[4:] = 0  # trailing zero Markov parameters
    for force_stability in (True, False):
        H = markov_hankel_operator(h, force_stability=force_stability)
        for side in ("right", "left"):
            ref = _dense_gramian(H, side)
            assert np.allclose(HankelGramianOperator(H, side).gramian_matrix(), ref, rtol=0, atol=1e-14)


def test_float32_data():
    h = lti_markov_parameters(6, 2, 3, 40).astype(np.float32)
    H = markov_hankel_operator(h, force_stability=False)
    G = HankelGramianOperator(H, side="left")
    Gd = G.gramian_matrix()
    assert Gd.dtype == np.float64
    ref = _dense_gramian(markov_hankel_operator(h.astype(np.float64), force_stability=False), "left")
    assert np.abs(Gd - ref).max() <= 1e-14 * np.abs(ref).max()


@pytest.mark.parametrize("force_stability", [True, False])
def test_numba_hankel(numba_hankel, force_stability):
    h = lti_markov_parameters(6, 3, 2, 21)
    H = markov_hankel_operator(h, force_stability=force_stability, operator_class=numba_hankel)
    assert isinstance(H, numba_hankel)
    for side in ("right", "left"):
        G = HankelGramianOperator(H, side=side)
        assert G.hankel_adjoint.operator is H
        ref = _dense_gramian(markov_hankel_operator(h, force_stability=force_stability), side)
        assert np.abs(G.gramian_matrix() - ref).max() <= 1e-14 * np.abs(ref).max()
        U = G.source.random(3)
        assert np.abs(G.apply(U).to_numpy() - ref @ U.to_numpy()).max() <= 1e-13 * np.abs(ref).max()
    B = hankel_row_blocks(H, 2, split="outputs")
    assert all(isinstance(op, numba_hankel) for op in B.blocks[:, 0])


@pytest.mark.parametrize("side", ["right", "left"])
def test_blockwise_application_memory(side):
    import tracemalloc

    # long side: 32 * 256 = 8192 rows, short side: 2 * 32 = 64
    h = _data(64, 256, 2)
    if side == "left":
        h = h.transpose(0, 2, 1)
    H = markov_hankel_operator(h, force_stability=False)
    long_dim = max(H.range.dim, H.source.dim)
    U = HankelGramianOperator(H, side=side).source.random(64)

    def peak(block_size):
        G = HankelGramianOperator(H, side=side, block_size=block_size)
        G.apply(U[:1])  # build the adjoint and the circulants
        tracemalloc.start()
        G.apply(U)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return peak

    peak_unblocked, peak_blocked = peak(64), peak(8)
    # temporaries of the long side are bounded by a few blocks of 8 vectors
    assert peak_blocked <= 8 * long_dim * 8 * 8
    assert peak_blocked <= peak_unblocked / 3


def test_numba_hankel_complex(numba_hankel):
    h = _data(9, 3, 2, iscomplex=True)
    H = markov_hankel_operator(h, force_stability=False, operator_class=numba_hankel)
    M = to_matrix(markov_hankel_operator(h, force_stability=False))
    U = H.source.random(3) + 1j * H.source.random(3)
    assert np.abs(H.apply(U).to_numpy() - M @ U.to_numpy()).max() <= 1e-13 * np.abs(M).max()
    G = HankelGramianOperator(H)
    assert np.abs(G.apply(U).to_numpy() - M.conj().T @ M @ U.to_numpy()).max() <= 1e-13 * np.abs(M).max() ** 2


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex128])
@pytest.mark.parametrize("with_r", [False, True])
@pytest.mark.parametrize("vec_iscomplex", [False, True])
def test_numba_hankel_apply_adjoint(numba_hankel, dtype, with_r, vec_iscomplex, monkeypatch):
    from pymor.operators.numpy import NumpyCirculantOperator

    h = _data(9, 3, 2, iscomplex=np.dtype(dtype).kind == "c").astype(dtype)
    H = numba_hankel(h[:5], r=h[4:]) if with_r else numba_hankel(h)
    M = to_matrix(NumpyHankelOperator(h[:5], r=h[4:]) if with_r else NumpyHankelOperator(h), format="dense")
    V = H.range.random(3, distribution="normal")
    if vec_iscomplex:
        V = V + 1j * H.range.random(3, distribution="normal")
    U = H.source.random(3, distribution="normal")

    # forward and adjoint share one stored FFT; neither H nor pyMOR's untransposed FFT cache is used
    monkeypatch.setattr(numba_hankel, "H", property(lambda self: pytest.fail("H was called")))
    monkeypatch.setattr(NumpyCirculantOperator, "_circulant", lambda self: pytest.fail("_circulant was called"))
    tol = 1e-5 if dtype == np.float32 else 1e-13
    scale = np.abs(M).max() * 10
    assert np.abs(H.apply(U).to_numpy() - M @ U.to_numpy()).max() <= tol * scale
    assert np.abs(H.apply_adjoint(V).to_numpy() - M.conj().T @ V.to_numpy()).max() <= tol * scale
    assert len(H._circulant._transposed_circulant_cache) == 1


@pytest.mark.parametrize("side", ["right", "left"])
def test_gramian_apply_builds_no_adjoint_operator(numba_hankel, side, monkeypatch):
    from pymor.operators.numpy import NumpyCirculantOperator

    h = _data(8, 3, 2)
    H = markov_hankel_operator(h, force_stability=False, operator_class=numba_hankel)
    G = HankelGramianOperator(H, side=side)
    ref = _dense_gramian(markov_hankel_operator(h, force_stability=False), side)
    monkeypatch.setattr(type(H), "H", property(lambda self: pytest.fail("H was called")))
    monkeypatch.setattr(NumpyCirculantOperator, "__init__", lambda *a, **kw: pytest.fail("new circulant"))
    U = G.source.random(2)
    assert np.abs(G.apply(U).to_numpy() - ref @ U.to_numpy()).max() <= 1e-13 * np.abs(ref).max()
