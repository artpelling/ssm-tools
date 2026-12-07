import numpy as np
import pytest
from across.pymor.reductors.era import (
    GramERAReductor,
    GramERAReductorBase,
    LanczosERAReductor,
    NystromERAReductor,
)
from conftest import lti_markov_parameters, markov_parameters
from pymor.core.logger import set_log_levels
from pymor.reductors.era import ERAReductor
from pymor.tools.random import new_rng

set_log_levels({"across.pymor.reductors.era": "WARNING", "across.pymor.algorithms": "WARNING"})

REDUCTORS = [GramERAReductor, LanczosERAReductor, NystromERAReductor]


@pytest.fixture(autouse=True)
def rng():
    with new_rng(0):
        yield


def rom_markov_parameters(rom, n):
    return markov_parameters(*rom.to_matrices()[:3], n)


def reference_rom(h, r, realization, force_stability, num_left=None, num_right=None, feedthrough=None):
    """ROM of pyMOR's ERAReductor or transposed ROM of transposed data (`realization='shift'`)."""
    if realization == "era":
        return ERAReductor(h, 1.0, force_stability=force_stability, feedthrough=feedthrough).reduce(
            r, num_left=num_left, num_right=num_right
        )
    hT = h.transpose(0, 2, 1)
    rom = ERAReductor(hT, 1.0, force_stability=force_stability).reduce(r, num_left=num_right, num_right=num_left)
    A, B, C = rom.to_matrices()[:3]
    return rom.from_matrices(A.T, C.T, B.T, sampling_time=1.0)


@pytest.mark.parametrize("refinement_iterations", [0, 1])
@pytest.mark.parametrize("tangential", [False, True])
@pytest.mark.parametrize("side,realization", [("left", "era"), ("right", "era"), ("right", "shift")])
@pytest.mark.parametrize("force_stability", [True, False])
@pytest.mark.parametrize("cls", REDUCTORS)
def test_reproduces_era(system, cls, force_stability, side, realization, tangential, refinement_iterations):
    h, D = system
    n, p, m = h.shape
    r = 8
    num_left, num_right = (p - 1, m - 1) if tangential else (None, None)
    red = cls(
        h,
        1.0,
        force_stability=force_stability,
        feedthrough=D,
        side=side,
        num_left=num_left,
        num_right=num_right,
        realization=realization,
        refinement_iterations=refinement_iterations,
    )
    assert red.side == side
    era = ERAReductor(h, 1.0, force_stability=force_stability)
    sv_ref = era._sv_U_V(num_left, num_right)[0]

    # randomized approximation errors of the Nyström method and Gramian rounding errors of the order
    # of eps * sv[0]**2 / sv[i] without refinement
    if refinement_iterations:
        tol_sv, tol_mp = 1e-13, 1e-9
    else:
        tol_sv, tol_mp = (1e-8, 1e-5) if cls is NystromERAReductor else (1e-10, 1e-9)
    sv = red.singular_values(r)
    assert np.abs(sv - sv_ref[:r]).max() <= tol_sv * sv_ref[0]

    rom = red.reduce(r)
    assert rom.order == r and rom.dim_input == m and rom.dim_output == p
    assert np.array_equal(rom.D.matrix, D)
    assert np.allclose(rom.presets["hsv"], sv)
    mp = rom_markov_parameters(rom, n)
    mp_ref = rom_markov_parameters(reference_rom(h, r, realization, force_stability, num_left, num_right), n)
    assert np.abs(mp - mp_ref).max() <= tol_mp * np.abs(mp_ref).max()


@pytest.mark.parametrize("force_stability", [True, False])
def test_shift_realization_close_to_era(system, force_stability):
    # the realizations only differ in the least squares solution for A
    h, _ = system
    n = h.shape[0]
    era = ERAReductor(h, 1.0, force_stability=force_stability)
    red = GramERAReductor(h, 1.0, force_stability=force_stability, side="right", realization="shift")
    for r in (4, 8):
        mp_era = rom_markov_parameters(era.reduce(r), n)
        mp = rom_markov_parameters(red.reduce(r), n)
        assert np.linalg.norm(mp - mp_era) <= 1e-2 * np.linalg.norm(mp_era - h)
    if not force_stability:
        # the Hankel matrix has rank 10, so that both realizations are equivalent
        mp_era, mp = rom_markov_parameters(era.reduce(10), n), rom_markov_parameters(red.reduce(10), n)
        assert np.abs(mp - mp_era).max() <= 1e-12 * np.abs(h).max()
        assert np.abs(mp - h).max() <= 1e-12 * np.abs(h).max()


def test_even_length():
    h = lti_markov_parameters(6, 2, 3, 30, seed=4)
    sv_ref = ERAReductor(h, 1.0, force_stability=False)._sv_U_V(None, None)[0]
    for side in ("left", "right"):
        red = GramERAReductor(h, 1.0, force_stability=False, side=side)
        assert np.abs(red.singular_values(6) - sv_ref[:6]).max() <= 1e-12 * sv_ref[0]
        assert np.abs(rom_markov_parameters(red.reduce(6), 30) - h).max() <= 1e-12 * np.abs(h).max()


def test_auto_side():
    h = lti_markov_parameters(4, 3, 2, 21)
    assert GramERAReductor(h, 1.0).side == "right"
    assert GramERAReductor(h.transpose(0, 2, 1), 1.0).side == "left"
    assert GramERAReductor(h, 1.0, num_left=1).side == "left"
    assert GramERAReductor(h[:, 0, 0], 1.0).gramian.source.dim == 21


@pytest.fixture(scope="module")
def spread_system():
    """Markov parameters with Hankel singular values spread from 1 to below 1e-13 (relative)."""
    h = lti_markov_parameters(14, 3, 2, 41, decay=0.1, seed=3)
    sv = ERAReductor(h, 1.0, force_stability=False)._sv_U_V(None, None)[0]
    assert sv[9] < 1e-11 * sv[0]
    return h, sv


def test_gram_floor(spread_system):
    h, sv = spread_system
    s = GramERAReductor(h, 1.0, force_stability=False).singular_values(12)
    assert np.abs(s - sv[:12]).max() > 1e-10 * sv[0]


@pytest.mark.parametrize("refinement_method", ["standard", "streaming"])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("cls", REDUCTORS)
def test_refinement(spread_system, cls, side, refinement_method):
    h, sv = spread_system
    r = 12
    red = cls(
        h,
        1.0,
        force_stability=False,
        side=side,
        refinement_iterations=1,
        refinement_method=refinement_method,
        refinement_oversampling=6,
        refinement_blocks=4,
    )
    s = red.singular_values(r)
    assert np.all(np.diff(s) <= 0)
    assert np.abs(s - sv[:r]).max() <= 1e-14 * sv[0]
    # singular values far below sqrt(eps) * sv[0] are resolved
    small = sv[:r] >= 1e-11 * sv[0]
    assert np.all(np.abs(s - sv[:r])[small] <= 1e-6 * sv[:r][small])
    # the reduced model is as accurate as the ERA model
    n = h.shape[0]
    err_era = np.linalg.norm(rom_markov_parameters(ERAReductor(h, 1.0, force_stability=False).reduce(10), n) - h)
    err = np.linalg.norm(rom_markov_parameters(red.reduce(10), n) - h)
    assert err <= 2 * err_era < 1e-12 * np.linalg.norm(h)


@pytest.mark.parametrize("tangential", [False, True])
@pytest.mark.parametrize("force_stability", [True, False])
def test_error_bounds(system, force_stability, tangential):
    h, _ = system
    _, p, m = h.shape
    num_left, num_right = (p - 1, m - 1) if tangential else (None, None)
    red = GramERAReductor(h, 1.0, force_stability=force_stability, num_left=num_left, num_right=num_right)
    era = ERAReductor(h, 1.0, force_stability=force_stability)
    eb, eb_ref = red.error_bounds(), era.error_bounds(num_left=num_left, num_right=num_right)
    assert eb.shape == eb_ref.shape
    assert np.abs(eb - eb_ref).max() <= 1e-7 * eb_ref[0]
    sv = red.gramian_singular_values()
    assert len(sv) == red.max_order
    assert np.allclose(sv[:5], red.singular_values(5), rtol=1e-12)

    tol = np.sqrt(eb_ref[4] * eb_ref[5])
    rom = red.reduce(tol=tol)
    assert rom.order == 6 == era.reduce(tol=tol, num_left=num_left, num_right=num_right).order
    assert red.reduce(r=3, tol=tol).order == 3


@pytest.mark.parametrize("cls", [LanczosERAReductor, NystromERAReductor])
def test_no_error_bounds(cls):
    red = cls(lti_markov_parameters(4, 2, 2, 21), 1.0)
    with pytest.raises(NotImplementedError):
        red.reduce(tol=1e-3)


@pytest.mark.parametrize("refinement_iterations", [0, 1])
@pytest.mark.parametrize("cls", REDUCTORS)
def test_caching(cls, refinement_iterations):
    h = lti_markov_parameters(10, 3, 2, 41, seed=1)
    red = cls(h, 1.0, refinement_iterations=refinement_iterations)
    calls = []
    compute = red._compute_gram_eigenpairs

    def counting_compute(r, n):
        calls.append(n)
        return compute(r, n)

    red._compute_gram_eigenpairs = counting_compute
    if not refinement_iterations:
        os = 0
    elif cls is NystromERAReductor:
        # the refinement starts from all eigenvectors of the Nyström approximation
        os = max(red.oversampling, red.refinement_oversampling)
    else:
        os = red.refinement_oversampling
    s6 = red.singular_values(6)
    red.reduce(6)
    red.reduce(3)
    assert np.array_equal(red.singular_values(3), s6[:3])
    assert calls == [6 + os]
    red.reduce(8)
    assert calls == [6 + os, 8 + os]
    if cls is NystromERAReductor:
        # the Nyström approximation is extended
        assert len(red.nystrom.Omega) == 8 + max(red.oversampling, os)
    if cls is LanczosERAReductor:
        # the Lanczos decomposition is kept for a warm start
        assert red._lanczos_state is not None


def test_gram_single_eigendecomposition(monkeypatch):
    import across.pymor.reductors.era as era_module

    h = lti_markov_parameters(10, 3, 2, 41, seed=1)
    red = GramERAReductor(h, 1.0)
    calls = []
    eigh = era_module.spla.eigh

    def counting_eigh(*args, **kwargs):
        calls.append(kwargs.get("subset_by_index"))
        return eigh(*args, **kwargs)

    monkeypatch.setattr(era_module.spla, "eigh", counting_eigh)
    red.reduce(4)
    assert len(calls) == 1 and calls[0] is not None
    red.reduce(tol=red.error_bounds()[6])
    red.reduce(10)
    red.gramian_singular_values()
    # one additional full eigendecomposition for the error bounds, reused for all orders
    assert len(calls) == 2 and calls[1] is None


def test_zero_singular_values(caplog):
    h = np.zeros(5)
    h[0] = 1.0
    red = GramERAReductor(h, 1.0, force_stability=False)
    assert red.reduce(1).order == 1
    assert red.reduce(2).order == 1
    assert "numerical rank" in caplog.text
    with pytest.raises(ValueError):
        GramERAReductor(np.zeros(5), 1.0).reduce(1)


@pytest.mark.parametrize("refinement_iterations", [0, 1])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("cls", REDUCTORS)
def test_beyond_numerical_rank(cls, side, refinement_iterations, caplog):
    # rank 6, consistent truncation for all methods and sides
    h = lti_markov_parameters(6, 3, 2, 41, seed=2)
    red = cls(h, 1.0, force_stability=False, side=side, refinement_iterations=refinement_iterations)
    rom = red.reduce(20)
    assert rom.order == 6
    assert "numerical rank 6" in caplog.text
    assert np.abs(rom_markov_parameters(rom, 41) - h).max() <= 1e-8 * np.abs(h).max()


def test_tol_warning(caplog):
    h = lti_markov_parameters(6, 3, 2, 41, seed=2)
    red = GramERAReductor(h, 1.0, force_stability=False)
    for tol in (0.0, 1e-30):
        assert red.reduce(tol=tol).order == 6
    assert "below the accuracy of the error bounds" in caplog.text


def test_numba_float32(numba_hankel):
    h = lti_markov_parameters(10, 3, 2, 41, seed=1)
    sv_ref = ERAReductor(h, 1.0)._sv_U_V(None, None)[0]
    for cls in REDUCTORS:
        red = cls(h.astype(np.float32), 1.0, hankel_operator_class=numba_hankel, refinement_iterations=1)
        assert isinstance(red.hankel, numba_hankel)
        assert np.abs(red.singular_values(8) - sv_ref[:8]).max() <= 1e-6 * sv_ref[0]
        mp = rom_markov_parameters(red.reduce(8), 41)
        mp_ref = rom_markov_parameters(ERAReductor(h, 1.0).reduce(8), 41)
        assert np.abs(mp - mp_ref).max() <= 1e-4 * np.abs(mp_ref).max()


def test_base_is_abstract():
    red = GramERAReductorBase(lti_markov_parameters(2, 1, 1, 11), 1.0)
    with pytest.raises(NotImplementedError):
        red.reduce(2)


@pytest.mark.parametrize("refinement_iterations", [0, 1])
def test_lanczos_large_order(refinement_iterations):
    # orders close to the Gramian dimension (>= 100) are solved densely without to_matrix
    h = np.random.default_rng(5).standard_normal(243)
    red = LanczosERAReductor(h, 1.0, force_stability=False, refinement_iterations=refinement_iterations)
    assert red.gramian.source.dim == 122
    sv_ref = ERAReductor(h, 1.0, force_stability=False)._sv_U_V(None, None)[0]
    r = 112 if refinement_iterations else 121
    rom = red.reduce(r)
    assert rom.order == r
    assert np.abs(red.singular_values(r) - sv_ref[:r]).max() <= 1e-12 * sv_ref[0]
    # the ROMs of random data are unstable, compare the first Markov parameters
    mp_ref = rom_markov_parameters(ERAReductor(h, 1.0, force_stability=False).reduce(r), 20)
    assert np.abs(rom_markov_parameters(rom, 20) - mp_ref).max() <= 1e-8 * np.abs(mp_ref).max()


@pytest.mark.parametrize("force_stability", [True, False])
@pytest.mark.parametrize("cls", [GramERAReductor, LanczosERAReductor])
def test_right_realization_large_order(cls, force_stability):
    # p > m, noisy data and orders close to the dimension of the right Gramian
    h = lti_markov_parameters(30, 3, 2, 41, decay=0.9, seed=6)
    h = h + 1e-3 * np.random.default_rng(6).standard_normal(h.shape) * np.abs(h).max()
    era = ERAReductor(h, 1.0, force_stability=force_stability)
    kwargs = {"block_size": 4} if cls is LanczosERAReductor else {}
    red = cls(h, 1.0, force_stability=force_stability, side="right", **kwargs)
    dim = red.gramian.source.dim
    for r in (dim // 3, (3 * dim) // 5):
        rom, rom_era = red.reduce(r), era.reduce(r)
        mp, mp_era = rom_markov_parameters(rom, 41), rom_markov_parameters(rom_era, 41)
        assert np.abs(mp - mp_era).max() <= 1e-8 * np.abs(mp_era).max()
        # same poles, in particular the same stability
        poles = np.sort_complex(np.linalg.eigvals(rom.A.matrix))
        poles_era = np.sort_complex(np.linalg.eigvals(rom_era.A.matrix))
        assert np.abs(poles - poles_era).max() <= 1e-6
        assert np.sum(np.abs(poles) >= 1) == np.sum(np.abs(poles_era) >= 1)


def test_float32_refinement_improves(numba_hankel):
    # the refinement uses a double precision Hankel operator of the rounded Markov parameters
    h = lti_markov_parameters(14, 3, 2, 41, decay=0.1, seed=3).astype(np.float32)
    sv = ERAReductor(h.astype(np.float64), 1.0, force_stability=False)._sv_U_V(None, None)[0]
    for cls in REDUCTORS:
        for side in ("left", "right"):
            errors = []
            for refinement_iterations in (0, 1):
                red = cls(
                    h,
                    1.0,
                    force_stability=False,
                    side=side,
                    hankel_operator_class=numba_hankel,
                    refinement_iterations=refinement_iterations,
                )
                errors.append(np.abs(red.singular_values(10) - sv[:10]) / sv[:10])
            assert errors[1][4] <= 1e-12
            assert np.all(errors[1][4:8] <= 1e-3 * errors[0][4:8])


@pytest.mark.parametrize("side", ["left", "right"])
def test_auto_refinement_method(spread_system, side, monkeypatch):
    import across.pymor.reductors.era as era_module

    h, sv = spread_system
    calls = []
    streaming = era_module.refine_svd_streaming

    def counting_streaming(blocks, *args, **kwargs):
        calls.append(len(blocks.blocks))
        return streaming(blocks, *args, **kwargs)

    monkeypatch.setattr(era_module, "refine_svd_streaming", counting_streaming)
    # the number of output groups is bounded by the number of outputs (inputs for side="left")
    num_outputs = 3 if side == "right" else 2
    for memory, expected in ((2**30, []), (100, [num_outputs])):
        red = GramERAReductor(
            h, 1.0, force_stability=False, side=side, refinement_iterations=1, refinement_memory=memory
        )
        s = red.singular_values(12)
        assert np.abs(s - sv[:12]).max() <= 1e-14 * sv[0]
        assert calls == expected
        calls.clear()
