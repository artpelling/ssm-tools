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


def reference_rom(h, r, side, force_stability, num_left=None, num_right=None, feedthrough=None):
    """ROM of pyMOR's ERAReductor (left side) or transposed ROM of transposed data (right side)."""
    if side == "left":
        return ERAReductor(h, 1.0, force_stability=force_stability, feedthrough=feedthrough).reduce(
            r, num_left=num_left, num_right=num_right
        )
    hT = h.transpose(0, 2, 1)
    rom = ERAReductor(hT, 1.0, force_stability=force_stability).reduce(r, num_left=num_right, num_right=num_left)
    A, B, C = rom.to_matrices()[:3]
    return rom.from_matrices(A.T, C.T, B.T, sampling_time=1.0)


@pytest.mark.parametrize("refinement_iterations", [0, 1])
@pytest.mark.parametrize("tangential", [False, True])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("force_stability", [True, False])
@pytest.mark.parametrize("cls", REDUCTORS)
def test_reproduces_era(system, cls, force_stability, side, tangential, refinement_iterations):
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
    mp_ref = rom_markov_parameters(reference_rom(h, r, side, force_stability, num_left, num_right), n)
    assert np.abs(mp - mp_ref).max() <= tol_mp * np.abs(mp_ref).max()


@pytest.mark.parametrize("force_stability", [True, False])
def test_right_realization_close_to_era(system, force_stability):
    # the realizations of both sides only differ in the least squares solution for A
    h, _ = system
    n = h.shape[0]
    era = ERAReductor(h, 1.0, force_stability=force_stability)
    red = GramERAReductor(h, 1.0, force_stability=force_stability, side="right")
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

    def counting_compute(n):
        calls.append(n)
        return compute(n)

    red._compute_gram_eigenpairs = counting_compute
    os = red.refinement_oversampling if refinement_iterations else 0
    s6 = red.singular_values(6)
    red.reduce(6)
    red.reduce(3)
    assert np.array_equal(red.singular_values(3), s6[:3])
    assert calls == [6 + os]
    red.reduce(8)
    assert calls == [6 + os, 8 + os]
    if cls is NystromERAReductor:
        # the Nyström approximation is extended
        assert len(red.nystrom.Omega) == 8 + os + red.oversampling


def test_zero_singular_values():
    h = np.zeros(5)
    h[0] = 1.0
    red = GramERAReductor(h, 1.0, force_stability=False)
    assert red.reduce(1).order == 1
    with pytest.raises(ValueError):
        red.reduce(2)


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
