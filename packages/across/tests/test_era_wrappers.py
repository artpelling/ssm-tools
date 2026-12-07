import os
from pathlib import Path

import numpy as np
import pyfar as pf
import pytest
from across import ERA, GramERA, LanczosERA, NystromERA, RandomizedERA
from conftest import lti_markov_parameters, markov_parameters
from pyfar.classes.filter import StateSpaceModel
from pymor.core.logger import set_log_levels
from pymor.tools.random import new_rng

set_log_levels({"across.pymor.reductors.era": "WARNING", "across.pymor.algorithms": "WARNING"})

# path to the raw MIRACLE D1 provider file, the test is skipped if not given
MIRACLE_D1 = os.environ.get("ACROSS_MIRACLE_D1")


@pytest.fixture(autouse=True)
def rng():
    with new_rng(0):
        yield


def _signal(h, D, sampling_rate=48000):
    """Return a pyfar Signal with cshape (n_inputs, n_outputs) from Markov parameters (n, p, m)."""
    return pf.Signal(np.concatenate([D[None], h]).T, sampling_rate)


@pytest.mark.parametrize("refine", [0, 1])
@pytest.mark.parametrize("pad_zero", [False, True])
@pytest.mark.parametrize("wrapper", [GramERA, LanczosERA, NystromERA])
def test_wrappers(system, wrapper, pad_zero, refine):
    h, D = system
    n, p, m = h.shape
    ir = _signal(h, D)
    assert ir.cshape == (m, p)
    era = ERA(ir, pad_zero=pad_zero)
    ssm_ref = era.reduce(8)
    for side in ("left", "right"):
        model = wrapper(ir, pad_zero=pad_zero, refine=refine, side=side)
        ssm = model.reduce(8)
        assert isinstance(ssm, StateSpaceModel)
        assert ssm.sampling_rate == ir.sampling_rate
        assert np.allclose(ssm.D, D)
        mp = markov_parameters(ssm.A, ssm.B, ssm.C, n)
        mp_ref = markov_parameters(ssm_ref.A, ssm_ref.B, ssm_ref.C, n)
        assert np.abs(mp - mp_ref).max() <= 1e-9 * np.abs(mp_ref).max()
    model = wrapper(ir, pad_zero=pad_zero, refine=refine, num_left=p - 1, num_right=m - 1)
    assert model.reduce(4).A.shape == (4, 4)


@pytest.mark.parametrize("wrapper", [GramERA, LanczosERA, NystromERA])
def test_wrapper_options(wrapper):
    h = lti_markov_parameters(14, 3, 2, 41, decay=0.1, seed=3)
    D = np.zeros((3, 2))
    ir = _signal(h, D)
    sv_ref = ERA(ir).reductor._sv_U_V(None, None)[0]
    ssm_ref = ERA(ir).reduce(10)
    mp_ref = markov_parameters(ssm_ref.A, ssm_ref.B, ssm_ref.C, 41)
    # streaming refinement with a small memory budget
    model = wrapper(ir, refine=1, side="right", refinement_method="streaming", refinement_memory=10_000)
    assert model.reductor.refinement_method == "streaming"
    ssm = model.reduce(10)
    assert np.abs(model.reductor.singular_values(10) - sv_ref[:10]).max() <= 1e-14 * sv_ref[0]
    assert np.abs(markov_parameters(ssm.A, ssm.B, ssm.C, 41) - mp_ref).max() <= 1e-9 * np.abs(mp_ref).max()
    # shift realization
    ssm = wrapper(ir, side="right", realization="shift").reduce(6)
    assert ssm.A.shape == (6, 6)
    # tolerance only for GramERA
    if wrapper is GramERA:
        eb = model.reductor.error_bounds()
        tol = np.sqrt(eb[4] * eb[5])
        assert model.reduce(tol=tol).A.shape == (6, 6)
        assert model.reduce(3, tol=tol).A.shape == (3, 3)
    else:
        with pytest.raises(NotImplementedError):
            model.reduce(tol=1e-3)


def test_lanczos_block_size():
    h = lti_markov_parameters(10, 3, 2, 41, seed=1)
    assert LanczosERA(_signal(h, np.zeros((3, 2)))).reductor.block_size == 16


@pytest.mark.parametrize("pad_zero", [False, True])
def test_randomized_era(system, pad_zero):
    h, D = system
    n = h.shape[0]
    ir = _signal(h, D)
    ssm_ref = ERA(ir, pad_zero=pad_zero).reduce(8)
    ssm = RandomizedERA(ir, pad_zero=pad_zero).reduce(8)
    assert isinstance(ssm, StateSpaceModel)
    assert ssm.A.shape == (8, 8)
    assert np.allclose(ssm.D, D)
    err = np.linalg.norm(markov_parameters(ssm.A, ssm.B, ssm.C, n) - h)
    err_ref = np.linalg.norm(markov_parameters(ssm_ref.A, ssm_ref.B, ssm_ref.C, n) - h)
    assert err <= 1.1 * err_ref + 1e-4 * np.linalg.norm(h)


@pytest.mark.parametrize("power_iterations", [0, 1])
def test_randomized_era_power_iterations(system, power_iterations):
    h, D = system
    model = RandomizedERA(_signal(h, D), power_iterations=power_iterations)
    assert model.reductor.randomized_svd.power_iterations == power_iterations
    assert model.reduce(6).A.shape == (6, 6)


@pytest.mark.skipif(not MIRACLE_D1 or not Path(MIRACLE_D1).exists(), reason="MIRACLE D1 data not available")
@pytest.mark.parametrize("pad_zero", [False, True])
def test_miracle(pad_zero):
    h5py = pytest.importorskip("h5py")
    with h5py.File(MIRACLE_D1, "r") as f:
        ir = pf.Signal(f["data/impulse_response"][:8, :4, :256].astype(np.float64), f["metadata/sampling_rate"][()])
    h = ir.time.T[1:]
    n = h.shape[0]
    era = ERA(ir, pad_zero=pad_zero)
    sv_ref = era.reductor._sv_U_V(None, None)[0]
    models = {
        "gram": GramERA(ir, pad_zero=pad_zero),
        "gram_right": GramERA(ir, pad_zero=pad_zero, side="right", refine=1),
        "lanczos": LanczosERA(ir, pad_zero=pad_zero, block_size=4),
        "nystrom": NystromERA(ir, pad_zero=pad_zero, refine=1),
    }
    for r in (10, 40, 80):
        ssm_ref = era.reduce(r)
        mp_ref = markov_parameters(ssm_ref.A, ssm_ref.B, ssm_ref.C, n)
        err_ref = np.linalg.norm(mp_ref - h)
        for name, model in models.items():
            ssm = model.reduce(r)
            sv = model.reductor.singular_values(r)
            mp = markov_parameters(ssm.A, ssm.B, ssm.C, n)
            err = np.linalg.norm(mp - h)
            if name in ("gram", "lanczos"):
                # left Gramian (fewer outputs than inputs): same realization as ERA
                assert model.reductor.side == "left"
                assert np.abs(sv - sv_ref[:r]).max() <= 1e-12 * sv_ref[0]
                assert np.linalg.norm(mp - mp_ref) <= 1e-10 * np.linalg.norm(h)
            elif name == "gram_right":
                assert np.abs(sv - sv_ref[:r]).max() <= 1e-12 * sv_ref[0]
                assert err <= 1.01 * err_ref
            else:
                # randomized approximation of slowly decaying singular values
                assert np.abs(sv - sv_ref[:r]).max() <= 2e-2 * sv_ref[0]
                assert err <= 1.05 * err_ref
