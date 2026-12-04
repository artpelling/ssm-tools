import numpy as np
import pytest
from pymor.core.logger import set_log_levels

set_log_levels({"pymor.algorithms.gram_schmidt": "WARNING"})


def lti_markov_parameters(nx, p, m, n, decay=1.0, seed=0):
    """Markov parameters of a random stable discrete-time LTI system with diagonal state matrix.

    The contribution of the `j`-th state is scaled by `decay**j` to obtain widely spread Hankel
    singular values for `decay < 1`.
    """
    rng = np.random.default_rng(seed)
    poles = rng.uniform(-0.9, 0.9, nx)
    scale = decay ** (np.arange(nx) / 2)
    B = rng.standard_normal((nx, m)) * scale[:, None]
    C = rng.standard_normal((p, nx)) * scale[None]
    return np.array([(C * poles**t) @ B for t in range(n)])


@pytest.fixture(scope="session")
def numba_hankel():
    """The numba Hankel operator class (compiled on first use)."""
    from across.fastoperators import NumbaHankelOperator

    return NumbaHankelOperator


def markov_parameters(A, B, C, n):
    """First `n` Markov parameters C A^i B of a realization."""
    out, X = [], B
    for _ in range(n):
        out.append(C @ X)
        X = A @ X
    return np.array(out)


@pytest.fixture(scope="module", params=[(3, 2), (2, 3)], ids=["p>m", "p<m"])
def system(request):
    """Markov parameters and feedthrough of random stable MIMO systems with p > m and p < m."""
    p, m = request.param
    # odd length such that the Hankel matrix of the transposed data is the transposed Hankel matrix
    h = lti_markov_parameters(10, p, m, 41, seed=1)
    D = np.random.default_rng(1).standard_normal((p, m))
    return h, D
