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
