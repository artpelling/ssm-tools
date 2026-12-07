"""Blockwise application of |Operators| to bound the memory of temporaries."""

from pymor.core.defaults import defaults
from pymor.operators.interface import Operator
from pymor.vectorarrays.interface import VectorArray


@defaults("block_size")
def block_slices(count, block_size=16):
    """Split `count` vectors into consecutive blocks of at most `block_size` vectors.

    Some |Operators| need temporary arrays that are several times larger than the result when
    applied to many vectors at once. For instance, the FFT-based application of a
    |NumpyHankelOperator| to :math:`k` vectors allocates several temporaries of the size of
    :math:`k` vectors in the operator's range. Applying the operator to blocks of at most
    `block_size` vectors bounds these temporaries. Block sizes of 16 to 32 vectors are usually as
    efficient (per vector) as larger blocks for FFT-based operators.

    The default of `block_size` is used by all blockwise applications in :mod:`across.pymor`.

    Parameters
    ----------
    count
        The number of vectors.
    block_size
        Maximum number of vectors per block.

    Returns
    -------
    List of slices.
    """
    assert count >= 0
    assert block_size >= 1
    return [slice(i, min(i + block_size, count)) for i in range(0, count, block_size)]


def apply_blockwise(op, U, mu=None, block_size=None):
    """Apply an |Operator| to a |VectorArray| in blocks of vectors.

    The result is assembled in a preallocated |VectorArray|, while the temporaries of the
    operator application are bounded by the block size (see :func:`block_slices`).

    Parameters
    ----------
    op
        The |Operator|.
    U
        |VectorArray| in `op.source`.
    mu
        The |parameter values| passed to `op.apply`.
    block_size
        Maximum number of vectors to which `op` is applied at once. If `None`, the default of
        :func:`block_slices` is used.

    Returns
    -------
    |VectorArray| `op.apply(U, mu=mu)`.
    """
    assert isinstance(op, Operator)
    assert isinstance(U, VectorArray)
    assert U in op.source
    slices = block_slices(len(U), block_size=block_size)
    if len(slices) <= 1:
        return op.apply(U, mu=mu)
    V = op.range.empty(reserve=len(U))
    for ind in slices:
        V.append(op.apply(U[ind], mu=mu), remove_from_other=True)
    return V
