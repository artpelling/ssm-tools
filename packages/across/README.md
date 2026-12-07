# `across`: Acoustic Reduced Order State-space Systems

Python package for reduced-order modelling of acoustic state-space systems with the
Eigensystem Realization Algorithm (ERA).

The package wraps [`pymor`](https://pymor.org) reductors for use with [`pyfar`](https://pyfar.org)
signals, removing boilerplate and ensuring compatibility.

## Installation

```toml
# pyproject.toml
dependencies = [
    "across @ git+https://github.com/artpelling/ssm-tools#subdirectory=packages/across"
]
```

## Example

Create a reduced-order state-space system from impulse response data:

```python
from across import ERA

era = ERA(ir)
ssm = era.reduce(50)
```

For large or dense IRs, randomized matrix approximations offer better scalability:

```python
from across import RandomizedERA

era = RandomizedERA(ir)
ssm = era.reduce(50)
```

Gramian-based variants compute the singular values and vectors of the Hankel matrix from the
smaller of its Gramians (inputs or outputs side) and never form the singular vectors of the larger
side:

```python
from across import GramERA, LanczosERA, NystromERA

ssm = GramERA(ir).reduce(50)  # dense eigendecomposition of the Gramian
ssm = LanczosERA(ir).reduce(50)  # matrix-free Lanczos method
ssm = NystromERA(ir).reduce(50)  # randomized Nyström approximation
```

Gramians only resolve singular values down to about `1e-8` times the largest one. Use, e.g.,
`GramERA(ir, refine=1)` to refine the singular values and vectors by a subspace iteration with the
Hankel matrix. For large problems, the refinement automatically processes groups of outputs one at
a time (`refinement_method='streaming'`) to bound its memory, see `refinement_method`,
`refinement_blocks` and `refinement_memory`. The underlying pyMOR reductors are available in
`across.pymor.reductors.era`. `dtype=np.float32` halves the memory of the Hankel operator but
perturbs it at single precision and does not speed up the computations; refinement and realization
always use double precision.

## References

- [Pelling et al., MSSP 2025](https://doi.org/10.1016/j.ymssp.2025.113613)
- [Pelling & Sarradj, Acoustics 2021](https://doi.org/10.3390/acoustics3030037)
- [Martinsson & Tropp, SIAM 2020](https://epubs.siam.org/doi/abs/10.1137/20M1327616)

