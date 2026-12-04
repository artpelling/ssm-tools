"""ERA variants under comparison."""

from dataclasses import dataclass, field

import numpy as np

LANCZOS_BLOCK_SIZE = 1
NYSTROM_OVERSAMPLING = 20


@dataclass(frozen=True)
class Method:
    """An across ERA wrapper with fixed arguments.

    `reductor_kwargs` are passed on to the pyMOR reductor of the Gram family wrappers.
    """

    wrapper: str
    label: str
    kwargs: dict = field(default_factory=dict)
    reductor_kwargs: dict = field(default_factory=dict)

    @property
    def family(self):
        return self.wrapper.removesuffix("ERA").lower() or "era"

    @property
    def refine(self):
        return self.kwargs.get("refine", 0)

    @property
    def power_iterations(self):
        return self.kwargs.get("power_iterations", 0)

    @property
    def streaming(self):
        return self.reductor_kwargs.get("refinement_method") == "streaming"


def _methods():
    methods = {"era": Method("ERA", "ERA")}
    for q in (0, 1, 2):
        methods[f"rera-q{q}"] = Method("RandomizedERA", f"RandomizedERA $q={q}$", {"power_iterations": q})
    refinements = ((0, "", ""), (1, "-ref", " + refinement"))
    for refine, suffix, label in refinements:
        methods[f"gram{suffix}"] = Method("GramERA", f"GramERA{label}", {"refine": refine})
    for refine, suffix, label in refinements:
        methods[f"lanczos{suffix}"] = Method(
            "LanczosERA", f"LanczosERA{label}", {"refine": refine, "block_size": LANCZOS_BLOCK_SIZE}
        )
    for refine, suffix, label in refinements:
        for q in (0, 1, 2):
            methods[f"nystrom-q{q}{suffix}"] = Method(
                "NystromERA",
                f"NystromERA $q={q}${label}",
                {"refine": refine, "power_iterations": q, "oversampling": NYSTROM_OVERSAMPLING},
            )
    # memory-lean refinement by row blocks of the Hankel matrix (not run by default)
    streaming = {"refinement_method": "streaming", "refinement_blocks": 8}
    methods["gram-ref-stream"] = Method("GramERA", "GramERA + streaming refinement", {"refine": 1}, streaming)
    methods["lanczos-ref-stream"] = Method(
        "LanczosERA",
        "LanczosERA + streaming refinement",
        {"refine": 1, "block_size": LANCZOS_BLOCK_SIZE},
        streaming,
    )
    return methods


METHODS = _methods()
DEFAULT_METHODS = tuple(name for name, method in METHODS.items() if not method.streaming)
REFERENCE_METHODS = ("era", "gram-ref", "lanczos-ref", "gram", "lanczos")


def default_dtype(method):
    """Data type of the Markov parameters that the wrapper uses by default."""
    return np.float32 if method.wrapper == "RandomizedERA" else np.float64


def make_model(name, ir, pad_zero=False, dtype=None):
    """Construct the across wrapper of method `name` for the pyfar signal `ir`."""
    import across

    method = METHODS[name]
    cls = getattr(across, method.wrapper)
    kwargs = dict(method.kwargs)
    if dtype is not None and method.wrapper != "ERA":
        kwargs["dtype"] = np.dtype(dtype).type
    if not method.reductor_kwargs:
        return cls(ir, pad_zero=pad_zero, **kwargs)
    # pass additional reductor arguments through the wrapper's reductor initialization
    model = cls.__new__(cls)
    refine = kwargs.pop("refine", 0)
    dtype = kwargs.pop("dtype", np.float64)
    model._init_reductor(ir, pad_zero, refine, "auto", None, None, dtype, **kwargs, **method.reductor_kwargs)
    return model
