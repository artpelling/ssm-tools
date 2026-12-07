"""ERA variants under comparison."""

from dataclasses import dataclass, field

import numpy as np

LANCZOS_BLOCK_SIZE = 16
NYSTROM_OVERSAMPLING = 20


@dataclass(frozen=True)
class Method:
    """An across ERA wrapper with fixed arguments."""

    wrapper: str
    label: str
    kwargs: dict = field(default_factory=dict)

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
        """Whether the refinement is forced to stream over output groups.

        With the default `refinement_method='auto'`, the wrappers stream automatically if the
        long-side basis of the standard refinement exceeds `refinement_memory` (2 GiB).
        """
        return self.kwargs.get("refinement_method") == "streaming"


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
    # refinement streaming over output groups also for small problems (not run by default; the
    # default refinement_method='auto' streams automatically for large problems)
    streaming = {"refine": 1, "refinement_method": "streaming"}
    methods["gram-ref-stream"] = Method("GramERA", "GramERA + streaming refinement", streaming)
    methods["lanczos-ref-stream"] = Method(
        "LanczosERA", "LanczosERA + streaming refinement", {**streaming, "block_size": LANCZOS_BLOCK_SIZE}
    )
    return methods


METHODS = _methods()
DEFAULT_METHODS = tuple(name for name, method in METHODS.items() if not method.streaming)
# execution order of the full sweep: fast unrefined methods first, refinements last
FULL_METHODS = (
    *(f"rera-q{q}" for q in (0, 1, 2)),
    "gram",
    "lanczos",
    *(f"nystrom-q{q}" for q in (0, 1, 2)),
    "gram-ref",
    "lanczos-ref",
    *(f"nystrom-q{q}-ref" for q in (0, 1, 2)),
)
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
    return cls(ir, pad_zero=pad_zero, **kwargs)
