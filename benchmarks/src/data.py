"""Loading of impulse response data sets as Markov parameters for ERA.

The impulse responses are read from HDF5 files with h5py, so that subsets can be read without
loading the whole file:

- MIRACLE and SRIRACHA provider files (`irdl` output format `'raw'`) with the data set
  `data/impulse_response` of shape (sources, receivers, samples) and `metadata/sampling_rate`,
- SOFA files (`irdl` output format `'sofa'`, e.g. FABIAN and the SRIRACHA full planes, which irdl
  merges from the four quadrant Split files) with `Data.IR` of shape (measurements, receivers,
  samples[, 1]) and `Data.SamplingRate`.

Only the selected sources, receivers and leading samples are read (h5py slicing, in blocks of at
most `READ_CHUNK_BYTES`), so a truncated full plane never needs the memory of the whole file.

By default, the sources (measurements) are the inputs and the receivers are the outputs of the
system, i.e. the pyfar signals passed to across have `cshape == (n_sources, n_receivers)`.
"""

from pathlib import Path

import h5py
import numpy as np

DATASETS = {
    "miracle": ("D1", "A1", "A2", "R2"),
    "sriracha": ("SR1-D", "SR2-D", "SRA1-D", "SRA2-D", "SR1", "SR2", "SRA1", "SRA2"),
    "fabian": ("measured", "simulated"),
}
DEFAULT_DATASETS = ("miracle", "sriracha")
LAYOUTS = (
    ("data/impulse_response", "metadata/sampling_rate"),  # ISTA provider HDF5
    ("Data.IR", "Data.SamplingRate"),  # SOFA
)
READ_CHUNK_BYTES = 2**28
# SRIRACHA full planes (4096 sources): irdl only provides them as merged SOFA files, not as 'raw'
SRIRACHA_FULL_PLANES = ("SR1", "SR2", "SRA1", "SRA2")


def resolve(dataset, scenario, cache_dir=None):
    """Return the path of the HDF5 file of a scenario, downloading it with irdl if necessary.

    `cache_dir=None` uses irdl's default cache directory (environment variable `IRDL_CACHE_DIR`).
    The SRIRACHA full planes are returned as the SOFA file that irdl merges from the four Split
    files (created once in the cache, about twice the size of the Splits since it is float64).
    """
    from irdl import FabianDataset, MiracleDataset, SrirachaDataset

    if dataset == "miracle":
        return Path(MiracleDataset.get(scenario=scenario, cache_dir=cache_dir, output_format="raw"))
    if dataset == "sriracha":
        output_format = "sofa" if scenario in SRIRACHA_FULL_PLANES else "raw"
        return Path(SrirachaDataset.get(scenario=scenario, cache_dir=cache_dir, output_format=output_format))
    if dataset == "fabian":
        return Path(FabianDataset.get(kind=scenario, hato=0, cache_dir=cache_dir, output_format="sofa"))
    raise ValueError(f"Unknown data set: {dataset}")


def subset(n, max_n=None):
    """Return `max_n` evenly spaced indices out of `n` (all, if `max_n` is `None`)."""
    if max_n is None or max_n >= n:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_n).round().astype(int))


class ImpulseResponseFile:
    """Subset of the impulse responses of an HDF5 file in input/output orientation.

    Parameters
    ----------
    path : str or Path
        HDF5 or SOFA file.
    inputs : str
        `'sources'` (default) or `'receivers'`: the file axis that is used as system inputs.
    max_sources, max_receivers : int or None
        Number of evenly spaced sources and receivers to use (all if `None`).
    max_samples : int or None
        Number of leading samples to use (all if `None`).
    """

    def __init__(self, path, inputs="sources", max_sources=None, max_receivers=None, max_samples=None):
        assert inputs in ("sources", "receivers")
        self.path, self.inputs = Path(path), inputs
        with h5py.File(self.path, "r") as f:
            layout = next((keys for keys in LAYOUTS if keys[0] in f), None)
            if layout is None:
                raise KeyError(f"No impulse responses found in {self.path}")
            ir_key, fs_key = layout
            self.key = ir_key
            self.file_shape = f[ir_key].shape
            self.file_itemsize = f[ir_key].dtype.itemsize
            self.sampling_rate = float(np.ravel(f[fs_key][()])[0])
        n_sources, n_receivers, n_samples = self.file_shape[:3]
        self.sources = subset(n_sources, max_sources)
        self.receivers = subset(n_receivers, max_receivers)
        self.n_samples = n_samples if max_samples is None else min(max_samples, n_samples)

    @property
    def shape(self):
        """Shape `(n_inputs, n_outputs, n_samples)`."""
        n_in, n_out = len(self.sources), len(self.receivers)
        if self.inputs == "receivers":
            n_in, n_out = n_out, n_in
        return n_in, n_out, self.n_samples

    def read(self, outputs=None, dtype=np.float32):
        """Read the impulse responses of shape `(n_inputs, len(outputs), n_samples)`.

        `outputs` are indices into the selected outputs (all, if `None`).
        """
        sources, receivers = self.sources, self.receivers
        if outputs is not None:
            if self.inputs == "sources":
                receivers = receivers[outputs]
            else:
                sources = sources[outputs]
        out = np.empty((len(sources), len(receivers), self.n_samples), dtype=dtype)
        all_receivers = len(receivers) == self.file_shape[1] and np.all(receivers == np.arange(len(receivers)))
        row_bytes = self.file_shape[1] * self.n_samples * max(self.file_itemsize, np.dtype(dtype).itemsize)
        step = max(1, READ_CHUNK_BYTES // row_bytes)
        with h5py.File(self.path, "r") as f:
            ds = f[self.key]
            for start in range(0, len(sources), step):
                rows = sources[start : start + step]
                if np.all(np.diff(rows) == 1):
                    block = ds[rows[0] : rows[-1] + 1, :, : self.n_samples]
                else:
                    block = ds[rows.tolist(), :, : self.n_samples]
                block = block.reshape(*block.shape[:3])  # drop trailing singleton (SOFA FIR-E)
                out[start : start + len(rows)] = block if all_receivers else block[:, receivers]
        return out if self.inputs == "sources" else out.transpose(1, 0, 2).copy()
