import numba as nb
import numpy as np
from pymor.operators.numpy import NumpyCirculantOperator, NumpyHankelOperator
from scipy.fft import fft, ifft, irfft, rfft
from scipy.sparse.linalg import LinearOperator


class NumbaCirculantOperator(NumpyCirculantOperator):
    @staticmethod
    @nb.njit(
        [
            nb.float32[:, ::1](
                nb.int64, nb.int64, nb.int64, nb.int64, nb.float32[:, ::1], nb.float32[:, ::1], nb.complex64[:, :, ::1]
            ),
            nb.float64[:, ::1](
                nb.int64, nb.int64, nb.int64, nb.int64, nb.float64[:, ::1], nb.float64[:, ::1], nb.complex128[:, :, ::1]
            ),
            nb.float32[::1, :](
                nb.int64, nb.int64, nb.int64, nb.int64, nb.float32[::1, :], nb.float32[::1, :], nb.complex64[:, :, ::1]
            ),
            nb.float64[::1, :](
                nb.int64, nb.int64, nb.int64, nb.int64, nb.float64[::1, :], nb.float64[::1, :], nb.complex128[:, :, ::1]
            ),
        ],
        parallel=True,
        fastmath=True,
        cache=True,
    )
    def _real_ops(m, p, n, d, vec, y, C):
        dim = d // p
        for j in range(m):
            x = vec[j::m]
            X = rfft(x, axis=0)
            for i in nb.prange(p):
                Y = X * C[j, i].reshape(-1, 1)
                # setting n=n below is necessary to allow uneven lengths but considerably slower
                # Hankel operator will always pad to even length to avoid that
                y[i::p] += irfft(Y, n=n, axis=0)[:dim]
        return y

    @staticmethod
    def _complex_ops(m, p, n, d, vec, y, C):
        for j in range(m):
            x = vec[j::m]
            X = fft(x, axis=0)
            for i in range(p):
                Y = X * C[j, i].reshape(-1, 1)
                Y = ifft(Y, axis=0, overwrite_x=True)
                y[i::p] += Y[: d // p]
        return y

    def _transposed_circulant(self, dtype):
        # the transposed circulant is cached per dtype (the untransposed one is not stored)
        cache = self.__dict__.setdefault("_transposed_circulant_cache", {})
        dtype = np.dtype(dtype)
        if dtype not in cache:
            C = rfft(self._arr, axis=0) if np.isrealobj(self._arr) else fft(self._arr, axis=0)
            cache[dtype] = np.ascontiguousarray(C.T, dtype=dtype)
        return cache[dtype]

    def _circular_matvec(self, vec, output_dim=None):
        n, p, m = self._arr.shape
        s, k = vec.shape
        d = self.range.dim if output_dim is None else output_dim
        order = "F" if vec.flags.f_contiguous and not vec.flags.c_contiguous else "C"
        vec = np.asfortranarray(vec) if order == "F" else np.ascontiguousarray(vec)

        # use real arithmetic if possible
        isreal = np.isrealobj(self._arr) and np.isrealobj(vec)
        ismixed = np.isrealobj(self._arr) and np.iscomplexobj(vec)

        dtype = np.promote_types(self._arr.dtype, vec.dtype)
        cdtype = np.complex64 if dtype == np.float32 else np.complex128
        if ismixed:
            C = self._circulant()
            l = s // m - C.shape[0] + 1
            C = np.concatenate([C, C[1:l].conj()[::-1]])
            C = np.ascontiguousarray(C.T, dtype=cdtype)
        else:
            C = self._transposed_circulant(cdtype)
        y = np.zeros((d, k), dtype=dtype, order=order)
        return self._real_ops(m, p, n, d, vec, y, C) if isreal else self._complex_ops(m, p, n, d, vec, y, C)


class NumbaHankelOperator(NumpyHankelOperator):
    def __init__(self, c, r=None, solver=None, name=None):
        super().__init__(c, r=r, solver=solver, name=name)
        k, l = self.c.shape[0], self.r.shape[0]
        n = k + l - 1
        z = int(np.isrealobj(self.c) and np.isrealobj(self.r) and n % 2)
        h = np.concatenate((self.c, self.r[1:], np.zeros([z, *self.c.shape[1:]], dtype=c.dtype)))
        shift = n // 2 + int(np.ceil((k - l) / 2)) + (n % 2) + z
        self._circulant = NumbaCirculantOperator(np.roll(h, shift, axis=0), name=self.name + " (implicit circulant)")

    def to_scipy_linear_operator(self):
        def matvec(x):
            return self.apply(self.source.from_numpy(x.T)).to_numpy().T

        def rmatvec(x):
            return self.apply_adjoint(self.range.from_numpy(x.T)).to_numpy().T

        return LinearOperator(shape=(self.range.dim, self.source.dim), matvec=matvec, rmatvec=rmatvec)
