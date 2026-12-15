"""Fast FFT wrappers and SciPy uarray backend powered by ``ducc0.fft`` (AVX-512 pocketfft).

Provides ``rfft``, ``irfft``, and ``ifft_unnorm`` with pre-allocated ``out=`` buffers and
single-thread defaults for worker processes, plus :func:`fast_fft_backend` and
:func:`set_global_fast_fft` to route ``scipy.fft`` (including ``scipy.signal.oaconvolve``)
through ``ducc0``.
"""
from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import ducc0.fft as _dfft
import numpy as np
import numpy.typing as npt
from scipy import fft as sfft

__all__ = [
    "fast_fft_backend",
    "ifft_unnorm",
    "irfft",
    "rfft",
    "set_global_fast_fft",
]

_INORM: dict[str | None, tuple[int, int]] = {
    None: (0, 2),
    "backward": (0, 2),
    "ortho": (1, 1),
    "forward": (2, 0),
}


def _resolve_workers(workers: int | None, default: int = 1) -> int:
    if workers is None:
        return default
    w = int(workers)
    return w if w > 0 else max(1, (os.cpu_count() or 1) + 1 + w)


def _as_real(x: npt.ArrayLike) -> np.ndarray | None:
    arr = np.asarray(x)
    if np.iscomplexobj(arr):
        return None
    if arr.dtype == np.float64 or arr.dtype == np.float32:
        return arr
    if arr.dtype == np.float16:
        return arr.astype(np.float32)
    if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
        return arr.astype(np.float64)
    return None


def _as_complex(x: npt.ArrayLike) -> tuple[np.ndarray | None, bool]:
    arr = np.asarray(x)
    if arr.dtype == np.complex128 or arr.dtype == np.complex64:
        return arr, False
    if arr.dtype == np.float32 or arr.dtype == np.float16:
        return arr.astype(np.complex64), True
    if arr.dtype == np.float64 or np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
        return arr.astype(np.complex128), True
    return None, False


def _norm_axes(
    ndim: int, axes: int | Sequence[int] | None, s: Sequence[int] | None
) -> tuple[int, ...] | None:
    if axes is None:
        return tuple(range(ndim)) if s is None else tuple(range(ndim - len(s), ndim))
    raw = (int(axes),) if isinstance(axes, (int, np.integer)) else tuple(int(a) for a in axes)
    out = tuple(a + ndim if a < 0 else a for a in raw)
    if any(a < 0 or a >= ndim for a in out) or len(set(out)) != len(out):
        return None
    return out


def _crop_or_pad(arr: np.ndarray, shape: Sequence[int], axes: tuple[int, ...]) -> tuple[np.ndarray, bool]:
    need_slice = any(sz < arr.shape[ax] for ax, sz in zip(axes, shape))
    need_pad = any(sz > arr.shape[ax] for ax, sz in zip(axes, shape))
    if need_slice:
        sl = [slice(None)] * arr.ndim
        for ax, sz in zip(axes, shape):
            if sz < arr.shape[ax]:
                sl[ax] = slice(0, sz)
        arr = arr[tuple(sl)]
    if need_pad:
        pad_shape = list(arr.shape)
        dst_sl = [slice(None)] * arr.ndim
        for ax, sz in zip(axes, shape):
            if sz > arr.shape[ax]:
                pad_shape[ax] = sz
                dst_sl[ax] = slice(0, arr.shape[ax])
        buf = np.zeros(pad_shape, dtype=arr.dtype)
        buf[tuple(dst_sl)] = arr
        arr = buf
    return arr, need_pad


def _run_real_fft(
    x: npt.ArrayLike,
    axes: int | Sequence[int] | None,
    s: Sequence[int] | None,
    norm: str | None,
    out: np.ndarray | None,
    nthreads: int,
    *,
    forward: bool,
    overwrite_x: bool = False,
) -> np.ndarray | None:
    inorm = _INORM.get(norm)
    if inorm is None:
        return None
    if forward:
        arr = _as_real(x)
        copied = False
    else:
        arr, copied = _as_complex(x)
    if arr is None or arr.ndim < 1 or arr.size == 0:
        return None
    ax = _norm_axes(arr.ndim, axes, s)
    if not ax:
        return None
    if s is not None:
        shp = tuple(int(v) for v in s)
    elif forward:
        shp = tuple(arr.shape[a] for a in ax)
    else:
        shp = tuple(arr.shape[a] for a in ax[:-1]) + (2 * (arr.shape[ax[-1]] - 1),)
    if len(shp) != len(ax) or any(v <= 0 for v in shp):
        return None
    if forward:
        arr, _ = _crop_or_pad(arr, shp, ax)
        return _dfft.r2c(arr, axes=ax, forward=True, inorm=inorm[0], out=out, nthreads=nthreads)
    in_shp = shp[:-1] + (shp[-1] // 2 + 1,)
    arr, padded = _crop_or_pad(arr, in_shp, ax)
    return _dfft.c2r(
        arr,
        axes=ax,
        lastsize=shp[-1],
        forward=False,
        inorm=inorm[1],
        out=out,
        nthreads=nthreads,
        allow_overwriting_input=overwrite_x or copied or padded,
    )


def _store_out(res: np.ndarray, out: np.ndarray | None) -> np.ndarray:
    if out is None:
        return res
    out[...] = res
    return out


def rfft(
    x: npt.ArrayLike,
    n: int | None = None,
    axis: int = -1,
    norm: str | None = None,
    *,
    out: np.ndarray | None = None,
    workers: int | None = 1,
    overwrite_x: bool = False,
) -> np.ndarray:
    """1-D real-to-complex forward FFT with optional pre-allocated *out* buffer."""
    if (
        isinstance(x, np.ndarray)
        and (x.dtype == np.float64 or x.dtype == np.float32)
        and n is None
        and norm is None
        and x.ndim >= 1
        and x.size > 0
        and isinstance(workers, int)
        and workers > 0
    ):
        ax = axis + x.ndim if axis < 0 else axis
        if 0 <= ax < x.ndim:
            return _dfft.r2c(x, axes=(ax,), forward=True, inorm=0, out=out, nthreads=workers)
    nth = _resolve_workers(workers)
    s = None if n is None else (int(n),)
    res = _run_real_fft(x, (axis,), s, norm, out, nth, forward=True)
    if res is not None:
        return res
    return _store_out(sfft.rfft(x, n=n, axis=axis, norm=norm, overwrite_x=overwrite_x, workers=nth), out)


def irfft(
    x: npt.ArrayLike,
    n: int | None = None,
    axis: int = -1,
    norm: str | None = None,
    *,
    out: np.ndarray | None = None,
    workers: int | None = 1,
    overwrite_x: bool = False,
) -> np.ndarray:
    """1-D complex-to-real inverse FFT with optional pre-allocated *out* buffer."""
    if (
        isinstance(x, np.ndarray)
        and (x.dtype == np.complex64 or x.dtype == np.complex128)
        and norm is None
        and x.ndim >= 1
        and x.size > 0
        and isinstance(workers, int)
        and workers > 0
    ):
        ax = axis + x.ndim if axis < 0 else axis
        if 0 <= ax < x.ndim:
            target = 2 * (x.shape[ax] - 1) if n is None else int(n)
            if target > 0 and x.shape[ax] == target // 2 + 1:
                return _dfft.c2r(
                    x, axes=(ax,), lastsize=target, forward=False, inorm=2,
                    out=out, nthreads=workers, allow_overwriting_input=overwrite_x,
                )
    nth = _resolve_workers(workers)
    s = None if n is None else (int(n),)
    res = _run_real_fft(x, (axis,), s, norm, out, nth, forward=False, overwrite_x=overwrite_x)
    if res is not None:
        return res
    return _store_out(sfft.irfft(x, n=n, axis=axis, norm=norm, overwrite_x=overwrite_x, workers=nth), out)


def ifft_unnorm(
    x: np.ndarray,
    axis: int = -1,
    *,
    out: np.ndarray | None = None,
    workers: int = 1,
) -> np.ndarray:
    """Unnormalized 1-D complex inverse FFT (equals ``ifft(x, axis=axis) * x.shape[axis]``)."""
    ax = axis + x.ndim if axis < 0 else axis
    return _dfft.c2c(x, axes=(ax,), forward=False, inorm=0, out=out, nthreads=workers)


class _Ducc0ScipyBackend:
    """``scipy.fft`` uarray backend delegating real FFTs (e.g. ``oaconvolve``) to ``ducc0.fft``."""

    __ua_domain__ = "numpy.scipy.fft"

    def __init__(self, default_nthreads: int = 1) -> None:
        self.default_nthreads = max(1, int(default_nthreads))

    def __ua_function__(self, method: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        name = method.__name__
        if kwargs.get("plan") is not None or name not in ("rfft", "irfft", "rfftn", "irfftn", "rfft2", "irfft2"):
            return NotImplemented
        nth = _resolve_workers(kwargs.get("workers"), default=self.default_nthreads)
        ow = bool(kwargs.get("overwrite_x", False))
        norm = kwargs.get("norm")
        x = args[0]
        if name in ("rfft", "irfft"):
            n = args[1] if len(args) > 1 else kwargs.get("n")
            axis = args[2] if len(args) > 2 else kwargs.get("axis", -1)
            s = None if n is None else (int(n),)
            axes: int | Sequence[int] | None = (axis,)
        else:
            s_arg = args[1] if len(args) > 1 else kwargs.get("s")
            s = (int(s_arg),) if isinstance(s_arg, (int, np.integer)) else s_arg
            axes = args[2] if len(args) > 2 else kwargs.get("axes", (-2, -1) if name.endswith("2") else None)
        res = _run_real_fft(x, axes, s, norm, None, nth, forward=name.startswith("r"), overwrite_x=ow)
        return NotImplemented if res is None else res


_REGISTERED_BACKEND: _Ducc0ScipyBackend | None = None


@contextmanager
def fast_fft_backend(nthreads: int = 1) -> Iterator[None]:
    """Context manager routing ``scipy.fft`` (including ``scipy.signal.oaconvolve``) through ``ducc0``."""
    with sfft.set_backend(_Ducc0ScipyBackend(nthreads)):
        yield


def set_global_fast_fft(nthreads: int = 1) -> None:
    """Register ``ducc0`` on top of ``scipy.fft``'s pocketfft backend."""
    global _REGISTERED_BACKEND
    nth = max(1, int(nthreads))
    if _REGISTERED_BACKEND is not None:
        _REGISTERED_BACKEND.default_nthreads = nth
        return
    _REGISTERED_BACKEND = _Ducc0ScipyBackend(nth)
    sfft.register_backend(_REGISTERED_BACKEND)
