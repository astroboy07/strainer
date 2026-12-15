"""Fast FFT wrappers and SciPy uarray backend powered by ``ducc0.fft`` (AVX-512 pocketfft).

Provides drop-in ``rfft``, ``irfft``, ``fft``, ``ifft`` (plus N-D variants and
``ifft_unnorm``) supporting pre-allocated ``out=`` output buffers and single-thread
defaults inside worker processes, with graceful fallback to ``scipy.fft`` when
``ducc0`` is unavailable.

Registering the ``scipy.fft`` backend via :func:`fast_fft_backend` or
:func:`set_global_fast_fft` also accelerates ``scipy.signal.oaconvolve`` (used in
broadband zero-phase high-pass and whitening filters) via AVX-512 ``ducc0``.
"""
from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import fft as sfft

try:
    import ducc0.fft as _dfft

    HAS_DUCC0 = True
except ImportError:  # pragma: no cover - graceful fallback if ducc0 is absent
    _dfft = None  # type: ignore[assignment]
    HAS_DUCC0 = False

__all__ = [
    "HAS_DUCC0",
    "fast_fft_backend",
    "fft",
    "fftfreq",
    "fftn",
    "ifft",
    "ifft_unnorm",
    "ifftn",
    "irfft",
    "irfftn",
    "next_fast_len",
    "rfft",
    "rfftfreq",
    "rfftn",
    "set_global_fast_fft",
]

rfftfreq = sfft.rfftfreq
fftfreq = sfft.fftfreq


def next_fast_len(target: int, real: bool = False) -> int:
    """Next fast FFT length >= *target*."""
    if HAS_DUCC0 and not real:
        return int(_dfft.good_size(int(target)))
    return int(sfft.next_fast_len(target, real=real))


def _resolve_workers(workers: int | None, default: int = 1) -> int:
    if workers is None:
        return default
    w = int(workers)
    if w > 0:
        return w
    cpus = os.cpu_count() or 1
    return max(1, cpus + 1 + w)


def _to_inorm(norm: str | None, forward: bool) -> int:
    if norm is None or norm == "backward":
        return 0 if forward else 2
    if norm == "ortho":
        return 1
    if norm == "forward":
        return 2 if forward else 0
    raise ValueError(f"Invalid norm value {norm!r}; expected None, 'backward', 'ortho', or 'forward'")


def _as_real(x: npt.ArrayLike) -> np.ndarray | None:
    arr = np.asarray(x)
    if np.iscomplexobj(arr):
        raise TypeError("rfft requires a real-valued input array")
    if arr.dtype == np.float32 or arr.dtype == np.float64:
        return arr
    if arr.dtype == np.float16:
        return arr.astype(np.float32)
    if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
        return arr.astype(np.float64)
    return None  # e.g. float128 / object -> fallback to scipy.fft


def _as_complex(x: npt.ArrayLike) -> np.ndarray | None:
    arr = np.asarray(x)
    if arr.dtype == np.complex64 or arr.dtype == np.complex128:
        return arr
    if arr.dtype == np.float32:
        return arr.astype(np.complex64)
    if arr.dtype == np.float64 or np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
        return arr.astype(np.complex128)
    if arr.dtype == np.float16:
        return arr.astype(np.complex64)
    return None


def _norm_axes(ndim: int, axes: Sequence[int] | None, s: Sequence[int] | None) -> tuple[int, ...] | None:
    if axes is None:
        if s is None:
            return tuple(range(ndim))
        return tuple(range(ndim - len(s), ndim))
    out = tuple(int(ax) + ndim if int(ax) < 0 else int(ax) for ax in axes)
    if any(ax < 0 or ax >= ndim for ax in out):
        return None
    if len(set(out)) != len(out):
        return None  # repeated axes -> let scipy.fft handle
    return out


def _crop_or_pad(arr: np.ndarray, shape: Sequence[int], axes: tuple[int, ...]) -> np.ndarray:
    need_slice = False
    need_pad = False
    for ax, sz in zip(axes, shape):
        cur = arr.shape[ax]
        if sz < cur:
            need_slice = True
        elif sz > cur:
            need_pad = True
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
    return arr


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
    nth = _resolve_workers(workers)
    if HAS_DUCC0:
        arr = _as_real(x)
        if arr is not None and arr.ndim >= 1:
            ax = axis + arr.ndim if axis < 0 else axis
            target = arr.shape[ax] if n is None else int(n)
            if target > 0 and arr.size > 0:
                if target != arr.shape[ax]:
                    arr = _crop_or_pad(arr, (target,), (ax,))
                return _dfft.r2c(arr, axes=(ax,), forward=True, inorm=_to_inorm(norm, True), out=out, nthreads=nth)
    res = sfft.rfft(x, n=n, axis=axis, norm=norm, overwrite_x=overwrite_x, workers=nth)
    if out is not None:
        out[...] = res
        return out
    return res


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
    nth = _resolve_workers(workers)
    if HAS_DUCC0:
        raw = np.asarray(x)
        was_copied = not (raw.dtype == np.complex64 or raw.dtype == np.complex128)
        arr = _as_complex(raw)
        if arr is not None and arr.ndim >= 1:
            ax = axis + arr.ndim if axis < 0 else axis
            target = 2 * (arr.shape[ax] - 1) if n is None else int(n)
            if target > 0 and arr.size > 0:
                want_in = target // 2 + 1
                allow_ow = overwrite_x or was_copied
                if arr.shape[ax] != want_in:
                    need_pad = want_in > arr.shape[ax]
                    arr = _crop_or_pad(arr, (want_in,), (ax,))
                    allow_ow = allow_ow or need_pad
                return _dfft.c2r(
                    arr,
                    axes=(ax,),
                    lastsize=target,
                    forward=False,
                    inorm=_to_inorm(norm, False),
                    out=out,
                    nthreads=nth,
                    allow_overwriting_input=allow_ow,
                )
    res = sfft.irfft(x, n=n, axis=axis, norm=norm, overwrite_x=overwrite_x, workers=nth)
    if out is not None:
        out[...] = res
        return out
    return res


def fft(
    x: npt.ArrayLike,
    n: int | None = None,
    axis: int = -1,
    norm: str | None = None,
    *,
    out: np.ndarray | None = None,
    workers: int | None = 1,
    overwrite_x: bool = False,
) -> np.ndarray:
    """1-D complex forward FFT with optional pre-allocated *out* buffer."""
    nth = _resolve_workers(workers)
    if HAS_DUCC0:
        arr = _as_complex(x)
        if arr is not None and arr.ndim >= 1:
            ax = axis + arr.ndim if axis < 0 else axis
            target = arr.shape[ax] if n is None else int(n)
            if target > 0 and arr.size > 0:
                if target != arr.shape[ax]:
                    arr = _crop_or_pad(arr, (target,), (ax,))
                return _dfft.c2c(arr, axes=(ax,), forward=True, inorm=_to_inorm(norm, True), out=out, nthreads=nth)
    res = sfft.fft(x, n=n, axis=axis, norm=norm, overwrite_x=overwrite_x, workers=nth)
    if out is not None:
        out[...] = res
        return out
    return res


def ifft(
    x: npt.ArrayLike,
    n: int | None = None,
    axis: int = -1,
    norm: str | None = None,
    *,
    out: np.ndarray | None = None,
    workers: int | None = 1,
    overwrite_x: bool = False,
) -> np.ndarray:
    """1-D complex inverse FFT with optional pre-allocated *out* buffer."""
    nth = _resolve_workers(workers)
    if HAS_DUCC0:
        arr = _as_complex(x)
        if arr is not None and arr.ndim >= 1:
            ax = axis + arr.ndim if axis < 0 else axis
            target = arr.shape[ax] if n is None else int(n)
            if target > 0 and arr.size > 0:
                if target != arr.shape[ax]:
                    arr = _crop_or_pad(arr, (target,), (ax,))
                return _dfft.c2c(arr, axes=(ax,), forward=False, inorm=_to_inorm(norm, False), out=out, nthreads=nth)
    res = sfft.ifft(x, n=n, axis=axis, norm=norm, overwrite_x=overwrite_x, workers=nth)
    if out is not None:
        out[...] = res
        return out
    return res


def ifft_unnorm(
    x: np.ndarray,
    axis: int = -1,
    *,
    out: np.ndarray | None = None,
    workers: int = 1,
) -> np.ndarray:
    """Unnormalized 1-D complex inverse FFT (equals ``ifft(x, axis=axis) * x.shape[axis]``)."""
    if HAS_DUCC0:
        ax = axis + x.ndim if axis < 0 else axis
        return _dfft.c2c(x, axes=(ax,), forward=False, inorm=0, out=out, nthreads=workers)
    res = sfft.ifft(x, axis=axis, norm="forward", workers=workers)
    if out is not None:
        out[...] = res
        return out
    return res


def rfftn(
    x: npt.ArrayLike,
    s: Sequence[int] | None = None,
    axes: Sequence[int] | None = None,
    norm: str | None = None,
    *,
    out: np.ndarray | None = None,
    workers: int | None = 1,
    overwrite_x: bool = False,
) -> np.ndarray:
    """N-D real-to-complex forward FFT."""
    nth = _resolve_workers(workers)
    if HAS_DUCC0:
        arr = _as_real(x)
        if arr is not None and arr.ndim >= 1:
            ax = _norm_axes(arr.ndim, axes, s)
            if ax is not None and len(ax) > 0:
                shp = tuple(arr.shape[a] for a in ax) if s is None else tuple(int(v) for v in s)
                if len(shp) == len(ax) and all(v > 0 for v in shp) and arr.size > 0:
                    arr = _crop_or_pad(arr, shp, ax)
                    return _dfft.r2c(arr, axes=ax, forward=True, inorm=_to_inorm(norm, True), out=out, nthreads=nth)
    res = sfft.rfftn(x, s=s, axes=axes, norm=norm, overwrite_x=overwrite_x, workers=nth)
    if out is not None:
        out[...] = res
        return out
    return res


def irfftn(
    x: npt.ArrayLike,
    s: Sequence[int] | None = None,
    axes: Sequence[int] | None = None,
    norm: str | None = None,
    *,
    out: np.ndarray | None = None,
    workers: int | None = 1,
    overwrite_x: bool = False,
) -> np.ndarray:
    """N-D complex-to-real inverse FFT."""
    nth = _resolve_workers(workers)
    if HAS_DUCC0:
        raw = np.asarray(x)
        was_copied = not (raw.dtype == np.complex64 or raw.dtype == np.complex128)
        arr = _as_complex(raw)
        if arr is not None and arr.ndim >= 1:
            ax = _norm_axes(arr.ndim, axes, s)
            if ax is not None and len(ax) > 0:
                if s is None:
                    shp = tuple(arr.shape[a] for a in ax[:-1]) + (2 * (arr.shape[ax[-1]] - 1),)
                else:
                    shp = tuple(int(v) for v in s)
                if len(shp) == len(ax) and all(v > 0 for v in shp) and arr.size > 0:
                    in_shp = shp[:-1] + (shp[-1] // 2 + 1,)
                    need_pad = any(w > arr.shape[a] for a, w in zip(ax, in_shp))
                    arr = _crop_or_pad(arr, in_shp, ax)
                    return _dfft.c2r(
                        arr,
                        axes=ax,
                        lastsize=shp[-1],
                        forward=False,
                        inorm=_to_inorm(norm, False),
                        out=out,
                        nthreads=nth,
                        allow_overwriting_input=overwrite_x or was_copied or need_pad,
                    )
    res = sfft.irfftn(x, s=s, axes=axes, norm=norm, overwrite_x=overwrite_x, workers=nth)
    if out is not None:
        out[...] = res
        return out
    return res


def fftn(
    x: npt.ArrayLike,
    s: Sequence[int] | None = None,
    axes: Sequence[int] | None = None,
    norm: str | None = None,
    *,
    out: np.ndarray | None = None,
    workers: int | None = 1,
    overwrite_x: bool = False,
) -> np.ndarray:
    """N-D complex forward FFT."""
    nth = _resolve_workers(workers)
    if HAS_DUCC0:
        arr = _as_complex(x)
        if arr is not None and arr.ndim >= 1:
            ax = _norm_axes(arr.ndim, axes, s)
            if ax is not None and len(ax) > 0:
                shp = tuple(arr.shape[a] for a in ax) if s is None else tuple(int(v) for v in s)
                if len(shp) == len(ax) and all(v > 0 for v in shp) and arr.size > 0:
                    arr = _crop_or_pad(arr, shp, ax)
                    return _dfft.c2c(arr, axes=ax, forward=True, inorm=_to_inorm(norm, True), out=out, nthreads=nth)
    res = sfft.fftn(x, s=s, axes=axes, norm=norm, overwrite_x=overwrite_x, workers=nth)
    if out is not None:
        out[...] = res
        return out
    return res


def ifftn(
    x: npt.ArrayLike,
    s: Sequence[int] | None = None,
    axes: Sequence[int] | None = None,
    norm: str | None = None,
    *,
    out: np.ndarray | None = None,
    workers: int | None = 1,
    overwrite_x: bool = False,
) -> np.ndarray:
    """N-D complex inverse FFT."""
    nth = _resolve_workers(workers)
    if HAS_DUCC0:
        arr = _as_complex(x)
        if arr is not None and arr.ndim >= 1:
            ax = _norm_axes(arr.ndim, axes, s)
            if ax is not None and len(ax) > 0:
                shp = tuple(arr.shape[a] for a in ax) if s is None else tuple(int(v) for v in s)
                if len(shp) == len(ax) and all(v > 0 for v in shp) and arr.size > 0:
                    arr = _crop_or_pad(arr, shp, ax)
                    return _dfft.c2c(arr, axes=ax, forward=False, inorm=_to_inorm(norm, False), out=out, nthreads=nth)
    res = sfft.ifftn(x, s=s, axes=axes, norm=norm, overwrite_x=overwrite_x, workers=nth)
    if out is not None:
        out[...] = res
        return out
    return res


class _Ducc0ScipyBackend:
    """``scipy.fft`` uarray backend delegating standard FFTs to ``ducc0.fft``."""

    __ua_domain__ = "numpy.scipy.fft"

    def __init__(self, default_nthreads: int = 1) -> None:
        self.default_nthreads = max(1, int(default_nthreads))

    def __ua_function__(self, method: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if not HAS_DUCC0 or kwargs.get("plan") is not None:
            return NotImplemented
        name = method.__name__
        w = kwargs.get("workers")
        nth = _resolve_workers(w, default=self.default_nthreads)
        ow = bool(kwargs.get("overwrite_x", False))
        norm = kwargs.get("norm")
        try:
            inorm_f = _to_inorm(norm, True)
            inorm_b = _to_inorm(norm, False)
        except ValueError:
            return NotImplemented

        if name in ("rfft", "irfft", "fft", "ifft"):
            x = args[0]
            n = args[1] if len(args) > 1 else kwargs.get("n")
            axis = args[2] if len(args) > 2 else kwargs.get("axis", -1)
            if name == "rfft":
                arr = _as_real(x)
                if arr is None or arr.ndim < 1 or arr.size == 0:
                    return NotImplemented
                ax = axis + arr.ndim if axis < 0 else axis
                if ax < 0 or ax >= arr.ndim:
                    return NotImplemented
                target = arr.shape[ax] if n is None else int(n)
                if target <= 0:
                    return NotImplemented
                if target != arr.shape[ax]:
                    arr = _crop_or_pad(arr, (target,), (ax,))
                return _dfft.r2c(arr, axes=(ax,), forward=True, inorm=inorm_f, nthreads=nth)
            if name == "irfft":
                raw = np.asarray(x)
                was_copied = not (raw.dtype == np.complex64 or raw.dtype == np.complex128)
                arr = _as_complex(raw)
                if arr is None or arr.ndim < 1 or arr.size == 0:
                    return NotImplemented
                ax = axis + arr.ndim if axis < 0 else axis
                if ax < 0 or ax >= arr.ndim:
                    return NotImplemented
                target = 2 * (arr.shape[ax] - 1) if n is None else int(n)
                if target <= 0:
                    return NotImplemented
                want_in = target // 2 + 1
                need_pad = want_in > arr.shape[ax]
                if arr.shape[ax] != want_in:
                    arr = _crop_or_pad(arr, (want_in,), (ax,))
                return _dfft.c2r(
                    arr,
                    axes=(ax,),
                    lastsize=target,
                    forward=False,
                    inorm=inorm_b,
                    nthreads=nth,
                    allow_overwriting_input=ow or was_copied or need_pad,
                )
            arr = _as_complex(x)
            if arr is None or arr.ndim < 1 or arr.size == 0:
                return NotImplemented
            ax = axis + arr.ndim if axis < 0 else axis
            if ax < 0 or ax >= arr.ndim:
                return NotImplemented
            target = arr.shape[ax] if n is None else int(n)
            if target <= 0:
                return NotImplemented
            if target != arr.shape[ax]:
                arr = _crop_or_pad(arr, (target,), (ax,))
            fwd = name == "fft"
            return _dfft.c2c(arr, axes=(ax,), forward=fwd, inorm=(inorm_f if fwd else inorm_b), nthreads=nth)

        if name in ("rfftn", "irfftn", "fftn", "ifftn", "rfft2", "irfft2", "fft2", "ifft2"):
            x = args[0]
            s = args[1] if len(args) > 1 else kwargs.get("s")
            default_axes = (-2, -1) if name.endswith("2") else None
            axes = args[2] if len(args) > 2 else kwargs.get("axes", default_axes)
            if name in ("rfftn", "rfft2"):
                arr = _as_real(x)
                if arr is None or arr.ndim < 1 or arr.size == 0:
                    return NotImplemented
                ax = _norm_axes(arr.ndim, axes, s)
                if ax is None or len(ax) == 0:
                    return NotImplemented
                shp = tuple(arr.shape[a] for a in ax) if s is None else tuple(int(v) for v in s)
                if len(shp) != len(ax) or any(v <= 0 for v in shp):
                    return NotImplemented
                arr = _crop_or_pad(arr, shp, ax)
                return _dfft.r2c(arr, axes=ax, forward=True, inorm=inorm_f, nthreads=nth)
            if name in ("irfftn", "irfft2"):
                raw = np.asarray(x)
                was_copied = not (raw.dtype == np.complex64 or raw.dtype == np.complex128)
                arr = _as_complex(raw)
                if arr is None or arr.ndim < 1 or arr.size == 0:
                    return NotImplemented
                ax = _norm_axes(arr.ndim, axes, s)
                if ax is None or len(ax) == 0:
                    return NotImplemented
                if s is None:
                    shp = tuple(arr.shape[a] for a in ax[:-1]) + (2 * (arr.shape[ax[-1]] - 1),)
                else:
                    shp = tuple(int(v) for v in s)
                if len(shp) != len(ax) or any(v <= 0 for v in shp):
                    return NotImplemented
                in_shp = shp[:-1] + (shp[-1] // 2 + 1,)
                need_pad = any(w > arr.shape[a] for a, w in zip(ax, in_shp))
                arr = _crop_or_pad(arr, in_shp, ax)
                return _dfft.c2r(
                    arr,
                    axes=ax,
                    lastsize=shp[-1],
                    forward=False,
                    inorm=inorm_b,
                    nthreads=nth,
                    allow_overwriting_input=ow or was_copied or need_pad,
                )
            arr = _as_complex(x)
            if arr is None or arr.ndim < 1 or arr.size == 0:
                return NotImplemented
            ax = _norm_axes(arr.ndim, axes, s)
            if ax is None or len(ax) == 0:
                return NotImplemented
            shp = tuple(arr.shape[a] for a in ax) if s is None else tuple(int(v) for v in s)
            if len(shp) != len(ax) or any(v <= 0 for v in shp):
                return NotImplemented
            arr = _crop_or_pad(arr, shp, ax)
            fwd = name in ("fftn", "fft2")
            return _dfft.c2c(arr, axes=ax, forward=fwd, inorm=(inorm_f if fwd else inorm_b), nthreads=nth)

        return NotImplemented


@contextmanager
def fast_fft_backend(nthreads: int = 1) -> Iterator[None]:
    """Context manager routing ``scipy.fft`` (including ``scipy.signal.oaconvolve``) through ``ducc0``."""
    if not HAS_DUCC0:
        yield
        return
    with sfft.set_backend(_Ducc0ScipyBackend(nthreads)):
        yield


_REGISTERED_BACKEND: _Ducc0ScipyBackend | None = None


def set_global_fast_fft(nthreads: int = 1) -> None:
    """Register ``ducc0`` on top of ``scipy.fft``'s pocketfft backend (falls back to pocketfft when needed)."""
    global _REGISTERED_BACKEND
    if not HAS_DUCC0:
        return
    if _REGISTERED_BACKEND is not None:
        _REGISTERED_BACKEND.default_nthreads = max(1, int(nthreads))
        return
    _REGISTERED_BACKEND = _Ducc0ScipyBackend(nthreads)
    sfft.register_backend(_REGISTERED_BACKEND)
