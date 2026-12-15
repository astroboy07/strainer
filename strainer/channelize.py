"""FFT channelizer: 4 kHz strain to one real, heterodyned series per band at
exactly 2B (ISSUES.md C1, C2, C3, C7, C8).

For each band ``[fmin, fmin + B]`` the output is sampled on the global grid
``t_n = t0 + n/(2B)`` and follows the Makefakedata_v5 convention that
rustyprune and pyloki read::

    y(t_n) = 2 Re[ z(t_n) exp(-2 pi i fmin (t_n - t0)) ]

where ``z`` is the positive-frequency band-pass of the input. A strain term
``A cos(2 pi f t + phi)`` in the band appears as
``A cos(2 pi (f - fmin)(t - t0) + phi + 2 pi f t0)``: same amplitude, one
global phase epoch t0, no per-file restart.

Method (overlap-save fast convolution)
--------------------------------------
* Kernel: a zero-phase complex band-pass ``h(t) = w(t) h_ideal(t)`` of length
  L, with ``w`` a continuous Kaiser window. Its response is
  ``H(f) = C(f - a0) - C(f - b0)``, with C the running integral of the
  Kaiser transform (closed form, integrated numerically to ~1e-15). Beta is
  tuned for 120 dB (|H| <= 1e-6 out of band).
* Blocks of ``T = hop + L`` seconds start at ``s_b = t0 + b hop - L/2``, so the
  block grid is anchored to the epoch. Each block is FFTed once for all
  bands. Per band: take the bins around the band, multiply by H, fold the
  bins outside [fmin, fmax] onto the band exactly as sampling at 2B aliases
  them, inverse-FFT onto the 2B grid (``M = 2 B T`` points), apply the
  global phase ``exp(-2 pi i fmin (s_b - t0))`` (computed exactly with
  fractions), take 2 Re and keep the central ``hop`` seconds.
* Every output sample comes from exactly one block, so the result is
  bit-identical however the time range is split into calls.

Constraints (checked): fmin and B are multiples of 1/1800 Hz, hop and L/2 are
multiples of 900 s, t0 is an integer GPS second. Then ``fmin T`` and ``2 B T``
are integers and every block starts on both grids.

Band edges (``edge``): a real series at exactly 2B has no room for a
transition band. ``"inside"`` (default) puts the transition inside the band:
|H| <= 1e-6 everywhere outside [fmin, fmax] (nothing aliases in) and the
response is flat to 1e-6 on ``[fmin + g, fmax - g]``, ``g = 2 v_s / L``
(2.18 mHz for L = 3600 s). ``"center"`` and ``"outside"`` are kept for
comparison only; both let content near the edges alias in.

Measured (``docs/cleaning_report.md``): in-band gain flat to 7e-7 beyond
2.2 mHz from the edges; aliasing below -123.6 dB from anywhere outside the
band (-260 dB for the 7.93 Hz line); phase error < 1e-9 rad; MFDv5 frames
reproduced to 2e-6 relative rms with t0 = tstart.
"""
from __future__ import annotations

import functools
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numba
import numpy as np
import numpy.typing as npt
from scipy import special

from . import _fft
from .config import FREQ_GRID_DEN, to_grid

__all__ = [
    "GRID_SECONDS",
    "BandDesign",
    "FFTChannelizer",
    "Reader",
    "channelize_block",
    "design_band",
    "kaiser_cum",
    "kaiser_ft",
    "optimal_beta",
    "transition_halfwidth",
    "warmup_channelizer",
]

#: hop and L/2 must be multiples of this (1/(2B) = 900/k s for B = k/1800 Hz).
GRID_SECONDS = FREQ_GRID_DEN // 2

_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)

#: Exact 0-ULP lookup table for ``exp(-2 pi i (r / 1800))``, ``r = 0..1799``.
_PHASOR_LUT: npt.NDArray[np.complex128] = np.array(
    [
        complex(
            float(np.cos(-2.0 * np.pi * float(Fraction(r, FREQ_GRID_DEN)))),
            float(np.sin(-2.0 * np.pi * float(Fraction(r, FREQ_GRID_DEN)))),
        )
        for r in range(FREQ_GRID_DEN)
    ],
    dtype=np.complex128,
)

Reader = Callable[[int, int], npt.NDArray[np.float64]]
"""``reader(gps_start, n)``: n input samples from integer GPS *gps_start*,
zero where there are no data (see :class:`conditioning.ConditionedStrain`)."""


# ---------------------------------------------------------------------------
# Compiled Numba kernels (fused spectrum slice, gain, cyclic fold & heterodyne)
# ---------------------------------------------------------------------------
@numba.njit(nogil=True, cache=True)
def _fold_bands_tile_kernel(
    X: npt.NDArray[np.complex128],
    lo_arr: npt.NDArray[np.int64],
    shape_row: npt.NDArray[np.int64],
    base_gain: npt.NDArray[np.float64],
    flat_gains: npt.NDArray[np.float64],
    fold_idx: npt.NDArray[np.int64],
    kfold: int,
    M: int,
    r0: int,
    n_rows: int,
    Y_tile: npt.NDArray[np.complex128],
) -> None:
    """Fold *n_rows* bands (rows ``r0 .. r0 + n_rows - 1``) of one bandwidth *B* into *Y_tile*.

    For ``0 <= kfold`` and ``K <= M + 1`` (all ``fold_frac <= 0.5`` configurations), uses
    two unit-stride contiguous SIMD loops + at most one wrap-around endpoint accumulate,
    preserving the exact IEEE-754 addition order of ``np.bincount`` with zero indirect
    index writes and zero preliminary zero-fill when ``K >= M``.
    """
    K = base_gain.shape[0]
    fast_cyclic = (kfold >= 0) and (K <= M + 1) and (kfold <= M)

    for t in range(n_rows):
        idx = r0 + t
        lo = lo_arr[idx]
        sr = shape_row[idx]

        if fast_cyclic:
            if kfold == 0:
                for j in range(K):
                    g = base_gain[j] if sr < 0 else flat_gains[sr, j]
                    Y_tile[t, j] = X[lo + j] * g
                for m in range(K, M):
                    Y_tile[t, m] = 0.0 + 0.0j
            elif K <= M:
                tail_start = M - kfold
                for j in range(kfold):
                    g = base_gain[j] if sr < 0 else flat_gains[sr, j]
                    Y_tile[t, tail_start + j] = X[lo + j] * g
                pos_end = K - kfold
                for m in range(pos_end):
                    j = m + kfold
                    g = base_gain[j] if sr < 0 else flat_gains[sr, j]
                    Y_tile[t, m] = X[lo + j] * g
                for m in range(pos_end, tail_start):
                    Y_tile[t, m] = 0.0 + 0.0j
            else:
                # K == M + 1 (standard fold_frac == 0.5 with even BT): covers all M bins + 1 endpoint wrap
                tail_start = M - kfold
                for j in range(kfold):
                    g = base_gain[j] if sr < 0 else flat_gains[sr, j]
                    Y_tile[t, tail_start + j] = X[lo + j] * g
                for m in range(tail_start):
                    j = m + kfold
                    g = base_gain[j] if sr < 0 else flat_gains[sr, j]
                    Y_tile[t, m] = X[lo + j] * g
                g_last = base_gain[M] if sr < 0 else flat_gains[sr, M]
                Y_tile[t, tail_start] = Y_tile[t, tail_start] + X[lo + M] * g_last
        else:
            for m in range(M):
                Y_tile[t, m] = 0.0 + 0.0j
            for j in range(K):
                g = base_gain[j] if sr < 0 else flat_gains[sr, j]
                fm = fold_idx[j]
                Y_tile[t, fm] = Y_tile[t, fm] + X[lo + j] * g


@numba.njit(nogil=True, cache=True)
def _extract_hop_phasor_kernel(
    Y_tile: npt.NDArray[np.complex128],
    fmin_rem: npt.NDArray[np.int64],
    dt_rem: int,
    phasor_lut: npt.NDArray[np.complex128],
    n_lo: int,
    sph: int,
    r0: int,
    n_rows: int,
    out_2d: npt.NDArray[np.float64],
) -> None:
    """Apply exact global-epoch heterodyne phasor and extract central ``hop`` real samples ``2 Re[ph * z]``."""
    den = phasor_lut.shape[0]
    for t in range(n_rows):
        rem = (fmin_rem[r0 + t] * dt_rem) % den
        ph = phasor_lut[rem]
        pr = ph.real
        pi = ph.imag
        dst_r = r0 + t
        for k in range(sph):
            z = Y_tile[t, n_lo + k]
            out_2d[dst_r, k] = 2.0 * (z.real * pr - z.imag * pi)


@numba.njit(nogil=True, cache=True)
def _fold_single_band_kernel(
    X: npt.NDArray[np.complex128],
    lo: int,
    gain: npt.NDArray[np.float64],
    fold_idx: npt.NDArray[np.int64],
    kfold: int,
    M: int,
    ph: complex,
    Y_out: npt.NDArray[np.complex128],
) -> None:
    K = gain.shape[0]
    if kfold >= 0 and K == M + 1 and kfold <= M:
        tail_start = M - kfold
        for j in range(kfold):
            Y_out[tail_start + j] = (X[lo + j] * gain[j]) * ph
        for m in range(tail_start):
            j = m + kfold
            Y_out[m] = (X[lo + j] * gain[j]) * ph
        Y_out[tail_start] = Y_out[tail_start] + (X[lo + M] * gain[M]) * ph
    else:
        for m in range(M):
            Y_out[m] = 0.0 + 0.0j
        for j in range(K):
            fm = fold_idx[j]
            Y_out[fm] = Y_out[fm] + (X[lo + j] * gain[j]) * ph


def warmup_channelizer() -> None:
    """Pre-compile and disk-cache all Numba kernels in :mod:`strainer.channelize`."""
    X = np.ones(64, dtype=np.complex128)
    lo_arr = np.array([4], dtype=np.int64)
    sr = np.array([-1], dtype=np.int64)
    bg = np.ones(17, dtype=np.float64)
    fg = np.ones((1, 17), dtype=np.float64)
    fi = np.mod(np.arange(-4, 13), 16).astype(np.int64)
    Y_tile = np.empty((1, 16), dtype=np.complex128)
    _fold_bands_tile_kernel(X, lo_arr, sr, bg, fg, fi, 4, 16, 0, 1, Y_tile)
    f_rem = np.array([0], dtype=np.int64)
    out_2d = np.empty((1, 8), dtype=np.float64)
    _extract_hop_phasor_kernel(Y_tile, f_rem, 0, _PHASOR_LUT, 4, 8, 0, 1, out_2d)
    Y_1d = np.empty(16, dtype=np.complex128)
    _fold_single_band_kernel(X, 4, bg, fi, 4, 16, 1.0 + 0.0j, Y_1d)


# ---------------------------------------------------------------------------
# Kaiser window in continuous time
# ---------------------------------------------------------------------------
def kaiser_beta(atten_db: float) -> float:
    """Kaiser's empirical beta for a stopband attenuation of *atten_db*."""
    a = float(atten_db)
    if a > 50:
        return 0.1102 * (a - 8.7)
    if a >= 21:
        return 0.5842 * (a - 21) ** 0.4 + 0.07886 * (a - 21)
    return 0.0


def kaiser_ft(v: npt.ArrayLike, beta: float) -> npt.NDArray[np.float64]:
    """Fourier transform of the continuous Kaiser window (``w(0) = 1``), with ``v = L f``."""
    v = np.asarray(v, dtype=np.float64)
    q = beta * beta - (np.pi * v) ** 2
    out = np.empty_like(q)
    pos, neg = q > 1e-8, q < -1e-8
    mid = ~(pos | neg)
    z = np.sqrt(q[pos])
    out[pos] = 0.5 * (np.exp(z - beta) - np.exp(-z - beta)) / z / special.i0e(beta)
    zn = np.sqrt(-q[neg])
    out[neg] = np.sin(zn) / zn * np.exp(-beta) / special.i0e(beta)
    out[mid] = (1.0 + q[mid] / 6.0) * np.exp(-beta) / special.i0e(beta)
    return out


def kaiser_cum(v: npt.ArrayLike, beta: float) -> npt.NDArray[np.float64]:
    """Running integral ``C(v)`` of :func:`kaiser_ft`: 0 at -inf, 1/2 at 0, 1 at +inf."""
    v = np.asarray(v, dtype=np.float64)
    shape = v.shape
    vv = np.atleast_1d(v).ravel()
    av = np.abs(vv)
    order = np.argsort(av)
    pts = av[order]
    knots = np.union1d([0.0], np.union1d(np.arange(0.0, float(pts[-1]), 0.25), pts))
    a, b = knots[:-1], knots[1:]
    half, mid = 0.5 * (b - a), 0.5 * (b + a)
    nodes = mid[:, None] + half[:, None] * _GL_X[None, :]
    seg = (kaiser_ft(nodes, beta) * _GL_W[None, :]).sum(axis=1) * half
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.empty_like(av)
    s[order] = cum[np.searchsorted(knots, pts)]
    return (0.5 + np.sign(vv) * s).reshape(shape)


@functools.lru_cache(maxsize=None)
def transition_halfwidth(beta: float, atten_db: float) -> float:
    """Smallest ``v_s`` (units of 1/L) with ``|C(-v)| <= 10^(-A/20)`` for all ``v >= v_s``."""
    delta = 10.0 ** (-atten_db / 20.0)
    v = np.arange(0.0, 60.0 + beta, 1e-3)
    tail = np.abs(kaiser_cum(-v, beta))
    sup = np.maximum.accumulate(tail[::-1])[::-1]
    ok = np.flatnonzero(sup <= delta)
    if ok.size == 0:
        raise ValueError("attenuation not reached; increase beta")
    return float(v[ok[0]])


@functools.lru_cache(maxsize=None)
def optimal_beta(atten_db: float) -> float:
    """Kaiser beta with the narrowest transition at *atten_db* (12.3053 for 120 dB)."""
    kb = kaiser_beta(atten_db)
    best = (np.inf, kb)
    for b in np.arange(kb - 0.3, kb + 1.0, 0.01):
        try:
            v = transition_halfwidth(float(b), atten_db)
        except ValueError:
            continue
        if v < best[0]:
            best = (v, float(b))
    return round(best[1], 4)


# ---------------------------------------------------------------------------
# Per-band filter design
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BandDesign:
    """Response of one bandwidth's kernel on the block FFT grid.

    ``gain[i]`` is H at ``(kmin + i)/T`` Hz from fmin, times 1/N (amplitude
    preserving).
    """

    bandwidth: Fraction
    T: int
    L: int
    beta: float
    a0: float  # ideal edges relative to fmin (Hz)
    b0: float
    kmin: int
    M: int  # output points per block, 2 B T
    gain: npt.NDArray[np.float64] = field(repr=False)
    fold_index: npt.NDArray[np.int64] = field(repr=False)


def design_band(
    bandwidth: Fraction,
    T: int,
    L: int,
    atten_db: float = 120.0,
    edge: str = "inside",
    fold_frac: float = 0.5,
    fs_in: int = 4096,
) -> BandDesign:
    """Kernel response for a band of width *bandwidth* (exact, Hz)."""
    B = float(bandwidth)
    beta = optimal_beta(float(atten_db))
    half = transition_halfwidth(beta, float(atten_db)) / L
    if edge == "inside":
        a0, b0 = half, B - half
    elif edge == "center":
        a0, b0 = 0.0, B
    elif edge == "outside":
        a0, b0 = -half, B + half
    else:
        raise ValueError(f"edge must be inside, center or outside, not {edge!r}")
    if b0 - a0 <= 2 * half:
        raise ValueError(
            f"band {B} Hz is too narrow for a {L} s kernel: its transitions ({2 * half:.4g} Hz each) "
            "overlap; use a longer kernel"
        )
    BT = bandwidth * T
    if BT.denominator != 1:
        raise ValueError("B * T must be an integer")
    BT_i = int(BT)
    kfold = int(np.floor(fold_frac * BT_i))
    k = np.arange(-kfold, BT_i + kfold + 1)
    f = k / T
    H = kaiser_cum(L * (f - a0), beta) - kaiser_cum(L * (f - b0), beta)
    M = 2 * BT_i
    return BandDesign(
        bandwidth=bandwidth,
        T=T,
        L=L,
        beta=beta,
        a0=a0,
        b0=b0,
        kmin=-kfold,
        M=M,
        gain=np.ascontiguousarray(H / (T * fs_in), dtype=np.float64),
        fold_index=np.ascontiguousarray(np.mod(k, M), dtype=np.int64),
    )


class _BandwidthGroupPlan:
    """Precomputed compact tables and PID-local output buffer for all bands sharing bandwidth *B*."""

    __slots__ = (
        "B",
        "band_indices",
        "n_bands",
        "M",
        "kfold",
        "n_lo",
        "sph",
        "tile_rows",
        "lo_arr",
        "fmin_rem",
        "shape_row",
        "base_gain",
        "flat_gains",
        "fold_index",
        "_out_pid",
        "_out_buf",
    )

    def __init__(
        self,
        B: Fraction,
        band_indices: tuple[int, ...],
        M: int,
        kfold: int,
        n_lo: int,
        sph: int,
        lo_arr: npt.NDArray[np.int64],
        fmin_rem: npt.NDArray[np.int64],
        shape_row: npt.NDArray[np.int64],
        base_gain: npt.NDArray[np.float64],
        flat_gains: npt.NDArray[np.float64],
        fold_index: npt.NDArray[np.int64],
    ) -> None:
        self.B = B
        self.band_indices = band_indices
        self.n_bands = len(band_indices)
        self.M = M
        self.kfold = kfold
        self.n_lo = n_lo
        self.sph = sph
        # Keep L2/L3-resident complex128 tile <= ~2 MB per worker for maximum 4-socket cache locality
        max_tile = max(16, (2 * 1024 * 1024) // max(1, M * 16))
        self.tile_rows = min(self.n_bands, max_tile)
        self.lo_arr = lo_arr
        self.fmin_rem = fmin_rem
        self.shape_row = shape_row
        self.base_gain = base_gain
        self.flat_gains = flat_gains
        self.fold_index = fold_index
        self._out_pid: int = -1
        self._out_buf: npt.NDArray[np.float64] | None = None

    def get_out_buf(self) -> npt.NDArray[np.float64]:
        pid = os.getpid()
        if self._out_buf is None or self._out_pid != pid:
            self._out_buf = np.empty((self.n_bands, self.sph), dtype=np.float64)
            self._out_pid = pid
        return self._out_buf


class _GroupedChannelizerPlan:
    """Compiled grouped plan across unique bandwidths *B* for :meth:`FFTChannelizer.channelize_grouped`."""

    __slots__ = ("groups", "_tile_pid", "_tile_bufs")

    def __init__(self, groups: dict[Fraction, _BandwidthGroupPlan]) -> None:
        self.groups = groups
        self._tile_pid: int = -1
        self._tile_bufs: dict[tuple[int, int], npt.NDArray[np.complex128]] = {}

    def get_tile_buf(self, rows: int, M: int) -> npt.NDArray[np.complex128]:
        pid = os.getpid()
        if self._tile_pid != pid:
            self._tile_bufs = {}
            self._tile_pid = pid
        key = (rows, M)
        buf = self._tile_bufs.get(key)
        if buf is None:
            buf = np.empty(key, dtype=np.complex128)
            self._tile_bufs[key] = buf
        return buf


# ---------------------------------------------------------------------------
# Channelizer
# ---------------------------------------------------------------------------
class FFTChannelizer:
    """Overlap-save FFT channelizer serving many bands from one FFT per block.

    Parameters
    ----------
    bands
        ``(fmin, band)`` pairs in Hz, on the 1/1800 Hz grid.
    t0
        Global epoch (integer GPS): output grid origin and heterodyne
        reference. Use the same t0 for every detector and band.
    L
        Kernel length (s), a multiple of 1800. Guard ``7.84 / L`` Hz at 120 dB.
    hop
        Output seconds per block, a multiple of 900. Block length ``T = hop + L``.
    atten_db, edge
        Stopband attenuation and transition placement (module docstring).
    fs_in
        Input sample rate (Hz).
    """

    def __init__(
        self,
        bands: Sequence[tuple[float | Fraction, float | Fraction]],
        t0: int,
        L: int = 3600,
        hop: int = 3600,
        atten_db: float = 120.0,
        edge: str = "inside",
        fs_in: int = 4096,
        fold_frac: float = 0.5,
        workers: int = 1,
    ) -> None:
        if int(t0) != t0:
            raise ValueError("t0 must be an integer GPS second")
        if L <= 0 or L % (2 * GRID_SECONDS):
            raise ValueError(f"L = {L} s must be a positive multiple of {2 * GRID_SECONDS} s")
        if hop <= 0 or hop % GRID_SECONDS:
            raise ValueError(f"hop = {hop} s must be a positive multiple of {GRID_SECONDS} s")
        self.t0 = int(t0)
        self.L = int(L)
        self.hop = int(hop)
        self.T = self.L + self.hop
        self.fs_in = int(fs_in)
        self.N = self.T * self.fs_in
        self.atten_db = float(atten_db)
        self.edge = edge
        self.fold_frac = float(fold_frac)
        self.workers = workers
        self.fmin: list[Fraction] = []
        self.B: list[Fraction] = []
        self.designs: dict[Fraction, BandDesign] = {}
        self._lo: list[int] = []
        self._fmin_rem: list[int] = []
        self._n_lo: dict[Fraction, int] = {}
        self._sph: dict[Fraction, int] = {}
        self._rel_df: dict[Fraction, npt.NDArray[np.float64]] = {}

        for fmin, band in bands:
            fm, B = to_grid(fmin, "fmin"), to_grid(band, "band")
            if B <= 0:
                raise ValueError(f"band ({fmin}, {band}) has non-positive width")
            if B not in self.designs:
                d_new = design_band(B, self.T, self.L, atten_db, edge, fold_frac, self.fs_in)
                self.designs[B] = d_new
                self._n_lo[B] = int(self.L // 2 * (2 * B))
                self._sph[B] = int(self.hop * (2 * B))
                self._rel_df[B] = (d_new.kmin + np.arange(d_new.gain.size, dtype=np.float64)) / self.T
            d = self.designs[B]
            if (fm * self.T).denominator != 1:  # ISSUES.md A11: int() would truncate a half-integer
                raise ValueError(
                    f"fmin {float(fm)} Hz x block length {self.T} s is not a whole number of cycles; "
                    "use hop and kernel_length that are multiples of 1800 s"
                )
            lo = int(fm * self.T) + d.kmin
            if lo < 1 or lo + d.gain.size > self.N // 2:
                raise ValueError(f"band ({float(fm)}, {float(B)}) Hz is too close to 0 Hz or to Nyquist")
            self.fmin.append(fm)
            self.B.append(B)
            self._lo.append(lo)
            self._fmin_rem.append(int(fm * FREQ_GRID_DEN) % FREQ_GRID_DEN)

        self.nbands = len(self.fmin)
        #: per band (fc, a1, a2, ...) of an extra smooth gain exp(-sum_k a_k u^k / 2), u = f - fc (Hz), or None
        self.shapes: list[tuple[float, ...] | None] = [None] * self.nbands
        self._eff_gains: list[npt.NDArray[np.float64] | None] = [None] * self.nbands
        self._eff_shape_keys: list[tuple[float, ...] | None] = [None] * self.nbands
        self._default_plan: _GroupedChannelizerPlan | None = None
        self._default_plan_shapes: list[tuple[float, ...] | None] | None = None

        # Per-process reusable buffers (allocated lazily on first touch in each worker for 4-socket NUMA locality)
        self._ws_pid: int = -1
        self._block_buf: npt.NDArray[np.float64] | None = None
        self._X_buf: npt.NDArray[np.complex128] | None = None
        self._Y1d_bufs: dict[int, npt.NDArray[np.complex128]] = {}
        self._Y1d_out_bufs: dict[int, npt.NDArray[np.complex128]] = {}

    def _ensure_worker_buffers(self) -> None:
        pid = os.getpid()
        if self._ws_pid != pid:
            self._block_buf = None
            self._X_buf = None
            self._Y1d_bufs = {}
            self._Y1d_out_bufs = {}
            self._ws_pid = pid

    def block_buffer(self) -> npt.NDArray[np.float64]:
        """Per-worker reusable ``float64`` time-domain buffer of shape ``(self.N,)``."""
        self._ensure_worker_buffers()
        if self._block_buf is None:
            self._block_buf = np.empty(self.N, dtype=np.float64)
        return self._block_buf

    def rfft_block(self, block: npt.NDArray[np.floating]) -> npt.NDArray[np.complex128]:
        """Compute the untapered ``float64`` ``rfft`` of *block* into a reusable ``complex128`` buffer."""
        if block.shape != (self.N,):
            raise ValueError(f"expected block of shape ({self.N},), got {block.shape}")
        self._ensure_worker_buffers()
        if self._X_buf is None:
            self._X_buf = np.empty(self.N // 2 + 1, dtype=np.complex128)
        if block.dtype == np.float64 and block.flags.c_contiguous:
            src = block
        else:
            src = self.block_buffer()
            np.copyto(src, block)
        return _fft.rfft(src, out=self._X_buf, workers=self.workers)

    def _effective_gain(self, i: int) -> npt.NDArray[np.float64]:
        sh = self.shapes[i]
        B = self.B[i]
        d = self.designs[B]
        if sh is None:
            self._eff_gains[i] = None
            self._eff_shape_keys[i] = None
            return d.gain
        if self._eff_gains[i] is None or self._eff_shape_keys[i] != sh:
            freqs = float(self.fmin[i]) + self._rel_df[B]
            g = np.ascontiguousarray(d.gain * self.shape_gain(i, freqs), dtype=np.float64)
            self._eff_gains[i] = g
            self._eff_shape_keys[i] = sh
        return self._eff_gains[i]  # type: ignore[return-value]

    def set_shape(self, i: int, shape: tuple[float, ...] | None) -> None:
        """Multiply band i's response by ``g(f) = exp(-sum_k a_k u^k / 2)``, ``u = f - fc``."""
        sh = None if shape is None else tuple(float(v) for v in shape)
        self.shapes[i] = sh
        self._default_plan = None
        if sh is None:
            self._eff_gains[i] = None
            self._eff_shape_keys[i] = None
        else:
            B = self.B[i]
            d = self.designs[B]
            freqs = float(self.fmin[i]) + self._rel_df[B]
            self._eff_gains[i] = np.ascontiguousarray(d.gain * self.shape_gain(i, freqs), dtype=np.float64)
            self._eff_shape_keys[i] = sh

    def shape_gain(self, i: int, f: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The gain g of band i at absolute frequencies *f* (1 where no shape is set)."""
        f = np.asarray(f, dtype=np.float64)
        sh = self.shapes[i]
        if sh is None:
            return np.ones_like(f)
        u = f - sh[0]
        return np.exp(-0.5 * sum(a * u ** (k + 1) for k, a in enumerate(sh[1:])))

    # -- grid -----------------------------------------------------------------
    def fs_out(self, i: int) -> Fraction:
        return 2 * self.B[i]

    def samples_per_hop(self, i: int) -> int:
        return self._sph[self.B[i]]

    def guard(self, i: int) -> float:
        """Hz from each edge of band i beyond which the response is flat (edge="inside")."""
        d = self.designs[self.B[i]]
        return 2 * transition_halfwidth(d.beta, self.atten_db) / self.L

    def block_start(self, b: int) -> int:
        """GPS start of block b; its output covers ``[t0 + b hop, t0 + (b+1) hop)``."""
        return self.t0 + b * self.hop - self.L // 2

    def blocks_for(self, gps_start: float | Fraction, gps_end: float | Fraction) -> range:
        """Blocks whose output intersects ``[gps_start, gps_end)``."""
        b0 = math.floor((Fraction(gps_start) - self.t0) / self.hop)
        b1 = math.ceil((Fraction(gps_end) - self.t0) / self.hop)
        return range(b0, b1)

    def _epoch_phasor(self, i: int, b: int) -> complex:
        dt_rem = (self.block_start(b) - self.t0) % FREQ_GRID_DEN
        rem = (self._fmin_rem[i] * dt_rem) % FREQ_GRID_DEN
        return complex(_PHASOR_LUT[rem])

    # -- grouped batched execution --------------------------------------------
    def prepare_groups(
        self, rows_by_B: Mapping[Fraction, Sequence[int]] | None = None
    ) -> _GroupedChannelizerPlan:
        """Compile compact per-bandwidth tables for :meth:`channelize_grouped`."""
        if rows_by_B is None:
            grouped: dict[Fraction, list[int]] = {}
            for i, B in enumerate(self.B):
                grouped.setdefault(B, []).append(i)
            rows_map: Mapping[Fraction, Sequence[int]] = grouped
        else:
            rows_map = rows_by_B

        plans: dict[Fraction, _BandwidthGroupPlan] = {}
        for B, idx_seq in rows_map.items():
            idxs = tuple(int(i) for i in idx_seq)
            if not idxs:
                continue
            d = self.designs[B]
            K = d.gain.size
            n_b = len(idxs)
            lo_arr = np.empty(n_b, dtype=np.int64)
            fmin_rem = np.empty(n_b, dtype=np.int64)
            shape_row = np.full(n_b, -1, dtype=np.int64)
            flat_list: list[npt.NDArray[np.float64]] = []

            for r, i in enumerate(idxs):
                lo_arr[r] = self._lo[i]
                fmin_rem[r] = self._fmin_rem[i]
                if self.shapes[i] is not None:
                    shape_row[r] = len(flat_list)
                    flat_list.append(self._effective_gain(i))

            if flat_list:
                flat_gains = np.ascontiguousarray(np.stack(flat_list, axis=0), dtype=np.float64)
            else:
                flat_gains = np.empty((1, K), dtype=np.float64)

            plans[B] = _BandwidthGroupPlan(
                B=B,
                band_indices=idxs,
                M=d.M,
                kfold=-d.kmin,
                n_lo=self._n_lo[B],
                sph=self._sph[B],
                lo_arr=lo_arr,
                fmin_rem=fmin_rem,
                shape_row=shape_row,
                base_gain=d.gain,
                flat_gains=flat_gains,
                fold_index=d.fold_index,
            )
        return _GroupedChannelizerPlan(plans)

    def _get_default_plan(self) -> _GroupedChannelizerPlan:
        if self._default_plan is None or self._default_plan_shapes != self.shapes:
            self._default_plan = self.prepare_groups(None)
            self._default_plan_shapes = list(self.shapes)
        return self._default_plan

    def channelize_grouped(
        self,
        X: npt.NDArray[np.complex128],
        b: int,
        groups: _GroupedChannelizerPlan | Mapping[Fraction, Sequence[int]] | None = None,
    ) -> dict[Fraction, npt.NDArray[np.float64]]:
        """Channelize all bands in *groups* from block *b*'s spectrum *X* via fused Numba fold + batched 2D IFFT.

        Returns ``{B: y_2d}`` where ``y_2d`` has shape ``(len(rows[B]), samples_per_hop(B))``
        (backed by a per-worker reusable buffer overwritten on the next call).
        """
        if groups is None:
            plan = self._get_default_plan()
        elif isinstance(groups, _GroupedChannelizerPlan):
            plan = groups
        else:
            plan = self.prepare_groups(groups)

        X_c = np.ascontiguousarray(X, dtype=np.complex128)
        dt_rem = int((self.block_start(b) - self.t0) % FREQ_GRID_DEN)
        out: dict[Fraction, npt.NDArray[np.float64]] = {}

        for B, grp in plan.groups.items():
            out_2d = grp.get_out_buf()
            tile_max = grp.tile_rows
            Y_full_tile = plan.get_tile_buf(tile_max, grp.M)

            for r0 in range(0, grp.n_bands, tile_max):
                n_rows = min(tile_max, grp.n_bands - r0)
                Y_tile = Y_full_tile if n_rows == tile_max else Y_full_tile[:n_rows]
                _fold_bands_tile_kernel(
                    X_c,
                    grp.lo_arr,
                    grp.shape_row,
                    grp.base_gain,
                    grp.flat_gains,
                    grp.fold_index,
                    grp.kfold,
                    grp.M,
                    r0,
                    n_rows,
                    Y_tile,
                )
                _fft.ifft_unnorm(Y_tile, axis=1, out=Y_tile, workers=1)
                _extract_hop_phasor_kernel(
                    Y_tile,
                    grp.fmin_rem,
                    dt_rem,
                    _PHASOR_LUT,
                    grp.n_lo,
                    grp.sph,
                    r0,
                    n_rows,
                    out_2d,
                )
            out[B] = out_2d
        return out

    # -- core -----------------------------------------------------------------
    def band_from_spectrum(self, X: npt.NDArray[np.complex128], i: int, b: int) -> npt.NDArray[np.float64]:
        """The ``hop * 2B`` output samples of band i from block b's spectrum X."""
        self._ensure_worker_buffers()
        B = self.B[i]
        d = self.designs[B]
        M = d.M
        Y = self._Y1d_bufs.get(M)
        if Y is None:
            Y = np.empty(M, dtype=np.complex128)
            self._Y1d_bufs[M] = Y
        Y_out = self._Y1d_out_bufs.get(M)
        if Y_out is None:
            Y_out = np.empty(M, dtype=np.complex128)
            self._Y1d_out_bufs[M] = Y_out

        X_c = X if (X.dtype == np.complex128 and X.flags.c_contiguous) else np.ascontiguousarray(X, dtype=np.complex128)
        _fold_single_band_kernel(
            X_c,
            self._lo[i],
            self._effective_gain(i),
            d.fold_index,
            -d.kmin,
            M,
            self._epoch_phasor(i, b),
            Y,
        )
        _fft.ifft_unnorm(Y, axis=0, out=Y_out, workers=1)
        n_lo = self._n_lo[B]
        sph = self._sph[B]
        return np.array(2.0 * Y_out[n_lo : n_lo + sph].real, dtype=np.float64)

    def iter_blocks(
        self, reader: Reader, gps_start: float | Fraction, gps_end: float | Fraction
    ) -> Iterator[tuple[int, list[npt.NDArray[np.float64]]]]:
        """Yield ``(b, [band outputs])`` per block. All-zero blocks skip the FFT."""
        plan = self._get_default_plan()
        for b in self.blocks_for(gps_start, gps_end):
            raw = reader(self.block_start(b), self.N)
            block = np.asarray(raw, dtype=np.float64)
            if block.shape != (self.N,):
                raise ValueError(f"reader returned {block.shape} samples for block {b}, expected ({self.N},)")
            if not block.any():
                yield b, [np.zeros(self.samples_per_hop(i)) for i in range(self.nbands)]
                continue
            X = self.rfft_block(block)
            del raw, block
            grouped = self.channelize_grouped(X, b, plan)
            ys: list[npt.NDArray[np.float64]] = [None] * self.nbands  # type: ignore[list-item]
            for B, grp in plan.groups.items():
                y_2d = grouped[B]
                for r, i in enumerate(grp.band_indices):
                    ys[i] = y_2d[r].copy()
            yield b, ys

    def run(
        self,
        reader: Reader,
        gps_start: float | Fraction,
        gps_end: float | Fraction,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[tuple[int, npt.NDArray[np.float64]]]:
        """Channelize ``[gps_start, gps_end)``. Returns ``(n_first, y)`` per band."""
        blocks = self.blocks_for(gps_start, gps_end)
        pieces: list[list[npt.NDArray[np.float64]]] = [[] for _ in range(self.nbands)]
        for count, (_, ys) in enumerate(self.iter_blocks(reader, gps_start, gps_end), 1):
            for i, y in enumerate(ys):
                pieces[i].append(y)
            if progress is not None:
                progress(count, len(blocks))
        out = []
        for i in range(self.nbands):
            fs = self.fs_out(i)
            n_blk0 = blocks.start * self.samples_per_hop(i)
            y = np.concatenate(pieces[i]) if pieces[i] else np.zeros(0)
            n_a = math.ceil((Fraction(gps_start) - self.t0) * fs)
            n_b = math.ceil((Fraction(gps_end) - self.t0) * fs)
            out.append((n_a, y[n_a - n_blk0 : n_b - n_blk0].copy()))
        return out

    def describe(self) -> dict[str, Any]:
        """Settings to store with each product."""
        d0 = next(iter(self.designs.values()))
        return {
            "channelizer": "fft_overlap_save_kaiser",
            "channelizer_kernel_length_s": self.L,
            "channelizer_hop_s": self.hop,
            "channelizer_block_length_s": self.T,
            "channelizer_atten_db": self.atten_db,
            "channelizer_kaiser_beta": d0.beta,
            "channelizer_edge": self.edge,
            "channelizer_fold_frac": self.fold_frac,
            "channelizer_guard_hz": 2 * transition_halfwidth(d0.beta, self.atten_db) / self.L,
            "fs_in": self.fs_in,
        }


def channelize_block(
    chan: FFTChannelizer,
    block: npt.NDArray[np.floating],
    b: int,
    groups: _GroupedChannelizerPlan | Mapping[Fraction, Sequence[int]] | None = None,
) -> dict[Fraction, npt.NDArray[np.float64]]:
    """Convenience helper: zero-alloc ``float64`` ``rfft_block`` + ``channelize_grouped``."""
    X = chan.rfft_block(block)
    return chan.channelize_grouped(X, b, groups)
