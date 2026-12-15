"""Noise level and lines of a band product (ISSUES.md O4, G1, G2, A7).

The searches normalise the data by one variance, ``Sx * B``, where Sx is the
one-sided strain PSD in the band. A plain sample variance of the output is
biased: the channelizer rolls off within ``g`` of each edge (about 2.5 % low
at B = 0.1 Hz), and a line in the band can inflate it by orders of magnitude.

Here Sx is measured per segment (default 1800 s, aligned to the epoch) from a
Kaiser-tapered periodogram of the band output (sidelobes below about -130 dB,
so even a very strong line stays within a few bins), using only the flat part
of the band ``[fmin + g, fmax - g]``. Lines are found on the spectrum
averaged over all segments (each normalised by its own Sx), relative to a
running-median baseline: a run of bins is a line if one bin exceeds the
baseline at a false-alarm probability of ``line_false_alarm`` per product
(exact Gamma tail for the number of segments), and the run extends while its
bins exceed a looser level. Features too wide for that baseline (a wandering
mains line) are found against a second, wide baseline: the running lower
quartile over 0.25 Hz (ISSUES.md R2). Sx is then the mean power of the
remaining bins; lines and Sx are iterated three times. Partly gated segments
are normalised by their window.

The product's ``sqrt_sx`` is the live-time average ``sqrt(<Sx>)``: with one
variance for all data (the searches today), the noise 2F has mean 4 exactly
when the variance is the average one. The harmonic mean (the effective noise
of a noise-weighted search) and the per-segment values are stored too. A
segment far above the band's median (100 times by default) is dropped whole
before that average (:func:`segment_veto`, ISSUES.md R9).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numba
import numpy as np
import numpy.typing as npt
from scipy import fft as sfft, ndimage, signal, special, stats

from .config import NoiseParams, VetoParams

try:
    import ducc0.fft as _ducc_fft
except ImportError:  # pragma: no cover - graceful fallback when ducc0 is absent
    _ducc_fft = None

__all__ = [
    "NoiseEstimate",
    "estimate_noise",
    "excess_power_veto",
    "find_broad_lines",
    "find_lines",
    "gwosc_antialias_gain",
    "inband_shape",
    "mean_psd",
    "narrowband_veto",
    "robust_scale",
    "segment_veto",
    "veto_band",
    "warmup_numba",
]


#: A partly filled noise segment needs at least this fraction of its data for the segment veto to measure it.
PARTIAL_MIN_LIVE = 0.05

_CHI2_1_MEDIAN = 0.45493642311957283  # median of a chi-square variable with 1 degree of freedom
_LN2 = float(np.log(2.0))


def _rfft_1d(x: npt.NDArray[np.float64], out: npt.NDArray[np.complex128] | None = None) -> npt.NDArray[np.complex128]:
    """1-D real-to-complex forward FFT with nthreads=1 and optional pre-allocated *out*."""
    if _ducc_fft is not None:
        return _ducc_fft.r2c(x, axes=(0,), forward=True, inorm=0, out=out, nthreads=1)
    res = np.asarray(sfft.rfft(x, workers=1), dtype=np.complex128)
    if out is not None:
        out[:] = res
        return out
    return res


def _rfft_2d_axis1(
    X: npt.NDArray[np.float64], out: npt.NDArray[np.complex128] | None = None
) -> npt.NDArray[np.complex128]:
    """Batched 2-D real-to-complex forward FFT along axis 1 with nthreads=1."""
    if _ducc_fft is not None:
        return _ducc_fft.r2c(X, axes=(1,), forward=True, inorm=0, out=out, nthreads=1)
    res = np.asarray(sfft.rfft(X, axis=1, workers=1), dtype=np.complex128)
    if out is not None:
        out[:] = res
        return out
    return res


# ---------------------------------------------------------------------------
# Cached statistical quantile / inverse-survival helpers
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4096)
def _gamma_median(n: int) -> float:
    """Median of Gamma(n, 1/n) (the mean of n unit exponentials)."""
    return float(stats.gamma.median(a=n, scale=1.0 / n))


@lru_cache(maxsize=16384)
def _gamma_isf(p: float, n: int) -> float:
    return float(stats.gamma.isf(p, a=n, scale=1.0 / n))


@lru_cache(maxsize=4096)
def _gamma_ppf(q: float, n: int) -> float:
    return float(stats.gamma.ppf(q, a=n, scale=1.0 / n))


@lru_cache(maxsize=65536)
def _chi2_mean_thr(k: int, p: float) -> float:
    """Exact ``scipy.stats.chi2.isf(p, k) / k`` via Cephes ``chdtri``."""
    fk = float(k)
    return float(special.chdtri(fk, float(p))) / fk


@lru_cache(maxsize=16384)
def _chi2_min_bound(W: int, k_min: int, p: float) -> float:
    """Exact minimum of ``chi2.isf(p, k) / k`` over ``k in [k_min, W]``."""
    if p <= 0.1:
        # Strictly decreasing in k >= 1 for upper-tail p <= 0.1.
        return _chi2_mean_thr(W, p)
    ks = np.arange(max(1, k_min), W + 1, dtype=np.float64)
    return float(np.min(special.chdtri(ks, float(p)) / ks))


@lru_cache(maxsize=128)
def _kaiser_taper(seg_n: int, beta: float) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    taper = np.asarray(signal.windows.kaiser(seg_n, beta, sym=False), dtype=np.float64)
    taper2 = taper * taper
    t2 = float(np.sum(taper2))
    taper.setflags(write=False)
    taper2.setflags(write=False)
    return taper, taper2, t2


@lru_cache(maxsize=128)
def _hann_window(nper: int) -> tuple[npt.NDArray[np.float64], float]:
    win = np.asarray(signal.windows.hann(nper, sym=False), dtype=np.float64)
    w2_sum = float(np.sum(win * win))
    win.setflags(write=False)
    return win, w2_sum


# ---------------------------------------------------------------------------
# Numba @njit(nogil=True, cache=True) compiled zero-allocation kernels
# NOTE: Never reassign an ndarray local variable inside a Numba loop, as that
# triggers NRT atomic incref/decref on every loop iteration. Fixed-capacity
# output buffers with clean overflow retry keep all inner loops 100% NRT-free.
# ---------------------------------------------------------------------------
@numba.njit(nogil=True, cache=True)
def _select_kth(buf: np.ndarray, n: int, k: int) -> float:
    """In-place median-of-three Hoare Quickselect partitioning *buf[:n]* around rank *k*."""
    lo = 0
    hi = n - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if buf[mid] < buf[lo]:
            buf[lo], buf[mid] = buf[mid], buf[lo]
        if buf[hi] < buf[lo]:
            buf[lo], buf[hi] = buf[hi], buf[lo]
        if buf[hi] < buf[mid]:
            buf[mid], buf[hi] = buf[hi], buf[mid]
        if hi - lo <= 2:
            return buf[k]
        pivot = buf[mid]
        buf[mid], buf[hi - 1] = buf[hi - 1], buf[mid]
        i = lo
        j = hi - 1
        while True:
            i += 1
            while buf[i] < pivot:
                i += 1
            j -= 1
            while buf[j] > pivot:
                j -= 1
            if i >= j:
                break
            buf[i], buf[j] = buf[j], buf[i]
        buf[i], buf[hi - 1] = buf[hi - 1], buf[i]
        if k < i:
            hi = i - 1
        elif k > i:
            lo = i + 1
        else:
            return buf[i]
    return buf[lo]


@numba.njit(nogil=True, cache=True)
def _quantile_of_buf(buf: np.ndarray, cnt: int, q: float) -> float:
    """Exact linear-interpolated quantile *q* of *cnt* (>= 1) non-NaN values in *buf[:cnt]*."""
    if cnt == 1:
        return buf[0]
    if q == 0.5:
        k = cnt >> 1
        v_hi = _select_kth(buf, cnt, k)
        if (cnt & 1) == 1:
            return v_hi
        v_lo = buf[0]
        for j in range(1, k):
            if buf[j] > v_lo:
                v_lo = buf[j]
        if v_lo == v_hi:
            return v_lo
        return 0.5 * (v_lo + v_hi)
    pos = q * (cnt - 1)
    k_lo = int(math.floor(pos))
    frac = pos - k_lo
    v_lo = _select_kth(buf, cnt, k_lo)
    if frac == 0.0 or k_lo >= cnt - 1:
        return v_lo
    v_hi = buf[k_lo + 1]
    for j in range(k_lo + 2, cnt):
        if buf[j] < v_hi:
            v_hi = buf[j]
    if v_lo == v_hi:
        return v_lo
    return v_lo + frac * (v_hi - v_lo)


@numba.njit(nogil=True, cache=True)
def _running_quantile_nb(r: np.ndarray, h: int, q: float) -> np.ndarray:
    n = r.size
    out = np.empty(n, dtype=np.float64)
    buf = np.empty(2 * h + 1, dtype=np.float64)
    for i in range(n):
        lo = 0 if i < h else i - h
        hi = n if i + h + 1 > n else i + h + 1
        cnt = 0
        for j in range(lo, hi):
            v = r[j]
            if not np.isnan(v):
                buf[cnt] = v
                cnt += 1
        if cnt == 0:
            out[i] = np.nan
        else:
            out[i] = _quantile_of_buf(buf, cnt, q)
    return out


@numba.njit(nogil=True, cache=True)
def _segment_duty_live_nb(
    window: np.ndarray, a0: int, nseg: int, seg_n: int, taper2: np.ndarray, t2: float
) -> tuple[np.ndarray, np.ndarray]:
    duty = np.empty(nseg, dtype=np.float64)
    live = np.empty(nseg, dtype=np.float64)
    inv_t2 = 1.0 / t2
    inv_seg_n = 1.0 / seg_n
    for s in range(nseg):
        base = a0 + s * seg_n
        sum_w2 = 0.0
        sum_wt = 0.0
        for j in range(seg_n):
            wj = np.float64(window[base + j])
            w2j = wj * wj
            sum_w2 += w2j
            sum_wt += w2j * taper2[j]
        duty[s] = sum_wt * inv_t2
        live[s] = sum_w2 * inv_seg_n
    return duty, live


@numba.njit(nogil=True, cache=True)
def _fill_tapered_batch_nb(
    data: np.ndarray,
    a0: int,
    seg_n: int,
    used: np.ndarray,
    b0: int,
    b1: int,
    taper: np.ndarray,
    out_batch: np.ndarray,
) -> None:
    for u in range(b0, b1):
        row = u - b0
        base = a0 + used[u] * seg_n
        for j in range(seg_n):
            out_batch[row, j] = data[base + j] * taper[j]


@numba.njit(nogil=True, cache=True)
def _periodogram_batch_nb(
    F_batch: np.ndarray,
    duty: np.ndarray,
    used: np.ndarray,
    b0: int,
    b1: int,
    fs_t2: float,
    P: np.ndarray,
) -> None:
    n_freq = F_batch.shape[1]
    for u in range(b0, b1):
        row = u - b0
        norm = 2.0 / (fs_t2 * duty[used[u]])
        for j in range(n_freq):
            c = F_batch[row, j]
            re = c.real
            im = c.imag
            P[u, j] = (re * re + im * im) * norm


@numba.njit(nogil=True, cache=True)
def _row_medians_masked_nb(P: np.ndarray, keep_idx: np.ndarray) -> np.ndarray:
    n_rows = P.shape[0]
    n_keep = keep_idx.size
    out = np.empty(n_rows, dtype=np.float64)
    buf = np.empty(n_keep, dtype=np.float64)
    inv_ln2 = 1.0 / _LN2
    for u in range(n_rows):
        for k in range(n_keep):
            buf[k] = P[u, keep_idx[k]]
        out[u] = _quantile_of_buf(buf, n_keep, 0.5) * inv_ln2
    return out


@numba.njit(nogil=True, cache=True)
def _row_means_masked_nb(P: np.ndarray, keep_idx: np.ndarray) -> np.ndarray:
    n_rows = P.shape[0]
    n_keep = keep_idx.size
    out = np.empty(n_rows, dtype=np.float64)
    inv_n = 1.0 / n_keep
    for u in range(n_rows):
        acc = 0.0
        for k in range(n_keep):
            acc += P[u, keep_idx[k]]
        out[u] = acc * inv_n
    return out


@numba.njit(nogil=True, cache=True)
def _masked_variance_nb(data: np.ndarray, window: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
    """Block-accumulated two-pass variance matching NumPy pairwise summation precision."""
    n = data.size
    cnt = 0
    sum_x = 0.0
    blk = 1024
    for b0 in range(0, n, blk):
        b1 = n if b0 + blk > n else b0 + blk
        b_sum = 0.0
        b_cnt = 0
        for i in range(b0, b1):
            if mask[i] and window[i] > 0:
                b_sum += data[i]
                b_cnt += 1
        sum_x += b_sum
        cnt += b_cnt
    if cnt <= 10:
        return np.nan, cnt
    mu = sum_x / cnt
    sum_sq = 0.0
    for b0 in range(0, n, blk):
        b1 = n if b0 + blk > n else b0 + blk
        b_sq = 0.0
        for i in range(b0, b1):
            if mask[i] and window[i] > 0:
                d = data[i] - mu
                b_sq += d * d
        sum_sq += b_sq
    return sum_sq / cnt, cnt


@numba.njit(nogil=True, cache=True)
def _compute_one_seg_scale_nb(
    data: np.ndarray,
    window: np.ndarray,
    s: int,
    seg_n: int,
    pad_lo: int,
    min_count: int,
    buf: np.ndarray,
) -> tuple[float, bool]:
    n = data.size
    i0 = s * seg_n - pad_lo
    i1 = i0 + seg_n
    if i0 < 0:
        i0 = 0
    if i1 > n:
        i1 = n
    if i1 - i0 < min_count:
        return np.nan, False
    cnt = 0
    n_fin = 0
    for i in range(i0, i1):
        if window[i] > 0.5:
            x = data[i]
            sq = x * x
            if np.isfinite(sq):
                buf[cnt] = sq
                cnt += 1
                n_fin += 1
            elif not np.isnan(sq):
                buf[cnt] = sq
                cnt += 1
    if n_fin < min_count or cnt == 0:
        return np.nan, False
    sc = _quantile_of_buf(buf, cnt, 0.5) / _CHI2_1_MEDIAN
    if np.isfinite(sc) and sc > 0.0:
        return sc, True
    return sc, False


@numba.njit(nogil=True, cache=True)
def _fill_nearest_seg_scales_nb(raw_scale: np.ndarray, raw_ok: np.ndarray, filled_scale: np.ndarray) -> None:
    n_segs = raw_scale.size
    good = np.empty(n_segs, dtype=np.int64)
    n_good = 0
    for s in range(n_segs):
        if raw_ok[s]:
            good[n_good] = s
            n_good += 1
    if n_good == 0:
        for s in range(n_segs):
            filled_scale[s] = 1.0
        return
    g = 0
    for s in range(n_segs):
        if raw_ok[s]:
            filled_scale[s] = raw_scale[s]
            if g < n_good and good[g] <= s:
                g += 1
        else:
            while g < n_good and good[g] < s:
                g += 1
            left = good[0] if g == 0 else good[g - 1]
            right = good[n_good - 1] if g >= n_good else good[g]
            if abs(s - left) <= abs(right - s):
                filled_scale[s] = raw_scale[left]
            else:
                filled_scale[s] = raw_scale[right]


@numba.njit(nogil=True, cache=True)
def _init_seg_scales_nb(
    data: np.ndarray,
    window: np.ndarray,
    n_segs: int,
    seg_n: int,
    pad_lo: int,
    min_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_scale = np.empty(n_segs, dtype=np.float64)
    raw_ok = np.empty(n_segs, dtype=np.bool_)
    filled_scale = np.empty(n_segs, dtype=np.float64)
    buf = np.empty(seg_n, dtype=np.float64)
    for s in range(n_segs):
        sc, ok = _compute_one_seg_scale_nb(data, window, s, seg_n, pad_lo, min_count, buf)
        raw_scale[s] = sc
        raw_ok[s] = ok
    _fill_nearest_seg_scales_nb(raw_scale, raw_ok, filled_scale)
    return raw_scale, raw_ok, filled_scale


@numba.njit(nogil=True, cache=True)
def _update_dirty_seg_scales_nb(
    data: np.ndarray,
    window: np.ndarray,
    dirty: np.ndarray,
    raw_scale: np.ndarray,
    raw_ok: np.ndarray,
    filled_scale: np.ndarray,
    seg_n: int,
    pad_lo: int,
    min_count: int,
) -> None:
    n_segs = raw_scale.size
    buf = np.empty(seg_n, dtype=np.float64)
    any_dirty = False
    for s in range(n_segs):
        if dirty[s]:
            sc, ok = _compute_one_seg_scale_nb(data, window, s, seg_n, pad_lo, min_count, buf)
            raw_scale[s] = sc
            raw_ok[s] = ok
            dirty[s] = False
            any_dirty = True
    if any_dirty:
        _fill_nearest_seg_scales_nb(raw_scale, raw_ok, filled_scale)


@numba.njit(nogil=True, cache=True)
def _expand_seg_scale_nb(filled_scale: np.ndarray, seg_n: int, pad_lo: int, out: np.ndarray) -> None:
    n = out.size
    n_segs = filled_scale.size
    for s in range(n_segs):
        i0 = s * seg_n - pad_lo
        i1 = i0 + seg_n
        if i0 < 0:
            i0 = 0
        if i1 > n:
            i1 = n
        val = filled_scale[s]
        for i in range(i0, i1):
            out[i] = val


@numba.njit(nogil=True, cache=True)
def _zero_ranges_nb(
    data: np.ndarray, window: np.ndarray, mask: np.ndarray, starts: np.ndarray, stops: np.ndarray
) -> None:
    for r in range(starts.size):
        a = starts[r]
        b = stops[r]
        data[a:b] = 0.0
        window[a:b] = 0.0
        mask[a:b] = False


@numba.njit(nogil=True, cache=True)
def _mark_dirty_ranges_nb(
    dirty: np.ndarray, starts: np.ndarray, stops: np.ndarray, seg_n: int, pad_lo: int
) -> None:
    n_segs = dirty.size
    for r in range(starts.size):
        a = starts[r]
        b = stops[r]
        if b > a:
            s0 = (a + pad_lo) // seg_n
            s1 = (b - 1 + pad_lo) // seg_n
            if s0 < 0:
                s0 = 0
            if s1 >= n_segs:
                s1 = n_segs - 1
            for s in range(s0, s1 + 1):
                dirty[s] = True


@numba.njit(nogil=True, cache=True)
def _narrowband_veto_sample_scale_nb(
    data: np.ndarray,
    window: np.ndarray,
    scale: np.ndarray,
    extent: float,
    seed: float,
    pad: int,
    max_nb: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    n = data.size
    out_a = np.empty(max_nb, dtype=np.int64)
    out_b = np.empty(max_nb, dtype=np.int64)
    out_pk = np.empty(max_nb, dtype=np.float64)
    n_out = 0
    overflow = False

    in_run = False
    run_start = 0
    run_peak = 0.0

    for i in range(n):
        if window[i] > 0:
            x = data[i]
            z = (x * x) / scale[i]
        else:
            z = 0.0
        if z > extent:
            if not in_run:
                in_run = True
                run_start = i
                run_peak = z
            elif z > run_peak:
                run_peak = z
        elif in_run:
            if run_peak > seed:
                a2 = 0 if run_start - pad < 0 else run_start - pad
                b2 = n if i + pad > n else i + pad
                if n_out > 0 and a2 <= out_b[n_out - 1]:
                    if b2 > out_b[n_out - 1]:
                        out_b[n_out - 1] = b2
                    if run_peak > out_pk[n_out - 1]:
                        out_pk[n_out - 1] = run_peak
                elif n_out < max_nb:
                    out_a[n_out] = a2
                    out_b[n_out] = b2
                    out_pk[n_out] = run_peak
                    n_out += 1
                else:
                    overflow = True
            in_run = False

    if in_run and run_peak > seed:
        a2 = 0 if run_start - pad < 0 else run_start - pad
        b2 = n
        if n_out > 0 and a2 <= out_b[n_out - 1]:
            if b2 > out_b[n_out - 1]:
                out_b[n_out - 1] = b2
            if run_peak > out_pk[n_out - 1]:
                out_pk[n_out - 1] = run_peak
        elif n_out < max_nb:
            out_a[n_out] = a2
            out_b[n_out] = b2
            out_pk[n_out] = run_peak
            n_out += 1
        else:
            overflow = True

    if overflow:
        return out_a[:0], out_b[:0], out_pk[:0], True
    return out_a[:n_out].copy(), out_b[:n_out].copy(), out_pk[:n_out].copy(), False


@numba.njit(nogil=True, cache=True)
def _ep_scan_sample_scale_nb(
    data: np.ndarray,
    window: np.ndarray,
    scale: np.ndarray,
    W_arr: np.ndarray,
    step_arr: np.ndarray,
    pre_thr_arr: np.ndarray,
    min_live: float,
    R: int,
    max_cand: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """NRT-free multi-scale L1 ring-buffer prefix-sum scan for standalone excess_power_veto."""
    n = data.size
    M = W_arr.size
    n_ok = np.zeros(M, dtype=np.int64)
    min_k = np.empty(M, dtype=np.float64)
    pre_mul = np.empty(M, dtype=np.float64)
    next_end = np.empty(M, dtype=np.int64)
    for m in range(M):
        min_k[m] = min_live * W_arr[m]
        pre_mul[m] = pre_thr_arr[m] * (1.0 - 1e-12)
        next_end[m] = W_arr[m]

    mask_R = R - 1
    ring_cz = np.empty(R, dtype=np.float64)
    ring_cl = np.empty(R, dtype=np.int64)
    ring_cz[0] = 0.0
    ring_cl[0] = 0
    acc_z = 0.0
    acc_l = 0

    cand_s = np.empty(max_cand, dtype=np.int64)
    cand_a = np.empty(max_cand, dtype=np.int64)
    cand_k = np.empty(max_cand, dtype=np.int64)
    cand_m = np.empty(max_cand, dtype=np.float64)
    n_cand = 0
    overflow = False

    if M <= 4:
        never = n + 2
        W0 = W_arr[0] if M > 0 else 2
        W1 = W_arr[1] if M > 1 else 2
        W2 = W_arr[2] if M > 2 else 2
        W3 = W_arr[3] if M > 3 else 2
        st0 = step_arr[0] if M > 0 else 1
        st1 = step_arr[1] if M > 1 else 1
        st2 = step_arr[2] if M > 2 else 1
        st3 = step_arr[3] if M > 3 else 1
        mk0 = min_k[0] if M > 0 else 0.0
        mk1 = min_k[1] if M > 1 else 0.0
        mk2 = min_k[2] if M > 2 else 0.0
        mk3 = min_k[3] if M > 3 else 0.0
        pt0 = pre_thr_arr[0] if M > 0 else 0.0
        pt1 = pre_thr_arr[1] if M > 1 else 0.0
        pt2 = pre_thr_arr[2] if M > 2 else 0.0
        pt3 = pre_thr_arr[3] if M > 3 else 0.0
        pm0 = pre_mul[0] if M > 0 else 0.0
        pm1 = pre_mul[1] if M > 1 else 0.0
        pm2 = pre_mul[2] if M > 2 else 0.0
        pm3 = pre_mul[3] if M > 3 else 0.0
        ne0 = W0 if M > 0 else never
        ne1 = W1 if M > 1 else never
        ne2 = W2 if M > 2 else never
        ne3 = W3 if M > 3 else never
        ok0 = ok1 = ok2 = ok3 = 0

        for i in range(n):
            if window[i] > 0:
                x = data[i]
                acc_z = acc_z + (x * x) / scale[i]
                acc_l += 1
            ip1 = i + 1
            slot = ip1 & mask_R
            ring_cz[slot] = acc_z
            ring_cl[slot] = acc_l
            if ip1 == ne0:
                a = ip1 - W0
                sa = a & mask_R
                k = acc_l - ring_cl[sa]
                if k >= mk0:
                    ok0 += 1
                    denom = k if k > 1 else 1
                    dz = acc_z - ring_cz[sa]
                    if dz > pm0 * denom:
                        mv = dz / denom
                        if mv > pt0:
                            if n_cand < max_cand:
                                cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = 0, a, k, mv
                                n_cand += 1
                            else:
                                overflow = True
                ne0 += st0
            if ip1 == ne1:
                a = ip1 - W1
                sa = a & mask_R
                k = acc_l - ring_cl[sa]
                if k >= mk1:
                    ok1 += 1
                    denom = k if k > 1 else 1
                    dz = acc_z - ring_cz[sa]
                    if dz > pm1 * denom:
                        mv = dz / denom
                        if mv > pt1:
                            if n_cand < max_cand:
                                cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = 1, a, k, mv
                                n_cand += 1
                            else:
                                overflow = True
                ne1 += st1
            if ip1 == ne2:
                a = ip1 - W2
                sa = a & mask_R
                k = acc_l - ring_cl[sa]
                if k >= mk2:
                    ok2 += 1
                    denom = k if k > 1 else 1
                    dz = acc_z - ring_cz[sa]
                    if dz > pm2 * denom:
                        mv = dz / denom
                        if mv > pt2:
                            if n_cand < max_cand:
                                cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = 2, a, k, mv
                                n_cand += 1
                            else:
                                overflow = True
                ne2 += st2
            if ip1 == ne3:
                a = ip1 - W3
                sa = a & mask_R
                k = acc_l - ring_cl[sa]
                if k >= mk3:
                    ok3 += 1
                    denom = k if k > 1 else 1
                    dz = acc_z - ring_cz[sa]
                    if dz > pm3 * denom:
                        mv = dz / denom
                        if mv > pt3:
                            if n_cand < max_cand:
                                cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = 3, a, k, mv
                                n_cand += 1
                            else:
                                overflow = True
                ne3 += st3
        if M > 0:
            n_ok[0] = ok0
        if M > 1:
            n_ok[1] = ok1
        if M > 2:
            n_ok[2] = ok2
        if M > 3:
            n_ok[3] = ok3
    else:
        for i in range(n):
            if window[i] > 0:
                x = data[i]
                acc_z = acc_z + (x * x) / scale[i]
                acc_l += 1
            ip1 = i + 1
            slot = ip1 & mask_R
            ring_cz[slot] = acc_z
            ring_cl[slot] = acc_l
            for m in range(M):
                if ip1 == next_end[m]:
                    W_m = W_arr[m]
                    a = ip1 - W_m
                    slot_a = a & mask_R
                    k = acc_l - ring_cl[slot_a]
                    if k >= min_k[m]:
                        n_ok[m] += 1
                        denom = k if k > 1 else 1
                        dz = acc_z - ring_cz[slot_a]
                        if dz > pre_mul[m] * denom:
                            mean_val = dz / denom
                            if mean_val > pre_thr_arr[m]:
                                if n_cand < max_cand:
                                    cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = m, a, k, mean_val
                                    n_cand += 1
                                else:
                                    overflow = True
                    next_end[m] += step_arr[m]

    if overflow:
        return n_ok, cand_s[:0], cand_a[:0], cand_k[:0], cand_m[:0], True
    return (
        n_ok,
        cand_s[:n_cand].copy(),
        cand_a[:n_cand].copy(),
        cand_k[:n_cand].copy(),
        cand_m[:n_cand].copy(),
        False,
    )


@numba.njit(nogil=True, cache=True)
def _ep_scan_seg_scale_nb(
    data: np.ndarray,
    window: np.ndarray,
    filled_seg_scale: np.ndarray,
    seg_n: int,
    pad_lo: int,
    W_arr: np.ndarray,
    step_arr: np.ndarray,
    pre_thr_arr: np.ndarray,
    min_live: float,
    R: int,
    max_cand: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """NRT-free multi-scale L1 ring-buffer scan using segment-level scales (unrolled for M <= 4)."""
    n = data.size
    n_segs = filled_seg_scale.size
    M = W_arr.size
    n_ok = np.zeros(M, dtype=np.int64)
    min_k = np.empty(M, dtype=np.float64)
    pre_mul = np.empty(M, dtype=np.float64)
    next_end = np.empty(M, dtype=np.int64)
    for m in range(M):
        min_k[m] = min_live * W_arr[m]
        pre_mul[m] = pre_thr_arr[m] * (1.0 - 1e-12)
        next_end[m] = W_arr[m]

    mask_R = R - 1
    ring_cz = np.empty(R, dtype=np.float64)
    ring_cl = np.empty(R, dtype=np.int64)
    ring_cz[0] = 0.0
    ring_cl[0] = 0
    acc_z = 0.0
    acc_l = 0

    cand_s = np.empty(max_cand, dtype=np.int64)
    cand_a = np.empty(max_cand, dtype=np.int64)
    cand_k = np.empty(max_cand, dtype=np.int64)
    cand_m = np.empty(max_cand, dtype=np.float64)
    n_cand = 0
    overflow = False

    if M <= 4:
        never = n + 2
        W0 = W_arr[0] if M > 0 else 2
        W1 = W_arr[1] if M > 1 else 2
        W2 = W_arr[2] if M > 2 else 2
        W3 = W_arr[3] if M > 3 else 2
        st0 = step_arr[0] if M > 0 else 1
        st1 = step_arr[1] if M > 1 else 1
        st2 = step_arr[2] if M > 2 else 1
        st3 = step_arr[3] if M > 3 else 1
        mk0 = min_k[0] if M > 0 else 0.0
        mk1 = min_k[1] if M > 1 else 0.0
        mk2 = min_k[2] if M > 2 else 0.0
        mk3 = min_k[3] if M > 3 else 0.0
        pt0 = pre_thr_arr[0] if M > 0 else 0.0
        pt1 = pre_thr_arr[1] if M > 1 else 0.0
        pt2 = pre_thr_arr[2] if M > 2 else 0.0
        pt3 = pre_thr_arr[3] if M > 3 else 0.0
        pm0 = pre_mul[0] if M > 0 else 0.0
        pm1 = pre_mul[1] if M > 1 else 0.0
        pm2 = pre_mul[2] if M > 2 else 0.0
        pm3 = pre_mul[3] if M > 3 else 0.0
        ne0 = W0 if M > 0 else never
        ne1 = W1 if M > 1 else never
        ne2 = W2 if M > 2 else never
        ne3 = W3 if M > 3 else never
        ok0 = ok1 = ok2 = ok3 = 0

        for s in range(n_segs):
            i0 = s * seg_n - pad_lo
            i1 = i0 + seg_n
            if i0 < 0:
                i0 = 0
            if i1 > n:
                i1 = n
            sc = filled_seg_scale[s]
            for i in range(i0, i1):
                if window[i] > 0:
                    x = data[i]
                    acc_z = acc_z + (x * x) / sc
                    acc_l += 1
                ip1 = i + 1
                slot = ip1 & mask_R
                ring_cz[slot] = acc_z
                ring_cl[slot] = acc_l
                if ip1 == ne0:
                    a = ip1 - W0
                    sa = a & mask_R
                    k = acc_l - ring_cl[sa]
                    if k >= mk0:
                        ok0 += 1
                        denom = k if k > 1 else 1
                        dz = acc_z - ring_cz[sa]
                        if dz > pm0 * denom:
                            mv = dz / denom
                            if mv > pt0:
                                if n_cand < max_cand:
                                    cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = 0, a, k, mv
                                    n_cand += 1
                                else:
                                    overflow = True
                    ne0 += st0
                if ip1 == ne1:
                    a = ip1 - W1
                    sa = a & mask_R
                    k = acc_l - ring_cl[sa]
                    if k >= mk1:
                        ok1 += 1
                        denom = k if k > 1 else 1
                        dz = acc_z - ring_cz[sa]
                        if dz > pm1 * denom:
                            mv = dz / denom
                            if mv > pt1:
                                if n_cand < max_cand:
                                    cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = 1, a, k, mv
                                    n_cand += 1
                                else:
                                    overflow = True
                    ne1 += st1
                if ip1 == ne2:
                    a = ip1 - W2
                    sa = a & mask_R
                    k = acc_l - ring_cl[sa]
                    if k >= mk2:
                        ok2 += 1
                        denom = k if k > 1 else 1
                        dz = acc_z - ring_cz[sa]
                        if dz > pm2 * denom:
                            mv = dz / denom
                            if mv > pt2:
                                if n_cand < max_cand:
                                    cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = 2, a, k, mv
                                    n_cand += 1
                                else:
                                    overflow = True
                    ne2 += st2
                if ip1 == ne3:
                    a = ip1 - W3
                    sa = a & mask_R
                    k = acc_l - ring_cl[sa]
                    if k >= mk3:
                        ok3 += 1
                        denom = k if k > 1 else 1
                        dz = acc_z - ring_cz[sa]
                        if dz > pm3 * denom:
                            mv = dz / denom
                            if mv > pt3:
                                if n_cand < max_cand:
                                    cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = 3, a, k, mv
                                    n_cand += 1
                                else:
                                    overflow = True
                    ne3 += st3
        if M > 0:
            n_ok[0] = ok0
        if M > 1:
            n_ok[1] = ok1
        if M > 2:
            n_ok[2] = ok2
        if M > 3:
            n_ok[3] = ok3
    else:
        for s in range(n_segs):
            i0 = s * seg_n - pad_lo
            i1 = i0 + seg_n
            if i0 < 0:
                i0 = 0
            if i1 > n:
                i1 = n
            sc = filled_seg_scale[s]
            for i in range(i0, i1):
                if window[i] > 0:
                    x = data[i]
                    acc_z = acc_z + (x * x) / sc
                    acc_l += 1
                ip1 = i + 1
                slot = ip1 & mask_R
                ring_cz[slot] = acc_z
                ring_cl[slot] = acc_l
                for m in range(M):
                    if ip1 == next_end[m]:
                        W_m = W_arr[m]
                        a = ip1 - W_m
                        sa = a & mask_R
                        k = acc_l - ring_cl[sa]
                        if k >= min_k[m]:
                            n_ok[m] += 1
                            denom = k if k > 1 else 1
                            dz = acc_z - ring_cz[sa]
                            if dz > pre_mul[m] * denom:
                                mv = dz / denom
                                if mv > pre_thr_arr[m]:
                                    if n_cand < max_cand:
                                        cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = m, a, k, mv
                                        n_cand += 1
                                    else:
                                        overflow = True
                        next_end[m] += step_arr[m]

    if overflow:
        return n_ok, cand_s[:0], cand_a[:0], cand_k[:0], cand_m[:0], True
    return (
        n_ok,
        cand_s[:n_cand].copy(),
        cand_a[:n_cand].copy(),
        cand_k[:n_cand].copy(),
        cand_m[:n_cand].copy(),
        False,
    )


@numba.njit(nogil=True, cache=True)
def _fused_nb_ep_seg_scale_nb(
    data: np.ndarray,
    window: np.ndarray,
    filled_seg_scale: np.ndarray,
    seg_n: int,
    pad_lo: int,
    extent: float,
    seed: float,
    pad: int,
    W_arr: np.ndarray,
    step_arr: np.ndarray,
    pre_thr_arr: np.ndarray,
    min_live: float,
    R: int,
    max_nb: int,
    max_cand: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool]:
    """Single NRT-free DDR4 pass fusing narrowband_veto with speculative multi-scale excess_power_veto."""
    n = data.size
    n_segs = filled_seg_scale.size
    M = W_arr.size

    nb_a = np.empty(max_nb, dtype=np.int64)
    nb_b = np.empty(max_nb, dtype=np.int64)
    nb_pk = np.empty(max_nb, dtype=np.float64)
    n_nb = 0
    nb_overflow = False
    in_run = False
    run_start = 0
    run_peak = 0.0

    ep_active = M > 0
    n_ok = np.zeros(M, dtype=np.int64)
    min_k = np.empty(M, dtype=np.float64)
    pre_mul = np.empty(M, dtype=np.float64)
    next_end = np.empty(M, dtype=np.int64)
    for m in range(M):
        min_k[m] = min_live * W_arr[m]
        pre_mul[m] = pre_thr_arr[m] * (1.0 - 1e-12)
        next_end[m] = W_arr[m]

    mask_R = R - 1
    ring_cz = np.empty(R, dtype=np.float64)
    ring_cl = np.empty(R, dtype=np.int64)
    ring_cz[0] = 0.0
    ring_cl[0] = 0
    acc_z = 0.0
    acc_l = 0

    cand_s = np.empty(max_cand, dtype=np.int64)
    cand_a = np.empty(max_cand, dtype=np.int64)
    cand_k = np.empty(max_cand, dtype=np.int64)
    cand_m = np.empty(max_cand, dtype=np.float64)
    n_cand = 0
    cand_overflow = False

    if M <= 4:
        never = n + 2
        W0 = W_arr[0] if M > 0 else 2
        W1 = W_arr[1] if M > 1 else 2
        W2 = W_arr[2] if M > 2 else 2
        W3 = W_arr[3] if M > 3 else 2
        st0 = step_arr[0] if M > 0 else 1
        st1 = step_arr[1] if M > 1 else 1
        st2 = step_arr[2] if M > 2 else 1
        st3 = step_arr[3] if M > 3 else 1
        mk0 = min_k[0] if M > 0 else 0.0
        mk1 = min_k[1] if M > 1 else 0.0
        mk2 = min_k[2] if M > 2 else 0.0
        mk3 = min_k[3] if M > 3 else 0.0
        pt0 = pre_thr_arr[0] if M > 0 else 0.0
        pt1 = pre_thr_arr[1] if M > 1 else 0.0
        pt2 = pre_thr_arr[2] if M > 2 else 0.0
        pt3 = pre_thr_arr[3] if M > 3 else 0.0
        pm0 = pre_mul[0] if M > 0 else 0.0
        pm1 = pre_mul[1] if M > 1 else 0.0
        pm2 = pre_mul[2] if M > 2 else 0.0
        pm3 = pre_mul[3] if M > 3 else 0.0
        ne0 = W0 if M > 0 else never
        ne1 = W1 if M > 1 else never
        ne2 = W2 if M > 2 else never
        ne3 = W3 if M > 3 else never
        ok0 = ok1 = ok2 = ok3 = 0

        for s in range(n_segs):
            i0 = s * seg_n - pad_lo
            i1 = i0 + seg_n
            if i0 < 0:
                i0 = 0
            if i1 > n:
                i1 = n
            sc = filled_seg_scale[s]
            if ep_active:
                for i in range(i0, i1):
                    if window[i] > 0:
                        x = data[i]
                        z = (x * x) / sc
                        live_i = 1
                    else:
                        z = 0.0
                        live_i = 0

                    if z > extent:
                        if not in_run:
                            in_run = True
                            run_start = i
                            run_peak = z
                        elif z > run_peak:
                            run_peak = z
                    elif in_run:
                        if run_peak > seed:
                            a2 = 0 if run_start - pad < 0 else run_start - pad
                            b2 = n if i + pad > n else i + pad
                            if n_nb > 0 and a2 <= nb_b[n_nb - 1]:
                                if b2 > nb_b[n_nb - 1]:
                                    nb_b[n_nb - 1] = b2
                                if run_peak > nb_pk[n_nb - 1]:
                                    nb_pk[n_nb - 1] = run_peak
                            elif n_nb < max_nb:
                                nb_a[n_nb], nb_b[n_nb], nb_pk[n_nb] = a2, b2, run_peak
                                n_nb += 1
                            else:
                                nb_overflow = True
                            ep_active = False
                        in_run = False

                    if ep_active:
                        if live_i:
                            acc_z = acc_z + z
                            acc_l += 1
                        ip1 = i + 1
                        slot = ip1 & mask_R
                        ring_cz[slot] = acc_z
                        ring_cl[slot] = acc_l

                        if ip1 == ne0:
                            a = ip1 - W0
                            sa = a & mask_R
                            k = acc_l - ring_cl[sa]
                            if k >= mk0:
                                ok0 += 1
                                denom = k if k > 1 else 1
                                dz = acc_z - ring_cz[sa]
                                if dz > pm0 * denom:
                                    mv = dz / denom
                                    if mv > pt0:
                                        if n_cand < max_cand:
                                            cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = 0, a, k, mv
                                            n_cand += 1
                                        else:
                                            cand_overflow = True
                            ne0 += st0
                        if ip1 == ne1:
                            a = ip1 - W1
                            sa = a & mask_R
                            k = acc_l - ring_cl[sa]
                            if k >= mk1:
                                ok1 += 1
                                denom = k if k > 1 else 1
                                dz = acc_z - ring_cz[sa]
                                if dz > pm1 * denom:
                                    mv = dz / denom
                                    if mv > pt1:
                                        if n_cand < max_cand:
                                            cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = 1, a, k, mv
                                            n_cand += 1
                                        else:
                                            cand_overflow = True
                            ne1 += st1
                        if ip1 == ne2:
                            a = ip1 - W2
                            sa = a & mask_R
                            k = acc_l - ring_cl[sa]
                            if k >= mk2:
                                ok2 += 1
                                denom = k if k > 1 else 1
                                dz = acc_z - ring_cz[sa]
                                if dz > pm2 * denom:
                                    mv = dz / denom
                                    if mv > pt2:
                                        if n_cand < max_cand:
                                            cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = 2, a, k, mv
                                            n_cand += 1
                                        else:
                                            cand_overflow = True
                            ne2 += st2
                        if ip1 == ne3:
                            a = ip1 - W3
                            sa = a & mask_R
                            k = acc_l - ring_cl[sa]
                            if k >= mk3:
                                ok3 += 1
                                denom = k if k > 1 else 1
                                dz = acc_z - ring_cz[sa]
                                if dz > pm3 * denom:
                                    mv = dz / denom
                                    if mv > pt3:
                                        if n_cand < max_cand:
                                            cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = 3, a, k, mv
                                            n_cand += 1
                                        else:
                                            cand_overflow = True
                            ne3 += st3
            else:
                # Pure narrowband-only fast path once an earlier segment had a narrowband hit
                for i in range(i0, i1):
                    if window[i] > 0:
                        x = data[i]
                        z = (x * x) / sc
                    else:
                        z = 0.0
                    if z > extent:
                        if not in_run:
                            in_run = True
                            run_start = i
                            run_peak = z
                        elif z > run_peak:
                            run_peak = z
                    elif in_run:
                        if run_peak > seed:
                            a2 = 0 if run_start - pad < 0 else run_start - pad
                            b2 = n if i + pad > n else i + pad
                            if n_nb > 0 and a2 <= nb_b[n_nb - 1]:
                                if b2 > nb_b[n_nb - 1]:
                                    nb_b[n_nb - 1] = b2
                                if run_peak > nb_pk[n_nb - 1]:
                                    nb_pk[n_nb - 1] = run_peak
                            elif n_nb < max_nb:
                                nb_a[n_nb], nb_b[n_nb], nb_pk[n_nb] = a2, b2, run_peak
                                n_nb += 1
                            else:
                                nb_overflow = True
                        in_run = False

        if M > 0:
            n_ok[0] = ok0
        if M > 1:
            n_ok[1] = ok1
        if M > 2:
            n_ok[2] = ok2
        if M > 3:
            n_ok[3] = ok3
    else:
        for s in range(n_segs):
            i0 = s * seg_n - pad_lo
            i1 = i0 + seg_n
            if i0 < 0:
                i0 = 0
            if i1 > n:
                i1 = n
            sc = filled_seg_scale[s]
            for i in range(i0, i1):
                if window[i] > 0:
                    x = data[i]
                    z = (x * x) / sc
                    live_i = 1
                else:
                    z = 0.0
                    live_i = 0

                if z > extent:
                    if not in_run:
                        in_run = True
                        run_start = i
                        run_peak = z
                    elif z > run_peak:
                        run_peak = z
                elif in_run:
                    if run_peak > seed:
                        a2 = 0 if run_start - pad < 0 else run_start - pad
                        b2 = n if i + pad > n else i + pad
                        if n_nb > 0 and a2 <= nb_b[n_nb - 1]:
                            if b2 > nb_b[n_nb - 1]:
                                nb_b[n_nb - 1] = b2
                            if run_peak > nb_pk[n_nb - 1]:
                                nb_pk[n_nb - 1] = run_peak
                        elif n_nb < max_nb:
                            nb_a[n_nb], nb_b[n_nb], nb_pk[n_nb] = a2, b2, run_peak
                            n_nb += 1
                        else:
                            nb_overflow = True
                        ep_active = False
                    in_run = False

                if ep_active:
                    if live_i:
                        acc_z = acc_z + z
                        acc_l += 1
                    ip1 = i + 1
                    slot = ip1 & mask_R
                    ring_cz[slot] = acc_z
                    ring_cl[slot] = acc_l
                    for m in range(M):
                        if ip1 == next_end[m]:
                            W_m = W_arr[m]
                            a = ip1 - W_m
                            sa = a & mask_R
                            k = acc_l - ring_cl[sa]
                            if k >= min_k[m]:
                                n_ok[m] += 1
                                denom = k if k > 1 else 1
                                dz = acc_z - ring_cz[sa]
                                if dz > pre_mul[m] * denom:
                                    mv = dz / denom
                                    if mv > pre_thr_arr[m]:
                                        if n_cand < max_cand:
                                            cand_s[n_cand], cand_a[n_cand], cand_k[n_cand], cand_m[n_cand] = m, a, k, mv
                                            n_cand += 1
                                        else:
                                            cand_overflow = True
                            next_end[m] += step_arr[m]

    if in_run and run_peak > seed:
        a2 = 0 if run_start - pad < 0 else run_start - pad
        b2 = n
        if n_nb > 0 and a2 <= nb_b[n_nb - 1]:
            if b2 > nb_b[n_nb - 1]:
                nb_b[n_nb - 1] = b2
            if run_peak > nb_pk[n_nb - 1]:
                nb_pk[n_nb - 1] = run_peak
        elif n_nb < max_nb:
            nb_a[n_nb], nb_b[n_nb], nb_pk[n_nb] = a2, b2, run_peak
            n_nb += 1
        else:
            nb_overflow = True

    if nb_overflow or cand_overflow:
        return (
            nb_a[:0],
            nb_b[:0],
            nb_pk[:0],
            n_ok,
            cand_s[:0],
            cand_a[:0],
            cand_k[:0],
            cand_m[:0],
            nb_overflow,
            cand_overflow,
        )
    return (
        nb_a[:n_nb].copy(),
        nb_b[:n_nb].copy(),
        nb_pk[:n_nb].copy(),
        n_ok,
        cand_s[:n_cand].copy(),
        cand_a[:n_cand].copy(),
        cand_k[:n_cand].copy(),
        cand_m[:n_cand].copy(),
        False,
        False,
    )


@numba.njit(nogil=True, cache=True)
def _dist_to_true_nb(mask_bool: np.ndarray) -> np.ndarray:
    """1-D Manhattan distance from each index to the nearest True entry (inf_val = n + 1 if none)."""
    n = mask_bool.size
    inf_val = n + 1
    dist = np.empty(n, dtype=np.int64)
    last = -inf_val
    for i in range(n):
        if mask_bool[i]:
            last = i
            dist[i] = 0
        else:
            d = i - last
            dist[i] = d if d < inf_val else inf_val
    last = 2 * inf_val
    for i in range(n - 1, -1, -1):
        if mask_bool[i]:
            last = i
        else:
            d = last - i
            if d < dist[i]:
                dist[i] = d
    return dist


@numba.njit(nogil=True, cache=True)
def _taper_segment_nb(strain: np.ndarray, i0: int, win: np.ndarray, out: np.ndarray) -> None:
    nper = win.size
    for j in range(nper):
        out[j] = np.float64(strain[i0 + j]) * win[j]


@numba.njit(nogil=True, cache=True)
def _accum_psd_nb(F: np.ndarray, scale: float, total: np.ndarray) -> None:
    for j in range(F.size):
        c = F[j]
        re = c.real
        im = c.imag
        total[j] += (re * re + im * im) * scale


@numba.njit(nogil=True, cache=True)
def _is_nondecreasing_nb(arr: np.ndarray) -> bool:
    for i in range(1, arr.size):
        if not (arr[i] >= arr[i - 1]):
            return False
    return True


def warmup_numba() -> None:
    """Pre-compile and cache all Numba kernels in :mod:`strainer.noise` across dtypes.

    Call once in the parent process before forking/spawning worker processes so
    ``cache=True`` artifacts are ready on disk with zero multi-worker contention.
    """
    d = np.ones(64, dtype=np.float64)
    d[10] = 20.0
    m = np.ones(64, dtype=np.bool_)
    sc = np.ones(64, dtype=np.float64)
    taper = np.ones(16, dtype=np.float64)
    W_arr = np.array([4, 8, 12, 16], dtype=np.int64)
    step_arr = np.array([1, 2, 3, 4], dtype=np.int64)
    pre_arr = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)

    _running_quantile_nb(d, 3, 0.5)
    _running_quantile_nb(d, 3, 0.25)

    P = np.ones((4, 9), dtype=np.float64)
    F2 = np.ones((4, 9), dtype=np.complex128)
    used = np.array([0, 1, 2, 3], dtype=np.int64)
    keep_idx = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
    X_batch = np.empty((4, 16), dtype=np.float64)
    _fill_tapered_batch_nb(d, 0, 16, used, 0, 4, taper, X_batch)
    _periodogram_batch_nb(F2, np.ones(4, dtype=np.float64), used, 0, 4, 16.0, P)
    _row_medians_masked_nb(P, keep_idx)
    _row_means_masked_nb(P, keep_idx)
    _dist_to_true_nb(m)
    _accum_psd_nb(F2[0], 1.0, np.zeros(9, dtype=np.float64))
    _is_nondecreasing_nb(d)

    for w_dtype in (np.float32, np.float64):
        w = np.ones(64, dtype=w_dtype)
        m_tmp = m.copy()
        d_tmp = d.copy()
        _segment_duty_live_nb(w, 0, 4, 16, taper, 16.0)
        _masked_variance_nb(d_tmp, w, m_tmp)
        raw_s, raw_ok, fill_s = _init_seg_scales_nb(d_tmp, w, 4, 16, 0, 8)
        dirty = np.ones(4, dtype=np.bool_)
        _update_dirty_seg_scales_nb(d_tmp, w, dirty, raw_s, raw_ok, fill_s, 16, 0, 8)
        _expand_seg_scale_nb(fill_s, 16, 0, np.empty(64, dtype=np.float64))
        _narrowband_veto_sample_scale_nb(d_tmp, w, sc, 9.0, 25.0, 1, 16)
        _ep_scan_sample_scale_nb(d_tmp, w, sc, W_arr, step_arr, pre_arr, 0.75, 32, 64)
        _ep_scan_seg_scale_nb(d_tmp, w, fill_s, 16, 0, W_arr, step_arr, pre_arr, 0.75, 32, 64)
        _fused_nb_ep_seg_scale_nb(d_tmp, w, fill_s, 16, 0, 9.0, 25.0, 1, W_arr, step_arr, pre_arr, 0.75, 32, 16, 64)
        _zero_ranges_nb(d_tmp, w, m_tmp, np.array([0], dtype=np.int64), np.array([1], dtype=np.int64))
        _mark_dirty_ranges_nb(dirty, np.array([0], dtype=np.int64), np.array([1], dtype=np.int64), 16, 0)
        _taper_segment_nb(w, 0, taper, np.empty(16, dtype=np.float64))


# ---------------------------------------------------------------------------
# Public data structures and functions
# ---------------------------------------------------------------------------
@dataclass
class NoiseEstimate:
    """Noise of one band product."""

    sqrt_sx: float  # sqrt of the live-time mean of Sx (normalisation for unweighted searches)
    sqrt_sx_harmonic: float  # sqrt of the live-time harmonic mean of Sx
    sqrt_sx_median: float
    #: per segment: gps_start, duration, duty (taper weighted), live (plain mean w^2), sx (NaN if not estimated)
    segments: dict[str, npt.NDArray] = field(default_factory=dict)
    #: averaged spectrum: freq (Hz, absolute), ratio (power / Sx), flat (bool)
    spectrum: dict[str, npt.NDArray] = field(default_factory=dict)
    #: lines: freq (Hz, absolute), ratio (peak bin of each flagged run of bins)
    lines: dict[str, npt.NDArray] = field(default_factory=dict)
    #: broad lines (ISSUES.md R2): freq_lo, freq_hi (Hz, absolute), ratio (peak bin, power / Sx)
    broad_lines: dict[str, npt.NDArray] = field(default_factory=dict)
    #: var(data) over fully good samples / (sqrt_sx^2 B); 1 - ~2.5 mHz/B expected (edge roll-off)
    variance_ratio: float = float("nan")
    n_segments_used: int = 0
    #: bins excluded from Sx (lines and their skirts)
    line_bins: npt.NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, dtype=bool))


def find_lines(
    ratio: npt.NDArray[np.float64], usable: npt.NDArray[np.bool_], n_segments: int, params: NoiseParams
) -> npt.NDArray[np.bool_]:
    """Bins of lines in a segment-averaged spectrum *ratio* (power / Sx).

    The baseline is a running median over ``baseline_bins`` usable bins (so a
    tilted or curved noise floor is not taken for lines). For n segments, a
    noise bin's ratio to the baseline is Gamma(n, 1/n) distributed. A run of
    bins above the extension level is a line if its peak passes the seed
    level (false alarm ``line_false_alarm`` over all usable bins).
    """
    out = np.zeros(ratio.size, dtype=bool)
    idx = np.flatnonzero(usable & np.isfinite(ratio))
    if idx.size < 8 or n_segments < 1:
        return out
    r = ratio[idx]
    n_seg = int(n_segments)
    # wider baseline for few segments, so its own scatter stays small next to the bins'
    k = min(params.baseline_bins * max(1, int(np.ceil(16 / n_seg))), idx.size) | 1
    base = _running_median(r, k) / _gamma_median(n_seg)
    rel = r / np.where(base > 0, base, np.inf)
    seed = _gamma_isf(float(params.line_false_alarm / idx.size), n_seg)
    ext = _gamma_isf(float(params.line_extend_false_alarm), n_seg)
    hot = rel > ext
    lab, nlab = ndimage.label(hot)
    if nlab:
        peak = ndimage.maximum(rel, lab, index=np.arange(1, nlab + 1))
        good = np.flatnonzero(peak > seed) + 1
        out[idx[np.isin(lab, good)]] = True
    return out


def _running_quantile(r: npt.NDArray[np.float64], k: int, q: float = 0.5) -> npt.NDArray[np.float64]:
    """Quantile *q* of the up to *k* values centred on each element (the window shrinks at the ends)."""
    r_arr = np.asarray(r, dtype=np.float64)
    h = int(k) // 2
    if r_arr.size <= k:
        return np.full(r_arr.size, float(np.quantile(r_arr, q)))
    return _running_quantile_nb(r_arr, h, float(q))


def _running_median(r: npt.NDArray[np.float64], k: int) -> npt.NDArray[np.float64]:
    """Median of the up to *k* values centred on each element (the window shrinks at the ends)."""
    return _running_quantile(r, k, 0.5)


def find_broad_lines(
    ratio: npt.NDArray[np.float64], usable: npt.NDArray[np.bool_], n_segments: int, df: float, params: NoiseParams
) -> npt.NDArray[np.bool_]:
    """Bins of features too wide for :func:`find_lines` (ISSUES.md R2).

    :func:`find_lines` compares each bin with a running median a few tens of
    bins wide, so a bump wider than about half of that (the wandering 60 Hz
    mains line, say) is taken for the noise floor. Here the baseline is the
    running lower quartile of the usable bins over ``broad_baseline_hz`` (the
    whole band if it is narrower), which stays at the floor as long as the
    feature covers less than about 70 % of that width. A run of bins above
    ``broad_extend_ratio`` times the baseline is flagged if its peak exceeds
    ``broad_min_ratio`` times the baseline and the seed level of
    :func:`find_lines` (so few segments cannot give false flags). The band's
    smooth slope must already be removed (in-band flattening), or be small
    next to ``broad_min_ratio``.
    """
    out = np.zeros(ratio.size, dtype=bool)
    if params.broad_min_ratio is None or n_segments < 1:
        return out
    idx = np.flatnonzero(usable & np.isfinite(ratio))
    if idx.size < 16:
        return out
    r = ratio[idx]
    n_seg = int(n_segments)
    k = min(int(round(params.broad_baseline_hz / df)), idx.size) | 1
    q25 = _gamma_ppf(0.25, n_seg)
    base = _running_quantile(r, k, 0.25) / q25
    rel = r / np.where(base > 0, base, np.inf)
    seed = max(params.broad_min_ratio, _gamma_isf(float(params.line_false_alarm / idx.size), n_seg))
    ext = max(params.broad_extend_ratio, _gamma_isf(float(params.line_extend_false_alarm), n_seg))
    lab, nlab = ndimage.label(rel > ext)
    if nlab:
        peak = ndimage.maximum(rel, lab, index=np.arange(1, nlab + 1))
        good = np.flatnonzero(peak > seed) + 1
        out[idx[np.isin(lab, good)]] = True
    return out


def _weighted_col_mean(P: npt.NDArray[np.float64], sx_u: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Compute ``np.mean(P / sx_u[:, None], axis=0)`` via chunked BLAS dgemv (0 large allocs, <1e-15 err)."""
    n_rows = P.shape[0]
    inv_sx = (1.0 / n_rows) / sx_u
    if n_rows <= 512:
        return inv_sx @ P
    out = np.zeros(P.shape[1], dtype=np.float64)
    for b0 in range(0, n_rows, 512):
        b1 = min(b0 + 512, n_rows)
        out += inv_sx[b0:b1] @ P[b0:b1]
    return out


def estimate_noise(
    data: npt.NDArray[np.float64],
    window: npt.NDArray[np.floating],
    mask: npt.NDArray[np.bool_],
    *,
    fmin: float,
    band: float,
    epoch: float,
    n0: int,
    guard: float,
    params: NoiseParams,
) -> NoiseEstimate:
    """Estimate Sx per segment, the band's lines and the global ``sqrt_sx``.

    Parameters
    ----------
    data, window, mask
        The band product's arrays (sample k at ``epoch + (n0 + k)/(2 band)``).
    guard
        Width (Hz) of the channelizer's roll-off at each band edge.
    """
    fs = 2.0 * band
    seg_n = int(round(params.segment * fs))
    if abs(seg_n - params.segment * fs) > 1e-6 or seg_n < 8:
        raise ValueError(f"noise segment {params.segment} s is not a whole number of samples at {fs} Hz")
    freqs = np.fft.rfftfreq(seg_n, 1.0 / fs)
    df = freqs[1]
    flat = (freqs >= guard + df) & (freqs <= band - guard - df)
    if flat.sum() < 8:
        raise ValueError("band too narrow for the noise estimate")
    taper, taper2, t2 = _kaiser_taper(seg_n, float(params.taper_beta))
    halfwidth = int(np.ceil(np.sqrt(1.0 + (params.taper_beta / np.pi) ** 2)))  # main-lobe half-width, bins

    data_arr = np.asarray(data, dtype=np.float64)
    win_arr = np.asarray(window)
    if win_arr.dtype not in (np.float32, np.float64):
        win_arr = np.asarray(win_arr, dtype=np.float64)
    mask_arr = np.asarray(mask, dtype=np.bool_)

    m_first = int(np.ceil(n0 / seg_n))
    m_last = int(np.floor((n0 + data_arr.size) / seg_n))  # exclusive
    nseg = max(0, m_last - m_first)
    a0 = m_first * seg_n - n0
    if nseg:
        duty, live = _segment_duty_live_nb(win_arr, a0, nseg, seg_n, taper2, t2)
    else:
        duty = np.zeros(0, dtype=np.float64)
        live = np.zeros(0, dtype=np.float64)
    starts_a = epoch + (m_first + np.arange(nseg)) * seg_n / fs
    used = np.flatnonzero((live >= params.min_duty) & (duty > 0))
    sx = np.full(nseg, np.nan)
    ratio = np.full(freqs.size, np.nan)
    line_bins = np.zeros(freqs.size, dtype=bool)
    if used.size:
        n_used = int(used.size)
        n_freq = int(freqs.size)
        P = np.empty((n_used, n_freq), dtype=np.float64)
        batch_sz = min(256, n_used)
        X_batch = np.empty((batch_sz, seg_n), dtype=np.float64)
        F_batch = np.empty((batch_sz, n_freq), dtype=np.complex128)
        fs_t2 = fs * t2
        for b0 in range(0, n_used, batch_sz):
            b1 = min(b0 + batch_sz, n_used)
            blen = b1 - b0
            xb = X_batch if blen == batch_sz else X_batch[:blen]
            fb = F_batch if blen == batch_sz else F_batch[:blen]
            _fill_tapered_batch_nb(data_arr, a0, seg_n, used, b0, b1, taper, xb)
            _rfft_2d_axis1(xb, out=fb)
            _periodogram_batch_nb(fb, duty, used, b0, b1, fs_t2, P)
        del X_batch, F_batch

        keep = flat.copy()
        sx_u = _row_medians_masked_nb(P, np.flatnonzero(keep))  # first pass: median of exponential bins
        skirt = np.ones(2 * halfwidth + 1, dtype=bool)
        for _ in range(3):
            ratio = _weighted_col_mean(P, sx_u)
            line_bins = find_lines(ratio, flat, n_used, params)
            grown = ndimage.binary_dilation(line_bins, structure=skirt)
            # broad features, against a wide baseline of the bins that are not narrow lines
            broad_bins = find_broad_lines(ratio, flat & ~grown, n_used, df, params)
            grown |= ndimage.binary_dilation(broad_bins, structure=skirt)
            keep_new = flat & ~grown
            keep_idx = np.flatnonzero(keep_new)
            if keep_idx.size < 8:
                break
            keep = keep_new
            sx_u = _row_means_masked_nb(P, keep_idx)
        ratio = _weighted_col_mean(P, sx_u)
        sx[used] = sx_u
        line_bins = flat & ~keep
        del P

    ok = np.isfinite(sx)
    if ok.any():
        wts = duty[ok]
        sx_ok = sx[ok]
        wts_sum = float(np.sum(wts))
        mean_sx = float(np.sum(wts * sx_ok) / wts_sum)
        harm_sx = float(wts_sum / np.sum(wts / sx_ok))
        med_sx = float(np.median(sx_ok))
        var_val, n_good = _masked_variance_nb(data_arr, win_arr, mask_arr)
        var_ratio = float(var_val / (mean_sx * band)) if n_good > 10 else float("nan")
    else:
        mean_sx = harm_sx = med_sx = var_ratio = float("nan")

    seeds = find_lines(ratio, flat, max(int(used.size), 1), params) if used.size else np.zeros(freqs.size, bool)
    lab, nlab = ndimage.label(seeds)
    peaks = (np.array(ndimage.maximum_position(ratio, lab, index=np.arange(1, nlab + 1)), dtype=np.int64).ravel()
             if nlab else np.zeros(0, np.int64))
    # broad features: the runs of excluded bins that hold a broad-line bin
    b_lo = b_hi = b_peak = np.zeros(0)
    if used.size:
        narrow = ndimage.binary_dilation(seeds, structure=np.ones(2 * halfwidth + 1, dtype=bool))
        broad_bins = find_broad_lines(ratio, flat & ~narrow, int(used.size), df, params)
        blab, nb = ndimage.label(broad_bins)
        if nb:
            sl = ndimage.find_objects(blab)
            b_lo = np.array([fmin + freqs[s_[0].start] for s_ in sl])
            b_hi = np.array([fmin + freqs[s_[0].stop - 1] for s_ in sl])
            b_peak = np.array(ndimage.maximum(ratio, blab, index=np.arange(1, nb + 1)), dtype=np.float64).ravel()
    return NoiseEstimate(
        sqrt_sx=float(np.sqrt(mean_sx)),
        sqrt_sx_harmonic=float(np.sqrt(harm_sx)),
        sqrt_sx_median=float(np.sqrt(med_sx)),
        segments={
            "gps_start": starts_a,
            "duration": np.full(nseg, float(params.segment)),
            "duty": duty,
            "live": live,
            "sx": sx,
        },
        spectrum={"freq": fmin + freqs, "ratio": ratio, "flat": flat, "excluded": line_bins},
        lines={"freq": fmin + freqs[peaks], "ratio": ratio[peaks] if peaks.size else np.zeros(0)},
        broad_lines={"freq_lo": b_lo, "freq_hi": b_hi, "ratio": b_peak},
        variance_ratio=var_ratio,
        n_segments_used=int(used.size),
        line_bins=line_bins,
    )


def gwosc_antialias_gain(f: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Amplitude gain of the GWOSC 16 -> 4 kHz decimation at frequency *f* (Hz).

    GWOSC made the 4 kHz files with ``scipy.signal.decimate(q=4)`` defaults
    (Chebyshev I, order 8, 0.05 dB ripple, applied forwards and backwards), so
    the strain is scaled by ``|H(f)|^2``: within 1.2 % of 1 below 1.5 kHz
    (passband ripple, 0.989-1.000), 0.78 at 1700 Hz, 0.0071 at 1991 Hz
    (measured on hardware injection P14). Signal and noise are scaled
    together, so SNR is unchanged, but absolute amplitudes must include this
    factor, above ~1.6 kHz especially.
    """
    b, a = signal.cheby1(8, 0.05, 0.8 / 4)
    _, h = signal.freqz(b, a, worN=np.atleast_1d(np.asarray(f, dtype=np.float64)), fs=16384)
    return np.abs(h) ** 2


def robust_scale(
    data: npt.NDArray[np.float64],
    window: npt.NDArray[np.floating],
    *,
    epoch: float,
    n0: int,
    fs: float,
    segment: float,
    min_live: float = 0.25,
    out: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Per-sample variance scale: ``median(x^2) / 0.4549`` over the live samples of its segment.

    For Gaussian noise this is the variance. A stationary line raises it as
    much as it raises x^2, so lines never look like outliers; a transient
    lasting a small part of the segment leaves it unchanged. Segments with
    fewer than ``min_live`` x segment live samples (window > 0.5) take the
    scale of the nearest segment that has enough (ISSUES.md A15).
    """
    del epoch  # grid origin is encoded in n0
    data_arr = np.asarray(data, dtype=np.float64)
    n = data_arr.size
    if n == 0:
        return out[:0] if out is not None else np.zeros(0, dtype=np.float64)
    win_arr = np.asarray(window)
    if win_arr.dtype not in (np.float32, np.float64):
        win_arr = np.asarray(win_arr, dtype=np.float64)
    seg_n = int(round(segment * fs))
    m0 = n0 // seg_n
    m1 = (n0 + n - 1) // seg_n + 1
    n_segs = m1 - m0
    pad_lo = n0 - m0 * seg_n
    min_count = max(8, int(min_live * seg_n))
    _, _, filled_scale = _init_seg_scales_nb(data_arr, win_arr, n_segs, seg_n, pad_lo, min_count)
    res = out if (out is not None and out.shape == (n,) and out.dtype == np.float64) else np.empty(n, dtype=np.float64)
    _expand_seg_scale_nb(filled_scale, seg_n, pad_lo, res)
    return res


def narrowband_veto(
    data: npt.NDArray[np.float64],
    window: npt.NDArray[np.floating],
    mask: npt.NDArray[np.bool_],
    scale: npt.NDArray[np.float64],
    params: VetoParams,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Zero runs of outlying samples in place (data, window, mask).

    ``z = data^2 / scale`` (see :func:`robust_scale`). A run is a maximal set
    of consecutive samples with ``z > params.extent``; runs whose peak exceeds
    ``params.seed`` are zeroed together with ``params.pad`` samples on each
    side. Padded runs that touch are merged, so each sample is counted once.

    Returns
    -------
    start, stop, peak_z
        Vetoed sample ranges ``[start, stop)`` (indices into *data*), disjoint
        and sorted, and the peak z of each.
    """
    if not params.enabled or data.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    scale_arr = np.asarray(scale, dtype=np.float64)
    max_nb = 4096
    while True:
        res_a, res_b, res_pk, overflow = _narrowband_veto_sample_scale_nb(
            data, window, scale_arr, float(params.extent), float(params.seed), int(params.pad), max_nb
        )
        if not overflow:
            break
        max_nb *= 8
    if res_a.size > 0:
        _zero_ranges_nb(data, window, mask, res_a, res_b)
    return res_a, res_b, res_pk


def _prepare_ep_scales(
    n: int, fs: float, params: VetoParams, min_live: float
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64], list[int], int]:
    """Build active excess-power window arrays and exact lower-bound prefilter thresholds."""
    Ws: list[int] = []
    steps: list[int] = []
    pre_thrs: list[float] = []
    k_mins: list[int] = []
    p_max = float(params.excess_false_alarm)
    for t in sorted(params.excess_scales):
        W = max(2, int(round(t * fs)))
        if W > n:
            continue
        Ws.append(W)
        steps.append(max(1, W // 4))
        k_min = max(1, int(math.floor(min_live * W)))
        k_mins.append(k_min)
        pre_thrs.append(_chi2_min_bound(W, k_min, p_max))
    if not Ws:
        empty_i = np.zeros(0, dtype=np.int64)
        return empty_i, empty_i, np.zeros(0, dtype=np.float64), [], 2
    W_max = max(Ws)
    R = 1
    while R <= W_max:
        R <<= 1
    return (
        np.array(Ws, dtype=np.int64),
        np.array(steps, dtype=np.int64),
        np.array(pre_thrs, dtype=np.float64),
        k_mins,
        R,
    )


def _filter_ep_scale_candidates(
    m_idx: int,
    W: int,
    k_min: int,
    n_ok: int,
    false_alarm: float,
    cand_s: npt.NDArray[np.int64],
    cand_a: npt.NDArray[np.int64],
    cand_k: npt.NDArray[np.int64],
    cand_m: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], list[tuple[int, int, float]]]:
    """Exact chi2.isf test on prefiltered candidates for scale *m_idx*."""
    if n_ok <= 0 or cand_s.size == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, []
    p = float(false_alarm) / int(n_ok)
    strict_min = _chi2_min_bound(W, k_min, p)
    sel = np.flatnonzero((cand_s == m_idx) & (cand_m > strict_min))
    if sel.size == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, []
    hit_starts: list[int] = []
    hit_stops: list[int] = []
    hits: list[tuple[int, int, float]] = []
    for idx in sel:
        mv = float(cand_m[idx])
        kv = int(cand_k[idx])
        if mv > _chi2_mean_thr(kv, p):
            a = int(cand_a[idx])
            hit_starts.append(a)
            hit_stops.append(a + W)
            hits.append((a, a + W, mv))
    if not hits:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, []
    return np.array(hit_starts, dtype=np.int64), np.array(hit_stops, dtype=np.int64), hits


def _merge_intervals(
    hits: list[tuple[int, int, float]]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    if not hits:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64)
    hits.sort()
    ranges: list[list[float]] = []
    for a, b, m in hits:
        if ranges and a <= ranges[-1][1]:
            if b > ranges[-1][1]:
                ranges[-1][1] = b
            if m > ranges[-1][2]:
                ranges[-1][2] = m
        else:
            ranges.append([a, b, m])
    return (
        np.array([r[0] for r in ranges], np.int64),
        np.array([r[1] for r in ranges], np.int64),
        np.array([r[2] for r in ranges], np.float64),
    )


def excess_power_veto(
    data: npt.NDArray[np.float64],
    window: npt.NDArray[np.floating],
    mask: npt.NDArray[np.bool_],
    scale: npt.NDArray[np.float64],
    fs: float,
    params: VetoParams,
    *,
    min_live: float = 0.75,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Zero windows of raised in-band power in place (data, window, mask).

    For each length t in ``params.excess_scales``, shortest first, windows of
    ``W = max(2, t fs)`` samples step by W/4. A window with at least
    ``min_live`` W live samples whose mean ``z = data^2 / scale`` over its k
    live samples exceeds ``chi2.isf(p, k) / k`` is zeroed, with p the
    false-alarm probability per band and length divided by the number of
    windows. Samples zeroed at one
    length are not live at the next, so an episode is cut at the shortest
    length that sees it. For Gaussian noise the expected loss is about
    ``excess_false_alarm`` windows per length per band.

    Returns
    -------
    start, stop, mean_z
        Zeroed sample ranges (disjoint, sorted) and the largest window mean in each.
    """
    if not params.enabled or not params.excess_scales or data.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    W_arr, step_arr, pre_thr_arr, k_mins, _ = _prepare_ep_scales(data.size, fs, params, min_live)
    M = int(W_arr.size)
    if M == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)

    scale_arr = np.asarray(scale, dtype=np.float64)
    all_hits: list[tuple[int, int, float]] = []
    cur = 0
    max_cand = 65536
    while cur < M:
        sub_W = W_arr[cur:]
        sub_step = step_arr[cur:]
        sub_pre = pre_thr_arr[cur:]
        W_max = int(sub_W.max())
        sub_R = 1
        while sub_R <= W_max:
            sub_R <<= 1
        while True:
            n_ok_arr, cand_s, cand_a, cand_k, cand_m, overflow = _ep_scan_sample_scale_nb(
                data, window, scale_arr, sub_W, sub_step, sub_pre, float(min_live), sub_R, max_cand
            )
            if not overflow:
                break
            max_cand *= 8
        rescan = False
        for rel_m in range(sub_W.size):
            abs_m = cur + rel_m
            hs, he, sc_hits = _filter_ep_scale_candidates(
                rel_m,
                int(W_arr[abs_m]),
                k_mins[abs_m],
                int(n_ok_arr[rel_m]),
                params.excess_false_alarm,
                cand_s,
                cand_a,
                cand_k,
                cand_m,
            )
            if sc_hits:
                all_hits.extend(sc_hits)
                _zero_ranges_nb(data, window, mask, hs, he)
                cur = abs_m + 1
                rescan = True
                break
        if not rescan:
            break

    return _merge_intervals(all_hits)


def mean_psd(
    strain: npt.NDArray[np.floating],
    gps_start: int,
    fs: int,
    stretches: Sequence[tuple[int, int]],
    gate_spans: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    *,
    seg: int,
    edge: float,
) -> tuple[npt.NDArray[np.float64], int]:
    """Sum of one-sided Hann periodograms (density) of *seg* s segments, and their count.

    Segments lie inside the stretches, *edge* s from their ends, and overlap
    no gate span (``(starts, ends)`` in GPS), so neither tapers nor gates
    smear lines into the estimate. *strain* starts at integer GPS *gps_start*.
    """
    nper = int(seg * fs)
    win, w2_sum = _hann_window(nper)
    scale = 2.0 / (fs * w2_sum)
    n_freq = nper // 2 + 1
    total = np.zeros(n_freq, dtype=np.float64)
    count = 0
    g0, g1 = gate_spans
    order = np.argsort(g0)
    g0_s = np.asarray(g0, dtype=np.float64)[order]
    g1_s = np.maximum.accumulate(np.asarray(g1, dtype=np.float64)[order]) if len(g1) else np.asarray(g1, dtype=np.float64)
    strain_arr = np.asarray(strain)
    if strain_arr.dtype not in (np.float32, np.float64):
        strain_arr = np.asarray(strain_arr, dtype=np.float64)
    buf = np.empty(nper, dtype=np.float64)
    fft_buf = np.empty(n_freq, dtype=np.complex128)
    for a, b in stretches:
        t = a + edge
        b_lim = b - edge
        while t + seg <= b_lim:
            k = int(np.searchsorted(g0_s, t + seg))
            if k == 0 or g1_s[k - 1] <= t:
                i0 = int(round((t - gps_start) * fs))
                _taper_segment_nb(strain_arr, i0, win, buf)
                _rfft_1d(buf, out=fft_buf)
                _accum_psd_nb(fft_buf, scale, total)
                count += 1
            t += seg
    return total, count


_SORTED_FREQS_CACHE: tuple[int, int, float, float, bool] = (0, 0, 0.0, 0.0, False)


def _freqs_is_sorted(freqs: npt.NDArray[np.float64]) -> bool:
    global _SORTED_FREQS_CACHE
    n = freqs.size
    if n < 2:
        return True
    if n <= 512:
        return bool(_is_nondecreasing_nb(freqs))
    key = (id(freqs), n, float(freqs[0]), float(freqs[-1]))
    if _SORTED_FREQS_CACHE[:4] == key:
        return _SORTED_FREQS_CACHE[4]
    is_s = bool(_is_nondecreasing_nb(freqs))
    _SORTED_FREQS_CACHE = (*key, is_s)
    return is_s


def inband_shape(
    freqs: npt.NDArray[np.float64],
    psd: npt.NDArray[np.float64],
    n_avg: int,
    fmin: float,
    band: float,
    *,
    min_change: float = 0.01,
    margin: float = 0.25,
    min_halfwidth: float = 0.25,
    max_range: float = 10.0,
    max_misfit: float = 0.05,
) -> tuple[float, ...] | None:
    """Smooth shape ``log S = c + a1 u + a2 u^2 (+ a3 u^3)`` (u = f - fc) of a mean PSD across one band.

    Fitted on ``fc +- max(B/2 + margin B, min_halfwidth)`` (a cubic when that
    holds 40 or more bins, else a quadratic), with lines (bins more than 3
    robust sigma above the fit) dropped iteratively. Returns
    ``(fc, a1, a2[, a3])``, or None if the fitted PSD changes by less than
    *min_change* across the band, the change is not significant (chi-square
    of the coefficients below 25), or there are too few bins. Also None when
    the shape is not a smooth floor: the fit changes S by more than
    *max_range* times across the band, or misses the kept bins by more than
    *max_misfit* rms beyond their statistical scatter (a band dominated by a
    strong line's skirt, where flattening would amplify the band edges).
    """
    fc = fmin + band / 2
    hw = max(band / 2 + margin * band, min_halfwidth)
    freqs_arr = np.asarray(freqs, dtype=np.float64)
    psd_arr = np.asarray(psd, dtype=np.float64)
    if freqs_arr.size > 64 and _freqs_is_sorted(freqs_arr):
        i0 = max(0, int(np.searchsorted(freqs_arr, fc - hw, side="left")) - 2)
        i1 = min(freqs_arr.size, int(np.searchsorted(freqs_arr, fc + hw, side="right")) + 2)
        f_sub = freqs_arr[i0:i1]
        p_sub = psd_arr[i0:i1]
        sel = (np.abs(f_sub - fc) <= hw) & (p_sub > 0)
        if sel.sum() < 6:
            return None
        u = f_sub[sel] - fc
        y = np.log(p_sub[sel])
    else:
        sel = (np.abs(freqs_arr - fc) <= hw) & (psd_arr > 0)
        if sel.sum() < 6:
            return None
        u = freqs_arr[sel] - fc
        y = np.log(psd_arr[sel])
    keep = np.ones(u.size, dtype=bool)
    deg = 3 if u.size >= 40 else (2 if u.size >= 8 else 1)
    coef = np.zeros(deg + 1)
    sig = 1.0
    for _ in range(8):
        if keep.sum() < deg + 4:
            return None
        coef = np.polyfit(u[keep], y[keep], deg)
        r = y - np.polyval(coef, u)
        rk = r[keep]
        sig = max(1.4826 * float(np.median(np.abs(rk - np.median(rk)))), 1.0 / np.sqrt(max(n_avg, 1)))
        new = (r < 3.0 * sig) & (r > -6.0 * sig)
        if np.array_equal(new, keep):
            break
        keep = new
    a = coef[::-1][1:]  # a1, a2, ...
    A = np.stack([u[keep] ** k for k in range(1, deg + 1)], axis=1)
    A = A - A.mean(axis=0)
    chi2 = float(a @ (A.T @ A) @ a) / sig**2
    grid = np.linspace(-band / 2, band / 2, 65)
    rel = sum(ak * grid ** (k + 1) for k, ak in enumerate(a))
    if np.max(np.abs(rel)) < np.log1p(min_change) or chi2 < 25.0:
        return None
    misfit = np.sqrt(max(sig**2 - 1.0 / max(n_avg, 1), 0.0))
    if np.ptp(rel) > np.log(max_range) or misfit > max_misfit:
        return None
    return (float(fc), *[float(x) for x in a])


def veto_band(
    data: npt.NDArray[np.float64],
    window: npt.NDArray[np.floating],
    mask: npt.NDArray[np.bool_],
    *,
    epoch: float,
    n0: int,
    fs: float,
    segment: float,
    params: VetoParams,
    max_passes: int = 6,
    scale_out: npt.NDArray[np.float64] | None = None,
) -> tuple[dict[str, npt.NDArray], dict[str, npt.NDArray], npt.NDArray[np.float64], int]:
    """Narrowband and excess-power vetoes, repeated until nothing new is vetoed (in place).

    A burst that fills most of a noise segment (a line ringing up at lock loss)
    inflates the segment's robust variance, so one pass removes only its core.
    Each pass recomputes the variance without the samples vetoed so far
    (ISSUES.md A9 follow-up, found on O4a).

    Returns
    -------
    narrow, excess
        ``{"start", "stop", "peak"}`` sample ranges of each veto (disjoint, sorted).
    scale
        The final per-sample variance scale.
    passes
        Number of passes run.
    """
    n = data.size
    if n == 0 or not params.enabled or max_passes <= 0:
        scale_arr = robust_scale(data, window, epoch=epoch, n0=n0, fs=fs, segment=segment, out=scale_out)
        passes = 1 if (max_passes >= 1 and (n == 0 or not params.enabled)) else 0
        empty = {"start": np.zeros(0, np.int64), "stop": np.zeros(0, np.int64), "peak": np.zeros(0, np.float64)}
        return dict(empty), dict(empty), scale_arr, passes

    seg_n = int(round(segment * fs))
    m0 = n0 // seg_n
    m1 = (n0 + n - 1) // seg_n + 1
    n_segs = m1 - m0
    pad_lo = n0 - m0 * seg_n
    min_count = max(8, int(0.25 * seg_n))

    raw_scale, raw_ok, filled_scale = _init_seg_scales_nb(data, window, n_segs, seg_n, pad_lo, min_count)
    dirty = np.zeros(n_segs, dtype=np.bool_)

    W_arr, step_arr, pre_thr_arr, k_mins, R = _prepare_ep_scales(n, fs, params, 0.75)
    M = int(W_arr.size)
    extent = float(params.extent)
    seed = float(params.seed)
    pad = int(params.pad)

    acc_nb: list[tuple[int, int, float]] = []
    acc_ep: list[tuple[int, int, float]] = []
    passes = 0
    max_nb = 4096
    max_cand = 65536

    for passes in range(1, max_passes + 1):
        while True:
            nb_a, nb_b, nb_pk, n_ok_arr, cand_s, cand_a, cand_k, cand_m, nb_ovf, cand_ovf = _fused_nb_ep_seg_scale_nb(
                data, window, filled_scale, seg_n, pad_lo, extent, seed, pad, W_arr, step_arr, pre_thr_arr, 0.75, R,
                max_nb, max_cand,
            )
            if not nb_ovf and not cand_ovf:
                break
            if nb_ovf:
                max_nb *= 8
            if cand_ovf:
                max_cand *= 8

        n_nb_hits = int(nb_a.size)
        if n_nb_hits > 0:
            _zero_ranges_nb(data, window, mask, nb_a, nb_b)
            _mark_dirty_ranges_nb(dirty, nb_a, nb_b, seg_n, pad_lo)
            acc_nb.extend(zip(nb_a.tolist(), nb_b.tolist(), nb_pk.tolist()))

        pass_ep_hits: list[tuple[int, int, float]] = []
        if M > 0:
            if n_nb_hits == 0:
                cur = 0
                rescan = False
                for rel_m in range(M):
                    hs, he, sc_hits = _filter_ep_scale_candidates(
                        rel_m,
                        int(W_arr[rel_m]),
                        k_mins[rel_m],
                        int(n_ok_arr[rel_m]),
                        params.excess_false_alarm,
                        cand_s,
                        cand_a,
                        cand_k,
                        cand_m,
                    )
                    if sc_hits:
                        pass_ep_hits.extend(sc_hits)
                        _zero_ranges_nb(data, window, mask, hs, he)
                        _mark_dirty_ranges_nb(dirty, hs, he, seg_n, pad_lo)
                        cur = rel_m + 1
                        rescan = True
                        break
                if not rescan:
                    cur = M
            else:
                cur = 0

            while cur < M:
                sub_W = np.ascontiguousarray(W_arr[cur:])
                sub_step = np.ascontiguousarray(step_arr[cur:])
                sub_pre = np.ascontiguousarray(pre_thr_arr[cur:])
                W_max = int(sub_W.max())
                sub_R = 1
                while sub_R <= W_max:
                    sub_R <<= 1
                while True:
                    n_ok_sub, cs_sub, ca_sub, ck_sub, cm_sub, cand_ovf = _ep_scan_seg_scale_nb(
                        data, window, filled_scale, seg_n, pad_lo, sub_W, sub_step, sub_pre, 0.75, sub_R, max_cand
                    )
                    if not cand_ovf:
                        break
                    max_cand *= 8
                rescan = False
                for rel_m in range(sub_W.size):
                    abs_m = cur + rel_m
                    hs, he, sc_hits = _filter_ep_scale_candidates(
                        rel_m,
                        int(W_arr[abs_m]),
                        k_mins[abs_m],
                        int(n_ok_sub[rel_m]),
                        params.excess_false_alarm,
                        cs_sub,
                        ca_sub,
                        ck_sub,
                        cm_sub,
                    )
                    if sc_hits:
                        pass_ep_hits.extend(sc_hits)
                        _zero_ranges_nb(data, window, mask, hs, he)
                        _mark_dirty_ranges_nb(dirty, hs, he, seg_n, pad_lo)
                        cur = abs_m + 1
                        rescan = True
                        break
                if not rescan:
                    break

        if pass_ep_hits:
            xa, xb, xm = _merge_intervals(pass_ep_hits)
            acc_ep.extend(zip(xa.tolist(), xb.tolist(), xm.tolist()))
            n_ep_hits = int(xa.size)
        else:
            n_ep_hits = 0

        if n_nb_hits == 0 and n_ep_hits == 0:
            break
        _update_dirty_seg_scales_nb(data, window, dirty, raw_scale, raw_ok, filled_scale, seg_n, pad_lo, min_count)

    scale_arr = (
        scale_out
        if (scale_out is not None and scale_out.shape == (n,) and scale_out.dtype == np.float64)
        else np.empty(n, dtype=np.float64)
    )
    _expand_seg_scale_nb(filled_scale, seg_n, pad_lo, scale_arr)

    na_m, nb_m, np_m = _merge_intervals(acc_nb)
    ea_m, eb_m, ep_m = _merge_intervals(acc_ep)
    return (
        {"start": na_m, "stop": nb_m, "peak": np_m},
        {"start": ea_m, "stop": eb_m, "peak": ep_m},
        scale_arr,
        passes,
    )


def segment_veto(
    data: npt.NDArray[np.float64],
    window: npt.NDArray[np.floating],
    mask: npt.NDArray[np.bool_],
    noise: NoiseEstimate,
    *,
    epoch: float,
    n0: int,
    fs: float,
    ratio: float,
    params: NoiseParams,
) -> dict[str, npt.NDArray[np.float64]]:
    """Drop the noise segments whose Sx exceeds *ratio* times the band's median (in place; ISSUES.md R9).

    In a band with a strong line, a few segments in which the line rings up or
    is switched carry most of the band's noise power: on O4a H1, 14 of 7682
    segments made the band of the 102.13 Hz calibration line 16 times noisier
    in the mean. A search that adds all segments with equal weight gains from
    dropping any segment above about twice the mean, so a large *ratio* only
    removes what is far beyond help.

    Segments with less than ``NoiseParams.min_duty`` of data have no Sx in
    *noise* and do not enter ``sqrt_sx``, but the search sees them, and they
    are the starts and ends of locks, where violin modes ring most. Their
    noise is measured on the piece itself: Kaiser taper over its live span,
    the band's line-free bins with the lines widened by the piece's coarser
    resolution. A piece with less than :data:`PARTIAL_MIN_LIVE` of a segment,
    or with too little line-free band left, cannot be measured and stays.

    Returns
    -------
    ``{"gps_start", "duration", "ratio"}`` of the dropped segments; estimate
    the noise again if there are any.
    """
    seg = noise.segments
    sx = np.array(seg["sx"], dtype=np.float64)
    ok = np.isfinite(sx)
    out = {"gps_start": np.zeros(0), "duration": np.zeros(0), "ratio": np.zeros(0)}
    if not ok.any():
        return out
    med = float(np.median(sx[ok]))
    seg_n = int(round(params.segment * fs))
    a0 = int(round((seg["gps_start"][0] - epoch) * fs)) - n0
    flat = np.asarray(noise.spectrum["flat"], dtype=np.bool_)
    excluded = np.asarray(noise.spectrum["excluded"], dtype=np.bool_)
    dist_excl = _dist_to_true_nb(excluded)
    halfwidth = int(np.ceil(np.sqrt(1.0 + (params.taper_beta / np.pi) ** 2)))  # main-lobe half-width, bins
    edges = np.flatnonzero(flat)
    min_keep = max(8, 0.1 * int(flat.sum()))

    partial_idx = np.flatnonzero(~ok & (seg["live"] >= PARTIAL_MIN_LIVE))
    if partial_idx.size:
        seg_buf = np.zeros(seg_n, dtype=np.float64)
        fft_buf = np.empty(seg_n // 2 + 1, dtype=np.complex128)
        beta = float(params.taper_beta)
        for m in partial_idx:
            a = a0 + int(m) * seg_n
            w = np.asarray(window[a : a + seg_n], dtype=np.float64)
            lv = np.flatnonzero(w > 0)
            if lv.size == 0:
                continue
            i0, i1 = int(lv[0]), int(lv[-1]) + 1
            L = i1 - i0
            if L < 8:
                continue
            grow = int(np.ceil(halfwidth * seg_n / L))  # the piece resolves seg_n / (i1 - i0) bins
            keep = flat & (dist_excl > grow)
            keep[: edges[0] + grow] = False
            keep[max(edges[-1] - grow + 1, 0) :] = False
            if int(keep.sum()) < min_keep:
                continue
            taper, taper2, _ = _kaiser_taper(L, beta)
            w_sub = w[i0:i1]
            denom = fs * float(np.dot(w_sub * w_sub, taper2))
            seg_buf[:L] = data[a + i0 : a + i1] * taper
            seg_buf[L:] = 0.0
            _rfft_1d(seg_buf, out=fft_buf)
            F_keep = fft_buf[keep]
            sx[m] = float(2.0 * np.mean(F_keep.real * F_keep.real + F_keep.imag * F_keep.imag) / denom)

    loud = np.flatnonzero(np.isfinite(sx) & (sx > ratio * med))
    for m in loud:
        a = a0 + int(m) * seg_n
        data[a : a + seg_n] = 0.0
        window[a : a + seg_n] = 0.0
        mask[a : a + seg_n] = False
    if loud.size:
        out = {
            "gps_start": seg["gps_start"][loud].astype(np.float64),
            "duration": seg["duration"][loud].astype(np.float64),
            "ratio": sx[loud] / med,
        }
    return out
