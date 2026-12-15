"""Broadband conditioning of 4 kHz strain: DQ stretches, zero-phase high-pass,
edge tapers and transient gating (ISSUES.md C1, C4, C6).

Each contiguous run of GWOSC files is processed as one series, so file
boundaries are never data edges. Per run:

1. **DQ stretches.** Runs of seconds where every requested DQ bit passes.
   Stretches shorter than ``min_stretch`` are dropped. Everything outside the
   kept stretches is zero.
2. **Zero-phase high-pass**, per stretch: a linear-phase Kaiser FIR
   (stopband <= 10 Hz at 120 dB, passband >= 15 Hz, ripple ~1e-6) applied
   centred, with odd-reflection padding at the stretch ends so no step is
   filtered. GWOSC strain is dominated by a 7.93 Hz line and 8-12 Hz noise
   about 110 dB above the 100 Hz floor. Without this filter, every window
   (gap edge, gate) smears that content into the analysis bands.
3. **Edge taper**: a half-Hann ramp of ``edge_taper`` s at both ends of each
   stretch.
4. **Gating.** Each file is searched for loud transients with
   ``gate_context`` s of neighbouring data: median-Welch PSD, FIR whitening
   over 20-1700 Hz, robust sigma, and a dual threshold (seed at
   ``threshold`` sigma, extent at ``low_threshold`` sigma). Each transient is
   zeroed from ``gate_pad`` s before its first to ``gate_pad`` s after its
   last crossing, with ``gate_taper`` s Hann tapers outside (inverse Tukey).
   One gate list (GPS) then applies to every band.
5. **Line fill.** A gate also removes the strong lines for its ~10 s, which
   spreads their power over about +-0.25 Hz. When the channelizer reads a
   block, the narrowband content around every strong line is interpolated
   across the block's gates and put back (:func:`fill_lines`), so the gates
   remove only the rest.

The total multiplicative window of the broadband noise is
``W(t) = DQ stretch x edge taper x gates``. The conditioned strain written per
run is ``high-passed strain x DQ stretch x edge taper``; gates are applied
when the channelizer reads it (:class:`ConditionedStrain`), so the gate list
can be stored and re-applied exactly.

Defaults are the values validated on the 56 local O3a H1 files (see
``docs/cleaning_report.md``): 274 gates at T = 20 (5.25 per hour), 0.23 % of
DQ-good time lost, no gate on coloured Gaussian noise, software CWs
recovered with amplitude 1.000 +- 0.01 through the gates.
"""
from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import h5py
import numba
import numpy as np
import numpy.typing as npt
from scipy import signal
from scipy.signal.windows import hann

from . import _fft
from .inventory import RawFile

__all__ = [
    "ConditionedRun",
    "ConditionedStrain",
    "Gate",
    "GateParams",
    "RunData",
    "block_psd",
    "check_run_stretches",
    "check_strain",
    "check_strain_array",
    "condition_run",
    "condition_stretch_chunk",
    "design_highpass",
    "detect_gates",
    "detect_gates_run",
    "edge_ramp",
    "fill_lines",
    "gate_window",
    "good_stretches",
    "highpass_zero_phase",
    "output_window",
    "warmup_broadband",
    "whitening_filter",
]

logger = logging.getLogger(__name__)

_ROBUST_SIGMA = 1.482602218505602  # 1 / Phi^-1(3/4): sigma of a Gaussian from median |x|


# ----------------------------------------------------------------------------
# Compiled Numba kernels (zero large temp allocations, GIL-free, disk-cached)
# ----------------------------------------------------------------------------
@numba.njit(nogil=True, cache=True)
def _check_strain_1hz_kernel(
    x: npt.NDArray[np.floating],
    good_1hz: npt.NDArray[np.bool_],
    fs: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Single-pass 1-Hz non-finite and constant-second detector matching :func:`check_strain`."""
    n_sec = good_1hz.shape[0]
    nf_buf = np.empty(n_sec, dtype=np.int64)
    cs_buf = np.empty(n_sec, dtype=np.int64)
    n_nf = 0
    n_cs = 0
    for s in range(n_sec):
        if not good_1hz[s]:
            continue
        base = s * fs
        v0 = float(x[base])
        if not math.isfinite(v0):
            nf_buf[n_nf] = s
            n_nf += 1
            continue
        vmin = v0
        vmax = v0
        is_fin = True
        for k in range(1, fs):
            v = float(x[base + k])
            if not math.isfinite(v):
                is_fin = False
                break
            if v < vmin:
                vmin = v
            elif v > vmax:
                vmax = v
        if not is_fin:
            nf_buf[n_nf] = s
            n_nf += 1
        elif vmin == vmax:
            cs_buf[n_cs] = s
            n_cs += 1
    return nf_buf[:n_nf].copy(), cs_buf[:n_cs].copy()


@numba.njit(nogil=True, cache=True)
def _any_lt_one_kernel(w: npt.NDArray[np.floating]) -> bool:
    for i in range(w.shape[0]):
        if w[i] < 1.0:
            return True
    return False


@numba.njit(nogil=True, cache=True)
def _max_abs_kernel(x: npt.NDArray[np.float64]) -> float:
    m = 0.0
    for i in range(x.shape[0]):
        v = abs(x[i])
        if v > m:
            m = v
    return m


@numba.njit(nogil=True, cache=True)
def _taper_to_f64_kernel(
    x: npt.NDArray[np.float64],
    ramp: npt.NDArray[np.float64],
    out: npt.NDArray[np.float64],
) -> None:
    n = x.shape[0]
    m = ramp.shape[0]
    for i in range(m):
        out[i] = x[i] * ramp[i]
    for i in range(m, n - m):
        out[i] = x[i]
    for i in range(n - m, n):
        out[i] = x[i] * ramp[n - 1 - i]


@numba.njit(nogil=True, cache=True)
def _quickselect_f64(arr: npt.NDArray[np.float64], k: int, length: int) -> float:
    """In-place Hoare/Floyd-style quickselect returning ``arr[k]`` on ``arr[:length]``."""
    lo = 0
    hi = length - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        # Median-of-three pivot
        if arr[mid] < arr[lo]:
            arr[lo], arr[mid] = arr[mid], arr[lo]
        if arr[hi] < arr[lo]:
            arr[lo], arr[hi] = arr[hi], arr[lo]
        if arr[mid] < arr[hi]:
            arr[mid], arr[hi] = arr[hi], arr[mid]
        pivot = arr[hi]
        i = lo
        j = hi - 1
        while True:
            while i <= j and arr[i] < pivot:
                i += 1
            while j >= i and arr[j] > pivot:
                j -= 1
            if i >= j:
                break
            arr[i], arr[j] = arr[j], arr[i]
            i += 1
            j -= 1
        arr[i], arr[hi] = arr[hi], arr[i]
        if i == k:
            return arr[k]
        if i < k:
            lo = i + 1
        else:
            hi = i - 1
    return arr[k]


@numba.njit(nogil=True, cache=True)
def _abs2_c128_kernel(X: npt.NDArray[np.complex128], P: npt.NDArray[np.float64]) -> None:
    for i in range(X.shape[0]):
        z = X[i]
        zr = z.real
        zi = z.imag
        P[i] = zr * zr + zi * zi


@numba.njit(nogil=True, cache=True)
def _norm_and_find_bins_f64_kernel(
    P: npt.NDArray[np.float64],
    floors: npt.NDArray[np.float64],
    chunk: int,
    i_lo: int,
    i_hi: int,
    d: int,
    min_ratio: float,
    reach: int,
    local_frac: float,
    cand_idx_buf: npt.NDArray[np.int64],
    cand_val_buf: npt.NDArray[np.float64],
) -> npt.NDArray[np.int64]:
    """Exact float64 floor normalisation + SIMD tile-skip +-d sum + sparse +-reach maximum filter."""
    m = P.shape[0]
    nfull = floors.shape[0]
    for c in range(nfull):
        fl = floors[c]
        base = c * chunk
        if fl > 0.0 and math.isfinite(fl):
            for k in range(chunk):
                v = P[base + k] / fl
                P[base + k] = v if math.isfinite(v) else 0.0
        else:
            for k in range(chunk):
                P[base + k] = 0.0

    fl_last = floors[nfull - 1]
    if fl_last > 0.0 and math.isfinite(fl_last):
        for idx in range(nfull * chunk, m):
            v = P[idx] / fl_last
            P[idx] = v if math.isfinite(v) else 0.0
    else:
        for idx in range(nfull * chunk, m):
            P[idx] = 0.0

    lo_clamp = min(max(0, i_lo), m)
    for idx in range(0, lo_clamp):
        P[idx] = 0.0
    hi_clamp = min(max(0, i_hi), m)
    for idx in range(hi_clamp, m):
        P[idx] = 0.0

    ci = cand_idx_buf
    cv = cand_val_buf
    cap = ci.shape[0]
    n_cand = 0

    TILE = 256
    cs = np.empty(TILE + 2 * d + 2, dtype=np.float64)
    win_len = 2 * d + 1

    for t0 in range(0, m, TILE):
        t1 = min(m, t0 + TILE)
        p_lo = t0 - d
        p_hi = t1 + d
        if p_lo >= 0 and p_hi <= m:
            n_span = p_hi - p_lo
            tot = 0.0
            for k in range(n_span):
                tot += P[p_lo + k]
            if tot <= min_ratio:
                continue
            acc = 0.0
            cs[0] = 0.0
            for k in range(n_span):
                acc += P[p_lo + k]
                cs[k + 1] = acc
        else:
            n_span = p_hi - p_lo
            acc = 0.0
            cs[0] = 0.0
            for k in range(n_span):
                src = p_lo + k
                if 0 <= src < m:
                    acc += P[src]
                cs[k + 1] = acc
            if acc <= min_ratio:
                continue

        n_t = t1 - t0
        if n_cand + n_t > cap:
            new_cap = max(cap * 2, n_cand + n_t + 1024)
            ti = np.empty(new_cap, dtype=np.int64)
            tv = np.empty(new_cap, dtype=np.float64)
            ti[:n_cand] = ci[:n_cand]
            tv[:n_cand] = cv[:n_cand]
            ci = ti
            cv = tv
            cap = new_cap

        for k in range(n_t):
            ws = cs[k + win_len] - cs[k]
            if ws > min_ratio:
                ci[n_cand] = t0 + k
                cv[n_cand] = ws
                n_cand += 1

    if n_cand == 0:
        return np.empty(0, dtype=np.int64)

    dq = np.empty(n_cand, dtype=np.int64)
    head = 0
    tail = 0
    r_ptr = 0
    out_idx = np.empty(n_cand, dtype=np.int64)
    n_out = 0

    for k in range(n_cand):
        pos = ci[k]
        max_pos = pos + reach
        while r_ptr < n_cand and ci[r_ptr] <= max_pos:
            v_new = cv[r_ptr]
            while tail > head and cv[dq[tail - 1]] <= v_new:
                tail -= 1
            dq[tail] = r_ptr
            tail += 1
            r_ptr += 1
        min_pos = pos - reach
        while head < tail and ci[dq[head]] < min_pos:
            head += 1
        if cv[k] > local_frac * cv[dq[head]]:
            out_idx[n_out] = pos
            n_out += 1

    return out_idx[:n_out].copy()


@numba.njit(nogil=True, cache=True)
def _extract_scaled_x0_to_c64_kernel(
    X64: npt.NDArray[np.complex128],
    keep_idx: npt.NDArray[np.int64],
    n_time: int,
    X32_out: npt.NDArray[np.complex64],
    x0_kept_32: npt.NDArray[np.complex64],
) -> float:
    """Extract ``X64[keep_idx]`` scaled into float32 dynamic range ``O(n_time)``, zeroing non-kept bins."""
    k = keep_idx.shape[0]
    max_c = 0.0
    for j in range(k):
        z = X64[keep_idx[j]]
        ar = abs(z.real)
        ai = abs(z.imag)
        if ar > max_c:
            max_c = ar
        if ai > max_c:
            max_c = ai
    if not (max_c > 0.0 and math.isfinite(max_c)):
        return 0.0
    # Scale so max |X32| == n_time (~2.95e7), making time-domain irfft(X32) O(1.0)!
    scale_L = max_c / float(n_time)
    inv_scale_L = float(n_time) / max_c
    for j in range(k):
        z = X64[keep_idx[j]]
        z32 = np.complex64(complex(np.float32(z.real * inv_scale_L), np.float32(z.imag * inv_scale_L)))
        x0_kept_32[j] = z32
    X32_out[:] = np.complex64(0.0)
    for j in range(k):
        X32_out[keep_idx[j]] = x0_kept_32[j]
    return scale_L


@numba.njit(nogil=True, cache=True)
def _pg_hole_taper_kernel(
    w_gate: npt.NDArray[np.floating],
    w_stretch: npt.NDArray[np.floating],
    ramp: npt.NDArray[np.float32],
    buf_t: npt.NDArray[np.float32],
) -> None:
    """In-place ``buf_t[i] *= c[i] * (1 - w_gate[i] * w_stretch[i])`` (avoids re-reading 236 MB *x*!)."""
    n = buf_t.shape[0]
    m = ramp.shape[0]
    for i in range(m):
        hole = np.float32(1.0) - np.float32(w_gate[i]) * np.float32(w_stretch[i])
        buf_t[i] = ramp[i] * hole * buf_t[i]
    for i in range(m, n - m):
        hole = np.float32(1.0) - np.float32(w_gate[i]) * np.float32(w_stretch[i])
        buf_t[i] = hole * buf_t[i]
    for i in range(n - m, n):
        hole = np.float32(1.0) - np.float32(w_gate[i]) * np.float32(w_stretch[i])
        buf_t[i] = ramp[n - 1 - i] * hole * buf_t[i]


@numba.njit(nogil=True, cache=True)
def _restrict_add_x0_kernel(
    X: npt.NDArray[np.complex64],
    keep_idx: npt.NDArray[np.int64],
    x0_kept: npt.NDArray[np.complex64],
    saved: npt.NDArray[np.complex64],
) -> None:
    k = keep_idx.shape[0]
    for j in range(k):
        saved[j] = x0_kept[j] + X[keep_idx[j]]
    X[:] = np.complex64(0.0)
    for j in range(k):
        X[keep_idx[j]] = saved[j]


@numba.njit(nogil=True, cache=True)
def _blend_filled_lines_inplace_kernel(
    y: npt.NDArray[np.float64],
    w_gate: npt.NDArray[np.floating],
    w_stretch: npt.NDArray[np.floating],
    L_scaled: npt.NDArray[np.float32],
    scale: float,
) -> None:
    n = y.shape[0]
    for i in range(n):
        wg = float(w_gate[i])
        if wg < 1.0:
            y[i] += (1.0 - wg) * float(w_stretch[i]) * (scale * float(L_scaled[i]))


@numba.njit(nogil=True, cache=True)
def _collect_abs_slices_kernel(
    hw: npt.NDArray[np.float64],
    starts: npt.NDArray[np.int64],
    stops: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    total = 0
    for k in range(starts.shape[0]):
        total += stops[k] - starts[k]
    out = np.empty(total, dtype=np.float64)
    pos = 0
    for k in range(starts.shape[0]):
        a = starts[k]
        b = stops[k]
        for i in range(a, b):
            out[pos] = abs(hw[i])
            pos += 1
    return out


@numba.njit(nogil=True, cache=True)
def _threshold_allowed_kernel(
    hw: npt.NDArray[np.float64],
    starts: npt.NDArray[np.int64],
    stops: npt.NDArray[np.int64],
    inv_sigma: float,
    lo_thr: float,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    raw_thr = lo_thr / inv_sigma
    count = 0
    for k in range(starts.shape[0]):
        a = starts[k]
        b = stops[k]
        for i in range(a, b):
            if abs(hw[i]) > raw_thr:
                count += 1
    idx = np.empty(count, dtype=np.int64)
    vals = np.empty(count, dtype=np.float64)
    pos = 0
    for k in range(starts.shape[0]):
        a = starts[k]
        b = stops[k]
        for i in range(a, b):
            v = abs(hw[i])
            if v > raw_thr:
                idx[pos] = i
                vals[pos] = v * inv_sigma
                pos += 1
    return idx, vals


def warmup_broadband() -> None:
    """Pre-compile and disk-cache all Numba kernels in :mod:`strainer.conditioning`."""
    x64 = np.ones(64, dtype=np.float64)
    x64[0] = 2.0
    g1 = np.ones(4, dtype=np.bool_)
    _check_strain_1hz_kernel(x64, g1, 16)
    x32 = np.ones(64, dtype=np.float32)
    _check_strain_1hz_kernel(x32, g1, 16)

    w32 = np.ones(64, dtype=np.float32)
    w64 = np.ones(64, dtype=np.float64)
    _any_lt_one_kernel(w32)
    _any_lt_one_kernel(w64)
    _max_abs_kernel(x64)

    ramp64 = np.linspace(0.1, 0.9, 8, dtype=np.float64)
    ramp32 = ramp64.astype(np.float32)
    buf_t64 = np.empty(64, dtype=np.float64)
    _taper_to_f64_kernel(x64, ramp64, buf_t64)

    X128 = np.ones(33, dtype=np.complex128)
    buf_p64 = np.empty(33, dtype=np.float64)
    _abs2_c128_kernel(X128, buf_p64)
    ci_b = np.empty(64, dtype=np.int64)
    cv_b = np.empty(64, dtype=np.float64)
    _norm_and_find_bins_f64_kernel(buf_p64, np.ones(2, dtype=np.float64), 16, 1, 32, 2, 10.0, 4, 0.01, ci_b, cv_b)

    X64 = np.ones(33, dtype=np.complex64)
    x0_k = np.empty(1, dtype=np.complex64)
    saved = np.empty(1, dtype=np.complex64)
    k_arr = np.array([1], dtype=np.int64)
    _extract_scaled_x0_to_c64_kernel(X128, k_arr, 64, X64, x0_k)
    _restrict_add_x0_kernel(X64, k_arr, x0_k, saved)

    buf_t32 = np.empty(64, dtype=np.float32)
    _pg_hole_taper_kernel(w32, w32, ramp32, buf_t32)
    _pg_hole_taper_kernel(w64, w64, ramp32, buf_t32)
    _blend_filled_lines_inplace_kernel(x64, w32, w32, buf_t32, 1.0)
    _blend_filled_lines_inplace_kernel(x64, w64, w64, buf_t32, 1.0)

    st_a = np.array([0], dtype=np.int64)
    st_b = np.array([32], dtype=np.int64)
    _collect_abs_slices_kernel(x64, st_a, st_b)
    _threshold_allowed_kernel(x64, st_a, st_b, 1.0, 5.0)


@dataclass(frozen=True)
class GateParams:
    """Settings of the broadband conditioning. Defaults are the recommended ones."""

    # High-pass (zero phase). "fir": Kaiser FIR with stopband edge hp_stop,
    # passband edge hp_pass and attenuation hp_atten_db. "none": no filter.
    hp_type: Literal["fir", "none"] = "fir"
    hp_stop: float = 10.0
    hp_pass: float = 15.0
    hp_atten_db: float = 120.0
    # DQ stretches
    edge_taper: float = 8.0  # s, half-Hann ramp at each stretch end (ISSUES.md A5)
    min_stretch: float = 16.0  # s, shorter DQ-good stretches are dropped
    # PSD and whitening (detection only)
    psd_seg: float = 4.0  # s, Welch segment length
    white_flo: float = 20.0  # Hz
    white_fhi: float = 1700.0  # Hz (GWOSC anti-alias roll-off starts above)
    white_edge: float = 2.0  # Hz, cosine roll-on/off outside [flo, fhi]
    white_dur: float = 4.0  # s, whitening FIR length
    # Detection
    detect: bool = True  # False: high-pass and tapers only, no gates
    threshold: float = 20.0  # seed threshold, robust sigma
    low_threshold: float | None = 6.0  # extent threshold; None = single threshold
    cluster_window: float = 0.5  # s
    # Gate shape
    gate_pad: float = 0.25  # s zeroed beyond the first/last crossing
    # 4 s, not 0.25 s: a short taper spreads strong lines (violin modes) over
    # +-1 Hz at every gate (ISSUES.md A5); 4 s confines that to ~0.1 Hz.
    gate_taper: float = 4.0  # s, Hann taper outside the zeroed region
    # Whitening PSD of each file: the lower of its own median PSD and the
    # run's median PSD, so a file full of glitches (a "storm") is still
    # whitened by quiet-time noise and its glitches stand out (ISSUES.md A12).
    ref_psd: bool = True
    # Keep strong lines through the gates (ISSUES.md R1). A gate removes a line
    # for ~10 s, which spreads its power over about +-0.25 Hz; for a line 1e6
    # times the floor that raises the noise of its band several times. Per
    # channelizer block, the narrowband content around every strong line is
    # interpolated across the gates from the data around them and put back;
    # only the rest is gated. A line is strong where the block periodogram,
    # summed over +- line_fill_halfwidth Hz, exceeds line_fill_min_ratio times
    # the floor of one bin: 3000 in a 7200 s block is a line with the power of
    # 0.42 Hz of noise, which the gates would spread as ~1 % of the floor.
    line_fill: bool = True
    line_fill_min_ratio: float = 3e3
    line_fill_halfwidth: float = 0.005  # Hz
    line_fill_iterations: int = 3

    def __post_init__(self) -> None:
        def bad(msg: str) -> None:
            raise ValueError(f"GateParams: {msg}")

        if self.hp_type not in ("fir", "none"):
            bad(f"hp_type must be 'fir' or 'none', not {self.hp_type!r}")
        if self.hp_type == "fir" and not (0 < self.hp_stop < self.hp_pass):
            bad(f"need 0 < hp_stop < hp_pass, got {self.hp_stop}, {self.hp_pass}")
        if self.hp_atten_db <= 0:
            bad("hp_atten_db must be positive")
        if self.edge_taper < 0 or self.gate_taper < 0 or self.gate_pad < 0 or self.cluster_window < 0:
            bad("edge_taper, gate_taper, gate_pad and cluster_window must be >= 0")
        if self.min_stretch <= 0 or self.min_stretch < 2 * self.edge_taper:
            bad(f"min_stretch ({self.min_stretch} s) must be positive and >= 2 x edge_taper ({self.edge_taper} s)")
        if self.psd_seg <= 0 or self.white_dur <= 0 or self.white_edge <= 0:
            bad("psd_seg, white_dur and white_edge must be positive")
        if not (0 < self.white_flo < self.white_fhi):
            bad(f"need 0 < white_flo < white_fhi, got {self.white_flo}, {self.white_fhi}")
        if self.threshold <= 0:
            bad("threshold must be positive")
        if self.low_threshold is not None and not (0 < self.low_threshold <= self.threshold):
            bad("low_threshold must be None or in (0, threshold]")
        if self.line_fill_min_ratio <= 1 or self.line_fill_halfwidth < 0 or self.line_fill_iterations < 1:
            bad("need line_fill_min_ratio > 1, line_fill_halfwidth >= 0 and line_fill_iterations >= 1")

    def as_attrs(self) -> dict[str, str | int | float | bool]:
        """Flat dict for HDF5 attrs (prefix ``gating_``; None is stored as "none")."""
        return {f"gating_{k}": ("none" if v is None else v) for k, v in dataclasses.asdict(self).items()}


@dataclass(frozen=True)
class Gate:
    """One gated transient. Sample indices count 1/fs steps from the epoch."""

    k_start: int  # first zeroed sample
    k_end: int  # one past the last zeroed sample
    k_peak: int  # sample of the maximum statistic
    peak: float  # maximum statistic, robust sigma
    fs: int
    epoch: int

    @property
    def gps_start(self) -> float:
        return self.epoch + self.k_start / self.fs

    @property
    def gps_end(self) -> float:
        return self.epoch + self.k_end / self.fs

    @property
    def gps_peak(self) -> float:
        return self.epoch + self.k_peak / self.fs


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
def good_stretches(good_1hz: npt.NDArray[np.bool_], min_stretch: float = 0.0) -> list[tuple[int, int]]:
    """``[start, stop)`` second offsets of runs of True, dropping runs shorter than *min_stretch*."""
    d = np.diff(np.concatenate(([0], np.asarray(good_1hz, dtype=np.int8), [0])))
    starts = np.flatnonzero(d == 1)
    stops = np.flatnonzero(d == -1)
    return [(int(a), int(b)) for a, b in zip(starts, stops) if (b - a) >= min_stretch]


def design_highpass(p: GateParams, fs: int) -> npt.NDArray[np.float64] | None:
    """Taps of the zero-phase high-pass (odd length, symmetric), or None."""
    if p.hp_type == "none":
        return None
    if p.hp_type != "fir":
        raise ValueError(f"unknown hp_type {p.hp_type!r}")
    nyq = fs / 2.0
    numtaps, beta = signal.kaiserord(p.hp_atten_db, (p.hp_pass - p.hp_stop) / nyq)
    numtaps |= 1  # odd length: type-I linear phase, integer delay
    cutoff = 0.5 * (p.hp_stop + p.hp_pass)
    return cast(
        npt.NDArray[np.float64],
        signal.firwin(numtaps, cutoff, window=cast(Any, ("kaiser", beta)), pass_zero=False, fs=fs),
    )


def highpass_zero_phase(
    read: Callable[[int, int], npt.NDArray[np.floating]],  # read(i0, i1) -> samples [i0, i1) of the stretch
    n: int,
    taps: npt.NDArray[np.float64],
    out: npt.NDArray[np.floating],
    *,
    chunk: int = 1 << 23,
) -> None:
    """Centred FIR of one stretch of *n* samples, in chunks, into *out* (length n).

    The stretch is extended at both ends by odd reflection (``2 x[0] - x[k]``),
    which is continuous in value and slope. The result equals
    ``oaconvolve(np.pad(x, half, "reflect", reflect_type="odd"), taps, "valid")``
    but needs only ``chunk + len(taps)`` samples in memory.
    """
    half = (len(taps) - 1) // 2
    if n <= half:
        raise ValueError(f"stretch of {n} samples is shorter than the filter half-length {half}")
    with _fft.fast_fft_backend(1):
        for i in range(0, n, chunk):
            j = min(n, i + chunk)
            lo, hi = max(0, i - half), min(n, j + half)
            seg = np.asarray(read(lo, hi), dtype=np.float64)
            parts = []
            if i - half < 0:  # odd reflection about x[0]
                k = half - i
                x0 = seg[0] if lo == 0 else read(0, 1)[0]
                first = seg if lo == 0 else read(0, k + 1)
                parts.append(2.0 * x0 - first[k:0:-1])
            parts.append(seg)
            if j + half > n:  # odd reflection about x[n-1]
                k = j + half - n
                last = seg if hi == n else read(n - k - 1, n)
                parts.append(2.0 * last[-1] - last[-2 : -k - 2 : -1])
            xp = np.concatenate(parts) if len(parts) > 1 else seg
            out[i:j] = signal.oaconvolve(xp, taps, mode="valid")


def edge_ramp(m: int) -> npt.NDArray[np.float64]:
    """Rising half-Hann ramp of *m* samples, ``sin^2(pi/2 (k + 1/2)/m)``."""
    s = np.asarray(np.sin(0.5 * np.pi * (np.arange(m, dtype=np.float64) + 0.5) / m), dtype=np.float64)
    return s**2


def gate_window(n: int, zero_ranges: Sequence[tuple[int, int]], taper: int) -> npt.NDArray[np.float64]:
    """Product of inverse-Tukey windows over samples ``0..n-1``.

    Each ``(i0, i1)`` in *zero_ranges* (sample indices, may lie partly
    outside ``[0, n)``) is zeroed, with a falling Hann taper on
    ``[i0 - taper, i0)`` and a rising one on ``[i1, i1 + taper)``.
    """
    w = np.ones(n)
    ramp = edge_ramp(taper) if taper > 0 else np.empty(0)
    for i0, i1 in zero_ranges:
        a, b = max(0, i0), min(n, i1)
        if b > a:
            w[a:b] = 0.0
        if taper > 0:
            lo = max(0, i0 - taper)
            if i0 > lo and lo < n:
                hi = min(i0, n)
                w[lo:hi] *= ramp[::-1][lo - (i0 - taper) : hi - (i0 - taper)]
            hi = min(n, i1 + taper)
            if hi > max(i1, 0):
                lo = max(i1, 0)
                w[lo:hi] *= ramp[lo - i1 : hi - i1]
    return w


def _median_bias(n: int) -> float:
    """Median/mean of n chi2(2) samples (the scipy.signal.welch correction)."""
    ii_2 = 2 * np.arange(1.0, (n - 1) // 2 + 1)
    return float(1 + np.sum(1.0 / (ii_2 + 1) - 1.0 / ii_2))


def whitening_filter(
    freqs: npt.NDArray[np.floating], psd: npt.NDArray[np.floating], p: GateParams, fs: int
) -> npt.NDArray[np.float64]:
    """Symmetric, odd-length FIR with gain 1/sqrt(PSD) on [flo, fhi], zero outside.

    Cosine roll-on/off of ``white_edge`` Hz, truncated to ``white_dur`` s with
    a Hann window (inverse spectrum truncation). Unnormalised.
    """
    nw = int(p.white_dur * fs)
    f = np.fft.rfftfreq(nw, 1.0 / fs)
    s = np.interp(f, freqs, psd)
    band = np.zeros_like(f)
    band[(f >= p.white_flo) & (f <= p.white_fhi)] = 1.0
    lo = (f > p.white_flo - p.white_edge) & (f < p.white_flo)
    band[lo] = 0.5 * (1 - np.cos(np.pi * (f[lo] - (p.white_flo - p.white_edge)) / p.white_edge))
    hi = (f > p.white_fhi) & (f < p.white_fhi + p.white_edge)
    band[hi] = 0.5 * (1 + np.cos(np.pi * (f[hi] - p.white_fhi) / p.white_edge))
    amp = np.where(s > 0, band / np.sqrt(np.where(s > 0, s, 1.0)), 0.0)
    h = np.roll(np.fft.irfft(amp, n=nw), nw // 2)
    taps = np.concatenate((h, h[:1]))
    return taps * cast(npt.NDArray[np.float64], hann(len(taps), sym=True))


def block_psd(
    x: npt.NDArray[np.float64],
    stretches: Sequence[tuple[int, int]],
    p: GateParams,
    fs: int,
) -> tuple[npt.NDArray[np.float64], int] | None:
    """Median-Welch PSD of the stretch interiors of *x*, and the segment count.

    Each stretch loses ``edge_taper + 2`` s at both ends (tapers and filter
    edges). Stretches too short for one ``psd_seg`` segment after that are
    skipped; None if none is left.
    """
    nper = int(p.psd_seg * fs)
    step = nper - (nper // 2)
    guard = int(round((p.edge_taper + 2.0) * fs))
    win = np.asarray(signal.get_window("hann", nper, fftbins=True), dtype=np.float64)
    scale = 1.0 / (fs * float(np.sum(win * win)))

    segs = []
    for a, b in stretches:
        if b - a - 2 * guard < nper:  # also keeps a + guard < b - guard (ISSUES.md A3)
            continue
        sub = np.asarray(x[a + guard : b - guard], dtype=np.float64)
        n_win = 1 + (sub.shape[0] - nper) // step
        views = np.lib.stride_tricks.sliding_window_view(sub, nper)[::step]
        segs.append(views[:n_win] * win)
    if not segs:
        return None
    batch = np.concatenate(segs, axis=0) if len(segs) > 1 else segs[0]
    n_cols = int(batch.shape[0])
    X = _fft.rfft(batch, axis=-1, workers=1)
    sxx = (X.real * X.real + X.imag * X.imag) * scale
    if nper % 2 == 0:
        if sxx.shape[1] > 2:
            sxx[:, 1:-1] *= 2.0
    elif sxx.shape[1] > 1:
        sxx[:, 1:] *= 2.0
    # In-place partition along axis=0 avoids full sort over n_cols segments
    mid = n_cols // 2
    if n_cols % 2 == 1:
        sxx_part = np.partition(sxx, mid, axis=0)
        med = sxx_part[mid]
    else:
        sxx_part = np.partition(sxx, (mid - 1, mid), axis=0)
        med = 0.5 * (sxx_part[mid - 1] + sxx_part[mid])
    return np.asarray(med / _median_bias(n_cols), dtype=np.float64), n_cols


def _merge_intervals(intervals: list[tuple[int, int]]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    if not intervals:
        z = np.empty(0, dtype=np.int64)
        return z, z
    pts = sorted(intervals)
    merged: list[list[int]] = [[pts[0][0], pts[0][1]]]
    for a, b in pts[1:]:
        if a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return (
        np.array([m[0] for m in merged], dtype=np.int64),
        np.array([m[1] for m in merged], dtype=np.int64),
    )


def detect_gates(
    x: npt.NDArray[np.float64],
    stretches: Sequence[tuple[int, int]],
    p: GateParams,
    fs: int,
    *,
    psd: npt.NDArray[np.float64] | None = None,
    valid: tuple[int, int] | None = None,
) -> tuple[list[tuple[int, int, int, float]], dict[str, float]]:
    """Find transients in one block of conditioned strain.

    Parameters
    ----------
    x
        High-passed, edge-tapered strain (zero outside *stretches*).
    stretches
        ``[start, stop)`` sample ranges of the DQ-good stretches in *x*.
    psd
        Whitening PSD on ``rfftfreq(psd_seg * fs)``; default: :func:`block_psd` of *x*.
    valid
        Sample range ``[a, b)`` where detections may lie (default: all of *x*).

    Returns
    -------
    clusters
        ``(first, last, peak_index, peak)`` per transient, in samples of *x*.
    info
        ``sigma`` (robust sigma of the whitened series) and ``n_psd_segments``.
    """
    n_x = len(x)
    nper = int(p.psd_seg * fs)
    n_seg = 0
    if psd is None:
        est = block_psd(x, stretches, p, fs)
        if est is None:
            return [], {"sigma": float("nan"), "n_psd_segments": 0}
        psd, n_seg = est
    taps = whitening_filter(np.fft.rfftfreq(nper, 1.0 / fs), psd, p, fs)
    with _fft.fast_fft_backend(1):
        hw = np.asarray(signal.oaconvolve(x, taps, mode="same"), dtype=np.float64)

    v_lo = 0 if valid is None else min(n_x, max(0, valid[0]))
    v_hi = n_x if valid is None else min(n_x, max(0, valid[1]))
    half_w = int(p.white_dur * fs / 2)
    g_edge = int(round(p.edge_taper * fs))

    allowed_list: list[tuple[int, int]] = []
    interior_list: list[tuple[int, int]] = []
    for a, b in stretches:
        aa = max(v_lo, max(0, a))
        bb = min(v_hi, min(n_x, b))
        if bb > aa:
            allowed_list.append((aa, bb))
        lo, hi = a + g_edge + half_w, b - g_edge - half_w
        if hi > lo:  # a negative bound would wrap around (ISSUES.md A3)
            ilo = max(aa, lo)
            ihi = min(bb, hi)
            if ihi > ilo:
                interior_list.append((ilo, ihi))

    al_a, al_b = _merge_intervals(allowed_list)
    in_a, in_b = _merge_intervals(interior_list)
    if in_a.size == 0:
        if al_a.size > 0:
            in_a, in_b = al_a, al_b
        else:
            in_a = np.array([0], dtype=np.int64)
            in_b = np.array([n_x], dtype=np.int64)

    abs_int = _collect_abs_slices_kernel(hw, in_a, in_b)
    if abs_int.size == 0:
        return [], {"sigma": float("nan"), "n_psd_segments": n_seg}
    mid = abs_int.size // 2
    if abs_int.size % 2 == 1:
        abs_int.partition(mid)
        med = float(abs_int[mid])
    else:
        abs_int.partition((mid - 1, mid))
        med = 0.5 * float(abs_int[mid - 1] + abs_int[mid])
    del abs_int
    sigma = _ROBUST_SIGMA * med
    if not sigma > 0:
        return [], {"sigma": sigma, "n_psd_segments": n_seg}

    lo_thr = p.threshold if p.low_threshold is None else min(p.low_threshold, p.threshold)
    if al_a.size == 0:
        return [], {"sigma": sigma, "n_psd_segments": n_seg}
    idx, vals = _threshold_allowed_kernel(hw, al_a, al_b, 1.0 / sigma, lo_thr)
    clusters: list[tuple[int, int, int, float]] = []
    if len(idx):
        split = np.flatnonzero(np.diff(idx) > p.cluster_window * fs) + 1
        idx_grps = np.split(idx, split)
        val_grps = np.split(vals, split)
        for grp, vgrp in zip(idx_grps, val_grps):
            rel_k = int(np.argmax(vgrp))
            pk = float(vgrp[rel_k])
            if pk > p.threshold:
                clusters.append((int(grp[0]), int(grp[-1]), int(grp[rel_k]), pk))
    return clusters, {"sigma": sigma, "n_psd_segments": n_seg}


# ----------------------------------------------------------------------------
# Runs of contiguous files
# ----------------------------------------------------------------------------
class RunData:
    """Read access to one run of back-to-back GWOSC files as one series.

    Parameters
    ----------
    files
        Sample-continuous files (one element of :func:`inventory.contiguous_runs`).
    dq_flags
        Bits that must all pass for a second to be good: GWOSC DQ bits
        (``DATA``, ``BURST_CAT2``, ...) and/or hardware-injection bits
        (``NO_STOCH_HW_INJ``, ...; True where that injection type is off).
    gwosc_files
        Optional pre-loaded :class:`io.GwoscFile` headers corresponding 1-to-1
        with *files* (with ``read_strain=False``), avoiding a second HDF5 open pass.
    """

    def __init__(
        self,
        files: Sequence[RawFile],
        dq_flags: Sequence[str],
        *,
        gwosc_files: Sequence[Any] | None = None,
    ) -> None:
        from .io import read_gwosc

        if not files:
            raise ValueError("empty run")
        for a, b in zip(files, files[1:]):
            if a.gps_end != b.gps_start:
                raise ValueError(f"{a.path.name} and {b.path.name} are not contiguous")
        if gwosc_files is not None and len(gwosc_files) != len(files):
            raise ValueError(f"gwosc_files length ({len(gwosc_files)}) does not match files ({len(files)})")
        self.files = list(files)
        self.gps_start = files[0].gps_start
        self.gps_end = files[-1].gps_end
        good, cw_off, fs, channels = [], [], set(), set()
        for idx_f, f in enumerate(files):
            g = gwosc_files[idx_f] if gwosc_files is not None else read_gwosc(f.path, read_strain=False)
            bits = {**g.injections, **g.dq}
            missing = [k for k in dq_flags if k not in bits]
            if missing:
                raise ValueError(f"{f.path.name}: DQ/injection bits {missing} not in file")
            good.append(np.logical_and.reduce([bits[k] for k in dq_flags]))
            cw_off.append(g.injections.get("NO_CW_HW_INJ", np.zeros(g.duration, bool)))
            fs.add(g.fs)
            channels.add(g.strain_channel)
        if len(fs) != 1:
            raise ValueError(f"files in one run have different sample rates {sorted(fs)}")
        self.fs: int = fs.pop()
        self.strain_channels = sorted(channels)
        self.good = np.concatenate(good)
        #: True where CW hardware injections were off (GWOSC NO_CW_HW_INJ bit).
        self.cw_injection_off = np.concatenate(cw_off)

    @property
    def duration(self) -> int:
        return self.gps_end - self.gps_start

    @property
    def n_samples(self) -> int:
        return self.duration * self.fs

    def read(self, i0: int, i1: int) -> npt.NDArray[np.float64]:
        """Strain samples ``[i0, i1)`` counted from the run start."""
        out = np.empty(i1 - i0)
        for f in self.files:
            f0 = (f.gps_start - self.gps_start) * self.fs
            f1 = f0 + f.duration * self.fs
            a, b = max(i0, f0), min(i1, f1)
            if b > a:
                with h5py.File(f.path, "r") as h:
                    ds = cast(h5py.Dataset, h["strain/Strain"])
                    out[a - i0 : b - i0] = cast(npt.NDArray[np.float64], ds[a - f0 : b - f0])
        return out


def check_strain_array(
    x: npt.NDArray[np.floating], good_1hz: npt.NDArray[np.bool_], fs: int
) -> dict[str, npt.NDArray[np.int64]]:
    """In-memory equivalent of :func:`check_strain` on an already-read strain vector *x*."""
    good = np.ascontiguousarray(good_1hz, dtype=np.bool_)
    if not good.any():
        empty = np.empty(0, dtype=np.int64)
        return {"nonfinite": empty, "constant": empty}
    flat = np.ascontiguousarray(x).ravel()
    nf, cs = _check_strain_1hz_kernel(flat, good, int(fs))
    return {"nonfinite": nf, "constant": cs}


def check_strain(path: str | Path, good_1hz: npt.NDArray[np.bool_], fs: int) -> dict[str, npt.NDArray[np.int64]]:
    """Second offsets in one file where *good_1hz* is True but the strain is unusable.

    Returns ``{"nonfinite": ..., "constant": ...}``: seconds with a NaN or
    infinite sample, and seconds whose samples are all equal (a dead or
    zero-filled channel, ISSUES.md A12).
    """
    good = np.ascontiguousarray(good_1hz, dtype=np.bool_)
    if not good.any():
        empty = np.empty(0, dtype=np.int64)
        return {"nonfinite": empty, "constant": empty}
    with h5py.File(path, "r") as h:
        ds = cast(h5py.Dataset, h["strain/Strain"])
        x = cast(npt.NDArray[np.float64], ds[()])
    return check_strain_array(x, good, fs)


def check_run_stretches(
    run: RunData, stretches_s: Sequence[tuple[int, int]]
) -> dict[str, list[int]]:
    """Check 1-Hz strain quality on ``[start_s, stop_s)`` run-offset stretches (e.g. dropped short blips)."""
    fs = run.fs
    nf_gps: list[int] = []
    cs_gps: list[int] = []
    for a_s, b_s in stretches_s:
        if b_s <= a_s:
            continue
        g = run.good[a_s:b_s]
        if not g.any():
            continue
        x = run.read(a_s * fs, b_s * fs)
        res = check_strain_array(x, g, fs)
        base_gps = run.gps_start + a_s
        if res["nonfinite"].size:
            nf_gps.extend((base_gps + res["nonfinite"]).tolist())
        if res["constant"].size:
            cs_gps.extend((base_gps + res["constant"]).tolist())
    nf_gps.sort()
    cs_gps.sort()
    return {"nonfinite": nf_gps, "constant": cs_gps}


@dataclass
class ConditionedRun:
    """High-passed, edge-tapered strain of one run (zero outside the stretches)."""

    gps_start: int
    fs: int
    path: Path
    stretches: list[tuple[int, int]]  # GPS seconds [start, stop)
    dropped: list[tuple[int, int]]  # DQ-good stretches shorter than min_stretch
    files: list[RawFile]
    nonfinite_seconds: list[int] = field(default_factory=list)
    constant_seconds: list[int] = field(default_factory=list)
    _gps_end: int | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._gps_end is None:
            if self.files:
                self._gps_end = int(self.files[-1].gps_end)
            elif self.path.exists():
                self._gps_end = int(self.gps_start + self.strain().shape[0] // self.fs)

    def strain(self) -> npt.NDArray[np.float64]:
        return np.load(self.path, mmap_mode="r")

    @property
    def gps_end(self) -> int:
        if self._gps_end is None:
            self._gps_end = int(self.gps_start + self.strain().shape[0] // self.fs)
        return self._gps_end


def condition_stretch_chunk(
    run: RunData,
    out_path: str | Path,
    a_s: int,
    b_s: int,
    i0: int,
    i1: int,
    taps: npt.NDArray[np.float64] | None,
    edge_taper: float,
    *,
    verify_strain: bool = True,
    raise_on_bad: bool = False,
    out_array: npt.NDArray[np.floating] | None = None,
) -> dict[str, list[int]]:
    """Condition sample slice ``[i0, i1)`` of stretch ``[a_s, b_s)`` into *out_path* in one HDF5 read pass.

    Checks all interior whole seconds ``[i0 // fs, i1 // fs)`` identically to :func:`check_strain`
    when *verify_strain* is True, returning ``{"nonfinite": [...], "constant": [...]}`` (sorted GPS seconds).
    """
    fs = run.fs
    a = a_s * fs
    b = b_s * fs
    n = b - a
    if i1 <= i0 or n <= 0:
        return {"nonfinite": [], "constant": []}

    half = 0 if taps is None else (len(taps) - 1) // 2
    if taps is not None and n <= half:
        raise ValueError(f"stretch of {n} samples is shorter than the filter half-length {half}")

    out = out_array if out_array is not None else np.load(out_path, mmap_mode="r+")
    mm = min(int(round(edge_taper * fs)), n // 2)
    step = max(fs, ((1 << 23) // fs) * fs)
    nf_gps: list[int] = []
    cs_gps: list[int] = []

    with _fft.fast_fft_backend(1):
        for s_i in range(i0, i1, step):
            s_j = min(i1, s_i + step)
            lo = max(0, s_i - half)
            hi = min(n, s_j + half)
            seg = np.asarray(run.read(a + lo, a + hi), dtype=np.float64)

            if verify_strain:
                sec0 = (s_i + fs - 1) // fs
                sec1 = s_j // fs
                if sec1 > sec0:
                    sub_x = seg[sec0 * fs - lo : sec1 * fs - lo]
                    sub_g = run.good[a_s + sec0 : a_s + sec1]
                    chk = check_strain_array(sub_x, sub_g, fs)
                    base_gps = run.gps_start + a_s + sec0
                    if chk["nonfinite"].size:
                        nf_gps.extend((base_gps + chk["nonfinite"]).tolist())
                    if chk["constant"].size:
                        cs_gps.extend((base_gps + chk["constant"]).tolist())
                if raise_on_bad and (nf_gps or cs_gps):
                    bad_all = sorted(nf_gps + cs_gps)
                    raise ValueError(
                        f"{len(nf_gps)} DQ-good second(s) with NaN/inf strain and {len(cs_gps)} with constant "
                        f"strain, e.g. GPS {bad_all[:5]}; pass bad_strain='drop' to treat them as DQ-bad"
                    )
                if nf_gps:
                    # Avoid wasting oaconvolve on non-finite data when caller will raise or re-condition
                    continue
            else:
                if not np.all(np.isfinite(seg)):
                    bad = int(np.flatnonzero(~np.isfinite(seg))[0]) + a + lo
                    raise ValueError(
                        f"non-finite strain in a DQ-good second, GPS {run.gps_start + bad // fs}"
                    )

            if taps is None:
                out[a + s_i : a + s_j] = seg[s_i - lo : s_j - lo]
            else:
                parts = []
                if s_i - half < 0:
                    k = half - s_i
                    first = seg if lo == 0 else np.asarray(run.read(a, a + k + 1), dtype=np.float64)
                    if not verify_strain and not np.all(np.isfinite(first)):
                        bad = int(np.flatnonzero(~np.isfinite(first))[0]) + a
                        raise ValueError(f"non-finite strain in a DQ-good second, GPS {run.gps_start + bad // fs}")
                    parts.append(2.0 * first[0] - first[k:0:-1])
                parts.append(seg)
                if s_j + half > n:
                    k = s_j + half - n
                    last = seg if hi == n else np.asarray(run.read(b - k - 1, b), dtype=np.float64)
                    if not verify_strain and not np.all(np.isfinite(last)):
                        bad = int(np.flatnonzero(~np.isfinite(last))[0]) + b - k - 1
                        raise ValueError(f"non-finite strain in a DQ-good second, GPS {run.gps_start + bad // fs}")
                    parts.append(2.0 * last[-1] - last[-2 : -k - 2 : -1])
                xp = np.concatenate(parts) if len(parts) > 1 else seg
                out[a + s_i : a + s_j] = signal.oaconvolve(xp, taps, mode="valid")

            # Apply edge taper on any overlap with [0, mm) and [n - mm, n) AFTER writing to out.dtype
            # so float32 and float64 rounding match unchunked condition_run bit-for-bit.
            if mm > 0:
                ov_l0, ov_l1 = max(0, s_i), min(mm, s_j)
                ov_r0, ov_r1 = max(n - mm, s_i), min(n, s_j)
                if ov_l1 > ov_l0 or ov_r1 > ov_r0:
                    r = edge_ramp(mm)
                    if ov_l1 > ov_l0:
                        out[a + ov_l0 : a + ov_l1] = out[a + ov_l0 : a + ov_l1] * r[ov_l0:ov_l1]
                    if ov_r1 > ov_r0:
                        r_rev = r[::-1]
                        out[a + ov_r0 : a + ov_r1] = (
                            out[a + ov_r0 : a + ov_r1] * r_rev[ov_r0 - (n - mm) : ov_r1 - (n - mm)]
                        )

    if out_array is None:
        out.flush()  # type: ignore[attr-defined]
    nf_gps.sort()
    cs_gps.sort()
    return {"nonfinite": nf_gps, "constant": cs_gps}


def condition_run(
    run: RunData,
    p: GateParams,
    out_path: str | Path,
    *,
    dtype: npt.DTypeLike = np.float64,
    verify_strain: bool = False,
    bad_strain: Literal["raise", "drop", "record"] = "raise",
) -> ConditionedRun:
    """Write the high-passed, edge-tapered strain of *run* to an ``.npy`` file.

    The filter runs in float64; *dtype* is the storage type (float32 halves
    the scratch space; its rounding, 6e-8 of the broadband rms, is ~1e-12 of
    the in-band noise power).

    When *verify_strain* is True, fuses Stage 2 :func:`check_strain` into the
    single HDF5 read pass (checking all ``run.good`` seconds for non-finite or
    constant 1-Hz strain without reading HDF5 twice).

    Raises
    ------
    ValueError
        If a DQ-good sample is NaN or infinite (ISSUES.md E5), or if
        ``verify_strain=True`` and ``bad_strain == "raise"`` encounters
        non-finite or constant DQ-good seconds.
    """
    fs = run.fs
    taps = design_highpass(p, fs)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=dtype, shape=(run.n_samples,))
    kept = good_stretches(run.good, p.min_stretch)
    kept_set = set(kept)
    every = good_stretches(run.good)
    dropped = [s for s in every if s not in kept_set]

    nf_gps: list[int] = []
    cs_gps: list[int] = []

    if verify_strain and dropped:
        chk_drop = check_run_stretches(run, dropped)
        nf_gps.extend(chk_drop["nonfinite"])
        cs_gps.extend(chk_drop["constant"])

    for a_s, b_s in kept:
        n = (b_s - a_s) * fs
        chk = condition_stretch_chunk(
            run,
            out_path,
            a_s,
            b_s,
            0,
            n,
            taps,
            p.edge_taper,
            verify_strain=verify_strain,
            raise_on_bad=False,
            out_array=out,
        )
        if verify_strain:
            nf_gps.extend(chk["nonfinite"])
            cs_gps.extend(chk["constant"])

    nf_gps.sort()
    cs_gps.sort()

    if verify_strain and (nf_gps or cs_gps):
        if bad_strain == "raise":
            out.flush()
            del out
            bad_all = sorted(nf_gps + cs_gps)
            raise ValueError(
                f"{len(nf_gps)} DQ-good second(s) with NaN/inf strain and {len(cs_gps)} with constant "
                f"strain, e.g. GPS {bad_all[:5]}; pass bad_strain='drop' to treat them as DQ-bad"
            )
        if bad_strain == "drop":
            for gps in nf_gps:
                run.good[gps - run.gps_start] = False
            for gps in cs_gps:
                run.good[gps - run.gps_start] = False
            out[:] = 0
            kept = good_stretches(run.good, p.min_stretch)
            kept_set = set(kept)
            every = good_stretches(run.good)
            dropped = [s for s in every if s not in kept_set]
            for a_s, b_s in kept:
                n = (b_s - a_s) * fs
                condition_stretch_chunk(
                    run,
                    out_path,
                    a_s,
                    b_s,
                    0,
                    n,
                    taps,
                    p.edge_taper,
                    verify_strain=False,
                    raise_on_bad=True,
                    out_array=out,
                )

    out.flush()
    del out
    to_gps = run.gps_start
    return ConditionedRun(
        gps_start=run.gps_start,
        fs=fs,
        path=out_path,
        stretches=[(a + to_gps, b + to_gps) for a, b in kept],
        dropped=[(a + to_gps, b + to_gps) for a, b in dropped],
        files=run.files,
        nonfinite_seconds=nf_gps,
        constant_seconds=cs_gps,
    )


def detect_gates_run(
    cond: ConditionedRun, p: GateParams, epoch: int, *, context: int = 64
) -> tuple[list[Gate], list[dict[str, float]]]:
    """Gates of one conditioned run, searching file by file with *context* s on each side."""
    fs = cond.fs
    x_all = cond.strain()
    if not p.detect:
        return [], []
    pad = int(round(p.gate_pad * fs))
    edge_zone = int(round(p.white_dur * fs))
    g0 = cond.gps_start
    run_end = cond.gps_end

    defs = []
    for f in cond.files:
        lo = max(g0, f.gps_start - context)
        hi = min(run_end, f.gps_end + context)
        st = [(max(a, lo), min(b, hi)) for a, b in cond.stretches if b > lo and a < hi]
        defs.append((f, lo, hi, [((a - lo) * fs, (b - lo) * fs) for a, b in st]))

    def block(lo: int, hi: int) -> npt.NDArray[np.float64]:
        return np.asarray(x_all[(lo - g0) * fs : (hi - g0) * fs], dtype=np.float64)

    psds: list[tuple[npt.NDArray[np.float64], int] | None] = []
    for _, lo, hi, st in defs:
        psds.append(block_psd(block(lo, hi), st, p, fs) if st else None)
    have = [q[0] for q in psds if q is not None]
    ref = np.median(np.stack(have), axis=0) if (p.ref_psd and len(have) >= 3) else None
    # for a file whose stretches are all too short for a PSD of their own (ISSUES.md R6)
    fallback = np.median(np.stack(have), axis=0) if have else None

    found: list[tuple[int, int, int, float]] = []  # [start, end) in epoch samples, peak sample, peak
    blocks: list[dict[str, float]] = []
    for (f, lo, hi, st), est in zip(defs, psds):
        info: dict[str, float] = {"gps_start": f.gps_start, "sigma": float("nan"), "n_psd_segments": 0, "n_gates": 0}
        blocks.append(info)
        if est is None:
            if fallback is None or not st:
                continue
            psd, n_seg = fallback, 0
        else:
            psd, n_seg = (est[0] if ref is None else np.minimum(est[0], ref)), est[1]
        x = block(lo, hi)
        a_ok = edge_zone if lo > g0 else 0
        b_ok = len(x) - edge_zone if hi < run_end else len(x)
        clusters, det = detect_gates(x, st, p, fs, psd=psd, valid=(a_ok, b_ok))
        info.update(det)
        info["n_psd_segments"] = n_seg
        k_lo = (lo - epoch) * fs
        for first, last, k, peak in clusters:
            found.append((k_lo + first, k_lo + last + 1, k_lo + k, peak))

    found.sort()
    merged: list[list[float]] = []
    join = int(round(p.cluster_window * fs))
    for a, b, k, peak in found:
        if merged and a <= merged[-1][1] + join:
            m = merged[-1]
            m[1] = max(m[1], b)
            if peak > m[3]:
                m[2], m[3] = k, peak
        else:
            merged.append([a, b, k, peak])
    gates = [Gate(int(a) - pad, int(b) + pad, int(k), float(pk), fs, epoch) for a, b, k, pk in merged]
    for info, (f, *_rest) in zip(blocks, defs):
        info["n_gates"] = sum(1 for g in gates if f.gps_start <= g.gps_peak < f.gps_end)
    return gates, blocks


#: Cosine ramp (s) at both ends of a block for the line estimate of :func:`fill_lines`;
#: the width (Hz) of the chunks whose lower quartile is the local noise floor, also the
#: reach of a gate's leakage; and how far below the strongest line within that reach a
#: bin may be and still count as a line rather than as that line's leakage.
LINE_FILL_RAMP = 600.0
LINE_FILL_BASELINE_HZ = 0.25
LINE_FILL_LOCAL = 1e-2


class _LineFillWorkspace:
    """Per-process reusable FFT & periodogram scratch buffers for :func:`fill_lines` (0 mmap churn)."""

    __slots__ = (
        "n",
        "m",
        "chunk",
        "nfull",
        "buf_t64",
        "buf_X64",
        "buf_p64",
        "scratch2d",
        "buf_t32",
        "buf_X32",
        "cand_idx",
        "cand_val",
        "ramp64",
        "ramp32",
    )

    def __init__(self, n: int, m: int, chunk: int) -> None:
        self.n = n
        self.m = m
        self.chunk = chunk
        n_freq = n // 2 + 1
        self.nfull = n_freq // chunk
        # Initial exact float64 rfft + periodogram buffers; float32 PG buffers alias buf_t64 / buf_p64!
        self.buf_t64 = np.empty(n, dtype=np.float64)
        self.buf_X64 = np.empty(n_freq, dtype=np.complex128)
        self.buf_p64 = np.empty(n_freq, dtype=np.float64)
        self.scratch2d = np.empty((self.nfull, chunk), dtype=np.float64)
        # Alias float32 PG time/freq buffers onto buf_t64 and buf_p64 (0 extra RAM!)
        self.buf_t32 = self.buf_t64.view(np.float32)[:n]
        self.buf_X32 = self.buf_p64.view(np.complex64)[:n_freq]
        self.cand_idx = np.empty(65536, dtype=np.int64)
        self.cand_val = np.empty(65536, dtype=np.float64)
        self.ramp64 = edge_ramp(m) if m > 0 else np.empty(0, dtype=np.float64)
        self.ramp32 = self.ramp64.astype(np.float32)


_LF_WS: _LineFillWorkspace | None = None
_LF_WS_PID: int = -1


def _get_line_fill_workspace(n: int, m: int, chunk: int) -> _LineFillWorkspace:
    import os

    global _LF_WS, _LF_WS_PID
    pid = os.getpid()
    if _LF_WS is None or _LF_WS_PID != pid or _LF_WS.n != n or _LF_WS.m != m or _LF_WS.chunk != chunk:
        _LF_WS = _LineFillWorkspace(n, m, chunk)
        _LF_WS_PID = pid
    return _LF_WS


def fill_lines(
    x: npt.NDArray[np.float64],
    w_gate: npt.NDArray[np.floating],
    w_stretch: npt.NDArray[np.floating],
    fs: int,
    p: GateParams,
    *,
    overwrite_x: bool = False,
) -> tuple[npt.NDArray[np.float64], dict[str, int]]:
    """Put the strong lines back into the gates of one block (ISSUES.md R1).

    Computes the initial tapered ``rfft(c * x)`` and line-bin mask ``M`` in ``float64``
    (guaranteeing bit-identical kept bins and zero broadband ``15-25`` Hz float32
    leakage into quiet buckets), then runs the 5 remaining Papoulis-Gerchberg FFTs
    on the isolated lines ``L`` in ``float32`` via ``X0_kept + rfft(c * hole * L)``
    using pre-allocated ``ducc0.fft`` buffers, returning ``float64`` ``y``.
    """
    n = x.size
    info = {"bins": 0}
    wg = np.ascontiguousarray(w_gate)
    if not _any_lt_one_kernel(wg):
        return x, info
    T = n / fs
    chunk = max(16, int(round(LINE_FILL_BASELINE_HZ * T)))
    n_freq = n // 2 + 1
    nfull = n_freq // chunk
    if nfull < 1:
        return x, info

    x_c = np.ascontiguousarray(x, dtype=np.float64)
    m = min(int(round(LINE_FILL_RAMP * fs)), n // 4)
    ws = _get_line_fill_workspace(n, m, chunk)

    # 1. Exact float64 tapered rfft + float64 periodogram floor & line-bin mask M
    _taper_to_f64_kernel(x_c, ws.ramp64, ws.buf_t64)
    _fft.rfft(ws.buf_t64, out=ws.buf_X64, workers=1)
    _abs2_c128_kernel(ws.buf_X64, ws.buf_p64)

    np.copyto(ws.scratch2d, ws.buf_p64[: nfull * chunk].reshape(nfull, chunk))
    q_idx = chunk // 4
    ws.scratch2d.partition(q_idx, axis=1)
    floors = ws.scratch2d[:, q_idx] / (-math.log(0.75))

    f_lo = p.hp_pass if p.hp_type == "fir" else 0.0
    i_lo = int(np.ceil(f_lo * T))
    i_hi = int(0.98 * (fs / 2) * T)
    d = min(int(np.ceil(p.line_fill_halfwidth * T)), (n_freq - 1) // 2)
    reach = int(round(LINE_FILL_BASELINE_HZ * T))

    keep_idx = _norm_and_find_bins_f64_kernel(
        ws.buf_p64,
        floors,
        chunk,
        i_lo,
        i_hi,
        d,
        float(p.line_fill_min_ratio),
        reach,
        float(LINE_FILL_LOCAL),
        ws.cand_idx,
        ws.cand_val,
    )
    if keep_idx.size == 0:
        return x, info

    info["bins"] = int(keep_idx.size)
    x0_kept_32 = np.empty(keep_idx.size, dtype=np.complex64)
    saved_32 = np.empty(keep_idx.size, dtype=np.complex64)
    scale_L = _extract_scaled_x0_to_c64_kernel(ws.buf_X64, keep_idx, n, ws.buf_X32, x0_kept_32)
    if scale_L == 0.0:
        return x, info

    # 2. Remaining 5 Papoulis-Gerchberg FFTs on isolated lines L in float32 (aliased buffers, 0 allocs)
    _fft.irfft(ws.buf_X32, n=n, out=ws.buf_t32, workers=1, overwrite_x=True)

    wst = np.ascontiguousarray(w_stretch)
    for _ in range(1, p.line_fill_iterations):
        _pg_hole_taper_kernel(wg, wst, ws.ramp32, ws.buf_t32)
        _fft.rfft(ws.buf_t32, out=ws.buf_X32, workers=1)
        _restrict_add_x0_kernel(ws.buf_X32, keep_idx, x0_kept_32, saved_32)
        _fft.irfft(ws.buf_X32, n=n, out=ws.buf_t32, workers=1, overwrite_x=True)

    y = x_c if (overwrite_x and x_c is x) else np.array(x_c, dtype=np.float64, copy=True)
    _blend_filled_lines_inplace_kernel(y, wg, wst, ws.buf_t32, scale_L)
    return y, info


class ConditionedStrain:
    """Reader of the conditioned, gated strain of all runs, for the channelizer.

    ``reader(gps_start, n)`` returns *n* samples from integer GPS *gps_start*:
    the conditioned strain of whichever run covers each sample (zero
    elsewhere) times the gate window. Each sample's value depends only on its
    GPS time, so any split of the processing gives identical output.
    """

    def __init__(self, runs: Sequence[ConditionedRun], gates: Sequence[Gate], p: GateParams, epoch: int) -> None:
        if not runs:
            raise ValueError("no runs")
        fs = {r.fs for r in runs}
        if len(fs) != 1:
            raise ValueError("runs have different sample rates")
        self.fs: int = fs.pop()
        self.runs = list(runs)
        self.epoch = epoch
        self.taper = int(round(p.gate_taper * self.fs))
        self.edge = int(round(p.edge_taper * self.fs))
        self._run_starts = np.array([r.gps_start for r in self.runs], dtype=np.int64)
        self._run_ends = np.array([r.gps_end for r in self.runs], dtype=np.int64)
        self._runs_sorted = bool(
            len(self.runs) <= 1 or np.all(self._run_starts[1:] >= self._run_ends[:-1])
        )
        self._starts = np.array([g.k_start for g in gates], dtype=np.int64)
        self._ends = np.array([g.k_end for g in gates], dtype=np.int64)
        self._maxlen = int((self._ends - self._starts).max()) if len(gates) else 0

    def _overlapping_runs(self, gps_start: int, t1: float) -> Sequence[ConditionedRun]:
        if self._runs_sorted:
            lo = int(np.searchsorted(self._run_ends, gps_start, side="right"))
            hi = int(np.searchsorted(self._run_starts, t1, side="left"))
            return self.runs[lo:hi]
        return [
            self.runs[idx]
            for idx in range(len(self.runs))
            if self._run_ends[idx] > gps_start and self._run_starts[idx] < t1
        ]

    def __call__(
        self, gps_start: int, n: int, *, out: npt.NDArray[np.float64] | None = None
    ) -> npt.NDArray[np.float64]:
        fs = self.fs
        if out is None:
            out = np.zeros(n, dtype=np.float64)
        else:
            out.fill(0.0)
        t1 = gps_start + n / fs
        for r in self._overlapping_runs(gps_start, t1):
            x = r.strain()
            a = max(0, (r.gps_start - gps_start) * fs)
            src0 = max(0, (gps_start - r.gps_start) * fs)
            m = min(n - a, x.shape[0] - src0)
            if m > 0:
                out[a : a + m] = x[src0 : src0 + m]
        # apply each gate only on its own span (a full-length window costs a block-sized array)
        for i0, i1 in self._gates_in(gps_start, n):
            a, b = max(0, i0 - self.taper), min(n, i1 + self.taper)
            out[a:b] *= gate_window(b - a, [(i0 - a, i1 - a)], self.taper)
        return out

    def _gates_in(self, gps_start: int, n: int) -> list[tuple[int, int]]:
        """Zeroed ranges ``(i0, i1)`` (samples from *gps_start*) of the gates that touch the block."""
        if not len(self._starts):
            return []
        k0 = (gps_start - self.epoch) * self.fs
        lo = np.searchsorted(self._starts, k0 - self.taper - self._maxlen)
        hi = np.searchsorted(self._starts, k0 + n + self.taper)
        return [
            (int(s - k0), int(e - k0))
            for s, e in zip(self._starts[lo:hi], self._ends[lo:hi])
            if e + self.taper > k0 and s - self.taper < k0 + n
        ]

    def weights(
        self,
        gps_start: int,
        n: int,
        *,
        out: tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]] | None = None,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        """Gate window and stretch window of the block (see :func:`fill_lines`).

        ``reader(gps_start, n)`` is ``w_stretch * w_gate`` times the high-passed strain.
        """
        fs = self.fs
        if out is None:
            w_gate = np.ones(n, dtype=np.float32)
            w_stretch = np.zeros(n, dtype=np.float32)
        else:
            w_gate, w_stretch = out
            w_gate.fill(np.float32(1.0))
            w_stretch.fill(np.float32(0.0))
        for i0, i1 in self._gates_in(gps_start, n):
            a, b = max(0, i0 - self.taper), min(n, i1 + self.taper)
            w_gate[a:b] *= gate_window(b - a, [(i0 - a, i1 - a)], self.taper).astype(np.float32)
        t1 = gps_start + n / fs
        for r in self._overlapping_runs(gps_start, t1):
            for a_s, b_s in r.stretches:
                a, b = (a_s - gps_start) * fs, (b_s - gps_start) * fs  # the stretch, in block samples
                if b <= 0 or a >= n:
                    continue
                w_stretch[max(a, 0) : min(b, n)] = 1.0
                mm = min(self.edge, (b - a) // 2)
                if mm > 0:
                    ramp = edge_ramp(mm).astype(np.float32)
                    lo, hi = max(a, 0), min(a + mm, n)  # rising ramp on [a, a + mm)
                    if hi > lo:
                        w_stretch[lo:hi] = ramp[lo - a : hi - a]
                    lo, hi = max(b - mm, 0), min(b, n)  # falling ramp on [b - mm, b)
                    if hi > lo:
                        w_stretch[lo:hi] = ramp[::-1][lo - (b - mm) : hi - (b - mm)]
        return w_gate, w_stretch


# ----------------------------------------------------------------------------
# Window on the output grid
# ----------------------------------------------------------------------------
def output_window(
    stretches: Sequence[tuple[int, int]],
    gates: Sequence[Gate],
    p: GateParams,
    *,
    epoch: int,
    fs_out: float,
    n0: int,
    n: int,
    oversample: int = 64,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """Weight and mask of each output sample from the strain window W(t)."""
    dt = 1.0 / fs_out
    t_first = epoch + n0 * dt
    win2 = np.zeros(n)
    edge = p.edge_taper
    tap = p.gate_taper

    def slot_index(t: float) -> int:
        return int(np.floor((t - t_first) / dt + 0.5))

    touched: list[np.ndarray] = []
    for a, b in stretches:
        # slots fully inside [a + edge, b - edge): weight 1
        i_lo = max(0, int(np.ceil((a + edge - t_first) / dt + 0.5)))
        i_hi = min(n, int(np.floor((b - edge - t_first) / dt - 0.5)) + 1)
        if i_hi > i_lo:
            win2[i_lo:i_hi] = 1.0
        for t_a, t_b in ((a, a + edge), (b - edge, b)):
            s0, s1 = max(0, slot_index(t_a)), min(n, slot_index(t_b) + 1)
            if s1 > s0:
                touched.append(np.arange(s0, s1))
    gate_slots = []
    for g in gates:
        s0, s1 = max(0, slot_index(g.gps_start - tap)), min(n, slot_index(g.gps_end + tap) + 1)
        gate_slots.append((s0, s1))
        if s1 > s0:
            touched.append(np.arange(s0, s1))
    mask = win2 == 1.0
    if touched:
        idx = np.unique(np.concatenate(touched))
        sub = (np.arange(oversample) + 0.5) / oversample - 0.5
        t = t_first + (idx[:, None] + sub[None, :]) * dt
        starts = np.array([s[0] for s in stretches], dtype=np.float64)
        stops = np.array([s[1] for s in stretches], dtype=np.float64)
        j = np.searchsorted(starts, t, side="right") - 1
        inside = (j >= 0) & (t < stops[np.clip(j, 0, None)])
        jj = np.clip(j, 0, None)
        if edge > 0:
            r = np.minimum((t - starts[jj]) / edge, (stops[jj] - t) / edge)
            w = np.where(inside, np.where(r < 1.0, np.sin(0.5 * np.pi * np.clip(r, 0, 1)) ** 2, 1.0), 0.0)
        else:
            w = inside.astype(np.float64)
        for g, (s0, s1) in zip(gates, gate_slots):
            if s1 <= s0:
                continue
            r0, r1 = np.searchsorted(idx, s0), np.searchsorted(idx, s1)
            ts = t[r0:r1]
            f = np.ones_like(ts)
            f[(ts >= g.gps_start) & (ts < g.gps_end)] = 0.0
            if tap > 0:
                fall = (ts < g.gps_start) & (ts >= g.gps_start - tap)
                f[fall] = np.sin(0.5 * np.pi * (g.gps_start - ts[fall]) / tap) ** 2
                rise = (ts >= g.gps_end) & (ts < g.gps_end + tap)
                f[rise] = np.sin(0.5 * np.pi * (ts[rise] - g.gps_end) / tap) ** 2
            w[r0:r1] *= f
        win2[idx] = np.mean(w**2, axis=1)
        mask[idx] = False
    return np.sqrt(win2).astype(np.float32), mask
