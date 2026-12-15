"""The v2 cleaning pipeline: raw GWOSC files to one band product per band.

Steps (``docs/cleaning_pipeline.md`` explains each and why):

1. **Inventory.** Find the detector's files, check each against its own
   metadata, and group them into runs of back-to-back files. Read the DQ
   and injection bits.
2. **Strain check.** Every DQ-good second must be finite and not constant
   (a dead channel); such seconds raise, or are dropped (``bad_strain``).
3. **Conditioning**, per run as one series: DQ stretches, zero-phase 10/15 Hz
   high-pass, edge tapers (:func:`conditioning.condition_run`).
4. **Gating.** Loud transients are found on whitened broadband strain, file
   by file with context, and merged into one GPS gate list per run
   (:func:`conditioning.detect_gates_run`).
5. **Channelizing.** One FFT per 2 h block serves every band: real series at
   exactly 2B, heterodyned at fmin against the global epoch
   (:class:`channelize.FFTChannelizer`). Strong lines are first put back into
   the block's gates (:func:`conditioning.fill_lines`), so that a gate does
   not spread them over their band. Contiguous block parts are buffered in
   bounded RAM and written to private sequential scratch files, so memory
   does not grow with the number of bands or days. If the scratch disk cannot
   hold all bands at once they are processed in chunks of at most
   ``chunk_gb``, one pass over the strain per chunk.
6. **Window and mask** of each output sample from the DQ stretches, tapers and
   gates (computed once per bandwidth); samples with no live data are set to
   exactly 0.
7. **Vetoes, noise and lines** per band: a narrowband outlier veto and an
   excess-power veto for what the broadband gate cannot see, repeated until
   nothing new is found (:func:`noise.veto_band`), then the noise per segment
   and the lines (:func:`noise.estimate_noise`). Segments far above the
   band's median noise are dropped whole (:func:`noise.segment_veto`).
8. **Write** one HDF5 product per band (:mod:`products`).

Steps 1-4 run in parallel over files and runs, step 5 over block parts and
steps 6-8 over bands, with ``workers`` processes.

Usage::

    from strainer import BandSpec, PipelineConfig, run_pipeline
    cfg = PipelineConfig(data_dir=..., out_dir=..., ifo="H1",
                         bands=[BandSpec(100.68, 0.1), BandSpec(145.4, 0.1)])
    paths = run_pipeline(cfg)

or ``python -m strainer clean --help``.
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import resource
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
)
for _env_key in _THREAD_ENV_VARS:
    os.environ.setdefault(_env_key, "1")

import numba
import numpy as np
import numpy.typing as npt
from numba import njit
from scipy.signal.windows import hann

from ._fft import rfft as _fast_rfft, set_global_fast_fft
from .channelize import FFTChannelizer, warmup_channelizer
from .conditioning import (
    ConditionedRun, ConditionedStrain, Gate, GateParams, RunData,
    block_psd, check_run_stretches, check_strain, condition_stretch_chunk,
    design_highpass, detect_gates, fill_lines, good_stretches, output_window, warmup_broadband,
)
from .config import BandSpec, PipelineConfig
from .inventory import RawFile, contiguous_runs, scan_directory
from .io import GwoscFile, read_gwosc
from .noise import (
    estimate_noise, gwosc_antialias_gain, inband_shape, segment_veto, veto_band,
    warmup_numba as _warmup_noise_numba,
)
from .planning import DOPPLER_MAX
from .products import BandProduct, product_path, write_product
from .provenance import provenance_attrs

__all__ = ["check_data", "product_range", "run_pipeline"]

logger = logging.getLogger(__name__)

_BLAS_PINNED_PID: int | None = None
_NUMBA_WARMED: bool = False


def _pin_single_thread() -> None:
    """Pin OpenMP, OpenBLAS/MKL, Numba, and FFT backends to 1 thread per worker."""
    global _BLAS_PINNED_PID
    for key in _THREAD_ENV_VARS:
        if key != "NUMBA_NUM_THREADS":
            os.environ[key] = "1"
    pid = os.getpid()
    if _BLAS_PINNED_PID != pid:
        _BLAS_PINNED_PID = pid
        try:
            soft_nofile, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
            target_nofile = 65536 if hard_nofile == resource.RLIM_INFINITY else min(hard_nofile, 65536)
            if soft_nofile < target_nofile:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target_nofile, hard_nofile))
        except OSError:
            pass
        site_dir = os.path.dirname(os.path.dirname(np.__file__))
        for pattern in ("*.libs/*openblas*.so*", "*.libs/*mkl*.so*"):
            for so_path in glob.glob(os.path.join(site_dir, pattern)):
                try:
                    lib = ctypes.CDLL(so_path)
                except OSError:
                    continue
                for sym in (
                    "scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads",
                    "openblas_set_num_threads", "MKL_Set_Num_Threads",
                ):
                    fn = getattr(lib, sym, None)
                    if fn is not None:
                        try:
                            fn.argtypes = [ctypes.c_int]
                            fn(1)
                        except Exception:  # noqa: BLE001
                            pass
    try:
        from numba.np.ufunc import parallel as _nb_parallel

        if not getattr(_nb_parallel, "_is_initialized", False):
            os.environ["NUMBA_NUM_THREADS"] = "1"
            numba.core.config.reload_config()
        else:
            os.environ["NUMBA_NUM_THREADS"] = str(numba.config.NUMBA_NUM_THREADS)
        if numba.get_num_threads() != 1:
            numba.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass
    set_global_fast_fft(nthreads=1)


# ---------------------------------------------------------------------------
# Compiled Numba kernels (pre-warmed once in parent before pool spawn)
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def _merge_intervals_numba(
    lo_sorted: npt.NDArray[np.float64], hi_ordered: npt.NDArray[np.float64], reach: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    m = lo_sorted.size
    ml = np.empty(m, dtype=np.float64)
    mh = np.empty(m, dtype=np.float64)
    if m == 0:
        return ml[:0], mh[:0]
    cur_l = lo_sorted[0] - reach
    cur_h = hi_ordered[0] + reach
    cnt = 0
    for idx in range(1, m):
        nl = lo_sorted[idx] - reach
        nh = hi_ordered[idx] + reach
        if nl <= cur_h:
            if nh > cur_h:
                cur_h = nh
        else:
            ml[cnt] = cur_l
            mh[cnt] = cur_h
            cnt += 1
            cur_l, cur_h = nl, nh
    ml[cnt] = cur_l
    mh[cnt] = cur_h
    cnt += 1
    return ml[:cnt].copy(), mh[:cnt].copy()


@njit(nogil=True, cache=True)
def _paint_near_grid_numba(
    epoch: float, n0: int, n: int, fs_out: float,
    ml: npt.NDArray[np.float64], mh: npt.NDArray[np.float64],
) -> npt.NDArray[np.bool_]:
    """O(G) grid-index interval paint matching ``epoch + (n0 + arange(n)) / fs_out`` bit-for-bit."""
    out = np.zeros(n, dtype=np.bool_)
    m = ml.size
    if m == 0 or n == 0:
        return out
    for idx in range(m):
        a, b = ml[idx], mh[idx]
        if b < a:
            continue
        kf_lo = (a - epoch) * fs_out - n0
        kf_hi = (b - epoch) * fs_out - n0
        if kf_hi < -4.0 or kf_lo > n + 4.0:
            continue
        k_lo = max(0, int(math.floor(kf_lo)) - 4)
        k_hi = min(n, int(math.ceil(kf_hi)) + 5)
        if k_hi <= k_lo:
            continue
        left_end = k_hi if k_hi - k_lo <= 32 else k_lo + 12
        for k in range(k_lo, left_end):
            tk = epoch + (n0 + float(k)) / fs_out
            if a <= tk <= b:
                out[k] = True
        if left_end < k_hi:
            right_start = k_hi - 12
            out[left_end:right_start] = True
            for k in range(right_start, k_hi):
                tk = epoch + (n0 + float(k)) / fs_out
                if a <= tk <= b:
                    out[k] = True
    return out


@njit(nogil=True, cache=True)
def _prep_band_slice_numba(
    src_1d: npt.NDArray[np.floating], col0: int,
    win_tmpl: npt.NDArray[np.float32], mask_tmpl: npt.NDArray[np.bool_],
    gap_tmpl: npt.NDArray[np.bool_], has_gap: bool,
    data_out: npt.NDArray[np.float64], win_out: npt.NDArray[np.float32], mask_out: npt.NDArray[np.bool_],
) -> None:
    """Copy a contiguous part slice into the worker's float64 band buffer, zeroing gaps."""
    m = src_1d.size
    if has_gap:
        for j in range(m):
            k = col0 + j
            win_out[k] = win_tmpl[k]
            mask_out[k] = mask_tmpl[k]
            data_out[k] = 0.0 if gap_tmpl[k] else float(src_1d[j])
    else:
        for j in range(m):
            k = col0 + j
            w = win_tmpl[k]
            win_out[k] = w
            mask_out[k] = mask_tmpl[k]
            data_out[k] = 0.0 if w == 0.0 else float(src_1d[j])


@njit(nogil=True, cache=True)
def _prep_band_zero_slice_numba(
    col0: int, col1: int,
    win_tmpl: npt.NDArray[np.float32], mask_tmpl: npt.NDArray[np.bool_],
    data_out: npt.NDArray[np.float64], win_out: npt.NDArray[np.float32], mask_out: npt.NDArray[np.bool_],
) -> None:
    for k in range(col0, col1):
        win_out[k] = win_tmpl[k]
        mask_out[k] = mask_tmpl[k]
        data_out[k] = 0.0


@njit(nogil=True, cache=True)
def _leakage_means_numba(
    data: npt.NDArray[np.float64], scale: npt.NDArray[np.float64], mask: npt.NDArray[np.bool_],
    raw_near_g: npt.NDArray[np.bool_], raw_near_e: npt.NDArray[np.bool_],
) -> tuple[float, float, float]:
    sum_g = sum_e = sum_f = 0.0
    cnt_g = cnt_e = cnt_f = 0
    for k in range(data.size):
        if mask[k]:
            d = data[k]
            z = (d * d) / scale[k]
            ig, ie = raw_near_g[k], raw_near_e[k]
            if ig:
                sum_g += z
                cnt_g += 1
            if ie:
                sum_e += z
                cnt_e += 1
            if not ig and not ie:
                sum_f += z
                cnt_f += 1
    return (
        sum_g / cnt_g if cnt_g > 0 else np.nan,
        sum_e / cnt_e if cnt_e > 0 else np.nan,
        sum_f / cnt_f if cnt_f > 0 else np.nan,
    )


def _warmup_numba() -> None:
    """Compile/load all Numba caches once in the parent process before forking/spawning workers."""
    global _NUMBA_WARMED
    _pin_single_thread()
    if _NUMBA_WARMED:
        return
    lo = np.array([1.0, 2.0], dtype=np.float64)
    hi = np.array([1.5, 2.5], dtype=np.float64)
    ml, mh = _merge_intervals_numba(lo, hi, 0.1)
    _paint_near_grid_numba(0.0, 0, 8, 2.0, ml, mh)

    # Read-only template arrays match np.load(..., mmap_mode="r") Numba array signatures.
    src32 = np.zeros(4, dtype=np.float32)
    src64 = np.zeros(4, dtype=np.float64)
    wf32 = np.ones(8, dtype=np.float32)
    mb = np.ones(8, dtype=np.bool_)
    gb = np.zeros(8, dtype=np.bool_)
    for arr in (src32, src64, wf32, mb, gb):
        arr.flags.writeable = False

    out_d = np.empty(8, dtype=np.float64)
    out_w = np.empty(8, dtype=np.float32)
    out_m = np.empty(8, dtype=np.bool_)
    _prep_band_slice_numba(src32, 0, wf32, mb, gb, True, out_d, out_w, out_m)
    _prep_band_slice_numba(src64, 0, wf32, mb, gb, True, out_d, out_w, out_m)
    _prep_band_zero_slice_numba(0, 4, wf32, mb, out_d, out_w, out_m)
    _leakage_means_numba(out_d, np.ones(8, dtype=np.float64), out_m, gb, gb)

    warmup_broadband()
    warmup_channelizer()
    _warmup_noise_numba()
    _NUMBA_WARMED = True


def _restrict(run: RunData, gps_start: float | None, gps_end: float | None) -> None:
    """Mark seconds outside ``[gps_start, gps_end)`` as not good."""
    t = run.gps_start + np.arange(run.duration)
    if gps_start is not None:
        run.good &= t >= gps_start
    if gps_end is not None:
        run.good &= t + 1 <= gps_end


def product_range(span_lo: int, span_hi: int, epoch: int, fs: Fraction) -> tuple[int, int]:
    """Output samples ``[n0, n1)`` whose slots overlap the live span ``[span_lo, span_hi)``.

    Sample n stands for ``[t_n - 1/(2 fs), t_n + 1/(2 fs))`` with
    ``t_n = epoch + n / fs`` (ISSUES.md A15: the product used to stop up to half
    a slot early and could start with an empty slot).
    """
    n0 = math.floor((Fraction(span_lo) - epoch) * fs + Fraction(1, 2))
    n1 = math.ceil((Fraction(span_hi) - epoch) * fs + Fraction(1, 2))
    return n0, n1


def _scratch_dtype(cfg: PipelineConfig) -> type[np.floating]:
    return np.float32 if cfg.work_dtype == "float32" else np.float64


def _batches(items: Sequence[Any], n_batches: int) -> list[Sequence[Any]]:
    step = max(1, math.ceil(len(items) / max(1, n_batches)))
    return [items[k : k + step] for k in range(0, len(items), step)]


# ---------------------------------------------------------------------------
# Process pool (workers > 1) or in-process execution (workers == 1)
# ---------------------------------------------------------------------------
_G: dict[str, Any] = {}  # per-process shared state, set by _init


def _init(state: dict[str, Any]) -> None:
    _pin_single_thread()
    _G.clear()
    _G.update(state)


class _Serial(Executor):
    def submit(self, fn, /, *args, **kwargs):  # type: ignore[override]
        fut: Future[Any] = Future()
        try:
            fut.set_result(fn(*args, **kwargs))
        except BaseException as e:  # noqa: BLE001 - re-raised by fut.result()
            fut.set_exception(e)
        return fut


@contextmanager
def _executor(workers: int, state: dict[str, Any]) -> Iterator[Executor]:
    _pin_single_thread()
    if workers <= 1:
        saved = dict(_G)
        _init(state)
        try:
            yield _Serial()
        finally:
            _G.clear()
            _G.update(saved)
        return
    _warmup_numba()
    ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init, initargs=(state,))
    try:
        yield ex
    except BaseException:
        ex.shutdown(wait=True, cancel_futures=True)  # do not start queued tasks after an error or a stop
        raise
    ex.shutdown(wait=True)


_SIGTERM_SIGNUM: int = 0


def _check_sigterm() -> None:
    if _SIGTERM_SIGNUM:
        raise SystemExit(128 + _SIGTERM_SIGNUM)


@contextmanager
def _stop_on_sigterm() -> Iterator[None]:
    """Turn SIGTERM (kill, scheduler time limits) into SystemExit, so the scratch folder is removed."""
    global _SIGTERM_SIGNUM
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    _SIGTERM_SIGNUM = 0

    def handler(signum: int, frame: Any) -> None:
        global _SIGTERM_SIGNUM
        _SIGTERM_SIGNUM = signum
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        _SIGTERM_SIGNUM = 0
        signal.signal(signal.SIGTERM, previous)


def _map(ex: Executor, fn: Callable[..., Any], items: Iterable[Any]) -> list[Any]:
    _check_sigterm()
    futs = [ex.submit(fn, *(it if isinstance(it, tuple) else (it,))) for it in items]
    out = []
    for f in futs:
        _check_sigterm()
        out.append(f.result())
    _check_sigterm()
    return out


# ---------------------------------------------------------------------------
# Stage 1: Single-pass parallel metadata + DQ loading
# ---------------------------------------------------------------------------
def _task_inspect_header_batch(
    batch: Sequence[RawFile], ifo: str, dq_flags: tuple[str, ...]
) -> list[GwoscFile]:
    """Read and validate GWOSC header + DQ/injection masks once per file."""
    out: list[GwoscFile] = []
    keep_dq = set(dq_flags)
    keep_inj = keep_dq | {"NO_CW_HW_INJ"}
    for raw in batch:
        g = read_gwosc(raw.path, read_strain=False)
        if (g.ifo, g.gps_start, g.duration) != (ifo, raw.gps_start, raw.duration):
            raise ValueError(
                f"{raw.path.name}: name says {ifo} {raw.gps_start}+{raw.duration} s but meta says "
                f"{g.ifo} {g.gps_start}+{g.duration} s"
            )
        bits = {**g.injections, **g.dq}
        missing = [k for k in dq_flags if k not in bits]
        if missing:
            raise ValueError(f"{raw.path.name}: DQ/injection bits {missing} not in file")
        out.append(
            GwoscFile(
                path=g.path, ifo=g.ifo, gps_start=g.gps_start, duration=g.duration, fs=g.fs,
                strain_channel=g.strain_channel,
                dq={k: v for k, v in g.dq.items() if k in keep_dq},
                injections={k: v for k, v in g.injections.items() if k in keep_inj},
                strain=None,
            )
        )
    return out


def _scan_and_build_runs(
    cfg: PipelineConfig,
) -> tuple[list[RawFile], list[list[RawFile]], list[RunData], tuple[float, float] | None]:
    rng = None
    if cfg.gps_start is not None or cfg.gps_end is not None:
        rng = (
            cfg.gps_start if cfg.gps_start is not None else -np.inf,
            cfg.gps_end if cfg.gps_end is not None else np.inf,
        )
    files = scan_directory(cfg.data_dir, cfg.ifo, rng, verify=False)
    if not files:
        return [], [], [], rng
    dq_tuple = tuple(cfg.dq_flags)
    if cfg.workers <= 1 or len(files) <= 1:
        headers = _task_inspect_header_batch(files, cfg.ifo, dq_tuple)
    else:
        batches = [(b, cfg.ifo, dq_tuple) for b in _batches(files, 4 * cfg.workers)]
        with _executor(min(cfg.workers, len(batches)), {}) as ex:
            headers = [g for part in _map(ex, _task_inspect_header_batch, batches) for g in part]
    runs = contiguous_runs(files)
    run_data: list[RunData] = []
    pos = 0
    for r in runs:
        rd = RunData(r, cfg.dq_flags, gwosc_files=headers[pos : pos + len(r)])
        pos += len(r)
        _restrict(rd, cfg.gps_start, cfg.gps_end)
        run_data.append(rd)
    return files, runs, run_data, rng


# ---------------------------------------------------------------------------
# Stages 2-4: Fused strain check + chunked conditioning + file-parallel gating
# ---------------------------------------------------------------------------
def _task_check(path: str, good: npt.NDArray[np.bool_], fs: int) -> dict[str, npt.NDArray[np.int64]]:
    return check_strain(path, good, fs)


@dataclass
class _RunResult:
    cond: ConditionedRun
    gates: list[Gate]
    blocks: list[dict[str, float]]
    cw_on_seconds: int
    seconds: float


_GatePsdItem = tuple[int, int, str, int, int, int, int, list[tuple[int, int]]]
_GateDetectItem = tuple[
    int, int, str, int, int, int, int, int, list[tuple[int, int]], npt.NDArray[np.float64] | None, int, bool
]


def _highpass_taps(p: GateParams, fs: int) -> npt.NDArray[np.float64] | None:
    cache: dict[tuple[GateParams, int], npt.NDArray[np.float64] | None] = _G.setdefault("_taps_cache", {})
    key = (p, fs)
    if key not in cache:
        cache[key] = design_highpass(p, fs)
    return cache[key]


def _task_cond_whole_run(
    r_idx: int, rd: RunData, out_path_str: str,
    kept: list[tuple[int, int]], dropped: list[tuple[int, int]], verify: bool,
) -> tuple[int, list[int], list[int], float]:
    t0 = time.perf_counter()
    cfg: PipelineConfig = _G["cfg"]
    p, fs = cfg.gating, rd.fs
    taps = _highpass_taps(p, fs)
    out = np.lib.format.open_memmap(out_path_str, mode="w+", dtype=_scratch_dtype(cfg), shape=(rd.n_samples,))
    nf_all: list[int] = []
    ct_all: list[int] = []
    try:
        if verify and dropped:
            nf_d, ct_d = check_run_stretches(rd, dropped)
            nf_all.extend(nf_d)
            ct_all.extend(ct_d)
        for a_s, b_s in kept:
            nf, ct = condition_stretch_chunk(
                rd, out, a_s, b_s, 0, (b_s - a_s) * fs, taps, p.edge_taper,
                verify_strain=verify, abort_on_bad=verify,
            )
            nf_all.extend(nf)
            ct_all.extend(ct)
    finally:
        del out
    return r_idx, nf_all, ct_all, time.perf_counter() - t0


def _task_cond_stretch_chunk(
    r_idx: int, rd: RunData, out_path_str: str, a_s: int, b_s: int, c0: int, c1: int, verify: bool
) -> tuple[int, list[int], list[int], float]:
    t0 = time.perf_counter()
    p: GateParams = _G["cfg"].gating
    taps = _highpass_taps(p, rd.fs)
    out = np.load(out_path_str, mmap_mode="r+")
    try:
        nf, ct = condition_stretch_chunk(
            rd, out, a_s, b_s, c0, c1, taps, p.edge_taper, verify_strain=verify, abort_on_bad=verify
        )
    finally:
        del out
    return r_idx, nf, ct, time.perf_counter() - t0


def _task_check_dropped_stretches(
    r_idx: int, rd: RunData, dropped: list[tuple[int, int]]
) -> tuple[int, list[int], list[int], float]:
    t0 = time.perf_counter()
    nf, ct = check_run_stretches(rd, dropped)
    return r_idx, nf, ct, time.perf_counter() - t0


def _task_gate_psd_batch(
    items: Sequence[_GatePsdItem],
) -> list[tuple[int, int, tuple[npt.NDArray[np.float64], int] | None]]:
    p: GateParams = _G["cfg"].gating
    out: list[tuple[int, int, tuple[npt.NDArray[np.float64], int] | None]] = []
    last_path, x_all = "", None
    for r_idx, f_idx, path_str, g0, fs, lo, hi, st_samples in items:
        if path_str != last_path:
            x_all, last_path = np.load(path_str, mmap_mode="r"), path_str
        blk = np.asarray(x_all[(lo - g0) * fs : (hi - g0) * fs], dtype=np.float64)
        out.append((r_idx, f_idx, block_psd(blk, st_samples, p, fs)))
    return out


def _task_gate_detect_batch(
    items: Sequence[_GateDetectItem],
) -> list[tuple[int, int, list[tuple[int, int, int, float]], float, int]]:
    cfg: PipelineConfig = _G["cfg"]
    p, epoch = cfg.gating, cfg.epoch
    out: list[tuple[int, int, list[tuple[int, int, int, float]], float, int]] = []
    last_path, x_all = "", None
    for r_idx, f_idx, path_str, g0, run_end, fs, lo, hi, st_samples, psd_in, n_seg_in, single_file in items:
        if path_str != last_path:
            x_all, last_path = np.load(path_str, mmap_mode="r"), path_str
        blk = np.asarray(x_all[(lo - g0) * fs : (hi - g0) * fs], dtype=np.float64)
        if single_file:
            est = block_psd(blk, st_samples, p, fs)
            if est is None:
                out.append((r_idx, f_idx, [], float("nan"), 0))
                continue
            psd, n_seg = est
        else:
            assert psd_in is not None
            psd, n_seg = psd_in, n_seg_in
        edge_zone = int(round(p.white_dur * fs))
        a_ok = edge_zone if lo > g0 else 0
        b_ok = len(blk) - edge_zone if hi < run_end else len(blk)
        clusters, det = detect_gates(blk, st_samples, p, fs, psd=psd, valid=(a_ok, b_ok))
        k_lo = (lo - epoch) * fs
        shifted = [(k_lo + first, k_lo + last + 1, k_lo + k, peak) for first, last, k, peak in clusters]
        out.append((r_idx, f_idx, shifted, float(det["sigma"]), n_seg))
    return out


def _run_stages_2_to_4(
    ex: Executor, cfg: PipelineConfig, run_data: list[RunData], work: Path
) -> tuple[list[RunData], list[_RunResult], int, int]:
    """Fused single-read Stage 2+3 conditioning + file-parallel Stage 4 gating."""
    p = cfg.gating
    dtype = _scratch_dtype(cfg)
    taps = design_highpass(p, run_data[0].fs)
    half = 0 if taps is None else (len(taps) - 1) // 2

    def _schedule_conditioning(
        runs_to_do: list[tuple[int, RunData, Path]], verify: bool
    ) -> tuple[
        dict[int, tuple[list[tuple[int, int]], list[tuple[int, int]]]],
        dict[int, list[int]], dict[int, list[int]], dict[int, float],
    ]:
        meta_by_run: dict[int, tuple[list[tuple[int, int]], list[tuple[int, int]]]] = {}
        whole_jobs: list[tuple[int, tuple[Any, ...]]] = []
        chunk_jobs: list[tuple[int, tuple[Any, ...]]] = []
        drop_jobs: list[tuple[int, tuple[Any, ...]]] = []

        for r_idx, rd, out_path in runs_to_do:
            fs = rd.fs
            every = good_stretches(rd.good)
            kept = [s for s in every if (s[1] - s[0]) >= p.min_stretch]
            dropped = [s for s in every if (s[1] - s[0]) < p.min_stretch]
            meta_by_run[r_idx] = (kept, dropped)
            chunk_sz = max(fs, ((1 << 23) // fs) * fs)

            for a_s, b_s in kept:
                if taps is not None and (b_s - a_s) * fs <= half:
                    raise ValueError(
                        f"stretch of {(b_s - a_s) * fs} samples is shorter than the filter half-length {half}"
                    )

            total_kept_samples = sum((b_s - a_s) * fs for a_s, b_s in kept)
            if cfg.workers <= 1 or (len(rd.files) == 1 and total_kept_samples <= chunk_sz):
                whole_jobs.append((rd.n_samples, (r_idx, rd, str(out_path), kept, dropped, verify)))
            else:
                del_arr = np.lib.format.open_memmap(out_path, mode="w+", dtype=dtype, shape=(rd.n_samples,))
                del del_arr
                if verify and dropped:
                    drop_jobs.append((sum((db - da) * fs for da, db in dropped), (r_idx, rd, dropped)))
                for a_s, b_s in kept:
                    n = (b_s - a_s) * fs
                    for c0 in range(0, n, chunk_sz):
                        c1 = min(n, c0 + chunk_sz)
                        chunk_jobs.append((c1 - c0, (r_idx, rd, str(out_path), a_s, b_s, c0, c1, verify)))

        # LPT scheduling: longest jobs first across all workers
        futs = [
            ex.submit(fn, *args)
            for fn, jobs in (
                (_task_cond_stretch_chunk, chunk_jobs),
                (_task_cond_whole_run, whole_jobs),
                (_task_check_dropped_stretches, drop_jobs),
            )
            for _, args in sorted(jobs, key=lambda item: -item[0])
        ]

        nf_by_run: dict[int, list[int]] = {r_idx: [] for r_idx, _, _ in runs_to_do}
        ct_by_run: dict[int, list[int]] = {r_idx: [] for r_idx, _, _ in runs_to_do}
        sec_by_run: dict[int, float] = {r_idx: 0.0 for r_idx, _, _ in runs_to_do}
        for fut in futs:
            r_idx, nf, ct, dt = fut.result()
            if nf:
                nf_by_run[r_idx].extend(nf)
            if ct:
                ct_by_run[r_idx].extend(ct)
            sec_by_run[r_idx] += dt
        return meta_by_run, nf_by_run, ct_by_run, sec_by_run

    t_check_cond = time.perf_counter()
    initial_specs = [(r_idx, rd, work / f"run{r_idx:04d}_{rd.gps_start}.npy") for r_idx, rd in enumerate(run_data)]
    meta_by_run, nf_by_run, ct_by_run, sec_by_run = _schedule_conditioning(initial_specs, verify=True)

    all_nf = sorted(s for v in nf_by_run.values() for s in v)
    all_ct = sorted(s for v in ct_by_run.values() for s in v)
    n_nonfinite, n_constant = len(all_nf), len(all_ct)
    if n_nonfinite + n_constant:
        bad_gps = sorted(all_nf + all_ct)
        msg = (
            f"{n_nonfinite} DQ-good second(s) with NaN/inf strain and {n_constant} with constant "
            f"strain, e.g. GPS {bad_gps[:5]}"
        )
        if cfg.bad_strain == "raise":
            raise ValueError(msg + "; pass bad_strain='drop' to treat them as DQ-bad")
        logger.warning("%s: dropped", msg)
        dirty_specs: list[tuple[int, RunData, Path]] = []
        for r_idx, rd, out_path in initial_specs:
            bad_r = nf_by_run[r_idx] + ct_by_run[r_idx]
            if not bad_r:
                continue
            rd.good[np.asarray(bad_r, dtype=np.int64) - rd.gps_start] = False
            if rd.good.any():
                dirty_specs.append((r_idx, rd, out_path))
            else:
                out_path.unlink(missing_ok=True)
        if dirty_specs:
            dirty_meta, _, _, dirty_sec = _schedule_conditioning(dirty_specs, verify=False)
            meta_by_run.update(dirty_meta)
            for k, v in dirty_sec.items():
                sec_by_run[k] += v

    surviving_pairs = [(r_idx, rd) for r_idx, rd in enumerate(run_data) if rd.good.any()]
    if not surviving_pairs:
        raise ValueError("no usable data after the strain check")
    logger.info("checked & conditioned %d runs in %.1f s", len(surviving_pairs), time.perf_counter() - t_check_cond)

    conds: list[ConditionedRun] = []
    surviving_rds: list[RunData] = []
    run_times: list[float] = []
    for orig_idx, rd in surviving_pairs:
        kept, dropped = meta_by_run[orig_idx]
        to_gps = rd.gps_start
        conds.append(
            ConditionedRun(
                gps_start=rd.gps_start, fs=rd.fs, path=work / f"run{orig_idx:04d}_{rd.gps_start}.npy",
                stretches=[(a + to_gps, b + to_gps) for a, b in kept],
                dropped=[(a + to_gps, b + to_gps) for a, b in dropped],
                files=rd.files,
            )
        )
        surviving_rds.append(rd)
        run_times.append(sec_by_run[orig_idx])

    # -- Stage 4: parallel per-file glitch gating across all runs --------------
    t_gate0 = time.perf_counter()
    n_runs = len(conds)
    gates_per_run: list[list[Gate]] = [[] for _ in range(n_runs)]
    blocks_per_run: list[list[dict[str, float]]] = [[] for _ in range(n_runs)]

    if p.detect:
        context = cfg.gate_context
        defs_per_run: list[list[tuple[int, int, list[tuple[int, int]]]]] = []
        psd_items: list[_GatePsdItem] = []
        for r_idx, cond in enumerate(conds):
            fs, g0 = cond.fs, cond.gps_start
            run_end = g0 + surviving_rds[r_idx].duration
            r_defs: list[tuple[int, int, list[tuple[int, int]]]] = []
            for f_idx, f in enumerate(cond.files):
                lo, hi = max(g0, f.gps_start - context), min(run_end, f.gps_end + context)
                st_samp = [((max(a, lo) - lo) * fs, (min(b, hi) - lo) * fs) for a, b in cond.stretches if b > lo and a < hi]
                r_defs.append((lo, hi, st_samp))
                blocks_per_run[r_idx].append(
                    {"gps_start": f.gps_start, "sigma": float("nan"), "n_psd_segments": 0, "n_gates": 0}
                )
                if len(cond.files) > 1 and st_samp:
                    psd_items.append((r_idx, f_idx, str(cond.path), g0, fs, lo, hi, st_samp))
            defs_per_run.append(r_defs)

        psds_map: dict[tuple[int, int], tuple[npt.NDArray[np.float64], int] | None] = {}
        if psd_items:
            for batch_res in _map(ex, _task_gate_psd_batch, [(b,) for b in _batches(psd_items, 4 * cfg.workers)]):
                for r_idx, f_idx, est in batch_res:
                    psds_map[(r_idx, f_idx)] = est

        detect_items: list[_GateDetectItem] = []
        for r_idx, cond in enumerate(conds):
            fs, g0 = cond.fs, cond.gps_start
            run_end = g0 + surviving_rds[r_idx].duration
            r_defs = defs_per_run[r_idx]
            if len(cond.files) == 1:
                lo, hi, st_samp = r_defs[0]
                if st_samp:
                    detect_items.append((r_idx, 0, str(cond.path), g0, run_end, fs, lo, hi, st_samp, None, 0, True))
            else:
                have = [
                    psds_map[(r_idx, f_idx)][0]  # type: ignore[index]
                    for f_idx in range(len(r_defs))
                    if psds_map.get((r_idx, f_idx)) is not None
                ]
                fallback = np.median(np.stack(have), axis=0) if have else None
                ref = fallback if (p.ref_psd and len(have) >= 3) else None
                for f_idx, (lo, hi, st_samp) in enumerate(r_defs):
                    if not st_samp:
                        continue
                    est = psds_map.get((r_idx, f_idx))
                    if est is None:
                        if fallback is None:
                            continue
                        psd_use, n_seg = fallback, 0
                    else:
                        psd_use, n_seg = (est[0] if ref is None else np.minimum(est[0], ref)), est[1]
                    detect_items.append(
                        (r_idx, f_idx, str(cond.path), g0, run_end, fs, lo, hi, st_samp, psd_use, n_seg, False)
                    )

        found_per_run: list[list[tuple[int, int, int, float]]] = [[] for _ in range(n_runs)]
        if detect_items:
            for batch_res in _map(ex, _task_gate_detect_batch, [(b,) for b in _batches(detect_items, 4 * cfg.workers)]):
                for r_idx, f_idx, shifted, sigma, n_seg in batch_res:
                    info = blocks_per_run[r_idx][f_idx]
                    info["sigma"] = sigma
                    info["n_psd_segments"] = n_seg
                    if shifted:
                        found_per_run[r_idx].extend(shifted)

        for r_idx, cond in enumerate(conds):
            fs = cond.fs
            pad, join = int(round(p.gate_pad * fs)), int(round(p.cluster_window * fs))
            merged: list[list[float]] = []
            for a, b, k, peak in sorted(found_per_run[r_idx]):
                if merged and a <= merged[-1][1] + join:
                    m = merged[-1]
                    m[1] = max(m[1], b)
                    if peak > m[3]:
                        m[2], m[3] = k, peak
                else:
                    merged.append([a, b, k, peak])
            r_gates = [Gate(int(a) - pad, int(b) + pad, int(k), float(pk), fs, cfg.epoch) for a, b, k, pk in merged]
            gates_per_run[r_idx] = r_gates
            for info, f in zip(blocks_per_run[r_idx], cond.files):
                info["n_gates"] = sum(1 for g in r_gates if f.gps_start <= g.gps_peak < f.gps_end)

    gate_share = (time.perf_counter() - t_gate0) / max(1, n_runs)
    results: list[_RunResult] = []
    for r_idx, (rd, cond) in enumerate(zip(surviving_rds, conds)):
        kept_mask = np.zeros(rd.duration, dtype=bool)
        for a, b in cond.stretches:
            kept_mask[a - rd.gps_start : b - rd.gps_start] = True
        results.append(
            _RunResult(
                cond=cond, gates=gates_per_run[r_idx], blocks=blocks_per_run[r_idx],
                cw_on_seconds=int(np.sum(kept_mask & ~rd.cw_injection_off)),
                seconds=run_times[r_idx] + gate_share,
            )
        )
    return surviving_rds, results, n_nonfinite, n_constant


# ---------------------------------------------------------------------------
# Stage 5a: Segment-chunked parallel mean_psd + sliced in-band shape fit
# ---------------------------------------------------------------------------
def _task_psd_segments(
    segs: Sequence[tuple[str, int]], fs: int, seg_s: int
) -> tuple[npt.NDArray[np.float64], int]:
    nper = int(seg_s * fs)
    win = hann(nper, sym=False)
    scale = 2.0 / (fs * float(np.sum(win**2)))
    total = np.zeros(nper // 2 + 1, dtype=np.float64)
    if not segs:
        return total, 0
    last_path, arr = "", None
    batch_sz = min(16, len(segs))
    batch_buf = np.empty((batch_sz, nper), dtype=np.float64)
    for k in range(0, len(segs), batch_sz):
        chunk_segs = segs[k : k + batch_sz]
        sub = batch_buf[: len(chunk_segs)]
        for row, (path_str, i0) in enumerate(chunk_segs):
            if path_str != last_path:
                arr, last_path = np.load(path_str, mmap_mode="r"), path_str
            np.multiply(arr[i0 : i0 + nper], win, out=sub[row], casting="unsafe")
        X = _fast_rfft(sub, axis=-1, workers=1)
        total += np.sum(X.real**2 + X.imag**2, axis=0) * scale
    return total, len(segs)


def _fit_inband_shapes(
    ex: Executor, cfg: PipelineConfig, results: Sequence[_RunResult],
    chan: FFTChannelizer, todo: Sequence[int], fs_in: int,
) -> int:
    cp = cfg.channelizer
    t1 = time.perf_counter()
    tap, edge_s, seg_s = cfg.gating.gate_taper, cfg.gating.edge_taper + 2.0, cp.flatten_psd_seg
    seg_jobs: list[tuple[str, int]] = []
    for res in results:
        c = res.cond
        if not c.stretches:
            continue
        g0 = np.array([g.gps_start - tap for g in res.gates], dtype=np.float64)
        g1 = np.array([g.gps_end + tap for g in res.gates], dtype=np.float64)
        if g0.size:
            order = np.argsort(g0)
            g0, g1 = g0[order], np.maximum.accumulate(g1[order])
        p_str = str(c.path)
        for a, b in c.stretches:
            t = a + edge_s
            while t + seg_s <= b - edge_s:
                k = int(np.searchsorted(g0, t + seg_s)) if g0.size else 0
                if k == 0 or g1[k - 1] <= t:
                    seg_jobs.append((p_str, int(round((t - c.gps_start) * fs_in))))
                t += seg_s
    n_psd = len(seg_jobs)
    if n_psd:
        psd_tasks = [(b, fs_in, seg_s) for b in _batches(seg_jobs, min(n_psd, 2 * cfg.workers))]
        psd = sum(t for t, _ in _map(ex, _task_psd_segments, psd_tasks)) / n_psd
        freqs = np.fft.rfftfreq(seg_s * fs_in, 1.0 / fs_in)
        df = float(freqs[1])
        for i in todo:
            fmin_f, band_f = float(cfg.bands[i].fmin), float(cfg.bands[i].band)
            fc, hw = fmin_f + 0.5 * band_f, max(0.75 * band_f, 0.25)
            k0 = max(0, int(math.floor((fc - hw) / df)) - 2)
            k1 = min(freqs.size, int(math.ceil((fc + hw) / df)) + 3)
            chan.set_shape(
                i,
                inband_shape(
                    freqs[k0:k1], psd[k0:k1], n_psd, fmin_f, band_f,
                    min_change=cp.flatten_min, max_range=cp.flatten_max_range,
                ),
            )
    n_flat = sum(chan.shapes[i] is not None for i in todo)
    logger.info(
        "in-band PSD from %d segments of %d s: %d of %d bands flattened (%.1f s)",
        n_psd, seg_s, n_flat, len(todo), time.perf_counter() - t1,
    )
    return n_psd


# ---------------------------------------------------------------------------
# Stage 5c-5d: Grouped batched channelizer + contiguous private block-part scratch
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Chunk:
    """Bands channelized together, grouped by distinct bandwidth."""

    bands: tuple[int, ...]  # indices into cfg.bands
    rows: dict[Fraction, tuple[int, ...]]  # bandwidth -> band indices, in row order
    ranges: dict[Fraction, tuple[int, int]]  # bandwidth -> (n0, n1)


def _partition_blocks_into_parts(
    blocks: Sequence[int], chunk: _Chunk, chan: FFTChannelizer, cfg: PipelineConfig
) -> tuple[int, list[tuple[int, list[int]]]]:
    """Split sorted *blocks* into contiguous block-range parts with bounded RAM & <=384 files/B."""
    if not blocks:
        return 1, []
    itemsize = np.dtype(_scratch_dtype(cfg)).itemsize
    bytes_per_block = max(
        1, sum(len(idx) * chan.samples_per_hop(idx[0]) * itemsize for idx in chunk.rows.values() if idx)
    )
    max_part_bytes = min(1.0e9, 96.0e9 / max(1, cfg.workers))
    bpp = max(
        max(1, math.ceil(len(blocks) / 384)),
        min(max(1, int(max_part_bytes // bytes_per_block)), max(1, len(blocks) // max(1, 2 * cfg.workers))),
    )
    return bpp, [(pid, list(blocks[k : k + bpp])) for pid, k in enumerate(range(0, len(blocks), bpp))]


def _task_channelize_part(
    chunk_id: int, part_id: int, max_bpp: int, chunk: _Chunk, part_blocks: Sequence[int]
) -> tuple[int, int, int, int, dict[Fraction, tuple[int, int, str]]]:
    """Channelize contiguous *part_blocks* in anonymous RAM and write one private sequential .npy per B."""
    if not part_blocks:
        return part_id, 0, 0, 0, {}
    _G.pop("_b_ws", None)
    cfg: PipelineConfig = _G["cfg"]
    chan: FFTChannelizer = _G["chan"]
    reader: ConditionedStrain = _G["reader"]
    gating, scratch_dt = cfg.gating, _scratch_dtype(cfg)
    n_data = n_filled = max_bins = 0

    s5_bufs = _G.get("_s5_bufs")
    if s5_bufs is None or s5_bufs[0] != chan.N:
        w_buf = (
            (np.empty(chan.N, dtype=np.float32), np.empty(chan.N, dtype=np.float32))
            if (gating.line_fill and gating.detect)
            else None
        )
        s5_bufs = (chan.N, chan.block_buffer(), w_buf)
        _G["_s5_bufs"] = s5_bufs
    _, block_buf, weights_buf = s5_bufs

    sph_by_B = {B: chan.samples_per_hop(idx[0]) for B, idx in chunk.rows.items() if idx}
    cached_grp = _G.get("_chan_groups")
    if cached_grp is None or cached_grp[0] != chunk_id:
        groups = chan.prepare_groups(chunk.rows)
        _G["_chan_groups"] = (chunk_id, groups)
    else:
        groups = cached_grp[1]

    # Reusable 1D flat RAM buffer per (worker, chunk_id, B) so every 2D reshape (n_rows, p_cols)
    # is 100% C-contiguous with zero per-part mmap/munmap page-fault churn and zero np.save copy.
    cached_fb = _G.get("_part_flat_bufs")
    if cached_fb is None or cached_fb[0] != chunk_id or cached_fb[1] != max_bpp:
        _G.pop("_part_flat_bufs", None)
        flat_bufs = {
            B: np.empty(len(idx) * max_bpp * sph_by_B[B], dtype=scratch_dt)
            for B, idx in chunk.rows.items() if idx
        }
        _G["_part_flat_bufs"] = (chunk_id, max_bpp, flat_bufs)
    else:
        flat_bufs = cached_fb[2]

    b_start, b_end = part_blocks[0], part_blocks[-1] + 1
    out_views: dict[Fraction, npt.NDArray[np.floating]] = {}
    part_ranges_B: dict[Fraction, tuple[int, int]] = {}
    for B, idx in chunk.rows.items():
        if not idx:
            continue
        sph = sph_by_B[B]
        n0, n1 = chunk.ranges[B]
        p_lo, p_hi = max(b_start * sph, n0), min(b_end * sph, n1)
        if p_hi > p_lo:
            view = flat_bufs[B][: len(idx) * (p_hi - p_lo)].reshape(len(idx), p_hi - p_lo)
            view.fill(0)
            out_views[B] = view
            part_ranges_B[B] = (p_lo, p_hi)

    for b in part_blocks:
        block = reader(chan.block_start(b), chan.N, out=block_buf)
        if not block.any():
            continue
        n_data += 1
        if gating.line_fill and gating.detect:
            w_gate, w_stretch = reader.weights(chan.block_start(b), chan.N, out=weights_buf)
            block, info = fill_lines(block, w_gate, w_stretch, reader.fs, gating, overwrite_x=True)
            n_filled += info["bins"] > 0
            max_bins = max(max_bins, info["bins"])
        X = chan.rfft_block(block)
        for B, y_2d in chan.channelize_grouped(X, b, groups).items():
            if B not in out_views:
                continue
            p_lo, p_hi = part_ranges_B[B]
            sph = sph_by_B[B]
            a, z = b * sph, (b + 1) * sph
            lo, hi = max(a, p_lo), min(z, p_hi)
            if hi > lo:
                out_views[B][:, lo - p_lo : hi - p_lo] = y_2d[:, lo - a : hi - a]

    work_dir = Path(_G["work"])
    part_manifest: dict[Fraction, tuple[int, int, str]] = {}
    for B, (p_lo, p_hi) in part_ranges_B.items():
        n0, _ = chunk.ranges[B]
        if n_data == 0:
            part_manifest[B] = (p_lo - n0, p_hi - n0, "")
        else:
            p_path = str(work_dir / f"chunk{chunk_id:04d}_p{part_id:04d}_B{float(B):.6f}.npy")
            np.save(p_path, out_views[B])
            part_manifest[B] = (p_lo - n0, p_hi - n0, p_path)

    return part_id, n_data, n_filled, max_bins, part_manifest


# ---------------------------------------------------------------------------
# Stage 6a-8: Window templates, per-(worker, B) caching, LPT finalization
# ---------------------------------------------------------------------------
def _paint_near_grid(
    epoch: int, n0: int, n: int, fs_out: float,
    lo: npt.NDArray[np.float64], hi: npt.NDArray[np.float64], reach: float,
) -> npt.NDArray[np.bool_]:
    if lo.size == 0 or n <= 0:
        return np.zeros(max(0, n), dtype=bool)
    order = np.argsort(lo)
    ml, mh = _merge_intervals_numba(
        np.ascontiguousarray(lo[order], dtype=np.float64),
        np.ascontiguousarray(hi[order], dtype=np.float64),
        float(reach),
    )
    return _paint_near_grid_numba(float(epoch), int(n0), int(n), float(fs_out), ml, mh)


def _task_build_window_for_B(
    B: Fraction, n0: int, n1: int, work_str: str
) -> tuple[Fraction, tuple[str, str, str, str, str]]:
    stretches: list[tuple[int, int]] = _G["stretches"]
    gates: list[Gate] = _G["gates"]
    p: GateParams = _G["cfg"].gating
    epoch: int = _G["cfg"].epoch
    g_lo, g_hi = _G["gate_spans"]
    e_lo, e_hi = _G["edge_spans"]
    work, fs_out, n = Path(work_str), float(2 * B), n1 - n0
    w, m = output_window(stretches, gates, p, epoch=epoch, fs_out=fs_out, n0=n0, n=n)
    wp, mp_ = work / f"window_B{float(B):.6f}.npy", work / f"mask_B{float(B):.6f}.npy"
    np.save(wp, w)
    np.save(mp_, m)
    gp = ""
    if p.line_fill and p.detect and gates:
        ws, _ = output_window(stretches, [], p, epoch=epoch, fs_out=fs_out, n0=n0, n=n)
        gp = str(work / f"gap_B{float(B):.6f}.npy")
        np.save(gp, ws == 0)
        del ws
    reach = 3.0 / fs_out
    ng_p, ne_p = work / f"nearg_B{float(B):.6f}.npy", work / f"neare_B{float(B):.6f}.npy"
    np.save(ng_p, _paint_near_grid(epoch, n0, n, fs_out, g_lo, g_hi, reach))
    np.save(ne_p, _paint_near_grid(epoch, n0, n, fs_out, e_lo, e_hi, reach))
    return B, (str(wp), str(mp_), gp, str(ng_p), str(ne_p))


def _get_worker_b_workspace(B: Fraction, manifest_path: str) -> tuple[Any, ...]:
    """Return cached read-only templates + single-active-B reusable mutable buffers for this worker."""
    cached = _G.get("_b_ws")
    if cached is not None and cached[0] == B and cached[1] == manifest_path:
        return cached[2:]
    _G.pop("_b_ws", None)
    _G.pop("_part_flat_bufs", None)
    if _G.get("_n_chunks", 1) == 1:
        _G.pop("_s5_bufs", None)

    win_path, mask_path, gap_path, ng_path, ne_path = _G["windows"][B]
    win_tmpl = np.load(win_path, mmap_mode="r")
    mask_tmpl = np.load(mask_path, mmap_mode="r")
    has_gap = bool(gap_path)
    if has_gap:
        gap_tmpl = np.load(gap_path, mmap_mode="r")
    else:
        gap_tmpl = np.empty(0, dtype=np.bool_)
        gap_tmpl.flags.writeable = False
    near_g_tmpl = np.load(ng_path, mmap_mode="r")
    near_e_tmpl = np.load(ne_path, mmap_mode="r")
    n = int(win_tmpl.size)

    raw_parts: list[list[Any]] = json.loads(Path(manifest_path).read_text())
    parts = [(int(c0), int(c1), (np.load(p_str, mmap_mode="r") if p_str else None)) for c0, c1, p_str in raw_parts]
    ws = (
        parts, win_tmpl, mask_tmpl, gap_tmpl, has_gap, near_g_tmpl, near_e_tmpl,
        np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64),
        np.empty(n, dtype=np.float32), np.empty(n, dtype=np.bool_),
    )
    _G["_b_ws"] = (B, manifest_path, *ws)
    return ws


def _task_finalize(order_idx: int, i: int, B: Fraction, row: int, manifest_path: str) -> tuple[int, dict[str, Any]]:
    """Window, noise, veto and product of band *i* from its row of the chunk block parts."""
    cfg: PipelineConfig = _G["cfg"]
    band: BandSpec = cfg.bands[i]
    fs, fs_f = band.fs, float(band.fs)
    n0, _ = _G["ranges"][B]
    (parts, win_tmpl, mask_tmpl, gap_tmpl, has_gap, near_g_tmpl, near_e_tmpl,
     data, scale_buf, window, mask) = _get_worker_b_workspace(B, manifest_path)

    cursor = 0
    for col0, col1, p_mmap in parts:
        if p_mmap is None:
            continue
        if col0 > cursor:
            _prep_band_zero_slice_numba(cursor, col0, win_tmpl, mask_tmpl, data, window, mask)
        _prep_band_slice_numba(p_mmap[row], col0, win_tmpl, mask_tmpl, gap_tmpl, has_gap, data, window, mask)
        cursor = col1
    if cursor < data.size:
        _prep_band_zero_slice_numba(cursor, data.size, win_tmpl, mask_tmpl, data, window, mask)

    guard = _G["guard"][i]
    kw = dict(fmin=float(band.fmin), band=float(band.band), epoch=cfg.epoch, n0=n0, guard=guard, params=cfg.noise)
    nv, xv, scale, passes = veto_band(
        data, window, mask, epoch=cfg.epoch, n0=n0, fs=fs_f,
        segment=cfg.noise.segment, params=cfg.veto, scale_out=scale_buf,
    )
    v_a, v_b, v_peak = nv["start"], nv["stop"], nv["peak"]
    x_a, x_b, x_mean = xv["start"], xv["stop"], xv["peak"]
    noise = estimate_noise(data, window, mask, **kw)
    # segments far above the band's median noise are dropped whole (ISSUES.md R9)
    s_veto = {"gps_start": np.zeros(0), "duration": np.zeros(0), "ratio": np.zeros(0)}
    if cfg.veto.enabled and cfg.veto.segment_ratio is not None:
        s_veto = segment_veto(
            data, window, mask, noise, epoch=cfg.epoch, n0=n0, fs=fs_f,
            ratio=cfg.veto.segment_ratio, params=cfg.noise,
        )
        if s_veto["gps_start"].size:
            noise = estimate_noise(data, window, mask, **kw)

    # leakage diagnostics: single-pass zero-allocation mean z = x^2/s^2 next to gates and stretch edges
    near_gate_mz, near_edge_mz, far_mz = _leakage_means_numba(
        data, np.asarray(scale, dtype=np.float64), mask, near_g_tmpl, near_e_tmpl
    )

    gain = gwosc_antialias_gain([float(band.fmin), float(band.fmax)])
    chan: FFTChannelizer = _G["chan"]
    chan_shape = chan.shapes[i]
    g_edges = chan.shape_gain(i, [float(band.fmin), float(band.fmax)])
    usable = band.usable
    d_lo, d_hi = (float(band.fmin) + guard) / (1 - DOPPLER_MAX), (float(band.fmax) - guard) / (1 + DOPPLER_MAX)
    common = _G["common_attrs"]
    attrs = {
        **common,
        "config": {**common["config"], "bands": [band.to_list()]},
        "fmin_exact": str(band.fmin),
        "band_exact": str(band.band),
        "guard_hz": guard,
        "flat_band": [float(band.fmin) + guard, float(band.fmax) - guard],
        "usable_source_band": [float("nan"), float("nan")] if usable is None else list(usable),
        "usable_doppler_only": [d_lo, d_hi],
        "sqrt_sx_harmonic": noise.sqrt_sx_harmonic,
        "sqrt_sx_median": noise.sqrt_sx_median,
        "variance_ratio": noise.variance_ratio,
        "n_noise_segments": noise.n_segments_used,
        "n_lines": int(noise.lines["freq"].size),
        "n_broad_lines": int(noise.broad_lines["freq_lo"].size),
        "n_vetoes": int(v_a.size),
        "vetoed_seconds": float(np.sum(v_b - v_a) / fs),
        "n_excess_vetoes": int(x_a.size),
        "excess_vetoed_seconds": float(np.sum(x_b - x_a) / fs),
        "veto_passes": passes,
        "n_segment_vetoes": int(s_veto["gps_start"].size),
        "segment_vetoed_seconds": float(np.sum(s_veto["duration"])),
        "near_gate_mean_z": float(near_gate_mz),
        "near_edge_mean_z": float(near_edge_mz),
        "far_mean_z": float(far_mz),
        "inband_shape": [float("nan")] if chan_shape is None else list(chan_shape),
        "inband_gain_fmin": float(g_edges[0]),
        "inband_gain_fmax": float(g_edges[1]),
        "inband_gain_convention": (
            "every strain component at frequency f is scaled by g(f) = exp(-sum_k a_k u^k / 2), u = f - fc, "
            "with (fc, a1, a2, ...) = inband_shape (g = 1 if NaN); it makes the band's mean noise PSD flat at "
            "sqrt_sx^2. A CW of strain amplitude A at f appears with amplitude A g(f) gwosc_antialias_gain(f)."
        ),
        "gwosc_antialias_gain_fmin": float(gain[0]),
        "gwosc_antialias_gain_fmax": float(gain[1]),
        "rustyprune_band_ok": bool((band.band * 10).denominator == 1 and 1 <= band.band * 10 <= 10),
    }
    product = BandProduct(
        ifo=cfg.ifo, fmin=float(band.fmin), band=float(band.band), epoch=float(cfg.epoch), n0=n0,
        data=data, window=window, mask=mask, sqrt_sx=noise.sqrt_sx,
        tables={
            **_G["tables_common"],
            "noise_segments": noise.segments,
            "spectrum": noise.spectrum,
            "lines": noise.lines,
            "broad_lines": noise.broad_lines,
            "vetoes": {
                "gps_start": cfg.epoch + (n0 + v_a) / fs_f,
                "gps_end": cfg.epoch + (n0 + v_b) / fs_f,
                "peak_z": v_peak,
            },
            "excess_vetoes": {
                "gps_start": cfg.epoch + (n0 + x_a) / fs_f,
                "gps_end": cfg.epoch + (n0 + x_b) / fs_f,
                "mean_z": x_mean,
            },
            "segment_vetoes": s_veto,
        },
        attrs=attrs,
    )
    path = Path(_G["paths"][i])
    duty = product.duty_factor
    write_product(product, path, overwrite=cfg.overwrite)
    return order_idx, {
        "band": band.label(), "path": str(path), "n": int(data.size), "fs": fs_f,
        "sqrt_sx": noise.sqrt_sx, "duty": duty, "n_lines": attrs["n_lines"],
        "n_vetoes": int(v_a.size), "n_excess_vetoes": int(x_a.size),
        "near_gate_mean_z": attrs["near_gate_mean_z"],
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _chunks(
    cfg: PipelineConfig, todo: Sequence[int], ranges: dict[Fraction, tuple[int, int]], work: Path
) -> list[_Chunk]:
    """Split bands (sorted by frequency) into chunks of at most ``chunk_gb`` of scratch output.

    Every chunk is one more pass over all the conditioned strain (read, gate,
    FFT each block), so the fewer the better (ISSUES.md R3). With
    ``chunk_gb = None`` a chunk may take half of the free space of the scratch
    disk.
    """
    itemsize = np.dtype(_scratch_dtype(cfg)).itemsize
    total = float(sum(itemsize * (ranges[cfg.bands[i].band][1] - ranges[cfg.bands[i].band][0]) for i in todo))
    free = float(shutil.disk_usage(work).free)
    limit = 0.5 * free if cfg.chunk_gb is None else cfg.chunk_gb * 1e9
    groups: list[list[int]] = []
    size = 0.0
    for i in sorted(todo, key=lambda k: cfg.bands[k].fmin):
        B = cfg.bands[i].band
        nb = float(itemsize * (ranges[B][1] - ranges[B][0]))
        if groups and size + nb <= limit:
            groups[-1].append(i)
            size += nb
        else:
            groups.append([i])
            size = nb
    out = []
    for g in groups:
        rows: dict[Fraction, list[int]] = {}
        for i in g:
            rows.setdefault(cfg.bands[i].band, []).append(i)
        out.append(_Chunk(tuple(g), {B: tuple(v) for B, v in rows.items()}, dict(ranges)))
    logger.info(
        "channelizer scratch: %.1f GB for %d bands in %d pass(es) over the strain (%.0f GB free in %s)",
        total / 1e9, len(todo), len(out), free / 1e9, work,
    )
    if len(out) > 4:
        logger.warning(
            "%d passes over the strain: each one reads and transforms all of it again; a scratch "
            "disk with %.0f GB free (work_dir), a larger chunk_gb or work_dtype='float32' would "
            "need fewer",
            len(out), 2 * total / 1e9,
        )
    return out


def check_data(cfg: PipelineConfig) -> dict[str, Any]:
    """Inventory, DQ and strain check only (no processing): what :func:`run_pipeline` would use.

    Returns a summary: files, runs, GPS span, DQ-good seconds, and the GPS
    seconds that are DQ-good but have NaN/inf or constant strain.
    """
    files, runs, run_data, _ = _scan_and_build_runs(cfg)
    jobs = []
    for rd in run_data:
        for f in rd.files:
            o = f.gps_start - rd.gps_start
            g = rd.good[o : o + f.duration]
            if g.any():
                jobs.append((rd.gps_start + o, (str(f.path), g, rd.fs)))
    with _executor(cfg.workers, {"cfg": cfg}) as ex:
        res = _map(ex, _task_check, [j[1] for j in jobs])
    bad = {
        k: sorted(int(t0 + s) for (t0, _), r in zip(jobs, res) for s in r[k])
        for k in ("nonfinite", "constant")
    }
    return {
        "ifo": cfg.ifo,
        "n_files": len(files),
        "n_runs": len(runs),
        "gps_span": [files[0].gps_start, files[-1].gps_end] if files else None,
        "good_seconds": int(sum(int(rd.good.sum()) for rd in run_data)),
        "nonfinite_seconds": bad["nonfinite"],
        "constant_seconds": bad["constant"],
    }


def run_pipeline(cfg: PipelineConfig) -> list[Path]:
    """Run every step for one detector and write one product per band.

    Returns
    -------
    list of Path
        The product files, in the order of ``cfg.bands`` (including skipped ones).

    Raises
    ------
    FileExistsError
        If a product exists and neither ``cfg.overwrite`` nor
        ``cfg.skip_existing`` is set (checked before any processing).
    ValueError
        If no file or no DQ-good data is found, a setting cannot work with the
        data (checked before any processing), or a DQ-good second has unusable
        strain and ``bad_strain == "raise"``.
    """
    t_begin = time.perf_counter()
    _pin_single_thread()
    p = cfg.gating

    # -- 1. parallel single-pass inventory + DQ metadata -----------------------
    files, runs, all_run_data, rng = _scan_and_build_runs(cfg)
    if not files:
        raise ValueError(f"no {cfg.ifo} files in {cfg.data_dir} for GPS range {rng}")
    logger.info("%s: %d files in %d contiguous runs", cfg.ifo, len(files), len(runs))

    run_data = [rd for rd in all_run_data if rd.good.any()]
    if not run_data:
        raise ValueError("no DQ-good data in the selected files")
    fs_set = {rd.fs for rd in run_data}
    if len(fs_set) != 1:
        raise ValueError(f"runs have different sample rates {sorted(fs_set)}")
    fs_in = fs_set.pop()
    if p.detect and p.white_fhi + p.white_edge >= fs_in / 2:
        raise ValueError(
            f"whitening band edge {p.white_fhi} Hz is too close to Nyquist ({fs_in / 2} Hz); "
            "lower GateParams.white_fhi"
        )
    cp = cfg.channelizer
    chan = FFTChannelizer(  # raises now, not after hours, for bands too close to Nyquist etc.
        [(b.fmin, b.band) for b in cfg.bands], cfg.epoch,
        L=cp.kernel_length, hop=cp.hop, atten_db=cp.atten_db, edge=cp.edge, fs_in=fs_in,
    )
    span_lo = run_data[0].gps_start + int(np.flatnonzero(run_data[0].good)[0])
    span_hi = run_data[-1].gps_start + int(np.flatnonzero(run_data[-1].good)[-1]) + 1

    paths = [
        product_path(cfg.out_dir, cfg.ifo, float(b.fmin), float(b.band), span_lo, span_hi - span_lo)
        for b in cfg.bands
    ]
    todo = list(range(len(cfg.bands)))
    existing = [i for i in todo if paths[i].exists()]
    if existing and not cfg.overwrite:
        if cfg.skip_existing:
            existing_set = set(existing)
            todo = [i for i in todo if i not in existing_set]
            logger.info("skipping %d existing products", len(existing))
        else:
            raise FileExistsError(
                f"{len(existing)} product(s) exist, e.g. {paths[existing[0]]}; pass overwrite or skip_existing"
            )
    if not todo:
        return paths

    # Pre-warm all Numba caches in parent BEFORE creating scratch folder / SIGTERM handler
    # so fork workers inherit compiled native code in 0 ms and llvmlite ctypes callbacks
    # never swallow asynchronous SIGTERM inside _stop_on_sigterm.
    _warmup_numba()

    made_parent = not cfg.work_path.exists()
    cfg.work_path.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"strainer-{cfg.ifo}-", dir=cfg.work_path))  # ISSUES.md A1
    logger.info("scratch folder %s", work)
    stop = _stop_on_sigterm()
    stop.__enter__()
    try:
        with _executor(cfg.workers, {"cfg": cfg, "work": str(work)}) as ex:
            # -- 2-4. single-read strain check + conditioning + file-parallel gating --
            t0 = time.perf_counter()
            run_data, results, n_nonfinite, n_constant = _run_stages_2_to_4(ex, cfg, run_data, work)
            for i, (rd, r) in enumerate(zip(run_data, results)):
                logger.debug(
                    "run %d/%d: GPS %d +%d s, %d files, %d stretches, %d gates (%.1f s)",
                    i + 1, len(run_data), rd.gps_start, rd.duration, len(rd.files),
                    len(r.cond.stretches), len(r.gates), r.seconds,
                )
            t_cond = time.perf_counter() - t0
            # -- 5a. in-band flattening: even-chunked parallel mean PSD + sliced fit --
            n_psd = _fit_inband_shapes(ex, cfg, results, chan, todo, fs_in) if cp.flatten else 0

        conds = [r.cond for r in results]
        gates = sorted((g for r in results for g in r.gates), key=lambda g: g.k_start)
        gate_blocks = [b for r in results for b in r.blocks]
        cw_on_seconds = sum(r.cw_on_seconds for r in results)
        stretches = [s for c in conds for s in c.stretches]
        dropped = [s for c in conds for s in c.dropped]
        if not stretches:
            raise ValueError("no DQ-good stretch longer than min_stretch")
        live_seconds = sum(b - a for a, b in stretches)
        logger.info(
            "conditioned %d runs: %d stretches, %d s live, %d gates (%.1f s)",
            len(conds), len(stretches), live_seconds, len(gates), t_cond,
        )

        # -- common metadata ---------------------------------------------------
        # each product stores its own band, not the whole list (566 kB x 9,137 products; ISSUES.md R4)
        band_list = [b.to_list() for b in cfg.bands]
        common_attrs = {
            "config": {**cfg.to_dict(), "bands": []},
            "n_bands_in_run": len(cfg.bands),
            "bands_sha256": hashlib.sha256(json.dumps(band_list).encode()).hexdigest(),
            "dq_flags": list(cfg.dq_flags),
            "strain_channel": ",".join(sorted({c for rd in run_data for c in rd.strain_channels})),
            "span_gps_start": span_lo,
            "span_gps_end": span_hi,
            "live_seconds": live_seconds,
            "dropped_short_seconds": sum(b - a for a, b in dropped),
            "dropped_nonfinite_seconds": n_nonfinite,
            "dropped_constant_seconds": n_constant,
            "n_gates": len(gates),
            "gated_zero_seconds": float(sum(g.k_end - g.k_start for g in gates) / fs_in),
            "cw_hwinj_on_fraction": cw_on_seconds / live_seconds,
            "inband_psd_segments": n_psd,
            **chan.describe(),
            **p.as_attrs(),
            **provenance_attrs(),
        }
        tables_common = {
            "gates": {
                "gps_start": np.array([g.gps_start for g in gates]),
                "gps_end": np.array([g.gps_end for g in gates]),
                "gps_peak": np.array([g.gps_peak for g in gates]),
                "peak_sigma": np.array([g.peak for g in gates]),
            },
            "stretches": {
                "gps_start": np.array([a for a, _ in stretches], dtype=np.int64),
                "gps_end": np.array([b for _, b in stretches], dtype=np.int64),
            },
            "dropped_stretches": {
                "gps_start": np.array([a for a, _ in dropped], dtype=np.int64),
                "gps_end": np.array([b for _, b in dropped], dtype=np.int64),
            },
            "runs": {
                "gps_start": np.array([rd.gps_start for rd in run_data], dtype=np.int64),
                "gps_end": np.array([rd.gps_end for rd in run_data], dtype=np.int64),
                "n_files": np.array([len(rd.files) for rd in run_data], dtype=np.int64),
            },
            "files": {
                "name": np.array([f.path.name for rd in run_data for f in rd.files]),
                "gps_start": np.array([f.gps_start for rd in run_data for f in rd.files], dtype=np.int64),
                "duration": np.array([f.duration for rd in run_data for f in rd.files], dtype=np.int64),
            },
            "gate_blocks": {
                k: np.array([b[k] for b in gate_blocks])
                for k in ("gps_start", "sigma", "n_psd_segments", "n_gates")
            },
        }

        # -- 6a. windows & leakage masks (once per unique bandwidth, in parallel) -
        tap, edge = p.gate_taper, p.edge_taper
        e_starts = np.array([a for a, _ in stretches], dtype=np.float64)
        e_stops = np.array([b for _, b in stretches], dtype=np.float64)
        gate_spans = (
            np.array([g.gps_start - tap for g in gates], dtype=np.float64),
            np.array([g.gps_end + tap for g in gates], dtype=np.float64),
        )
        edge_spans = (
            np.concatenate([e_starts, e_stops - edge]),
            np.concatenate([e_starts + edge, e_stops]),
        )

        ranges: dict[Fraction, tuple[int, int]] = {}
        unique_Bs: list[Fraction] = []
        for i in todo:
            B = cfg.bands[i].band
            if B not in ranges:
                ranges[B] = product_range(span_lo, span_hi, cfg.epoch, 2 * B)
                unique_Bs.append(B)
        unique_Bs.sort(key=float, reverse=True)  # LPT: widest bandwidth first
        win_state = {
            "cfg": cfg, "stretches": stretches, "gates": gates,
            "gate_spans": gate_spans, "edge_spans": edge_spans,
        }
        win_jobs = [(B, ranges[B][0], ranges[B][1], str(work)) for B in unique_Bs]
        with _executor(min(cfg.workers, max(1, len(win_jobs))), win_state) as win_ex:
            windows = dict(_map(win_ex, _task_build_window_for_B, win_jobs))

        chunks = _chunks(cfg, todo, ranges, work)
        state = {
            "cfg": cfg, "work": str(work), "chan": chan,
            "reader": ConditionedStrain(conds, gates, p, cfg.epoch),
            "ranges": ranges, "windows": windows,
            "guard": [chan.guard(i) for i in range(len(cfg.bands))],
            "paths": [str(q) for q in paths],
            "common_attrs": common_attrs, "tables_common": tables_common,
            "_n_chunks": len(chunks),
        }

        # -- 5c-5d & 6b-8. channelize in chunks, unlink Stage 3 scratch, finalize -
        blocks = list(chan.blocks_for(Fraction(span_lo) - cp.hop, Fraction(span_hi) + cp.hop))
        cond_end_info = [(c.path, c.gps_start + rd.duration) for c, rd in zip(conds, run_data)]
        summaries: list[dict[str, Any]] = []
        with _executor(cfg.workers, state) as ex:
            for c, chunk in enumerate(chunks):
                t0 = time.perf_counter()
                max_bpp, part_specs = _partition_blocks_into_parts(blocks, chunk, chan, cfg)
                is_last_chunk = c == len(chunks) - 1
                if is_last_chunk and not cfg.keep_work and len(blocks) >= 64 and len(part_specs) >= 4:
                    # Progressive chronological waves so Stage 3 and Stage 5d scratch do not both
                    # stay resident in kernel page cache simultaneously.
                    wave_sz = math.ceil(len(part_specs) / 4)
                    waves = [part_specs[w : w + wave_sz] for w in range(0, len(part_specs), wave_sz)]
                else:
                    waves = [part_specs]

                part_results: list[tuple[int, int, int, int, dict[Fraction, tuple[int, int, str]]]] = []
                for w_idx, wave_parts in enumerate(waves):
                    part_results.extend(
                        _map(ex, _task_channelize_part, [(c, pid, max_bpp, chunk, p_blks) for pid, p_blks in wave_parts])
                    )
                    if w_idx + 1 < len(waves) and waves[w_idx + 1]:
                        safe_gps = chan.block_start(waves[w_idx + 1][0][1][0])
                        for c_path, c_end in cond_end_info:
                            if c_end <= safe_gps:
                                c_path.unlink(missing_ok=True)

                if is_last_chunk and not cfg.keep_work:
                    for c_path, _ in cond_end_info:
                        c_path.unlink(missing_ok=True)

                part_results.sort(key=lambda item: item[0])
                manifests_B: dict[Fraction, str] = {}
                created_part_files: list[str] = []
                for B in chunk.rows:
                    b_entries: list[list[Any]] = []
                    for _, _, _, _, p_man in part_results:
                        if B in p_man:
                            c0_b, c1_b, p_str = p_man[B]
                            b_entries.append([c0_b, c1_b, p_str])
                            if p_str:
                                created_part_files.append(p_str)
                    m_path = work / f"chunk{c:04d}_B{float(B):.6f}_parts.json"
                    m_path.write_text(json.dumps(b_entries))
                    manifests_B[B] = str(m_path)

                t1 = time.perf_counter()
                if c == 0 and p.line_fill and p.detect:
                    logger.info(
                        "line fill: strong lines kept through the gates in %d of %d blocks "
                        "(up to %d spectrum bins)",
                        sum(d[2] for d in part_results), sum(d[1] for d in part_results),
                        max((d[3] for d in part_results), default=0),
                    )

                raw_jobs = [
                    (ord_k, i, B, r, manifests_B[B])
                    for ord_k, (i, B, r) in enumerate(
                        (i, B, r) for B, idx in chunk.rows.items() for r, i in enumerate(idx)
                    )
                ]
                # LPT scheduling: widest bandwidth B (most samples) first
                chunk_res = _map(ex, _task_finalize, sorted(raw_jobs, key=lambda job: (-float(job[2]), job[1])))
                chunk_res.sort(key=lambda pair: pair[0])
                summaries.extend(s for _, s in chunk_res)

                for p_str in created_part_files:
                    Path(p_str).unlink(missing_ok=True)
                for m_str in manifests_B.values():
                    Path(m_str).unlink(missing_ok=True)
                logger.info(
                    "chunk %d/%d: %d bands, channelized in %.1f s, products in %.1f s",
                    c + 1, len(chunks), len(chunk.bands), t1 - t0, time.perf_counter() - t1,
                )

        for s in summaries:
            logger.debug(
                "%s %s: %d samples at %s Hz, sqrt_sx %.3e, duty %.3f, %d lines, %d vetoes -> %s",
                cfg.ifo, s["band"], s["n"], s["fs"], s["sqrt_sx"], s["duty"],
                s["n_lines"], s["n_vetoes"], Path(s["path"]).name,
            )
        summary = {
            "ifo": cfg.ifo,
            "span": [span_lo, span_hi],
            "live_seconds": live_seconds,
            "n_gates": len(gates),
            "dropped_nonfinite_seconds": n_nonfinite,
            "dropped_constant_seconds": n_constant,
            "products": [str(q) for q in paths],
            "skipped_existing": [str(paths[i]) for i in existing] if cfg.skip_existing else [],
            "bands": summaries,
            "runtime_s": time.perf_counter() - t_begin,
        }
        stamp = time.strftime("%Y%m%dT%H%M%S")
        name = f"{cfg.ifo}_pipeline_summary_{span_lo}-{span_hi - span_lo}_{stamp}_{os.getpid()}.json"
        (cfg.out_dir / name).write_text(json.dumps(summary, indent=2, default=float) + "\n")
        logger.info("%s: %d products in %.1f s", cfg.ifo, len(todo), time.perf_counter() - t_begin)
    finally:
        stop.__exit__(None, None, None)
        if cfg.keep_work:
            logger.info("kept scratch folder %s", work)
        else:
            shutil.rmtree(work, ignore_errors=True)
            if made_parent:
                try:
                    cfg.work_path.rmdir()  # only if empty: other jobs' folders are never touched
                except OSError:
                    pass
    return paths
