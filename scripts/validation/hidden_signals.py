"""Hide weak continuous-wave signals in the raw strain, in memory, to measure what the cleaning costs a real signal.

The raw files are only read: the signals are added to the samples as the pipeline reads them. Every product cleaned this
way carries the attribute ``hidden_signals`` (the checksum of the signals' list), and the search refuses it unless told
that it is a test. ``strainer clean`` itself has no way to add a signal.

    python scripts/validation/hidden_signals.py make REF_H1.h5 REF_L1.h5 --count 48 -o signals.json
    python scripts/validation/hidden_signals.py clean --signals signals.json <the options of `strainer clean`>
    python scripts/validation/hidden_signals.py timing signals.json --gps 1368195072 1389459456 -o timing.npz
    python scripts/validation/hidden_signals.py check signals.json --ifo H1 --gps 1368195072 1389459456

``make``
    A list of random signals for one band: sky position, orientation, phase and spin-down at random, frequencies spread
    over the band's usable range, and strengths that give the wanted 2F in the noise of the band's signal-free products.
``clean``
    ``strainer clean`` with the signals of the list in the data.
``timing``
    Delay and antenna functions of every signal on an even time grid, so that ``tools/validation/hidden_signals.py`` of
    rustyprune can make the same signals without LAL.
``check``
    The signals as ``clean`` adds them against the exact formula, at random times and where it is hardest: the error
    must stay below 0.5 %.

The signal is that of ``cwtools`` (LAL timing, DE405; validated on the hardware injections). It is added as a complex
envelope around the nearest multiple of 0.1 Hz, interpolated with a cubic through 4 points. The envelope's grid is as
fine as the signals need: the higher the frequency, the further the Doppler shift takes them from that multiple. ``h0``
is the strength in the 4 kHz files; GWOSC's filter has lowered a real signal's by up to 1.2 % below 1.5 kHz
(``strainer.gwosc_antialias_gain``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import mmap
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import h5py
import numba
import numpy as np
import numpy.typing as npt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import cwtools  # noqa: E402

import strainer.cli  # noqa: E402
import strainer.conditioning  # noqa: E402
import strainer.pipeline  # noqa: E402
import strainer.products  # noqa: E402
from strainer.config import DEFAULT_EPOCH, PipelineConfig  # noqa: E402
from strainer.inventory import scan_directory  # noqa: E402

logger = logging.getLogger("strainer.hidden_signals")

MARK = "hidden_signals"
CARRIERS_PER_HZ = 10  # carriers are multiples of 0.1 Hz, so their phase repeats every 10 s
PAD = 64  # s of envelope beyond the data
STEP = 600  # s between the nodes of the LAL timing
BLOCK = 1 << 18  # points of envelope per task
GRID_ERROR = 1e-3  # largest error from the envelope's grid, relative to a signal's amplitude
MAX_ERROR = 5e-3  # largest error of the added strain, relative to its rms


def read_signals(path: str | Path) -> tuple[list[dict[str, Any]], str]:
    """The signals and the checksum of their list."""
    raw = Path(path).read_bytes()
    signals = json.loads(raw)
    names = [s["name"] for s in signals]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"{path}: the signals need names, all different")
    return signals, hashlib.sha256(raw).hexdigest()


class Source:
    """One signal at one detector, at times counted from *epoch*."""

    def __init__(self, signal: dict[str, Any], ifo: str, gps_lo: float, gps_hi: float, epoch: int, edat: Any,
                 step: int = STEP) -> None:
        self.timing = cwtools.timing(signal, ifo, gps_lo, gps_hi, epoch, edat, step=step)
        phi, self.f, self.fdot = cwtools.phase_at_t0(signal, epoch)
        self.amplitudes = cwtools.jks_amplitudes(signal, phi)

    def frequency(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Frequency at the detector, Hz."""
        return self.f * (1 + self.timing.delay(x, 1)) + self.fdot * (x + self.timing.delay(x))

    def quadratures(self, x: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Factors of the cosine and sine of the phase."""
        a, b, c = self.timing.a(x), self.timing.b(x), self.amplitudes
        return c[0] * a + c[1] * b, c[2] * a + c[3] * b

    def cycles(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Phase in cycles, without the one at the epoch, which sits in the amplitudes."""
        delay = self.timing.delay(x)
        d = x + delay
        return np.mod(self.f * x, 1.0) + np.mod(self.f * delay, 1.0) + np.mod(0.5 * self.fdot * d * d, 1.0)

    def strain(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        cos, sin = self.quadratures(x)
        phase = 2 * np.pi * self.cycles(x)
        return cos * np.cos(phase) + sin * np.sin(phase)


# --- adding the signals -----------------------------------------------------------------------------------------------


@numba.njit(cache=False)
def _add_seconds(out: np.ndarray, z: np.ndarray, carriers: np.ndarray, fs: int, rate: int, s0: int) -> None:
    """Add ``Re[z(t) exp(2 pi i fc t)]`` to the whole seconds of *out*, except where a second is constant.

    *out* starts ``s0`` seconds after the epoch; ``z[c]`` has *rate* points a second and starts one point earlier, and
    its carrier is ``carriers[c]`` tenths of a Hz.
    """
    step = fs // rate
    period = CARRIERS_PER_HZ * rate  # points after which every carrier's phase repeats
    u = np.arange(step) / step
    w = (-u * (u - 1) * (u - 2) / 6, (u + 1) * (u - 1) * (u - 2) / 2,
         -(u + 1) * u * (u - 2) / 2, (u + 1) * u * (u - 1) / 6)
    turns = np.empty((carriers.size, step), np.complex128)
    for c in range(carriers.size):
        turns[c] = np.exp(2j * np.pi * carriers[c] / period * u)
    for sec in range(out.size // fs):
        x = out[sec * fs : (sec + 1) * fs]
        if x.min() == x.max():  # a dead channel must stay one, for the pipeline's strain check
            continue
        for k in range(rate):
            j = sec * rate + k + 1
            for c in range(carriers.size):
                m1, p0, p1, p2 = z[c, j - 1], z[c, j], z[c, j + 1], z[c, j + 2]
                turn = np.exp(2j * np.pi * ((carriers[c] * (((s0 + sec) * rate + k) % period)) % period) / period)
                for i in range(step):
                    v = w[0][i] * m1 + w[1][i] * p0 + w[2][i] * p1 + w[3][i] * p2
                    x[k * step + i] += (v * turn * turns[c, i]).real


_FILL: dict[str, Any] = {}  # what the processes that fill the envelopes share


def _fill_block(block: tuple[int, int]) -> None:
    lo, hi = block
    z, carriers, rate = _FILL["z"], _FILL["carriers"].tolist(), _FILL["rate"]
    points = _FILL["j0"] * rate + np.arange(lo, hi, dtype=np.int64)
    x, period = points / rate, CARRIERS_PER_HZ * rate
    for k, source in _FILL["sources"]:
        cos, sin = source.quadratures(x)
        carrier = np.mod(k * (points % period), period) / period
        z[carriers.index(k), lo:hi] += (cos - 1j * sin) * np.exp(2j * np.pi * (source.cycles(x) - carrier))


class HiddenSignals:
    """The sum of the signals at one detector over ``[gps_start, gps_end)``, as envelopes in shared memory.

    They take 16 bytes a point and carrier: over all of O4a 0.34 GB for each 0.1 Hz of band where one point a second is
    enough (up to about 150 Hz), and 1.4 GB with the four of 1500 Hz.
    """

    def __init__(self, signals: Sequence[dict[str, Any]], ifo: str, gps_start: int, gps_end: int, epoch: int,
                 workers: int = 1) -> None:
        self.epoch, self.gps_start, self.gps_end = int(epoch), int(gps_start), int(gps_end)
        self.j0 = self.gps_start - PAD - self.epoch
        seconds = self.gps_end + PAD - self.epoch - self.j0 + 1
        edat = cwtools.load_ephemeris()
        sources = [
            (round(s["f0_gw_Hz"] * CARRIERS_PER_HZ),
             Source(s, ifo, self.gps_start - 2 * PAD, self.gps_end + 2 * PAD, self.epoch, edat))
            for s in signals
        ]
        self.carriers = np.array(sorted({k for k, _ in sources}), dtype=np.int64)
        x = np.arange(self.j0, self.j0 + seconds, STEP, dtype=np.float64)
        offsets = np.max([np.abs(source.frequency(x) - k / CARRIERS_PER_HZ) for k, source in sources], axis=0)
        self.hardest = self.epoch + int(x[offsets.argmax()])  # GPS time of the largest offset from a carrier
        self.rate = 1  # points a second
        while 3 / 128 * (2 * np.pi * offsets.max() / self.rate) ** 4 > GRID_ERROR:  # error bound of the cubic
            self.rate *= 2
        n = seconds * self.rate
        memory = mmap.mmap(-1, 16 * n * self.carriers.size)  # forked processes see the same memory
        self.z = np.frombuffer(memory, np.complex128).reshape(self.carriers.size, n)
        _FILL.update(z=self.z, carriers=self.carriers, sources=sources, j0=self.j0, rate=self.rate)
        blocks = [(lo, min(lo + BLOCK, n)) for lo in range(0, n, BLOCK)]
        if workers > 1:
            with get_context("fork").Pool(min(workers, len(blocks))) as pool:
                pool.map(_fill_block, blocks, chunksize=1)
        else:
            for block in blocks:
                _fill_block(block)
        _FILL.clear()
        self.add(np.zeros(self.rate), self.gps_start, self.rate)  # compiled before any process starts

    def add(self, out: npt.NDArray[np.float64], gps: int, fs: int) -> None:
        """Add the signals to the whole seconds *out*, which start at *gps*."""
        end = gps + out.size // fs
        if out.size % fs or gps < self.gps_start or end > self.gps_end:
            raise ValueError(f"the hidden signals cover GPS {self.gps_start} to {self.gps_end}, not {gps} to {end}")
        s0 = gps - self.epoch
        first = (s0 - self.j0) * self.rate - 1
        part = np.ascontiguousarray(self.z[:, first : first + (end - gps) * self.rate + 3])
        _add_seconds(out, part, self.carriers, fs, self.rate, s0)


@contextmanager
def hidden(source: HiddenSignals, mark: str) -> Iterator[None]:
    """While active, strainer reads the raw strain with the signals in it and marks every product it writes."""
    read: Callable[..., npt.NDArray[np.float64]] = strainer.conditioning.RunData.read
    write = strainer.products.write_product

    def read_with_signals(self: Any, i0: int, i1: int) -> npt.NDArray[np.float64]:
        s0, s1 = i0 // self.fs, -(-i1 // self.fs)  # whole seconds, so that chunks do not change what is added
        out = read(self, s0 * self.fs, s1 * self.fs)
        source.add(out, self.gps_start + s0, self.fs)
        return out[i0 - s0 * self.fs : i1 - s0 * self.fs]

    def write_marked(product: Any, *args: Any, **kwargs: Any) -> Any:
        product.attrs[MARK] = mark
        return write(product, *args, **kwargs)

    strainer.conditioning.RunData.read = read_with_signals  # type: ignore[method-assign]
    strainer.products.write_product = strainer.pipeline.write_product = write_marked
    try:
        yield
    finally:
        strainer.conditioning.RunData.read = read  # type: ignore[method-assign]
        strainer.products.write_product = strainer.pipeline.write_product = write


def run_with_signals(cfg: PipelineConfig, signals_path: str | Path) -> list[Path]:
    """``run_pipeline`` with the signals of the list hidden in the raw data."""
    if cfg.workers > 1 and not sys.platform.startswith("linux"):
        raise RuntimeError("more than one worker needs Linux: elsewhere the workers would clean without the signals")
    signals, mark = read_signals(signals_path)
    lo = -np.inf if cfg.gps_start is None else cfg.gps_start
    hi = np.inf if cfg.gps_end is None else cfg.gps_end
    files = scan_directory(cfg.data_dir, cfg.ifo, (lo, hi), verify=False)
    if not files:
        raise ValueError(f"no {cfg.ifo} files in {cfg.data_dir}")
    span = min(f.gps_start for f in files), max(f.gps_end for f in files)
    source = HiddenSignals(signals, cfg.ifo, *span, cfg.epoch, cfg.workers)
    logger.info("%d hidden signals of list %s, GPS %d to %d", len(signals), mark, *span)
    with hidden(source, mark):
        paths = strainer.pipeline.run_pipeline(cfg)
    for path in paths:
        with h5py.File(path, "r") as f:
            found = f.attrs.get(MARK)
        if found != mark:
            raise RuntimeError(f"{path} was not cleaned with these signals (its mark is {found})")
    return paths


# --- commands ---------------------------------------------------------------------------------------------------------


def make_signals(products: Sequence[str], *, count: int, targets: Sequence[float], fdot: tuple[float, float],
                 seed: int, edat: Any, own: tuple[float, float] | None = None) -> list[dict[str, Any]]:
    """Random signals for the band of the signal-free *products*, one or more per detector.

    Their frequencies fill *own*, or else the range whose tracks stay inside the flat part of the band.
    """
    heads = []
    for path in products:
        with h5py.File(path, "r") as f:
            if MARK in f.attrs:
                raise ValueError(f"{path} already holds hidden signals")
            table = {k: f["noise_segments"][k][()] for k in ("gps_start", "duration", "live", "sx")}
            heads.append((dict(f.attrs), table))
    first = heads[0][0]
    if any((h["fmin_exact"], h["band_exact"], h["epoch"]) != (first["fmin_exact"], first["band_exact"], first["epoch"])
           for h, _ in heads):
        raise ValueError("the products are not of one band")
    fmin, band, epoch = float(Fraction(first["fmin_exact"])), float(Fraction(first["band_exact"])), int(first["epoch"])
    lo, hi = (float(v) for v in first["usable_doppler_only"])
    start = min(t["gps_start"].min() for _, t in heads)
    end = max((t["gps_start"] + t["duration"]).max() for _, t in heads)
    middle = int((start + end) / 2)
    drift = max(map(abs, fdot)) * (end - start) / 2
    lo, hi = lo + drift, hi - drift
    if own is not None:
        if not lo <= own[0] < own[1] <= hi:
            raise ValueError(f"the range {own} is not inside {(lo, hi)}, whose tracks stay in the band's flat part")
        lo, hi = own
    if not lo < hi:
        raise ValueError(f"band {fmin} Hz, {band} Hz wide, holds no source frequency for its whole track")
    rng = np.random.default_rng(seed)
    out = []
    for k in range(count):
        signal = {
            "name": f"{fmin:.6f}_{k:03d}",
            "target": targets[k % len(targets)],
            "f0_gw_Hz": float(lo + (hi - lo) * (k + rng.uniform()) / count),
            "f1dot_gw_Hz_s": float(rng.uniform(*fdot)),
            "ref_time_gps": middle,
            "ra_rad": float(rng.uniform(0, 2 * np.pi)),
            "dec_rad": float(np.arcsin(rng.uniform(-1, 1))),
            "cosi": float(rng.uniform(-1, 1)),
            "psi_rad": float(rng.uniform(0, np.pi / 2)),
            "phi0_gw_rad": float(rng.uniform(0, 2 * np.pi)),
            "h0": 1.0,
        }
        # squared signal-to-noise ratio for h0 = 1: the sum over the segments of 2 <h^2> live time / Sx (the odd ends
        # of the data, shorter than a segment, are left out)
        snr2 = 0.0
        for head, t in heads:
            used = t["live"] > 0
            sx = np.where(np.isfinite(t["sx"]), t["sx"], head["sqrt_sx"] ** 2)[used]  # as cwtools.fstat
            source = Source(signal, head["ifo"], start, end, epoch, edat)
            x = (t["gps_start"] + t["duration"] / 2)[used] - epoch
            cos, sin = source.quadratures(x)
            power = cos**2 + sin**2
            shape = np.atleast_1d(head.get("inband_shape", np.nan))
            if np.isfinite(shape).all():  # the signal is scaled as the noise around it was when the band was flattened
                offset = source.frequency(x) - shape[0]
                power *= np.exp(-sum(a * offset ** (i + 1) for i, a in enumerate(shape[1:])))
            snr2 += float((power * t["live"][used] * t["duration"][used] / sx).sum())
        signal["h0"] = math.sqrt((signal["target"] - 4) / snr2)
        out.append(signal)
    return out


def _make(args: argparse.Namespace) -> None:
    signals = make_signals(args.products, count=args.count, targets=args.target, fdot=(args.fdot_min, args.fdot_max),
                           seed=args.seed, edat=cwtools.load_ephemeris(), own=args.range)
    with open(args.output, "x") as f:
        json.dump(signals, f, indent=0)
    h0 = [s["h0"] for s in signals]
    print(f"{args.output}: {len(signals)} signals, h0 {min(h0):.2e} to {max(h0):.2e}")


def _clean(args: argparse.Namespace, rest: list[str]) -> int:
    run = strainer.cli.run_pipeline
    strainer.cli.run_pipeline = lambda cfg: run_with_signals(cfg, args.signals)
    try:
        return strainer.cli.main(["clean", *rest])
    finally:
        strainer.cli.run_pipeline = run


def _timing(args: argparse.Namespace) -> None:
    signals, mark = read_signals(args.signals)
    edat = cwtools.load_ephemeris()
    grid = np.arange(math.floor(args.gps[0]) - 4 * args.step, math.ceil(args.gps[1]) + 4 * args.step + 1, args.step)
    x = (grid - args.epoch).astype(np.float64)
    out: dict[str, Any] = {"grid": x, "epoch": float(args.epoch), "signals": mark}
    for s in signals:
        for ifo in ("H1", "L1"):
            source = Source(s, ifo, grid[0], grid[-1], args.epoch, edat)
            t = source.timing
            out[f"{ifo}/{s['name']}"] = np.stack([t.delay(x), t.a(x), t.b(x)])
        out[f"amplitudes/{s['name']}"] = np.array([*source.amplitudes, source.f, source.fdot])
    with open(args.output, "xb") as f:
        np.savez(f, **out)
    print(f"{args.output}: {len(signals)} signals, {grid.size} times")


def _check(args: argparse.Namespace) -> int:
    signals, _ = read_signals(args.signals)
    edat = cwtools.load_ephemeris()
    lo, hi = args.gps
    rng = np.random.default_rng(1)
    fs, seconds, worst = 4096, 8, 0.0
    source = HiddenSignals(signals, args.ifo, lo, hi, args.epoch, args.workers)
    print(f"{args.ifo}: envelopes with {source.rate} points a second")
    hardest = min(max(source.hardest, lo), hi - seconds)
    for gps in (lo, *map(int, rng.integers(lo, hi - seconds, 4)), hardest, hi - seconds):
        noise = rng.normal(size=seconds * fs) * 1e-30  # far below the signals, but never a constant second
        added = noise.copy()
        source.add(added, gps, fs)
        x = (gps - args.epoch) + np.arange(added.size) / fs
        models = [Source(s, args.ifo, gps - 600, gps + 600, args.epoch, edat, step=60) for s in signals]
        exact = sum(model.strain(x) for model in models)
        power = sum(np.mean(q**2) / 2 for model in models for q in model.quadratures(x))  # whatever cancels just now
        error = float(np.abs(added - noise - exact).max() / np.sqrt(power))
        worst = max(worst, error)
        print(f"{args.ifo} GPS {gps}: largest error {error:.1e} of the signals' rms")
    print("ok" if worst < MAX_ERROR else f"FAILED: above {MAX_ERROR:g}")
    return 0 if worst < MAX_ERROR else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make", help="random signals for one band")
    m.add_argument("products", nargs="+", help="the band's signal-free products, of every detector")
    m.add_argument("--count", type=int, default=48)
    m.add_argument("--target", type=float, nargs="+", default=[143.0, 160.0, 180.0, 200.0],
                   help="2F of all detectors together, in turn (default 143 160 180 200)")
    m.add_argument("--range", type=float, nargs=2, metavar=("LO", "HI"),
                   help="source frequencies, Hz (default: all whose tracks stay in the flat part of the band)")
    m.add_argument("--fdot-min", type=float, default=-3e-10, help="Hz/s (default -3e-10)")
    m.add_argument("--fdot-max", type=float, default=1e-11, help="Hz/s (default 1e-11)")
    m.add_argument("--seed", type=int, default=1)
    m.add_argument("-o", "--output", required=True)
    c = sub.add_parser("clean", help="`strainer clean` with the signals in the data", add_help=False,
                       allow_abbrev=False)
    c.add_argument("--signals", required=True)
    for name, text in (("timing", "delay and antenna functions on a time grid"), ("check", "test the added signals")):
        p = sub.add_parser(name, help=text)
        p.add_argument("signals")
        p.add_argument("--gps", type=int, nargs=2, required=True, metavar=("START", "END"))
        p.add_argument("--epoch", type=int, default=DEFAULT_EPOCH)
        if name == "timing":
            p.add_argument("--step", type=int, default=1800, help="s (default 1800)")
            p.add_argument("-o", "--output", required=True)
        else:
            p.add_argument("--ifo", choices=("H1", "L1"), required=True)
            p.add_argument("--workers", type=int, default=1)
    args, rest = parser.parse_known_args(argv)
    if args.command == "clean":
        return _clean(args, rest)
    if rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.command == "check":
        return _check(args)
    {"make": _make, "timing": _timing}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
