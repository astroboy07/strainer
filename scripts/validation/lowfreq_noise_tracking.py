"""Low-frequency non-stationarity and a local noise tracker (ISSUES.md A17; exploration, not pipeline code).

Below about 50 Hz the O4a H1 noise level changes by factors of 1.5-3 within seconds, so 0.1 Hz bands
keep 8-17 times the Gaussian rate of 4-sigma samples. This script measures, on a sample of raw files,
what dividing each 0.1 Hz band sample by a local noise level would do. The level is tracked with the
pooled power of a wider sub-band around the band (half-width HALF Hz, averaged over TAUS seconds).

Each sampled file is conditioned, gated and whitened as the pipeline does. It prints, per test window,
the outlier rate relative to Gaussian without and with the normalisation, and the SNR^2 a search would
keep.

    python scripts/validation/lowfreq_noise_tracking.py DATA_DIR [--every 120] [--workers 32] [--tmp DIR]

Result on O4a H1 (28 files spread over the run, 2026-11-24): see ISSUES.md A17.
"""
import argparse
import json
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy import signal

from strainer.conditioning import (
    ConditionedStrain,
    GateParams,
    RunData,
    block_psd,
    condition_run,
    detect_gates_run,
    whitening_filter,
)
from strainer.inventory import scan_directory

EPOCH = 1238319104
P = GateParams()
TEST = [(20.5, 21.5), (24.0, 26.0), (27.0, 29.0), (30.0, 31.0), (36.0, 38.0), (40.0, 42.0), (46.0, 48.0),
        (55.0, 57.0), (70.0, 72.0), (100.0, 102.0), (155.0, 157.0)]
HALF = (1.0, 2.0, 6.0)          # half-width (Hz) of the tracking sub-band around the test band
TAUS = (10.0, 30.0, 100.0)      # averaging time (s) of the tracker
OUT_THR = -np.log(6.334e-5)

def one(job):
    data_dir, ifo, idx, tmp = job
    try:
        files = scan_directory(data_dir, ifo)
        f = files[idx]
        rd = RunData([f], ("DATA", "NO_STOCH_HW_INJ", "NO_DETCHAR_HW_INJ"))
        if rd.good.mean() < 0.98:
            return None
        fs = rd.fs
        with tempfile.TemporaryDirectory(dir=tmp) as d:
            cond = condition_run(rd, P, Path(d) / "c.npy", dtype=np.float32)
            gates, _ = detect_gates_run(cond, P, EPOCH)
            reader = ConditionedStrain([cond], gates, P, EPOCH)
            n = cond.strain().shape[0]
            x = reader(cond.gps_start, n)
            wg, ws = reader.weights(cond.gps_start, n)
            st = [((a - cond.gps_start) * fs, (b - cond.gps_start) * fs) for a, b in cond.stretches]
            est = block_psd(np.asarray(cond.strain(), dtype=np.float64), st, P, fs)
        if est is None:
            return None
        nper = int(P.psd_seg * fs)
        taps = whitening_filter(np.fft.rfftfreq(nper, 1.0 / fs), est[0], P, fs)
        hw = signal.oaconvolve(x, taps, mode="same")
        full = (wg == 1) & (ws == 1)
        H = sfft.rfft(hw)
        T = n / fs
        cfull = np.concatenate(([0], np.cumsum(full)))

        def series(f1, f2):
            k1, k2 = int(round(f1 * T)), int(round(f2 * T))
            z = sfft.ifft(H[k1:k2])
            m = k2 - k1
            c = np.arange(m) * n / m
            lo = np.clip((c - 1.5 * n / m).astype(int), 0, n); hi = np.clip((c + 1.5 * n / m).astype(int) + 1, 0, n)
            return np.abs(z) ** 2, (cfull[hi] - cfull[lo]) == (hi - lo), m / T

        res = {}
        for (a, b) in TEST:
            key = f"{a}-{b}"
            r = res[key] = {}
            fc = 0.5 * (a + b)
            tracks = {}
            for hw_ in HALF:
                f1, f2 = max(20.0, fc - hw_), max(20.0, fc - hw_) + 2 * hw_
                pw, lv, bw = series(f1, f2)
                pw = pw / (np.median(pw[lv]) / np.log(2.0))
                cz = np.concatenate(([0.0], np.cumsum(np.where(lv, pw, 0.0)))); cl = np.concatenate(([0], np.cumsum(lv)))
                tracks[hw_] = (cz, cl, bw)
            for fb in np.arange(a, b - 1e-9, 0.1):
                pw, lv, bw = series(fb, fb + 0.1)
                m = pw.size
                seg = int(round(1800 * bw))
                scale = np.full(m, np.nan)
                for s0 in range(0, m, seg):
                    sl = slice(s0, min(m, s0 + seg))
                    if lv[sl].sum() >= 20:
                        scale[sl] = np.median(pw[sl][lv[sl]]) / np.log(2.0)
                zz = pw / scale
                good = lv & np.isfinite(zz)
                tc = np.arange(m) / bw
                q = r.setdefault("none", {"n": 0, "out": 0, "s1": 0.0, "s2": 0.0})
                q["n"] += int(good.sum()); q["out"] += int((zz[good] > OUT_THR).sum())
                for hw_, (cz, cl, tbw) in tracks.items():
                    for tau in TAUS:
                        lo = np.clip(np.round((tc - tau / 2) * tbw).astype(int), 0, cl.size - 1)
                        hi = np.clip(np.round((tc + tau / 2) * tbw).astype(int), 0, cl.size - 1)
                        k = cl[hi] - cl[lo]
                        aa = np.where(k > 0.5 * tau * tbw, (cz[hi] - cz[lo]) / np.maximum(k, 1), np.nan)
                        # renormalise per 1800 s segment so the median of z/a stays ln 2
                        z2 = pw / aa
                        sc2 = np.full(m, np.nan)
                        for s0 in range(0, m, seg):
                            sl = slice(s0, min(m, s0 + seg))
                            g = lv[sl] & np.isfinite(z2[sl])
                            if g.sum() >= 20:
                                sc2[sl] = np.median(z2[sl][g]) / np.log(2.0)
                        z2 = z2 / sc2
                        g2 = lv & np.isfinite(z2)
                        q = r.setdefault(f"{hw_}|{tau}", {"n": 0, "out": 0, "s1": 0.0, "s2": 0.0})
                        q["n"] += int(g2.sum()); q["out"] += int((z2[g2] > OUT_THR).sum())
                        an = aa[g2] / np.nanmedian(aa[g2])
                        q["s1"] += float(np.sum(1 / np.sqrt(an))); q["s2"] += float(np.sum(1 / an))
        return res
    except Exception as e:  # noqa: BLE001 (report and go on with the other files)
        return {"error": repr(e)}

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir")
    ap.add_argument("--ifo", default="H1")
    ap.add_argument("--every", type=int, default=120, help="use every N-th file")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--tmp", default=None, help="scratch folder (default: the system one)")
    ap.add_argument("--json", default=None, help="also write the raw counts here")
    args = ap.parse_args()
    nfiles = len(scan_directory(args.data_dir, args.ifo))
    jobs = [(args.data_dir, args.ifo, i, args.tmp) for i in range(11, nfiles, args.every)]
    with Pool(args.workers) as pool:
        out = [r for r in pool.map(one, jobs) if r]
    errs = [r for r in out if "error" in r]
    out = [r for r in out if "error" not in r]
    print(len(jobs), "files sampled,", len(out), "used,", len(errs), "errors", errs[:2])
    if args.json:
        Path(args.json).write_text(json.dumps(out))
    print("0.1 Hz bands: 4-sigma-equivalent outliers relative to Gaussian; tracker = pooled power of "
          "+-half-width Hz over tau s")
    print("columns: " + "  ".join(f"hw{h:g}/tau{t:g}" for h in HALF for t in TAUS))
    for key in out[0]:
        n0 = sum(r[key]["none"]["n"] for r in out)
        o0 = sum(r[key]["none"]["out"] for r in out)
        row = []
        for h in HALF:
            for t in TAUS:
                kk = f"{h}|{t}"
                n = sum(r[key][kk]["n"] for r in out)
                o = sum(r[key][kk]["out"] for r in out)
                row.append(f"{o / (6.334e-5 * n):5.1f}")
        print(f"  {key:12s} none {o0 / (6.334e-5 * n0):5.1f}x | " + "  ".join(row))
    print("SNR^2 kept by normalising (unweighted search on normalised data) and with weights, +-2 Hz over 30 s:")
    for key in out[0]:
        kk = "2.0|30.0"
        n = sum(r[key][kk]["n"] for r in out)
        s1 = sum(r[key][kk]["s1"] for r in out)
        s2 = sum(r[key][kk]["s2"] for r in out)
        print(f"  {key:12s} normalised {(s1 / n) ** 2:.3f}   weighted {s2 / n:.3f}   (1 = stationary at the median)")


if __name__ == "__main__":
    main()
