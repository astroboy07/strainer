"""Noise estimate, lines and the narrowband veto."""
from __future__ import annotations

import numpy as np

from strainer.config import NoiseParams, VetoParams
from strainer.noise import estimate_noise, gwosc_antialias_gain, narrowband_veto, robust_scale

B, FS = 0.1, 0.2
N = int(20 * 1800 * FS)


def _noise(seed: int = 0, sx: float = 4.0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, np.sqrt(sx * B), N)


def test_white_noise_level_and_line() -> None:
    x = _noise()
    t = np.arange(N) / FS
    x_line = x + 3.0 * np.cos(2 * np.pi * 0.05 * t)  # a line at fmin + 0.05 Hz
    w = np.ones(N, dtype=np.float32)
    est = estimate_noise(x_line, w, w == 1, fmin=100.0, band=B, epoch=0, n0=0, guard=0.0022, params=NoiseParams())
    assert abs(est.sqrt_sx**2 / 4.0 - 1) < 0.05  # the line does not bias Sx
    assert np.any(np.abs(est.lines["freq"] - 100.05) < 1e-3)
    assert est.n_segments_used == 20


def _coloured(psd_of_f, band: float, nseg: int, seed: int) -> np.ndarray:
    """Gaussian noise at 2 * band Hz with one-sided PSD ``psd_of_f(f)``, f from the band's lower edge."""
    rng = np.random.default_rng(seed)
    fs = 2 * band
    n = int(round(1800 * fs)) * nseg
    f = np.fft.rfftfreq(n, 1 / fs)
    X = (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)) * np.sqrt(psd_of_f(f) * n * fs / 4)
    return np.fft.irfft(X, n)


def _estimate(x: np.ndarray, band: float):
    w = np.ones(x.size, dtype=np.float32)
    return estimate_noise(x, w, w == 1, fmin=60.0, band=band, epoch=0, n0=0, guard=0.0022, params=NoiseParams())


def test_broad_line_is_listed_and_kept_out_of_sx() -> None:
    """ISSUES.md R2: a 20 mHz wide bump (a wandering mains line) was taken for the noise floor."""
    def bump(f: np.ndarray) -> np.ndarray:
        return 1.0 + 9.0 * np.exp(-0.5 * ((f - 0.05) / (0.020 / 2.355)) ** 2)

    est = _estimate(_coloured(bump, 0.1, 200, 3), 0.1)
    assert abs(est.sqrt_sx**2 - 1.0) < 0.08  # was 3.05, the band mean
    b = est.broad_lines
    assert b["freq_lo"].size == 1 and b["freq_lo"][0] < 60.04 and b["freq_hi"][0] > 60.06 and b["ratio"][0] > 5
    off = NoiseParams(broad_min_ratio=None)
    w = np.ones(200 * 360, dtype=np.float32)
    x = _coloured(bump, 0.1, 200, 3)
    assert estimate_noise(x, w, w == 1, fmin=60.0, band=0.1, epoch=0, n0=0, guard=0.0022,
                          params=off).sqrt_sx ** 2 > 2.5


def test_no_false_broad_lines() -> None:
    """White noise with 1 to 200 segments, and a 30 % slope across a 0.5 Hz band, give no broad line."""
    for nseg, seeds in ((1, 30), (4, 30), (30, 20), (200, 5)):
        for seed in range(seeds):
            est = _estimate(_coloured(lambda f: np.ones_like(f), 0.1, nseg, 100 + seed), 0.1)
            assert est.broad_lines["freq_lo"].size == 0, (nseg, seed)
    est = _estimate(_coloured(lambda f: 1.0 + 0.6 * f, 0.5, 100, 7), 0.5)
    assert est.broad_lines["freq_lo"].size == 0 and est.lines["freq"].size == 0
    assert abs(est.sqrt_sx**2 / 1.15 - 1) < 0.03  # the band mean of a smooth slope


def test_veto_removes_transient_not_line_or_noise() -> None:
    x = _noise(1)
    t = np.arange(N) / FS
    x += 5.0 * np.cos(2 * np.pi * 0.03 * t)  # strong stationary line (amplitude ~8 sigma)
    x[1000:1003] += 40.0  # a short transient
    w = np.ones(N, dtype=np.float32)
    m = w == 1
    scale = robust_scale(x, w, epoch=0, n0=0, fs=FS, segment=1800)
    a, b, peak = narrowband_veto(x, w, m, scale, VetoParams())
    assert len(a) == 1 and a[0] <= 1000 and b[0] >= 1003 and np.all(x[a[0] : b[0]] == 0)
    clean = _noise(2)
    w2 = np.ones(N, dtype=np.float32)
    a2, _, _ = narrowband_veto(clean, w2, w2 == 1, robust_scale(clean, w2, epoch=0, n0=0, fs=FS, segment=1800),
                               VetoParams())
    assert len(a2) == 0


def test_gwosc_antialias_gain() -> None:
    g = gwosc_antialias_gain([100.0, 1700.0, 1991.28])
    assert abs(g[0] - 1) < 0.02 and 0.7 < g[1] < 0.85 and abs(g[2] / 0.00712 - 1) < 0.05


def test_excess_power_veto() -> None:
    """ISSUES.md A9: a 2-minute episode of 3x variance is removed; Gaussian noise loses nothing."""
    from strainer.config import VetoParams
    from strainer.noise import excess_power_veto

    fs = 2.0
    rng = np.random.default_rng(4)
    x = rng.normal(size=int(2 * 86400 * fs))
    x[100000:100240] *= np.sqrt(3.0)
    w = np.ones(x.size, np.float32)
    m = w == 1
    s = robust_scale(x, w, epoch=0, n0=0, fs=fs, segment=1800)
    a, b, _ = excess_power_veto(x, w, m, s, fs, VetoParams())
    assert a.size >= 1 and a[0] <= 100040 and b[-1] >= 100200 and np.sum(b - a) < 2.5 * 240
    clean = rng.normal(size=x.size)
    w2 = np.ones(x.size, np.float32)
    a2, _, _ = excess_power_veto(clean, w2, w2 == 1, robust_scale(clean, w2, epoch=0, n0=0, fs=fs, segment=1800),
                                 fs, VetoParams())
    assert a2.size == 0


def test_excess_power_veto_partly_live_window() -> None:
    """ISSUES.md R5: a window with k < W live samples is tested against the k-sample threshold."""
    from scipy import stats

    from strainer.config import VetoParams
    from strainer.noise import excess_power_veto

    fs, W = 0.2, 20
    params = VetoParams(excess_scales=(100.0,))

    def run(c: float) -> int:
        x = np.full(2000, 0.1)
        w = np.ones(x.size, np.float32)
        w[1000:1005] = 0.0  # 5 dead samples, then 15 raised ones: the window from 1000 has k = 15
        x[1005:1020] = np.sqrt(c)
        a, _, _ = excess_power_veto(x, w, w == 1, np.ones(x.size), fs, params)
        return a.size

    n_ok = len(range(0, 2000 - W + 1, W // 4))
    thr = {k: stats.chi2.isf(params.excess_false_alarm / n_ok, k) / k for k in (15, 20)}
    assert thr[15] > thr[20]
    assert run(0.5 * (thr[20] + thr[15])) == 0  # above the 20-sample level, below the 15-sample one
    assert run(1.2 * thr[15]) == 1


def test_inband_shape_fit() -> None:
    """ISSUES.md A8: the shape of a tilted PSD is found through lines; a flat one gives None."""
    from strainer.noise import inband_shape

    rng = np.random.default_rng(8)
    n_avg = 2000
    freqs = np.arange(0, 60, 1 / 128)
    true = np.exp(-0.8 * (freqs - 25.5))  # PSD falls 55 % over 1 Hz
    psd = true * rng.gamma(n_avg, 1 / n_avg, freqs.size)
    psd[(np.abs(freqs - 25.2) < 0.02) | (np.abs(freqs - 25.7) < 0.01)] *= 50  # two lines
    sh = inband_shape(freqs, psd, n_avg, 25.0, 1.0)
    assert sh is not None and abs(sh[0] - 25.5) < 1e-12 and abs(sh[1] + 0.8) < 0.02
    flat = rng.gamma(n_avg, 1 / n_avg, freqs.size)
    assert inband_shape(freqs, flat, n_avg, 25.0, 1.0) is None
    assert inband_shape(freqs, flat, n_avg, 25.0, 0.1) is None


def test_veto_band_iterates_through_a_long_burst() -> None:
    """A burst filling most of a segment inflates its variance; repeated passes still remove its wings."""
    from strainer.config import VetoParams
    from strainer.noise import veto_band

    fs = 1.0
    rng = np.random.default_rng(3)
    x = rng.normal(size=86400)
    env = np.zeros(x.size)
    a0 = 18300
    env[a0 : a0 + 700] = 40.0
    env[a0 + 700 : a0 + 1600] = 40 * np.exp(-np.arange(900) / 150)
    x += env * rng.normal(size=x.size)
    w = np.ones(x.size, np.float32)
    m = w == 1
    _, _, _, passes = veto_band(x, w, m, epoch=0, n0=0, fs=fs, segment=1800, params=VetoParams())
    z = x**2 / robust_scale(x, w, epoch=0, n0=0, fs=fs, segment=1800)
    assert passes > 1 and np.sum(z[m] > 25) == 0 and np.sum(~m) < 1700


def test_inband_shape_skips_line_skirts() -> None:
    """A band centred on a strong Lorentzian line is not flattened (its edges would be amplified)."""
    from strainer.noise import inband_shape

    rng = np.random.default_rng(9)
    n_avg = 20000
    freqs = np.arange(500, 520, 1 / 128)
    psd = (1 + 300 / (1 + ((freqs - 510.0) / 0.01) ** 2)) * rng.gamma(n_avg, 1 / n_avg, freqs.size)
    assert inband_shape(freqs, psd, n_avg, 509.85, 0.3) is None
