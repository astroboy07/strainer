"""Signals hidden in the raw strain by scripts/validation/hidden_signals.py (needs LAL)."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

pytest.importorskip("lalpulsar")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation"))
import cwtools  # noqa: E402
import hidden_signals as hs  # noqa: E402

import strainer.pipeline  # noqa: E402
from fakegwosc import make_dataset  # noqa: E402
from strainer import BandSpec, GateParams, PipelineConfig, read_product, run_pipeline  # noqa: E402
from strainer.conditioning import RunData  # noqa: E402

EPOCH = 1238319104
GPS = EPOCH + 4096 * 1000 + 512  # not a multiple of 10 s from the epoch
FS = 1024
GATING = GateParams(white_fhi=400.0)
BANDS = [BandSpec("100.68", "0.1"), BandSpec("100.88", "0.1")]
N_FILES = 3


def signal(name: str, f0: float, h0: float, **kw: float) -> dict:
    return {"name": name, "f0_gw_Hz": f0, "f1dot_gw_Hz_s": -2e-10, "ref_time_gps": GPS, "ra_rad": 1.0, "dec_rad": 0.4,
            "cosi": 0.3, "psi_rad": 0.7, "phi0_gw_rad": 1.1, "h0": h0} | kw


# on three carriers: 100.7, 100.8 and 100.9 Hz
SIGNALS = [signal("a", 100.735, 3e-24), signal("b", 100.752, 4e-24, ra_rad=4.0, dec_rad=-1.2, cosi=-0.8),
           signal("c", 100.93, 3e-24, psi_rad=0.1)]


def exact(t: np.ndarray, ifo: str = "H1") -> np.ndarray:
    """The signals straight from cwtools, at every sample."""
    edat = cwtools.load_ephemeris()
    x, out = t - EPOCH, np.zeros(t.size)
    for s in SIGNALS:
        out += hs.Source(s, ifo, t[0] - 600, t[-1] + 600, EPOCH, edat, step=60).strain(x)
    return out


def config(raw: Path, out: Path, ifo: str = "H1", **kw) -> PipelineConfig:
    return PipelineConfig(data_dir=raw, out_dir=out, ifo=ifo, bands=BANDS, gating=GATING, **kw)


def checksums(raw: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(raw.iterdir())}


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> dict:
    top = tmp_path_factory.mktemp("hidden")
    for name in ("raw", "with"):
        (top / name).mkdir()
    make = dict(gps_start=GPS, n_files=N_FILES, fs=FS, gaps=[(GPS + 5000, GPS + 5100)])
    make_dataset(top / "raw", **make)
    make_dataset(top / "with", signal=exact, **make)
    (top / "signals.json").write_text(json.dumps(SIGNALS))
    before = checksums(top / "raw")
    ref = run_pipeline(config(top / "raw", top / "ref"))
    direct = run_pipeline(config(top / "with", top / "direct"))
    hidden = hs.run_with_signals(config(top / "raw", top / "hid"), top / "signals.json")
    assert checksums(top / "raw") == before
    return {"top": top, "ref": ref, "direct": direct, "hidden": hidden}


def test_hidden_signals_equal_signals_in_the_raw_files(data: dict) -> None:
    for paths in zip(data["ref"], data["direct"], data["hidden"]):
        ref, direct, hidden = map(read_product, paths)
        added = direct.data - ref.data
        rms = float(np.sqrt(np.mean(added**2)))
        assert rms > 0.05 * float(np.std(ref.data))
        assert np.array_equal(direct.window, hidden.window)
        assert np.abs(hidden.data - direct.data).max() < hs.MAX_ERROR * rms


def test_only_products_with_signals_are_marked(data: dict) -> None:
    mark = hashlib.sha256((data["top"] / "signals.json").read_bytes()).hexdigest()
    for key, want in (("ref", None), ("direct", None), ("hidden", mark)):
        for path in data[key]:
            with h5py.File(path, "r") as f:
                assert f.attrs.get("hidden_signals") == want
    # nothing of it is left behind: a later cleaning is an ordinary one
    top = data["top"]
    again = run_pipeline(config(top / "raw", top / "again"))
    for a, b in zip(again, data["ref"]):
        assert np.array_equal(read_product(a).data, read_product(b).data)
        assert "hidden_signals" not in read_product(a).attrs


def test_chunks_of_a_read_do_not_change_what_is_added(data: dict) -> None:
    top = data["top"]
    files = hs.scan_directory(top / "raw", "H1")
    run = RunData(files, ("DATA",))
    end = GPS + 4096 * N_FILES
    source = hs.HiddenSignals(SIGNALS, "H1", GPS, end, EPOCH)
    lo, hi = 3 * FS + 17, 40 * FS + 5
    with hs.hidden(source, "x"):
        whole = run.read(lo, hi)
        cuts = [lo, lo + 1, 7 * FS, 7 * FS + 900, 20 * FS - 1, hi]
        parts = np.concatenate([run.read(a, b) for a, b in zip(cuts, cuts[1:])])
        last = run.read(run.n_samples - 10, run.n_samples)
    assert np.array_equal(whole, parts) and last.size == 10
    t = GPS + np.arange(lo, hi) / FS
    added, want = whole - run.read(lo, hi), exact(t)
    assert np.abs(added - want).max() < hs.MAX_ERROR * np.sqrt(np.mean(want**2))
    for gps in (GPS - 1, end):
        with pytest.raises(ValueError, match="the hidden signals cover GPS"):
            source.add(np.ones(FS), gps, FS)


@pytest.mark.parametrize("f0, rate", [(110.14, 1), (500.34, 2), (1500.34, 4)])
def test_high_frequencies(f0: float, rate: int) -> None:
    """At 1500 Hz the Doppler shift takes a signal 0.15 Hz away from its carrier: the envelope needs a finer grid."""
    s = signal("a", f0, 1.0, ra_rad=5.78, dec_rad=-0.21)  # where the Earth is heading
    fs, end = 4096, GPS + 300
    source = hs.HiddenSignals([s], "H1", GPS, end, EPOCH)
    assert source.rate == rate and GPS - hs.PAD <= source.hardest < end + hs.PAD
    model = hs.Source(s, "H1", GPS - 600, end + 600, EPOCH, cwtools.load_ephemeris(), step=60)
    x = GPS - EPOCH + np.arange((end - GPS) * fs) / fs
    assert 0.95e-4 < model.frequency(x[:1])[0] / f0 - 1 < 1e-4
    phase = np.unwrap(2 * np.pi * model.cycles(x[:fs]))
    assert abs(np.polyfit(x[:fs] - x[0], phase, 1)[0] / (2 * np.pi) - model.frequency(x[:1])[0]) < 1e-6
    noise = np.random.default_rng(3).normal(size=x.size) * 1e-12
    whole, want = noise.copy(), model.strain(x)
    source.add(whole, GPS, fs)
    assert np.abs(whole - noise - want).max() < 1.5 * hs.GRID_ERROR * np.sqrt(np.mean(want**2))
    parts = [noise[a * fs : b * fs].copy() for a, b in ((0, 1), (1, 94), (94, 300))]
    for gps, part in zip((GPS, GPS + 1, GPS + 94), parts):
        source.add(part, gps, fs)
    assert np.array_equal(np.concatenate(parts), whole)


def test_a_dead_channel_is_still_noticed(tmp_path: Path, data: dict) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = make_dataset(raw, gps_start=GPS, n_files=1, fs=FS)
    with h5py.File(paths[0], "r+") as f:
        f["strain/Strain"][100 * FS : 110 * FS] = 1e-22
    with pytest.raises(ValueError, match="constant"):
        hs.run_with_signals(config(raw, tmp_path / "o"), data["top"] / "signals.json")


def test_products_without_the_signals_are_not_taken_for_theirs(data: dict) -> None:
    top = data["top"]
    with pytest.raises(RuntimeError, match="was not cleaned with these signals"):
        hs.run_with_signals(config(top / "raw", top / "ref", skip_existing=True), top / "signals.json")


def test_workers(tmp_path: Path, data: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    top = data["top"]
    if sys.platform.startswith("linux"):
        paths = hs.run_with_signals(config(top / "raw", tmp_path / "o", workers=3), top / "signals.json")
        for a, b in zip(paths, data["hidden"]):
            assert np.array_equal(read_product(a).data, read_product(b).data)
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(RuntimeError, match="needs Linux"):
        hs.run_with_signals(config(top / "raw", tmp_path / "p", workers=2), top / "signals.json")


def test_commands(tmp_path: Path, data: dict, capsys: pytest.CaptureFixture[str]) -> None:
    """make, clean, timing and check, as they are used."""
    top = data["top"]
    raw_l1 = tmp_path / "raw_l1"
    raw_l1.mkdir()
    make_dataset(raw_l1, ifo="L1", gps_start=GPS, n_files=N_FILES, fs=FS, seed=5)
    cfg = config(raw_l1, tmp_path / "ref_l1", ifo="L1")
    ref = {"H1": data["ref"][0], "L1": run_pipeline(cfg)[0]}
    listing = tmp_path / "s.json"
    make = ["make", *map(str, ref.values()), "--count", "3", "--target", "150", "400", "--seed", "7",
            "--fdot-min=-3e-10", "--fdot-max=-2.9e-10"]
    assert hs.main([*make, "-o", str(listing)]) == 0
    signals, mark = hs.read_signals(listing)
    edat = cwtools.load_ephemeris()
    products = [read_product(p) for p in ref.values()]
    for p in products:  # the odd ends of the data, which are in no segment, do not count
        seg = p.tables["noise_segments"]
        p.mask &= (p.times >= seg["gps_start"][0]) & (p.times < seg["gps_start"][-1] + seg["duration"][-1])
    for s, target in zip(signals, (150, 400, 150)):
        expected = 4 + sum(cwtools.fstat(p, s, edat).expected_2F - 4 for p in products)
        assert abs(expected / target - 1) < 0.01
    # live data whose noise was not measured count with the product's mean noise
    given = {}
    for name, sx in (("measured", None), ("unmeasured", np.nan)):
        given[name] = str(shutil.copy(ref["H1"], tmp_path / f"{name}.h5"))
        with h5py.File(given[name], "r+") as f:
            f.attrs["sqrt_sx"] = np.sqrt(f["noise_segments/sx"][0])
            if sx is not None:
                f["noise_segments/sx"][0] = sx
    a, b = (hs.make_signals([p], count=2, targets=[150], fdot=(-1e-10, 0), seed=3, edat=edat) for p in given.values())
    assert np.allclose([s["h0"] for s in a], [s["h0"] for s in b], rtol=1e-12, atol=0)
    # in a band that was flattened, the signal is scaled as the noise around it
    with h5py.File(given["measured"], "r+") as f:
        f.attrs["inband_shape"] = [100.5, 8.0, 30.0]
        middle = f["noise_segments/gps_start"][:].mean() + 900 - EPOCH
    for s, flat in zip(hs.make_signals([given["measured"]], count=2, targets=[150], fdot=(-1e-10, 0), seed=3,
                                       edat=edat), a):
        off = hs.Source(s, "H1", GPS, GPS + 20000, EPOCH, edat).frequency(np.array([middle]))[0] - 100.5
        assert np.isclose(s["h0"] / flat["h0"], np.exp((8 * off + 30 * off**2) / 2), rtol=1e-3, atol=0)
    assert hs.main([*make, "--range", "100.72", "100.73", "-o", str(tmp_path / "r.json")]) == 0
    assert all(100.72 <= s["f0_gw_Hz"] <= 100.73 for s in hs.read_signals(tmp_path / "r.json")[0])
    with pytest.raises(ValueError, match="is not inside"):
        hs.main([*make, "--range", "100.6", "100.73", "-o", str(tmp_path / "no.json")])

    settings = tmp_path / "gating.json"
    settings.write_text(json.dumps({"gating": {"white_fhi": 400.0}}))
    out = tmp_path / "hid"
    assert hs.main(["clean", "--config", str(settings), "--signals", str(listing), "--data-dir", str(top / "raw"),
                    "--ifo", "H1", "--band", "100.68", "0.1", "--out-dir", str(out), "-q"]) == 0
    path, = out.glob("*.h5")
    product = read_product(path)
    assert product.attrs["hidden_signals"] == mark
    # the loud one comes back as it was hidden: nothing but the noise is between it and a measurement
    product.data -= read_product(data["ref"][0]).data
    found = cwtools.fstat(product, signals[1], edat)
    assert abs(found.twoF[0] / (found.expected_2F - 4) - 1) < 0.1
    with pytest.raises(ValueError, match="already holds hidden signals"):
        hs.main(["make", str(path), "-o", str(tmp_path / "no.json")])
    assert strainer.cli.run_pipeline is run_pipeline

    gps = ["--gps", str(GPS), str(GPS + 4096 * N_FILES)]
    table = tmp_path / "t.npz"
    assert hs.main(["timing", str(listing), *gps, "--step", "600", "-o", str(table)]) == 0
    with np.load(table) as z:
        assert str(z["signals"]) == mark and float(z["epoch"]) == EPOCH
        assert z["grid"][0] + EPOCH < GPS - 600 and z["grid"][-1] + EPOCH > GPS + 4096 * N_FILES + 600
        source = hs.Source(signals[2], "L1", GPS - 6000, GPS + 20000, EPOCH, edat, step=60)
        delay, plus, _ = z[f"L1/{signals[2]['name']}"]
        assert np.abs(delay - source.timing.delay(z["grid"])).max() < 1e-7
        assert np.abs(plus - source.timing.a(z["grid"])).max() < 1e-6
        assert np.array_equal(z[f"amplitudes/{signals[2]['name']}"], [*source.amplitudes, source.f, source.fdot])
    capsys.readouterr()
    assert hs.main(["check", str(listing), "--ifo", "L1", *gps]) == 0
    assert capsys.readouterr().out.endswith("ok\n")


def test_a_list_needs_different_names(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text(json.dumps([SIGNALS[0], SIGNALS[0]]))
    with pytest.raises(ValueError, match="all different"):
        hs.read_signals(path)
