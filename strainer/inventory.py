"""Find raw GWOSC files and group them into contiguous runs.

GWOSC 4 kHz files are named ``<obs>-<IFO>_GWOSC_<run>_4KHZ_R<n>-<gps>-<dur>.hdf5``
and adjacent files are sample-continuous. A *run* is a maximal sequence of
files where each one starts exactly where the previous one ends; the pipeline
processes each run as one continuous series, so file boundaries never act as
data edges (ISSUES.md C6).
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .io import read_meta

__all__ = ["DETECTORS", "RawFile", "contiguous_runs", "scan_directory"]

#: Detectors the pipeline supports.
DETECTORS: tuple[str, ...] = ("H1", "L1")

_NAME = re.compile(r"^[A-Z]-(?P<ifo>[A-Z][0-9])_GWOSC_.*-(?P<gps>\d+)-(?P<dur>\d+)\.hdf5$")


@dataclass(frozen=True, order=True)
class RawFile:
    """One raw strain file. Sorting orders files by GPS start."""

    gps_start: int
    duration: int
    ifo: str
    path: Path

    @property
    def gps_end(self) -> int:
        return self.gps_start + self.duration


def _verify_meta_batch(batch: list[RawFile]) -> None:
    for raw in batch:
        meta = read_meta(raw.path)
        if (meta["Detector"], meta["GPSstart"], meta["Duration"]) != (raw.ifo, raw.gps_start, raw.duration):
            raise ValueError(
                f"{raw.path.name}: name says {raw.ifo} {raw.gps_start}+{raw.duration} s but meta says "
                f"{meta['Detector']} {meta['GPSstart']}+{meta['Duration']} s"
            )


def scan_directory(
    data_dir: str | Path,
    ifo: str,
    gps_range: tuple[float, float] | None = None,
    *,
    verify: bool = True,
    workers: int = 1,
) -> list[RawFile]:
    """List the GWOSC files of one detector in *data_dir*, sorted by GPS start.

    Parameters
    ----------
    data_dir
        Directory holding the raw ``.hdf5`` files.
    ifo
        Detector to select (``"H1"`` or ``"L1"``).
    gps_range
        Keep only files overlapping ``[start, end)``.
    verify
        Open each file and check that ``meta/Detector``, ``meta/GPSstart`` and
        ``meta/Duration`` agree with its name.
    workers
        Number of worker processes when *verify* is True.

    Raises
    ------
    ValueError
        For an unsupported detector, a name/content mismatch, or overlapping
        files.
    """
    if ifo not in DETECTORS:
        raise ValueError(f"detector {ifo!r} is not one of {DETECTORS}")
    base = Path(data_dir)
    files: list[RawFile] = []
    for name in os.listdir(base):
        m = _NAME.match(name)
        if m is None or m["ifo"] != ifo:
            continue
        gps = int(m["gps"])
        dur = int(m["dur"])
        if gps_range is not None and not (gps + dur > gps_range[0] and gps < gps_range[1]):
            continue
        files.append(RawFile(gps, dur, ifo, base / name))
    files.sort()
    if verify and files:
        if workers <= 1 or len(files) <= 1:
            _verify_meta_batch(files)
        else:
            step = max(1, math.ceil(len(files) / (4 * workers)))
            batches = [files[k : k + step] for k in range(0, len(files), step)]
            ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
            with ProcessPoolExecutor(max_workers=min(workers, len(batches)), mp_context=ctx) as ex:
                for fut in [ex.submit(_verify_meta_batch, b) for b in batches]:
                    fut.result()
    for a, b in zip(files, files[1:]):
        if b.gps_start < a.gps_end:
            raise ValueError(f"{a.path.name} and {b.path.name} overlap in time")
    return files


def contiguous_runs(files: list[RawFile]) -> list[list[RawFile]]:
    """Split time-sorted files into runs of back-to-back files."""
    runs: list[list[RawFile]] = []
    for f in files:
        if runs and runs[-1][-1].gps_end == f.gps_start:
            runs[-1].append(f)
        else:
            runs.append([f])
    return runs
