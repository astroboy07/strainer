"""strainer: GWOSC strain I/O and the cleaning pipeline that feeds the CW searches.

v2 pipeline (``docs/cleaning_report.md``)::

    from strainer import BandSpec, PipelineConfig, run_pipeline, read_product
    paths = run_pipeline(PipelineConfig(data_dir=..., out_dir=..., ifo="H1",
                                        bands=[BandSpec(100.68, 0.1)]))
    product = read_product(paths[0])

The v1 per-file chain (``preprocessing``, ``process_run``) is kept unchanged
for comparison; its names are still importable from here but are loaded only
when used.
"""
from __future__ import annotations

import importlib
from typing import Any

from strainer.channelize import FFTChannelizer
from strainer.conditioning import ConditionedStrain, Gate, GateParams, RunData, condition_run, detect_gates_run
from strainer.config import (
    DEFAULT_EPOCH,
    BandSpec,
    ChannelizerParams,
    NoiseParams,
    PipelineConfig,
    VetoParams,
    band_around,
    to_grid,
)
from strainer.inventory import DETECTORS, RawFile, contiguous_runs, scan_directory
from strainer.io import GwoscFile, loaddata, read_gwosc, read_hdf5, read_meta
from strainer.noise import NoiseEstimate, estimate_noise, gwosc_antialias_gain, narrowband_veto
from strainer.pipeline import run_pipeline
from strainer.products import BandProduct, export_rustyprune, product_path, read_product, write_product
from strainer.provenance import provenance_attrs

# v1 names, imported on first use (process_run needs `rich`, preprocessing `matplotlib`).
_LEGACY = {
    "apply_dq_mask": "strainer.preprocessing",
    "clean_narrowband": "strainer.preprocessing",
    "data_loss_stats": "strainer.preprocessing",
    "heterodyne_downsample": "strainer.preprocessing",
    "plot_cleaning": "strainer.preprocessing",
    "process_band": "strainer.preprocessing",
    "processing_attrs": "strainer.preprocessing",
    "process_ligo_files": "strainer.process_run",
    "save_hdf5_file": "strainer.process_run",
    "source_attrs": "strainer.process_run",
}


def __getattr__(name: str) -> Any:
    if name in _LEGACY:
        return getattr(importlib.import_module(_LEGACY[name]), name)
    raise AttributeError(f"module 'strainer' has no attribute {name!r}")


__all__ = [
    # v2
    "DEFAULT_EPOCH",
    "DETECTORS",
    "BandProduct",
    "BandSpec",
    "ChannelizerParams",
    "ConditionedStrain",
    "FFTChannelizer",
    "Gate",
    "GateParams",
    "GwoscFile",
    "NoiseEstimate",
    "NoiseParams",
    "PipelineConfig",
    "RawFile",
    "VetoParams",
    "RunData",
    "band_around",
    "condition_run",
    "contiguous_runs",
    "detect_gates_run",
    "estimate_noise",
    "export_rustyprune",
    "gwosc_antialias_gain",
    "narrowband_veto",
    "product_path",
    "provenance_attrs",
    "read_gwosc",
    "read_product",
    "run_pipeline",
    "scan_directory",
    "to_grid",
    "write_product",
    # I/O shared with v1
    "loaddata",
    "read_hdf5",
    "read_meta",
    # v1 (lazy)
    *_LEGACY,
]
