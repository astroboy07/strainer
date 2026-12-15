# Pipeline architecture (v2)

> Back to [docs README](README.md). How each step works and why, and the measurements, are in
> [`cleaning_pipeline.md`](cleaning_pipeline.md).

## Stages and data flow

```
plan_bands(f_lo, f_hi, tspan, ...) ──▶ [BandSpec(fmin, B, usable)]             planning.py
scan_directory(data_dir, ifo) ──▶ [RawFile] ──contiguous_runs──▶ [[RawFile]]   inventory.py
          │  parallel single-pass header + DQ read
          ▼  per run
RunData(files, dq_flags, gwosc_files)  1 Hz good mask (DQ and injection bits)    conditioning.py
          │
          ▼  stretch chunks in parallel (long runs split across workers; strain check fused)
condition_stretch_chunk / check_run_stretches ──▶ ConditionedRun (.npy in private scratch)
   verifies finite/non-constant DQ-good seconds inline; high-pass (ducc0 oaconvolve) × 8 s tapers
detect_gates (parallel per file block with 64 s context) ──▶ [Gate]
   whitened by min(file PSD, run PSD); detections merged over blocks
          │
mean_psd (parallel batched ducc0 rfft) ──▶ inband_shape ──▶ FFTChannelizer.set_shape    noise.py
          │
          ▼  all runs
ConditionedStrain(runs, gates)    O(log R) run lookup; reusable out= block/weight buffers
          │
          ▼  contiguous block parts in parallel (pipeline._task_channelize_part); all bands in one
          │  pass if scratch holds them; consumed Stage 3 .npy unlinked progressively when keep_work=False
fill_lines(block, w_gate, w_stretch) ──▶ 1×f64 + 5×f32 ducc0 PG iterations + Numba dilation  conditioning.py
FFTChannelizer.rfft_block (f64) + channelize_grouped ──▶ private block-part .npy per B       channelize.py
   Numba cyclic band folding + 1 batched 2D ducc0 IFFT per unique bandwidth B
          │
          ▼  per band, parallel LPT-ordered by descending B (pipeline._task_finalize)
output_window + near-gate/edge masks (cached per B; Numba grid paint)
veto_band: zero-alloc Numba narrowband + L1 ring-buffer excess-power veto (scale_out reuse)  noise.py
estimate_noise (L2 batched ducc0 rfft + BLAS dgemv + Numba _running_quantile) ──▶ Sx, lines, sqrt_sx
segment_veto ──▶ drop segments > 100 x the band's median Sx, then estimate_noise again
          │
BandProduct ──write_product (gzip-1 + shuffle, zero-copy views)──▶ H1_...h5     products.py
          │
export_rustyprune([products], out, tstart, duration, tseg) ──▶ data.npy, band.json, ...
```

## Design rules

- **Each run is one series.** Back-to-back files are never cut. Every filter sees continuous data, and file boundaries leave no trace (C6).
- **The output depends only on GPS time and the input range.**
  - The block grid and phase are anchored to the global epoch.
  - The conditioned strain and gate window are functions of GPS time alone.
  - So splitting the bands, blocks or workers gives bit-identical output (tested).
  - Splitting the GPS range is different: the cut becomes a tapered data edge, and the halves differ next to it.
  - Splitting one run into separate files gives the same output only without gates; with gates, gate edges can move by a few ms (different PSD blocks).
- **Exact arithmetic for the grid.**
  - Band edges are `Fraction`s on the 1/1800 Hz grid.
  - The heterodyne phase per block is `(fmin · (s_b − epoch)) mod 1`, computed exactly; `fmin · T` must be an integer (checked).
  - The rate is 2B by construction.
- **One broadband step, then cheap per-band steps.**
  - Conditioning and gating run once per detector, with long runs split into parallel stretch chunks and per-file gating tasks.
  - One float64 `ducc0` FFT per 7200 s block serves every band (via `_fft.py` reusable buffers), followed by a Numba cyclic-fold kernel and one batched 2D IFFT per unique bandwidth `B`.
  - Narrowband vetoes, noise estimation, and `_running_quantile` run as zero-allocation `@numba.njit(nogil=True, cache=True)` kernels (caches pre-warmed once in the parent; worker BLAS/OpenMP/Numba thread counts pinned to 1).
- **Memory and disk.** Memory is bounded by `workers`, not by the number of bands or days. The conditioned strain and channelizer output stay in a private scratch folder (`work_dir/strainer-<ifo>-XXXX`), deleted afterwards; `work_dtype="float32"` halves both. Stage 5 writes private sequential block-part files (`chunk*_p*_B*.npy`) per worker rather than contending on shared strided `mmap` files, and progressively unlinks consumed Stage 3 `.npy` files on the final chunk when `keep_work=False` so narrowband scratch stays resident in page cache. If half of the free scratch space cannot hold all bands, they are done in chunks (`chunk_gb`), each a full pass over the strain.
- **Fail early.** Settings, the band grid, Nyquist and existing products are checked before any HDF5 reads; bad DQ-good strain is checked inline during the single conditioning read pass and raises before gating or writing products (`bad_strain="raise"`), or can be checked standalone via `python -m strainer check`.
- **Lines are kept, noise is gated.** A gate removes the broadband noise and the glitch; the narrowband content around strong lines is interpolated across it (`fill_lines`), so gates do not spread lines over their bands.
- **Store, don't decide for the search.** Gaps are zero, as the searches expect. The weights, mask, per-segment noise, gates, vetoes, lines and usable source range are stored, so a later mask-aware or noise-weighted search can use them.

## Product file (HDF5, `FORMAT_VERSION = "2.0"`, `gzip` level 1 + `shuffle`)

| Item | Content |
|---|---|
| attrs | `ifo, fmin, band, fmax, fs (= 2B), f_het (= fmin), epoch, n0, gps_start, n_samples, sqrt_sx, variance, duty_factor`, convention strings, `fmin_exact`/`band_exact`, `guard_hz`, `flat_band`, `usable_source_band`, `usable_doppler_only`, `inband_shape`, `inband_gain_fmin/fmax`, `sqrt_sx_harmonic`, `sqrt_sx_median`, `variance_ratio`, `n_gates`, `n_vetoes`, `n_excess_vetoes`, `n_segment_vetoes`, `n_lines`, `n_broad_lines`, `near_gate_mean_z`, `near_edge_mean_z`, `far_mean_z`, `live_seconds`, dropped seconds, `cw_hwinj_on_fraction`, GWOSC anti-alias gain, `config` (JSON), channelizer and `gating_*` settings, git commit, versions |
| `data` | float64, sample k at `epoch + (n0 + k)/fs` |
| `window` | float32, RMS of the strain window over each sample's slot |
| `mask` | uint8, 1 where the slot is fully good |
| `noise_segments/` | `gps_start, duration, duty, live, sx` (one-sided PSD per 1800 s) |
| `spectrum/` | `freq, ratio, flat, excluded`: mean normalised power per 1/1800 Hz bin |
| `lines/` | `freq, ratio` |
| `broad_lines/` | `freq_lo, freq_hi, ratio` |
| `gates/` | `gps_start, gps_end, gps_peak, peak_sigma` |
| `vetoes/` | `gps_start, gps_end, peak_z` (narrowband outlier veto) |
| `excess_vetoes/` | `gps_start, gps_end, mean_z` (excess-power veto) |
| `segment_vetoes/` | `gps_start, duration, ratio` (dropped noise segments; ratio to the band's median Sx) |
| `stretches/`, `dropped_stretches/`, `runs/`, `files/`, `gate_blocks/` | where the data came from |

## Extending

- **L1:** run the same command with `--ifo L1` and the same epoch, then pass both products to `export_rustyprune`, which writes a (2, N) array.
- **New bands:** rerun with more `--band` options or a `plan` bands file. Conditioning is done once per run, so ask for all bands in one run; `--skip-existing` resumes.
- **Other settings:** `GateParams`, `ChannelizerParams`, `NoiseParams` and `VetoParams` in `PipelineConfig`, or a JSON file via `--config`. Every product records the values used.
