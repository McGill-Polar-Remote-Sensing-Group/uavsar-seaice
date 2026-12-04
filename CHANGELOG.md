# Changelog

## 0.4.1 (2026-12-04)

First public release.

- `uavsar-seaice scene <folder>` / `process_scene()`: finds every input file in an LS-ASAR /
  UAVSAR product folder and produces the selected products in one call (`--dry-run` to preview).
- Product selection: `-p backscatter span`, groups (`all`, `backscatter`, `ratios`, `cloude`,
  `freeman`, `fractions`, `paper`), aliases, `--list-products`. Only the needed inputs are read.
- Level-2 pipeline: Eq. (1) calibration with N and K from BAND_META, Eq. (2) incidence
  normalization with signed slopes, linear-domain adaptive speckle filter; HH, HV, VV, VH.
- RSLC pipeline: SPAN, Cloude–Pottier H/A/ᾱ, Freeman–Durden Ps/Pd/Pv and fractions, |ρ_HHVV|,
  HH–VV phase; blockwise with halo rows, validSamples-aware, parallel (`--workers`),
  partial strips with `--rows START STOP`.
- Polarization ratios VV/HH and HV/HH.
- Every output georeferenced by default on an aligned grid (`--crs auto` = scene UTM zone, or an
  EPSG code; `--res`, default 2 m). RSLC products are geocoded with the geolocation grid in the
  RSLC file; Level-1 GeoTIFF GCPs (thin-plate spline) are the fallback. Power products are
  resampled in linear units, the HH–VV phase with nearest neighbour.
- Every setting exposed: `--no-filter`, `--filter-window`, `--sigma-v`, `--theta-ref`,
  `--reference`, `--slope`, `--gcp-method`.
- Tests for the physics, georeferencing accuracy, grid alignment, chunk seams and
  parallel/serial agreement.
