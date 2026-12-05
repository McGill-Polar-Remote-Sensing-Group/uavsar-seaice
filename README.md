# uavsar-seaice
[![Related IEEE JSTARS paper](https://img.shields.io/badge/Related%20paper-IEEE%20JSTARS-00629B)](https://doi.org/10.1109/JSTARS.2026.3754265)

An open-source Python package for polarimetric processing of **L- and S-band UAVSAR / LS-ASAR** (NASA–ISRO airborne SAR) observations of Arctic sea ice.

The package converts RSLC HDF5 and Level-2 GeoTIFF products into georeferenced, analysis-ready polarimetric parameters, with configurable radiometric calibration, incidence-angle normalization, speckle filtering, polarimetric decomposition and geocoding.

The package was developed following research conducted at the McGill Polar Remote Sensing Group. It is intended as a standalone processing toolkit rather than an exact reproduction of the published study.

> M. Mahboob, M. Mahmud, V. Nandan, S. E. L. Howell, M. Brady, A. Cabaj, A. Dewan,
> "Discrimination of Arctic Sea Ice Types From L- and S-Band Fully Polarimetric UAVSAR: A NISAR
> Baseline Study," *IEEE JSTARS*, 2026. doi:[10.1109/JSTARS.2026.3754265](https://doi.org/10.1109/JSTARS.2026.3754265)

The package provides a foundation for future extensions to NISAR polarimetric sea-ice processing. Current support is focused on UAVSAR / LS-ASAR products.
## Install

```bash
pip install git+https://github.com/McGill-Polar-Remote-Sensing-Group/uavsar-seaice.git
```

or, to develop:

```bash
git clone https://github.com/McGill-Polar-Remote-Sensing-Group/uavsar-seaice.git
cd uavsar-seaice
pip install -e ".[dev]"
pytest
```

Dependencies: `numpy`, `scipy`, `h5py`, `rasterio`, `tqdm`. Everything installs from pip wheels;
the `osgeo`/GDAL Python bindings are **not** needed.

## Quick start: one command per product folder

```bash
uavsar-seaice scene /data/ASAR/Winter/S/ASAR_S_JOINT_FP_ID01118_LINE01_RUN01_141219_V1.3.B \
    --season winter -o out/winter_S
```

This finds the RSLC `.h5`, the Level-2 HH/HV/VV GeoTIFFs, the incidence map and the BAND_META
file in that folder (and the Level-1 HH GeoTIFF, used only as a georeferencing fallback), and writes **georeferenced, analysis-ready GeoTIFFs** of
every product below, all on **one aligned 2 m UTM grid** so they overlay pixel for pixel.
`--dry-run` lists the files it would use without processing anything.

### Choosing products

By default `scene` makes all 14 products per band. Pick only what you need with `-p`. Names,
groups and aliases can be mixed, and only the inputs those products need are read (a
backscatter-only run never opens the RSLC file):

```bash
uavsar-seaice scene <folder> --season winter -p backscatter span -o out/   # sigma0 HH/HV/VV + SPAN
uavsar-seaice scene <folder> -p cloude rho -o out/                           # H, A, alpha, rho
uavsar-seaice scene <folder> --season winter -p paper -o out/                # the 9 parameters ranked in the paper
uavsar-seaice scene --list-products                                          # everything available
```

Groups: `all`, `backscatter` (HH HV VV), `ratios`, `cloude` (H A alpha), `freeman` (Ps Pd Pv),
`fractions` (fs fd fv), `paper`. `--season` (or `--slope`) is only needed when HH or VV is
involved, because those are incidence-normalized.

### Settings

The default settings are configured for Arctic sea-ice applications using UAVSAR / LS-ASAR data. All settings are customizable.

| Option | Default | Meaning |
|---|---|---|
| `--crs` | `auto` | output CRS: UTM zone of the scene, or an EPSG code (`32607` in the paper), or `none` |
| `--res` | `2` | output pixel size (m) |
| `--window` | `5` | polarimetric multilook window |
| `--no-filter` | filter on | turn the backscatter speckle filter off |
| `--filter-window` | `5` | speckle filter window |
| `--sigma-v` | L 0.10 / S 0.05 | speckle coefficient of variation |
| `--season` / `--slope` | — | Eq. (2) slope: published winter/summer value, or your own (dB/°, negative) |
| `--theta-ref` | `35` | reference incidence angle (°) |
| `--reference` | `auto` | RSLC georeferencing: the .h5 geolocation grid, else the Level-1 GeoTIFF's GCPs |
| `--gcp-method` | `tps` | warp method when GCPs are used: `tps` or `polynomial` |
| `--workers` | CPUs (≤ 8) | processes for the RSLC computation |

To put several scenes (e.g. L- and S-band, winter and summer) on the same grid, give them the
same CRS. The paper used UTM zone 7N for everything:

```bash
uavsar-seaice scene <L-band folder> --season winter --crs 32607 -o out/winter_L
uavsar-seaice scene <S-band folder> --season winter --crs 32607 -o out/winter_S
```

## What it produces

| Source | Product | Reference in associated publication |
|---|---|---|
| Level-2 MLGRD GeoTIFF (DN) | σ⁰ HH, HV, VV (dB): calibrated, incidence-normalized, speckle-filtered | (1), (2) |
| σ⁰ (dB) | co-pol ratio VV/HH, cross-pol ratio HV/HH (dB) | Table II |
| Level-1 RSLC HDF5 | SPAN (dB) | (4) |
| | Freeman–Durden Ps, Pd, Pv (dB) and fractions fs, fd, fv | (7)–(10) |
| | Cloude–Pottier entropy H, anisotropy A, mean alpha ᾱ (°) | (11)–(15) |
| | co-pol correlation \|ρ_HHVV\| | (5) |
| | HH–VV phase difference (°) | Table II |

All second-order products use a mask-aware N×N boxcar (5×5 by default) and are written block by
block, so whole flight lines (≈100 000 × 3 500 SLC pixels, ≈59 000 × 20 000 L2 pixels) run in
bounded memory (≈1.5 GB).

Outputs are float32 GeoTIFFs (LZW, tiled, with overviews) with **NaN** as nodata.

## Python

```python
import uavsar_seaice as us

# whole product folder (same as the `scene` command)
out = us.process_scene("ASAR_S_JOINT_FP_..._V1.3.B", "out/winter_S", season="winter", crs=32607)

# only some products
out = us.process_scene("ASAR_S_JOINT_FP_..._V1.3.B", "out/winter_S", products=["backscatter", "span"],
                       season="winter", crs=32607)

# or step by step
us.inspect_rslc("ASAR_L_JOINT_FP_*_RSLC_V1.3.B.h5")                       # check an RSLC file
params = us.process_rslc("ASAR_L_..._LEVEL1_RSLC_V1.3.B.h5", "out")      # georeferenced via the L1 GeoTIFF
bs = us.process_l2_backscatter(
    {"LHH": "..._LEVEL2_HH_V1.3.B.tif", "LHV": "..._LEVEL2_HV_V1.3.B.tif", "LVV": "..._LEVEL2_VV_V1.3.B.tif"},
    incidence="..._LEVEL2_INC_MAP_V1.3.B.tif",
    band_meta="..._LEVEL2_BAND_META_V1.3.B.txt",
    out_dir="out",
    season="winter",          # or slopes={"L": -0.255, "S": -0.19}
)
us.polarization_ratios(bs["LHH"], bs["LVV"], bs["LHV"], "out", prefix="L_")
```

## Other commands

```bash
uavsar-seaice inspect data/*.h5                       # check RSLC files
uavsar-seaice polsar  <RSLC .h5> -o out/               # RSLC products only (georeferenced)
uavsar-seaice backscatter --dn LHH=... LHV=... LVV=... --incidence ... --band-meta ... --season winter -o out/
uavsar-seaice ratios --hh out/LHH_sigma0_dB.tif --vv out/LVV_sigma0_dB.tif --hv out/LHV_sigma0_dB.tif -o out/
uavsar-seaice georef <reference.tif> <targets...>     # copy GCPs / transform
uavsar-seaice warp <src> <dst> --crs 32607 --res 2    # reproject onto the aligned grid
```

All processing commands accept `--crs` (`auto` = UTM zone of the scene, an EPSG code, or `none`)
and `--res` (metres, default 2).

## Processing details

**Calibration (Eq. 1).** `σ⁰ = (DN² − N)·sin θᵢ / K`. `N` (image noise bias) and `K` (calibration
constant, dB) are read from the product's `*_BAND_META*.txt`. N changes between flight lines and
dates, so it is not hard-coded. Pixels with `DN² ≤ N`, `DN = 0` or invalid incidence are NaN.

**Incidence normalization (Eq. 2).** `σ⁰_norm,dB = σ⁰_dB − θ_d (θᵢ − 35°)` with **negative** slopes
θ_d (backscatter falls with incidence angle), so far range is raised and near range lowered.
Published slopes are in `uavsar_seaice.INCIDENCE_SLOPES`:

| season | L-band | S-band | source |
|---|---|---|---|
| winter | −0.255 | −0.190 dB/° | Mahmud et al. (2018), ref. [41] |
| summer | −0.1675 | −0.215 dB/° | ref. [43] |

By default only HH and VV are normalized, as in the paper. The paper additionally harmonizes every
parameter to 35° with an empirical within-class slope (Eq. 3). That step needs ice-type ROIs, so it
belongs to the analysis rather than this processing package.

**Speckle filter**. Lee-type adaptive (MMSE) filter on _linear_ σ⁰, 5×5 window, σᵥ = 0.10 (L) / 0.05 (S) (ENL ≈ 1/σᵥ²). This implementation does not use the sigma-range pixel selection of Lee et al. (2009).

**RSLC calibration.** The RSLC LUT `calibrationInformation/geometry/sigma0` stores K **in dB**
(42 dB in every scene checked). Powers are scaled by `10^(−K/10)`. No sin θ or noise term is applied
to the SLC, so SLC-derived SPAN is a few dB above the sum of calibrated MLGRD channels. This
offset cancels in H, A, ᾱ, ρ, phase and the FD fractions.

**Georeferencing.** RSLC products are computed on the slant-range grid and then geocoded with
the **geolocation grid stored in the RSLC file itself** (longitude/latitude every 32 lines and 32
samples, at 0 m height). The grid is interpolated to every pixel and the products are warped with
GDAL geolocation arrays, so they follow the aircraft's actual track. No extra file is needed. If an
RSLC has no grid, the GCPs of the Level-1 HH GeoTIFF next to it are used with a thin-plate spline
(`--gcp-method tps`).

Why this matters, measured on the winter 2019 S-band scene (116 km strip): products warped with
GDAL's default polynomial through the Level-1 GeoTIFF's 676 GCPs were displaced by **1–28 m, varying along the strip**. Products geocoded with the
geolocation grid sit at a **constant 2–6 m** from the independently geocoded Level-2 backscatter
at the start, middle and end of the strip. LS-ASAR Level-1 GCPs are also stored at
pixel centres while GDAL reads them as pixel corners; the fallback corrects this half-pixel shift.

Level-2 products, which are already map-projected, are warped from their own UTM zone. Every output
is snapped to a grid whose origin is a multiple of the pixel size, so products from different
pipelines and bands overlay exactly. Continuous products use bilinear resampling; power products
(σ⁰, SPAN, Ps/Pd/Pv) are interpolated in linear power and converted to dB afterwards, because
averaging in dB biases the result low. The HH–VV phase uses nearest neighbour, because bilinear
interpolation averages across the ±180° wrap. Tests check that geocoded pixels land within a
fraction of a metre of their true position, that processing chunks join without gaps, and that the
parallel and serial computations give identical results.

**Speed.** The RSLC computation runs on several processes (`--workers`, default: number of CPUs,
up to 8). Geocoding inverts the geolocation grid once, exactly (Newton iterations on the same
bilinear model), on a coarse grid of output pixels, interpolates that inverse to every pixel and
samples the products directly; it matches GDAL's geolocation-array warping (correlation 0.9999,
0 m offset on real data) about 10× faster.

**Decompositions.** Cloude–Pottier: ᾱ = Σ pᵢ αᵢ with αᵢ = arccos|u₁ᵢ|, the first component of
each eigenvector. Freeman–Durden (1998): `Pv = 8fv/3`, surface or double-bounce branch chosen from
the sign of Re⟨HH VV*⟩, and `Ps + Pd + Pv = SPAN`; pixels where the inversion gives a negative
component are clipped.

**validSamples.** Each RSLC row's valid range comes from `validSamplesSubSwath1`. Both the
`(first, count)` and `(first, last+1)` conventions are handled, and exact-zero samples are masked.

## Citing

If you use this package, please cite the paper above (see `CITATION.cff`).

## License

MIT, see `LICENSE`.
