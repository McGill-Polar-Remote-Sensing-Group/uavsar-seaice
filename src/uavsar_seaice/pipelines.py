"""End-to-end processing of whole scenes, block by block (bounded memory)."""

from __future__ import annotations

import glob
import os
import re
import warnings
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import rasterio

from .calibration import rslc_power_scale, sigma0_from_dn
from .filters import lee_sigma_filter, lee_sigma_halo
from .georef import build_overviews, copy_georef, linear_to_db_inplace, resolve_crs, warp
from .io import open_float_writer, progress, quiet_georef, row_blocks, row_window
from .metadata import BandMeta, read_band_meta
from .normalization import incidence_slope, normalize_incidence_linear
from .polarimetry import (
    cloude_pottier,
    coherency_from_covariance,
    copol_correlation,
    copol_phase_deg,
    covariance_terms,
    freeman_durden,
    span,
)
from .rslc import RSLC

PathLike = Union[str, Path]

#: Products available from :func:`process_rslc`. ``*_dB`` products are 10 log10 of power.
RSLC_PRODUCTS = (
    "SPAN_dB", "H", "A", "alpha",
    "Ps_dB", "Pd_dB", "Pv_dB", "fs", "fd", "fv",
    "rho", "phase_HHVV_deg",
)
DEFAULT_RSLC_PRODUCTS = ("SPAN_dB", "H", "A", "alpha", "Ps_dB", "Pd_dB", "Pv_dB", "rho", "phase_HHVV_deg")


def _db(x):
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x) & (x > 0)
    out[ok] = 10.0 * np.log10(x[ok])
    return out


# ------------------------------------------------------------------------ RSLC
def _compute_block(r, r0, r1, h0, h1, window, scale, products):
    """All requested products for output rows [r0, r1) (power products in linear units)."""
    shh, shv, svv = (r.read_stripe(p, h0, h1) for p in ("HH", "HV", "VV"))
    c = covariance_terms(shh, shv, svv, window, scale=scale)
    c = {key: v[r0 - h0: r1 - h0] for key, v in c.items()}
    out: Dict[str, np.ndarray] = {}
    total = span(c)
    if "SPAN_dB" in products:
        out["SPAN_dB"] = total
    if {"H", "A", "alpha"} & set(products):
        out.update(cloude_pottier(coherency_from_covariance(c)))
    if {"Ps_dB", "Pd_dB", "Pv_dB", "fs", "fd", "fv"} & set(products):
        fd = freeman_durden(c)
        out["Ps_dB"], out["Pd_dB"], out["Pv_dB"] = fd["Ps"], fd["Pd"], fd["Pv"]
        with np.errstate(divide="ignore", invalid="ignore"):
            out["fs"], out["fd"], out["fv"] = fd["Ps"] / total, fd["Pd"] / total, fd["Pv"] / total
    if "rho" in products:
        out["rho"] = copol_correlation(c)
    if "phase_HHVV_deg" in products:
        out["phase_HHVV_deg"] = copol_phase_deg(c)
    return {p: out[p].astype(np.float32) for p in products}


_WORKER_RSLC: Dict = {}


def _worker_block(args):
    """Process-pool entry point: each worker keeps its own open RSLC handle."""
    h5, band, r0, r1, h0, h1, window, scale, products = args
    key = (h5, band)
    if key not in _WORKER_RSLC:
        _WORKER_RSLC[key] = RSLC(h5, band=band)
    return r0, r1, _compute_block(_WORKER_RSLC[key], r0, r1, h0, h1, window, scale, products)


def process_rslc(
    h5_path: PathLike,
    out_dir: PathLike,
    *,
    band: Optional[str] = None,
    products: Iterable[str] = DEFAULT_RSLC_PRODUCTS,
    window: int = 5,
    block_rows: int = 256,
    k_db: Optional[float] = None,
    prefix: str = "",
    reference: Optional[PathLike] = "auto",
    crs="auto",
    resolution: Optional[float] = 2.0,
    gcp_method: str = "tps",
    keep_slant_range: bool = False,
    workers: Optional[int] = None,
    rows: Optional[Tuple[int, int]] = None,
    show_progress: bool = True,
) -> Dict[str, str]:
    """Polarimetric parameters from an RSLC HDF5 file, as georeferenced float32 GeoTIFFs.

    Parameters are computed on the native slant-range grid (blocks in parallel), then
    geocoded onto a map grid aligned to multiples of ``resolution``:

    * by default with the RSLC's own geolocation grid (lon/lat every 32 pixels), which
      follows the flight geometry closely and needs no other file;
    * if the file has no grid, with the GCPs of the Level-1 HH GeoTIFF next to it.

    The HH-VV phase uses nearest-neighbour resampling (angles wrap at +/-180); power
    products are interpolated in linear units and written in dB.

    Parameters
    ----------
    window : boxcar multilook window (odd), 5 in the paper.
    block_rows : rows per block; blocks overlap by ``window // 2`` rows, so results do
        not depend on the block size.
    k_db : calibration constant (dB). Default: read the RSLC sigma0 LUT (stored in dB).
        Only absolute powers (SPAN, Ps, Pd, Pv) depend on it.
    reference : ``"auto"`` (geolocation grid, else Level-1 GeoTIFF GCPs),
        ``"geolocation"`` (grid only), a GeoTIFF path (use its GCPs), or ``None``
        (keep slant range).
    crs : ``"auto"`` (UTM zone of the scene centre), an EPSG code such as 32607, or
        ``None`` (no warp; outputs stay on the slant-range grid).
    resolution : output pixel size in metres (2 m in the paper).
    gcp_method : warp method when GCPs are used: ``"tps"`` (default) or ``"polynomial"``.
    keep_slant_range : keep the un-warped products in ``out_dir/slant_range``.
    workers : processes for the block computation (default: CPU count, max 8; 1 = serial).
    rows : ``(start, stop)`` azimuth lines to process instead of the whole strip, e.g. for a
        quick test. Outputs then cover only that part of the scene.

    Returns
    -------
    ``{product: path}`` of the final files.
    """
    from .geolocation import GeolocationUnavailable, geocode_rslc_products, read_geolocation_grid

    rows_arg = rows
    products = tuple(products)
    unknown = set(products) - set(RSLC_PRODUCTS)
    if unknown:
        raise ValueError(f"Unknown products {sorted(unknown)}; choose from {RSLC_PRODUCTS}")
    os.makedirs(out_dir, exist_ok=True)
    halo = int(window) // 2

    # ---- how to georeference
    method, ref = None, None
    if reference is not None:
        if reference in ("auto", "geolocation"):
            try:
                read_geolocation_grid(h5_path, band)
                method = "geolocation"
            except GeolocationUnavailable as e:
                if reference == "geolocation":
                    raise
                ref = find_level1_reference(h5_path)
                method = "gcps" if ref else None
                warnings.warn(f"{e}; " + (f"using the GCPs of {ref}" if ref else
                              "no Level-1 GeoTIFF either: outputs stay in slant range"))
        else:
            ref, method = str(reference), "gcps"
    slant_dir = Path(out_dir) / "slant_range" if method and crs is not None else Path(out_dir)
    os.makedirs(slant_dir, exist_ok=True)

    # ---- compute on the slant-range grid
    with RSLC(h5_path, band=band) as r:
        b = r.band
        rows, cols = r.rows, r.cols
        line_range = None
        if rows_arg is not None:
            a_, b_ = max(0, int(rows_arg[0])), min(rows, int(rows_arg[1]))
            if b_ <= a_:
                raise ValueError(f"rows={rows_arg} is empty for an image of {rows} lines")
            line_range = (a_, b_)
        k = r.calibration_db(default=42.0) if k_db is None else float(k_db)
        scale = rslc_power_scale(k)
        paths = {p: str(slant_dir / f"{prefix}{b}_{p}.tif") for p in products}
        writers = {p: open_float_writer(paths[p], cols, rows) for p in products}
        if line_range is None:
            blocks = list(row_blocks(rows, block_rows, halo))
        else:
            blocks = [(r0, min(line_range[1], r0 + block_rows), max(0, r0 - halo),
                       min(rows, min(line_range[1], r0 + block_rows) + halo))
                      for r0 in range(line_range[0], line_range[1], block_rows)]
        n_workers = min(8, os.cpu_count() or 1) if workers is None else max(1, int(workers))
        bar = progress(range(len(blocks)), total=len(blocks), desc=f"{b}-band RSLC", enabled=show_progress)
        bar_it = iter(bar)

        def write(r0, r1, out):
            win = row_window(r0, r1, cols)
            for p in products:
                writers[p].write(out[p], 1, window=win)
            next(bar_it, None)

        try:
            if n_workers == 1 or len(blocks) < 4:
                for r0, r1, h0, h1 in blocks:
                    write(r0, r1, _compute_block(r, r0, r1, h0, h1, window, scale, products))
            else:
                import multiprocessing as mp
                from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
                ctx = mp.get_context("spawn")
                with ProcessPoolExecutor(n_workers, mp_context=ctx) as ex:
                    pending, it = set(), iter(blocks)
                    for blk in it:
                        pending.add(ex.submit(_worker_block, (str(h5_path), b, *blk, window, scale, products)))
                        if len(pending) >= 2 * n_workers:
                            done, pending = wait(pending, return_when=FIRST_COMPLETED)
                            for fut in done:
                                write(*fut.result())
                    for fut in pending:
                        write(*fut.result())
            for _ in bar_it:
                pass
        finally:
            for w in writers.values():
                w.close()

    is_db = {p for p in products if p.endswith("_dB")}
    if method is None or crs is None:
        for p, path in paths.items():
            if method == "gcps":
                copy_georef(path, ref, gcp_half_pixel_shift=True)
            if p in is_db:
                linear_to_db_inplace(path)
        return paths

    # ---- geocode
    nearest = {p for p in products if p.startswith("phase")}
    if method == "geolocation":
        target = crs if not (isinstance(crs, str) and crs.lower() == "auto") else "auto"
        final = geocode_rslc_products(paths, h5_path, out_dir, target, resolution, nearest=nearest,
                                      to_db=is_db, band=b, rows=line_range, show_progress=show_progress)
        for p, out in final.items():
            build_overviews(out)
    else:
        target = resolve_crs(crs, ref)
        final = {}
        for p, slant in progress(list(paths.items()), desc=f"{b}-band georeferencing", enabled=show_progress):
            copy_georef(slant, ref, gcp_half_pixel_shift=True)
            out = str(Path(out_dir) / Path(slant).name)
            warp(slant, out, target, resolution, resampling="nearest" if p in nearest else "bilinear",
                 gcp_method=gcp_method, overviews=False)
            if p in is_db:
                linear_to_db_inplace(out)
            build_overviews(out)
            final[p] = out
    for p, slant in paths.items():
        if keep_slant_range:
            if p in is_db:
                linear_to_db_inplace(slant)
        else:
            os.remove(slant)
    if not keep_slant_range:
        try:
            slant_dir.rmdir()
        except OSError:
            pass
    return final


def find_level1_reference(h5_path: PathLike) -> Optional[str]:
    """The ``*_LEVEL1_HH_*.tif`` next to an RSLC file (same slant-range grid), or None."""
    h5 = Path(h5_path)
    direct = h5.with_name(h5.name.replace("_RSLC_", "_HH_")).with_suffix(".tif")
    if direct.exists() and direct != h5:
        return str(direct)
    m = re.search(r"ASAR_([LS])_", h5.name)
    pat = f"ASAR_{m.group(1)}_*LEVEL1_HH_*.tif" if m else "*LEVEL1_HH_*.tif"
    hits = sorted(glob.glob(str(h5.parent / pat)))
    return hits[0] if len(hits) == 1 else None


# ------------------------------------------------------------------ Level-2 sigma0
_KEY_RE = re.compile(r"^(?:([LS])[_-]?)?(HH|HV|VH|VV)$", re.IGNORECASE)
_NAME_BAND_RE = re.compile(r"ASAR_([LS])_|(?:^|[_\-])([LS])[_-]?(?:HH|HV|VH|VV)(?:[_\-.]|$)", re.IGNORECASE)
_NAME_POL_RE = re.compile(r"(?:^|[_\-]|[LS])(HH|HV|VH|VV)(?:[_\-.]|$)", re.IGNORECASE)


def _band_pol(key: str, path: str, band: Optional[str]):
    """Band and polarization from a dict key ('LHH', 'L_HH', 'HH') or, failing that, the file name."""
    b = pol = None
    m = _KEY_RE.match(str(key).strip())
    if m:
        b = (m.group(1) or band or "").upper()[:1] or None
        pol = m.group(2).upper()
    name = os.path.basename(path)
    if b is None:
        mb = _NAME_BAND_RE.search(name)
        if mb:
            b = (mb.group(1) or mb.group(2)).upper()
    if pol is None:
        mp = _NAME_POL_RE.search(name)
        if mp:
            pol = mp.group(1).upper()
    if b not in ("L", "S") or pol is None:
        raise ValueError(f"Cannot infer band/polarization for {key!r} ({path}); use keys like 'LHH'")
    return b, pol


def process_l2_backscatter(
    dn_files: Mapping[str, PathLike],
    incidence: PathLike,
    band_meta: Union[PathLike, BandMeta],
    out_dir: PathLike,
    *,
    band: Optional[str] = None,
    season: Optional[str] = None,
    slopes: Optional[Union[float, Mapping[str, float]]] = None,
    theta_ref: float = 35.0,
    normalize_pols: Sequence[str] = ("HH", "VV"),
    speckle_filter: bool = True,
    window: int = 5,
    sigma_v: Optional[Union[float, Mapping[str, float]]] = None,
    threshold: float = 0.5,
    garbage_db: Optional[float] = -140.0,
    block_rows: int = 512,
    prefix: str = "",
    crs="auto",
    resolution: Optional[float] = 2.0,
    keep_native: bool = False,
    show_progress: bool = True,
) -> Dict[str, str]:
    """Level-2 DN GeoTIFFs -> sigma0 (dB) GeoTIFFs: Eq. (1), Eq. (2), speckle filter, warp.

    Steps per polarization:
      1. calibrate with Eq. (1) using N and K from ``band_meta``
      2. incidence-normalize HH/VV (``normalize_pols``) to ``theta_ref`` with Eq. (2)
      3. optional adaptive speckle filter on linear power
      4. convert to dB, set values below ``garbage_db`` to NaN
      5. warp to ``crs`` at ``resolution`` on an aligned grid (EPSG:32607, 2 m in the
         paper). ``crs=None`` keeps the product's own grid.

    Parameters
    ----------
    dn_files : ``{"LHH": path, "LHV": path, ...}``. Keys may also be ``"HH"`` with ``band=``.
    incidence : incidence-angle GeoTIFF (degrees) on the same grid as the DN files.
    band_meta : ``*_BAND_META*.txt`` path or a :class:`BandMeta`.
    season : ``"winter"`` or ``"summer"`` to use the published slopes, or pass ``slopes``
        as a float or ``{"L": -0.255, "S": -0.19}``. Required if any pol is normalized.
    sigma_v : speckle CV per band; default L = 0.10, S = 0.05 (as in the paper).
    crs : ``"auto"`` (UTM zone of the scene centre), an EPSG code, or ``None``.
    keep_native : keep the un-warped products in ``out_dir/native``.
    """
    meta = band_meta if isinstance(band_meta, BandMeta) else read_band_meta(band_meta)
    os.makedirs(out_dir, exist_ok=True)
    native_dir = Path(out_dir) / "native" if crs is not None else Path(out_dir)
    os.makedirs(native_dir, exist_ok=True)
    target = None
    norm_pols = {p.upper() for p in normalize_pols}
    halo = lee_sigma_halo(window) if speckle_filter else 0
    written: Dict[str, str] = {}

    for key, path in dn_files.items():
        b, pol = _band_pol(key, str(path), band)
        noise, k_db = meta.noise(b, pol), meta.k_db(b, pol)
        slope = None
        if pol in norm_pols:
            if slopes is None:
                if season is None:
                    raise ValueError("Give season='winter'/'summer' or slopes= to normalize HH/VV")
                slope = incidence_slope(season, b)
            elif isinstance(slopes, Mapping):
                slope = float(slopes[b])
            else:
                slope = float(slopes)
        if isinstance(sigma_v, Mapping):
            sv = float(sigma_v[b])
        elif sigma_v is None:
            sv = 0.10 if b == "L" else 0.05
        else:
            sv = float(sigma_v)

        out_path = str(native_dir / f"{prefix}{b}{pol}_sigma0_dB.tif")
        with quiet_georef(), rasterio.open(path) as src, rasterio.open(incidence) as inc_src:
            if (src.width, src.height) != (inc_src.width, inc_src.height):
                raise ValueError(f"{path} and {incidence} have different shapes")
            base = src.profile.copy()
            gcps = src.gcps
            with open_float_writer(out_path, src.width, src.height, base) as dst:
                n_blocks = -(-src.height // block_rows)
                for r0, r1, h0, h1 in progress(
                    row_blocks(src.height, block_rows, halo), total=n_blocks,
                    desc=f"{b}{pol}", enabled=show_progress,
                ):
                    w = row_window(h0, h1, src.width)
                    dn = src.read(1, window=w)
                    inc = inc_src.read(1, window=w)
                    sig = sigma0_from_dn(dn, inc, noise, k_db)
                    if slope is not None:
                        sig = normalize_incidence_linear(sig, inc, slope, theta_ref)
                    if speckle_filter:
                        sig = lee_sigma_filter(sig, window=window, sigma_v=sv, threshold=threshold)
                    sig = sig[r0 - h0: r1 - h0]
                    if garbage_db is not None:
                        sig[sig < 10.0 ** (garbage_db / 10.0)] = np.nan
                    # linear power when warping follows (interpolate power, not dB), else dB
                    vals = sig if crs is not None else _db(sig)
                    dst.write(vals.astype(np.float32), 1, window=row_window(r0, r1, src.width))
                if gcps and gcps[0] and not base.get("crs"):
                    dst.gcps = gcps
        if crs is not None:
            if target is None:
                target = resolve_crs(crs, out_path)
            final = str(Path(out_dir) / Path(out_path).name)
            warp(out_path, final, target, resolution, resampling="bilinear", overviews=False)
            linear_to_db_inplace(final)
            build_overviews(final)
            if keep_native:
                linear_to_db_inplace(out_path)
            else:
                os.remove(out_path)
            out_path = final
        written[f"{b}{pol}"] = out_path
    if crs is not None and not keep_native:
        try:
            native_dir.rmdir()
        except OSError:
            pass
    return written


# ------------------------------------------------------------------ product catalogue
#: Every product ``process_scene`` can make: name -> (source, description).
PRODUCTS = {
    "HH": ("L2", "sigma0 HH (dB), calibrated, incidence-normalized, speckle-filtered"),
    "HV": ("L2", "sigma0 HV (dB), calibrated, speckle-filtered"),
    "VV": ("L2", "sigma0 VV (dB), calibrated, incidence-normalized, speckle-filtered"),
    "VH": ("L2", "sigma0 VH (dB), calibrated, speckle-filtered (not used in the paper)"),
    "co_pol_ratio": ("ratio", "VV/HH (dB), from the sigma0 products"),
    "cross_pol_ratio": ("ratio", "HV/HH (dB), from the sigma0 products"),
    "SPAN_dB": ("RSLC", "total power |HH|^2 + 2|HV|^2 + |VV|^2 (dB)"),
    "H": ("RSLC", "Cloude-Pottier entropy"),
    "A": ("RSLC", "Cloude-Pottier anisotropy"),
    "alpha": ("RSLC", "Cloude-Pottier mean alpha angle (deg)"),
    "Ps_dB": ("RSLC", "Freeman-Durden surface power (dB)"),
    "Pd_dB": ("RSLC", "Freeman-Durden double-bounce power (dB)"),
    "Pv_dB": ("RSLC", "Freeman-Durden volume power (dB)"),
    "fs": ("RSLC", "Freeman-Durden surface fraction Ps/SPAN"),
    "fd": ("RSLC", "Freeman-Durden double-bounce fraction Pd/SPAN"),
    "fv": ("RSLC", "Freeman-Durden volume fraction Pv/SPAN"),
    "rho": ("RSLC", "HH-VV co-polarization correlation |rho|"),
    "phase_HHVV_deg": ("RSLC", "HH-VV phase difference (deg)"),
}

#: Shorthand names accepted wherever products are chosen.
PRODUCT_GROUPS = {
    "all": ["HH", "HV", "VV", "co_pol_ratio", "cross_pol_ratio", "SPAN_dB", "H", "A", "alpha",
            "Ps_dB", "Pd_dB", "Pv_dB", "rho", "phase_HHVV_deg"],
    "backscatter": ["HH", "HV", "VV"],
    "ratios": ["co_pol_ratio", "cross_pol_ratio"],
    "cloude": ["H", "A", "alpha"],
    "freeman": ["Ps_dB", "Pd_dB", "Pv_dB"],
    "fractions": ["fs", "fd", "fv"],
    # the 9 per-band parameters ranked in Mahboob et al. (2026)
    "paper": ["HH", "HV", "VV", "SPAN_dB", "rho", "H", "A", "alpha", "phase_HHVV_deg"],
}

_ALIASES = {
    "span": "SPAN_dB", "entropy": "H", "anisotropy": "A", "phase": "phase_HHVV_deg",
    "phase_diff": "phase_HHVV_deg", "ps": "Ps_dB", "pd": "Pd_dB", "pv": "Pv_dB",
    "co_pol": "co_pol_ratio", "copol": "co_pol_ratio", "cross_pol": "cross_pol_ratio",
    "crosspol": "cross_pol_ratio", "sigma0": "backscatter",
}


def resolve_products(names: Iterable[str]) -> list:
    """Expand groups and aliases (case-insensitive) into a list of product names."""
    lower = {k.lower(): k for k in list(PRODUCTS) + list(PRODUCT_GROUPS)}
    out: list = []
    for raw in ([names] if isinstance(names, str) else names):
        key = _ALIASES.get(raw.lower(), raw)
        key = lower.get(key.lower(), key)
        if key in PRODUCT_GROUPS:
            items = PRODUCT_GROUPS[key]
        elif key in PRODUCTS:
            items = [key]
        else:
            raise ValueError(f"Unknown product {raw!r}. Products: {', '.join(PRODUCTS)}; "
                             f"groups: {', '.join(PRODUCT_GROUPS)}")
        out += [i for i in items if i not in out]
    return out


# ------------------------------------------------------------------- whole scene
def find_scene_files(folder: PathLike, band: Optional[str] = None) -> Dict[str, object]:
    """Locate the files of one LS-ASAR / UAVSAR product folder for one band.

    Looks for (``<B>`` = band)::

        ASAR_<B>_*_LEVEL1_RSLC_*.h5             RSLC (polarimetric parameters)
        ASAR_<B>_*_LEVEL1_HH_*.tif              slant-range reference with GCPs
        ASAR_<B>_*_LEVEL2_{HH,HV,VV}_*.tif      Level-2 DN
        *_LEVEL2_INC_MAP_*.tif                  incidence angle
        *_LEVEL2_BAND_META_*.txt                noise bias / calibration constant
    """
    folder = Path(folder)
    files = [p for p in folder.iterdir() if p.is_file()]
    h5s = [p for p in files if p.suffix.lower() == ".h5" and "RSLC" in p.name.upper()]

    def band_of(name):
        m = re.search(r"ASAR_([LS])_", name)
        return m.group(1) if m else None

    if band is None:
        bands = sorted({band_of(p.name) for p in h5s} - {None}) or sorted(
            {band_of(p.name) for p in files if "LEVEL2_" in p.name} - {None})
        if len(bands) != 1:
            raise ValueError(f"{folder}: found bands {bands or 'none'}; pass band='L' or 'S'")
        band = bands[0]
    band = band.upper()[0]
    out: Dict[str, object] = {"band": band}

    h5 = [p for p in h5s if band_of(p.name) in (band, None)]
    out["rslc"] = str(h5[0]) if len(h5) == 1 else None
    out["reference"] = find_level1_reference(h5[0]) if len(h5) == 1 else None

    dn = {}
    for pol in ("HH", "HV", "VV", "VH"):
        hits = [p for p in files if p.suffix.lower() == ".tif" and band_of(p.name) == band
                and re.search(rf"_LEVEL2_{pol}_", p.name)]
        if len(hits) == 1:
            dn[f"{band}{pol}"] = str(hits[0])
    out["dn"] = dn
    inc = [p for p in files if p.suffix.lower() == ".tif" and "LEVEL2_INC_MAP" in p.name]
    out["incidence"] = str(inc[0]) if len(inc) == 1 else None
    meta = [p for p in files if p.suffix.lower() == ".txt" and "LEVEL2_BAND_META" in p.name]
    out["band_meta"] = str(meta[0]) if len(meta) == 1 else None
    return out


def process_scene(
    folder: PathLike,
    out_dir: PathLike,
    *,
    products: Iterable[str] = ("all",),
    season: Optional[str] = None,
    slopes: Optional[Union[float, Mapping[str, float]]] = None,
    band: Optional[str] = None,
    crs="auto",
    resolution: float = 2.0,
    window: int = 5,
    speckle_filter: bool = True,
    filter_window: int = 5,
    sigma_v: Optional[float] = None,
    theta_ref: float = 35.0,
    reference: Optional[PathLike] = "auto",
    gcp_method: str = "tps",
    workers: Optional[int] = None,
    rows: Optional[Tuple[int, int]] = None,
    show_progress: bool = True,
) -> Dict[str, str]:
    """Process one band of one product folder, making only the products asked for.

    ``products`` takes product names, shorthands and groups (see ``PRODUCTS`` and
    ``PRODUCT_GROUPS``), e.g. ``["backscatter", "span"]`` or ``["paper"]``. Only the
    inputs those products need are read: Level-2-only requests never open the RSLC.

    Every output is georeferenced to the same ``crs`` and ``resolution`` on one
    aligned grid, so all rasters overlay pixel for pixel. The defaults are the
    settings of Mahboob et al. (2026): 5x5 multilook, 5x5 speckle filter with
    sigma_v = 0.10 (L) / 0.05 (S), incidence normalization of HH/VV to 35 deg,
    2 m pixels.

    ``season`` (``"winter"``/``"summer"``) or ``slopes`` is needed when HH or VV
    (or a ratio built from them) is requested.
    """
    from .ratios import polarization_ratios

    wanted = resolve_products(products)
    rslc_p = [p for p in wanted if PRODUCTS[p][0] == "RSLC"]
    ratio_p = [p for p in wanted if PRODUCTS[p][0] == "ratio"]
    pols = [p for p in wanted if PRODUCTS[p][0] == "L2"]
    need = list(pols)
    for r in ratio_p:
        for pol in (("HH", "VV") if r == "co_pol_ratio" else ("HH", "HV")):
            if pol not in need:
                need.append(pol)

    f = find_scene_files(folder, band)
    b = f["band"]
    problems = []
    if rslc_p and not f["rslc"]:
        problems.append(f"{rslc_p} need the {b}-band RSLC .h5")
    if need:
        missing = [f"{b}{p}" for p in need if f"{b}{p}" not in f["dn"]]
        missing += [k for k in ("incidence", "band_meta") if not f[k]]
        if missing:
            problems.append(f"{need} need Level-2 files that are missing: {missing}")
        if any(p in ("HH", "VV") for p in need) and season is None and slopes is None:
            problems.append("HH/VV need season='winter'/'summer' or slopes= for incidence normalization")
    if problems:
        raise ValueError(f"{folder}: " + "; ".join(problems))

    # one CRS for everything in this scene
    target = crs
    if isinstance(crs, str) and crs.lower() == "auto":
        from .geolocation import GeolocationUnavailable, rslc_center_lonlat
        from .georef import utm_crs
        target = None
        if rslc_p:
            try:
                target = utm_crs(*rslc_center_lonlat(f["rslc"], b))
            except GeolocationUnavailable:
                pass
        if target is None:
            like = f["reference"] if (rslc_p and f["reference"]) else (f["dn"][f"{b}{need[0]}"] if need else None)
            target = resolve_crs("auto", like) if like else "auto"
    elif crs is not None:
        target = resolve_crs(crs)
    out: Dict[str, str] = {}

    if rslc_p:
        out.update(process_rslc(f["rslc"], out_dir, band=b, products=rslc_p, window=window,
                                reference=reference, crs=target, resolution=resolution,
                                gcp_method=gcp_method, workers=workers, rows=rows,
                                show_progress=show_progress))
    if need:
        dn = {f"{b}{p}": f["dn"][f"{b}{p}"] for p in need}
        bs = process_l2_backscatter(dn, f["incidence"], f["band_meta"], out_dir,
                                    season=season, slopes=slopes, theta_ref=theta_ref,
                                    speckle_filter=speckle_filter, window=filter_window,
                                    sigma_v=sigma_v, crs=target, resolution=resolution,
                                    show_progress=show_progress)
        for r in ratio_p:
            other = bs[f"{b}VV"] if r == "co_pol_ratio" else bs[f"{b}HV"]
            res = polarization_ratios(bs[f"{b}HH"], other if r == "co_pol_ratio" else None,
                                      other if r == "cross_pol_ratio" else None, out_dir, prefix=f"{b}_")
            out[r] = res[f"{r}_dB"]
        for p in need:
            if p in pols:
                out[p] = bs[f"{b}{p}"]
            else:                       # only computed to build a ratio
                os.remove(bs[f"{b}{p}"])
    return {k: out[k] for k in wanted if k in out}
