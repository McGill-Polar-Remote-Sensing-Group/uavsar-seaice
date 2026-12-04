"""Geocoding RSLC products with the geolocation grid stored in the RSLC HDF5 file.

The RSLC file carries longitude/latitude for a grid of (zero-Doppler time, slant
range) nodes, every 32 lines and 32 samples for LS-ASAR::

    science/<B>SAR/RSLC/metadata/geolocationGrid/coordinateX   (heights, az, rg)  lon
    science/<B>SAR/RSLC/metadata/geolocationGrid/coordinateY   (heights, az, rg)  lat
    science/<B>SAR/RSLC/metadata/geolocationGrid/heightAboveEllipsoid
    science/<B>SAR/RSLC/metadata/geolocationGrid/{zeroDopplerTime, slantRange, epsg}

Each node is the position of a pixel centre. Products are geocoded by interpolating
this grid to every pixel and warping with GDAL geolocation arrays. This follows the
acquisition geometry to the accuracy of the grid itself, unlike a single polynomial
through a few hundred GCPs: on the winter 2019 S-band scene, products warped with GDAL's
default GCP polynomial were displaced by 1-28 m, varying along the
strip, while grid-geocoded products sat at a constant 2-6 m from the independently geocoded
Level-2 backscatter.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union

import h5py
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject, transform as transform_coords
from rasterio.windows import Window

from .io import float32_profile, progress, quiet_georef
from .rslc import _base, detect_band

PathLike = Union[str, Path]


class GeolocationUnavailable(Exception):
    """The RSLC file has no usable geolocation grid."""


def read_geolocation_grid(h5_path: PathLike, band: Optional[str] = None, height: float = 0.0) -> Dict:
    """Longitude/latitude grid of an RSLC file and the pixel position of each node.

    Uses the height layer closest to ``height`` (m above the ellipsoid) that is
    filled; sea ice sits at ~0 m. Returns ``lon``, ``lat`` (nodes_az x nodes_rg),
    ``rows``, ``cols`` (pixel-centre index of each node), ``shape`` (image rows, cols)
    and ``height``.
    """
    with h5py.File(h5_path, "r") as f:
        b = (band or detect_band(f)).upper()[0]
        base = _base(b)
        g = f"{base}/metadata/geolocationGrid"
        need = [f"{g}/coordinateX", f"{g}/coordinateY", f"{g}/zeroDopplerTime", f"{g}/slantRange",
                f"{base}/swaths/zeroDopplerTime", f"{base}/swaths/frequencyA/slantRange"]
        missing = [k for k in need if k not in f]
        if missing:
            raise GeolocationUnavailable(f"{h5_path}: missing {missing}")
        epsg = int(f[f"{g}/epsg"][()]) if f"{g}/epsg" in f else 4326
        X = f[f"{g}/coordinateX"][()]
        Y = f[f"{g}/coordinateY"][()]
        heights = f[f"{g}/heightAboveEllipsoid"][()] if f"{g}/heightAboveEllipsoid" in f else np.zeros(1)
        zg = f[f"{g}/zeroDopplerTime"][()].astype(np.float64)
        rg = f[f"{g}/slantRange"][()].astype(np.float64)
        zs = f[f"{base}/swaths/zeroDopplerTime"][()].astype(np.float64)
        rs = f[f"{base}/swaths/frequencyA/slantRange"][()].astype(np.float64)
        shape = tuple(f[f"{base}/swaths/frequencyA/HH"].shape)
    if X.ndim == 2:
        X, Y, heights = X[None], Y[None], np.atleast_1d(heights)[:1]
    filled = [k for k in range(X.shape[0])
              if np.mean(np.isfinite(X[k]) & np.isfinite(Y[k]) & ((X[k] != 0) | (Y[k] != 0))) > 0.99]
    if not filled:
        raise GeolocationUnavailable(f"{h5_path}: geolocation grid is empty")
    k = min(filled, key=lambda i: abs(float(heights[i]) - height))
    lon, lat = X[k].astype(np.float64), Y[k].astype(np.float64)
    if epsg != 4326:
        lon, lat = (np.asarray(v).reshape(lon.shape) for v in
                    transform_coords(CRS.from_epsg(epsg), "EPSG:4326", lon.ravel(), lat.ravel()))
    # pixel-centre index of each node (regular swath sampling; extrapolates past the edges)
    dz = float(np.median(np.diff(zs)))
    dr = float(np.median(np.diff(rs)))
    rows = (zg - zs[0]) / dz
    cols = (rg - rs[0]) / dr
    if rows[0] > rows[-1]:
        lon, lat, rows = lon[::-1], lat[::-1], rows[::-1]
    if cols[0] > cols[-1]:
        lon, lat, cols = lon[:, ::-1], lat[:, ::-1], cols[::-1]
    return {"lon": lon, "lat": lat, "rows": rows, "cols": cols, "shape": shape,
            "height": float(heights[k]), "band": b}


def rslc_center_lonlat(h5_path: PathLike, band: Optional[str] = None) -> Tuple[float, float]:
    g = read_geolocation_grid(h5_path, band)
    i, j = g["lon"].shape[0] // 2, g["lon"].shape[1] // 2
    return float(g["lon"][i, j]), float(g["lat"][i, j])


def _weights(nodes: np.ndarray, q: np.ndarray):
    k = np.clip(np.searchsorted(nodes, q) - 1, 0, len(nodes) - 2)
    w = (q - nodes[k]) / (nodes[k + 1] - nodes[k])
    return k, w                                         # w outside [0, 1] = linear extrapolation


def _interp_grid(V: np.ndarray, nr: np.ndarray, nc: np.ndarray, qr: np.ndarray, qc: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of node values V at query rows qr x cols qc."""
    kr, wr = _weights(nr, qr)
    kc, wc = _weights(nc, qc)
    A = V[kr] * (1.0 - wr)[:, None] + V[kr + 1] * wr[:, None]
    return A[:, kc] * (1.0 - wc) + A[:, kc + 1] * wc


def _geocode_gdal_geoloc(
    slant: Dict[str, str],
    h5_path: PathLike,
    out_dir: PathLike,
    crs,
    resolution: float = 2.0,
    *,
    nearest: Iterable[str] = (),
    to_db: Iterable[str] = (),
    chunk_rows: int = 2048,
    band: Optional[str] = None,
    rows: Optional[Tuple[int, int]] = None,
    show_progress: bool = True,
) -> Dict[str, str]:
    """Reference implementation with GDAL geolocation arrays (slow; kept for testing).

    Parameters
    ----------
    slant : ``{product: slant-range GeoTIFF}``, all with the RSLC shape.
    crs : target CRS (a :class:`rasterio.crs.CRS`, EPSG code or string).
    nearest : products to resample with nearest neighbour (angles); others bilinear.
    to_db : products that are linear power in ``slant`` and must be written in dB.
    chunk_rows : azimuth lines per chunk (bounds memory: ~0.5 GB at 2048 x 3452).
    rows : ``(start, stop)`` to geocode only those azimuth lines (output covers only them).

    Every output shares one grid whose origin is a multiple of ``resolution``.
    """
    from .georef import resolve_crs  # local import to avoid a cycle

    os.makedirs(out_dir, exist_ok=True)
    grid = read_geolocation_grid(h5_path, band)
    target = resolve_crs(crs, None) if not (isinstance(crs, str) and crs.lower() == "auto") else None
    if target is None:
        from .georef import utm_crs
        i, j = grid["lon"].shape[0] // 2, grid["lon"].shape[1] // 2
        target = utm_crs(grid["lon"][i, j], grid["lat"][i, j])
    nrows, ncols = grid["shape"]
    first, last = (0, nrows) if rows is None else (max(0, int(rows[0])), min(nrows, int(rows[1])))
    nx, ny = transform_coords("EPSG:4326", target, grid["lon"].ravel(), grid["lat"].ravel())
    NX = np.asarray(nx).reshape(grid["lon"].shape)
    NY = np.asarray(ny).reshape(grid["lon"].shape)
    # nodes relevant to the requested lines (one node of margin) define the output extent
    step_r = float(np.median(np.diff(grid["rows"])))
    sel = (grid["rows"] >= first - step_r) & (grid["rows"] <= last + step_r)
    EX, EY = NX[sel], NY[sel]

    res = float(resolution)
    # nodes are pixel centres: pad by one node spacing so edge pixels' footprints fit
    pad_m = max(np.abs(np.diff(NX, axis=0)).max(initial=0), np.abs(np.diff(NX, axis=1)).max(initial=0),
                np.abs(np.diff(NY, axis=0)).max(initial=0), np.abs(np.diff(NY, axis=1)).max(initial=0))
    pad_m = pad_m / max(1.0, min(np.diff(grid["rows"]).min(), np.diff(grid["cols"]).min())) + res
    left = math.floor((EX.min() - pad_m) / res) * res
    right = math.ceil((EX.max() + pad_m) / res) * res
    bottom = math.floor((EY.min() - pad_m) / res) * res
    top = math.ceil((EY.max() + pad_m) / res) * res
    width, height = int(round((right - left) / res)), int(round((top - bottom) / res))
    dst_tr = Affine(res, 0.0, left, 0.0, -res, top)

    nearest, to_db = set(nearest), set(to_db)
    groups = [[p for p in slant if p not in nearest], [p for p in slant if p in nearest]]
    out_paths = {p: str(Path(out_dir) / Path(s).name) for p, s in slant.items()}
    prof = float32_profile(width, height, {"crs": target, "transform": dst_tr})
    with quiet_georef():
        srcs = {p: rasterio.open(s) for p, s in slant.items()}
        dsts = {p: rasterio.open(out_paths[p], "w+", **prof) for p in slant}
    cols_c = np.arange(ncols, dtype=np.float64)
    pad = 4
    try:
        with quiet_georef():
            n_chunks = -(-(last - first) // chunk_rows)
            for a in progress(range(first, last, chunk_rows), total=n_chunks, desc="geocoding", enabled=show_progress):
                b = min(last, a + chunk_rows)
                a0, b0 = max(0, a - pad), min(nrows, b + pad)
                rows_c = np.arange(a0, b0, dtype=np.float64)
                # GDAL reads geolocation arrays as pixel top-left corners: evaluate the grid at (r-0.5, c-0.5)
                gx = _interp_grid(NX, grid["rows"], grid["cols"], rows_c - 0.5, cols_c - 0.5)
                gy = _interp_grid(NY, grid["rows"], grid["cols"], rows_c - 0.5, cols_c - 0.5)
                # destination window covering the full footprint of this chunk's core lines
                # (corners of rows a-1 .. b+1), plus one source pixel of margin
                core = slice(max(0, a - a0 - 1), min(b0 - a0, b - a0 + 2))
                cx, cy = gx[core], gy[core]
                step = max(np.abs(np.diff(gx, axis=0)).max(initial=0), np.abs(np.diff(gx, axis=1)).max(initial=0),
                           np.abs(np.diff(gy, axis=0)).max(initial=0), np.abs(np.diff(gy, axis=1)).max(initial=0))
                m = int(math.ceil(step / res)) + 2
                c0 = max(0, int(math.floor((cx.min() - left) / res)) - m)
                c1 = min(width, int(math.ceil((cx.max() - left) / res)) + m)
                r0 = max(0, int(math.floor((top - cy.max()) / res)) - m)
                r1 = min(height, int(math.ceil((top - cy.min()) / res)) + m)
                if c1 <= c0 or r1 <= r0:
                    continue
                win = Window(c0, r0, c1 - c0, r1 - r0)
                win_tr = rasterio.windows.transform(win, dst_tr)
                src_win = Window(0, a0, ncols, b0 - a0)
                # chunk-relative line index, carried through the warp to assign each output
                # pixel to exactly one chunk (small numbers: no float rounding at the seams)
                row_band = np.broadcast_to((rows_c - a0)[:, None], (b0 - a0, ncols)).astype(np.float32)
                geoloc = np.stack([gx, gy])
                for prods, rs in zip(groups, (Resampling.bilinear, Resampling.nearest)):
                    if not prods:
                        continue
                    stack = np.stack([srcs[p].read(1, window=src_win).astype(np.float32) for p in prods] + [row_band])
                    out = np.full((len(prods) + 1, win.height, win.width), np.nan, dtype=np.float32)
                    reproject(stack, out, src_geoloc_array=geoloc, src_crs=target, dst_transform=win_tr,
                              dst_crs=target, resampling=rs, src_nodata=np.nan, dst_nodata=np.nan,
                              num_threads=2)
                    rowv = out[-1].astype(np.float64) + a0
                    own = np.isfinite(rowv) & (np.floor(rowv + 0.5) >= a) & (np.floor(rowv + 0.5) < b)
                    if not own.any():
                        continue
                    for i, p in enumerate(prods):
                        v = out[i].astype(np.float64)
                        if p in to_db:
                            with np.errstate(divide="ignore", invalid="ignore"):
                                v = np.where(np.isfinite(v) & (v > 0), 10.0 * np.log10(v), np.nan)
                        cur = dsts[p].read(1, window=win).astype(np.float64)
                        cur[own] = v[own]
                        dsts[p].write(cur.astype(np.float32), 1, window=win)
    finally:
        for d in list(srcs.values()) + list(dsts.values()):
            d.close()
    return out_paths


# --------------------------------------------------------------------------- fast geocoding
def _forward(NX, NY, nr, nc, R, C):
    """Bilinear forward model: map position (x, y) of fractional pixel (R, C) and its Jacobian."""
    kr, wr = _weights(nr, R)
    kc, wc = _weights(nc, C)
    dr = nr[kr + 1] - nr[kr]
    dc = nc[kc + 1] - nc[kc]

    def f(V):
        v00, v10, v01, v11 = V[kr, kc], V[kr + 1, kc], V[kr, kc + 1], V[kr + 1, kc + 1]
        val = v00 * (1 - wr) * (1 - wc) + v10 * wr * (1 - wc) + v01 * (1 - wr) * wc + v11 * wr * wc
        d_r = ((v10 - v00) * (1 - wc) + (v11 - v01) * wc) / dr
        d_c = ((v01 - v00) * (1 - wr) + (v11 - v10) * wr) / dc
        return val, d_r, d_c

    x, xr, xc = f(NX)
    y, yr, yc = f(NY)
    return x, y, xr, xc, yr, yc


def _invert(NX, NY, nr, nc, qx, qy, iterations: int = 4):
    """Fractional pixel (R, C) of map points (qx, qy): Delaunay first guess, then Newton steps
    on the bilinear forward model (exact inverse of the model used to geolocate)."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    from scipy.spatial import Delaunay

    RR, CC = np.meshgrid(nr, nc, indexing="ij")
    pts = np.c_[NX.ravel(), NY.ravel()]
    q = np.c_[qx, qy]
    tri = Delaunay(pts)
    r = LinearNDInterpolator(tri, RR.ravel())(q)
    c = LinearNDInterpolator(tri, CC.ravel())(q)
    bad = ~(np.isfinite(r) & np.isfinite(c))
    if bad.any():                                   # outside the node hull: start from the nearest node
        nn = NearestNDInterpolator(pts, np.c_[RR.ravel(), CC.ravel()])(q[bad])
        r[bad], c[bad] = nn[:, 0], nn[:, 1]
    for _ in range(iterations):
        x, y, xr, xc, yr, yc = _forward(NX, NY, nr, nc, r, c)
        ex, ey = qx - x, qy - y
        det = xr * yc - xc * yr
        r = r + (ex * yc - xc * ey) / det
        c = c + (xr * ey - ex * yr) / det
    return r, c


def geocode_rslc_products(
    slant: Dict[str, str],
    h5_path: PathLike,
    out_dir: PathLike,
    crs,
    resolution: float = 2.0,
    *,
    nearest: Iterable[str] = (),
    to_db: Iterable[str] = (),
    chunk_rows: int = 1024,
    band: Optional[str] = None,
    rows: Optional[Tuple[int, int]] = None,
    coarse: int = 16,
    show_progress: bool = True,
) -> Dict[str, str]:
    """Geocode slant-range products (same grid as the RSLC) onto an aligned map grid.

    The geolocation grid defines a bilinear map from pixel (line, sample) to map (x, y).
    It is inverted once, exactly (Newton iterations), on a coarse grid of output pixels
    (every ``coarse`` pixels); the inverse is interpolated to every output pixel and the
    slant-range products are sampled there. Each output block is written once.

    Parameters
    ----------
    slant : ``{product: slant-range GeoTIFF}``, all with the RSLC shape.
    crs : target CRS (a :class:`rasterio.crs.CRS`, EPSG code or string) or ``"auto"``.
    nearest : products to resample with nearest neighbour (angles); others bilinear.
    to_db : products that are linear power in ``slant`` and must be written in dB.
    chunk_rows : output rows per block.
    rows : ``(start, stop)`` to geocode only those azimuth lines (output covers only them).

    Every output shares one grid whose origin is a multiple of ``resolution``.
    """
    from scipy.ndimage import map_coordinates

    from .georef import resolve_crs, utm_crs

    os.makedirs(out_dir, exist_ok=True)
    grid = read_geolocation_grid(h5_path, band)
    if isinstance(crs, str) and crs.lower() == "auto":
        i, j = grid["lon"].shape[0] // 2, grid["lon"].shape[1] // 2
        target = utm_crs(grid["lon"][i, j], grid["lat"][i, j])
    else:
        target = resolve_crs(crs, None)
    nrows, ncols = grid["shape"]
    first, last = (0, nrows) if rows is None else (max(0, int(rows[0])), min(nrows, int(rows[1])))
    nr, nc = grid["rows"], grid["cols"]
    nx, ny = transform_coords("EPSG:4326", target, grid["lon"].ravel(), grid["lat"].ravel())
    NX = np.asarray(nx).reshape(grid["lon"].shape)
    NY = np.asarray(ny).reshape(grid["lon"].shape)

    # output grid: footprint of lines [first, last) (pixel edges), snapped to the resolution
    res = float(resolution)
    edge_r = np.array([first - 0.5] * 2 + [last - 0.5] * 2 + list(np.linspace(first - 0.5, last - 0.5, 64)) * 2)
    edge_c = np.array([-0.5, ncols - 0.5] * 2 + [-0.5] * 64 + [ncols - 0.5] * 64)
    ex, ey = _forward(NX, NY, nr, nc, edge_r, edge_c)[:2]
    sel = (nr >= first - 64) & (nr <= last + 64)    # nodes near the requested lines
    ex = np.concatenate([ex, NX[sel].ravel()]); ey = np.concatenate([ey, NY[sel].ravel()])
    left = math.floor(ex.min() / res) * res - res
    right = math.ceil(ex.max() / res) * res + res
    bottom = math.floor(ey.min() / res) * res - res
    top = math.ceil(ey.max() / res) * res + res
    width, height = int(round((right - left) / res)), int(round((top - bottom) / res))
    dst_tr = Affine(res, 0.0, left, 0.0, -res, top)

    # exact inverse on a coarse grid of output pixel centres, restricted to nodes near the lines
    # coarse samples anchored to absolute map coordinates (multiples of k pixels), so partial and
    # full runs, and different scenes on the same grid, sample the inverse at identical points
    k = max(1, int(coarse))
    c_off = -(int(round(left / res)) % k)
    r_off = -(int(round(-top / res)) % k)
    ci = np.arange(c_off, width - 1 + k, k, dtype=np.float64)
    ri = np.arange(r_off, height - 1 + k, k, dtype=np.float64)
    X, Y = np.meshgrid(left + (ci + 0.5) * res, top - (ri + 0.5) * res)
    rsel = np.nonzero(sel)[0]
    lo, hi = max(0, rsel.min() - 1), min(len(nr), rsel.max() + 2)
    Rc, Cc = _invert(NX[lo:hi], NY[lo:hi], nr[lo:hi], nc, X.ravel(), Y.ravel())
    Rc, Cc = Rc.reshape(X.shape), Cc.reshape(X.shape)

    nearest, to_db = set(nearest), set(to_db)
    out_paths = {p: str(Path(out_dir) / Path(s).name) for p, s in slant.items()}
    prof = float32_profile(width, height, {"crs": target, "transform": dst_tr})
    with quiet_georef():
        srcs = {p: rasterio.open(s) for p, s in slant.items()}
        dsts = {p: rasterio.open(out_paths[p], "w", **prof) for p in slant}
    cols_out = np.arange(width, dtype=np.float64)
    try:
        n_blocks = -(-height // chunk_rows)
        for a in progress(range(0, height, chunk_rows), total=n_blocks, desc="geocoding", enabled=show_progress):
            b = min(height, a + chunk_rows)
            R = _interp_grid(Rc, ri, ci, np.arange(a, b, dtype=np.float64), cols_out)
            C = _interp_grid(Cc, ri, ci, np.arange(a, b, dtype=np.float64), cols_out)
            ok = (R >= first - 0.5) & (R <= last - 0.5) & (C >= -0.5) & (C <= ncols - 0.5)
            if not ok.any():
                continue                                # all nodata: leave the block unwritten
            r_ok = np.clip(R[ok], 0, nrows - 1)
            c_ok = np.clip(C[ok], 0, ncols - 1)
            r0 = max(0, int(math.floor(r_ok.min())) - 1)
            r1 = min(nrows, int(math.ceil(r_ok.max())) + 2)
            win = rasterio.windows.Window(0, 0 + a, width, b - a)
            src_win = Window(0, r0, ncols, r1 - r0)
            coords = np.vstack([r_ok - r0, c_ok])
            for p in slant:
                with quiet_georef():
                    data = srcs[p].read(1, window=src_win).astype(np.float32)
                vals = map_coordinates(data, coords, order=0 if p in nearest else 1,
                                       mode="nearest", prefilter=False).astype(np.float64)
                if p in to_db:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        vals = np.where(np.isfinite(vals) & (vals > 0), 10.0 * np.log10(vals), np.nan)
                block = np.full((b - a, width), np.nan, dtype=np.float32)
                block[ok] = vals
                dsts[p].write(block, 1, window=win)
    finally:
        for d in list(srcs.values()) + list(dsts.values()):
            d.close()
    return out_paths
