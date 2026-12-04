"""Georeferencing: GCP/transform copy, UTM selection and grid-aligned warping.

When an RSLC file has no geolocation grid, its products are on the slant-range
grid of the Level-1 GeoTIFFs, so the GCPs of ``*_LEVEL1_HH_*.tif`` are copied onto
them and they are warped to a projected CRS (UTM; the paper used EPSG:32607 at 2 m).

In addition:

* every output is snapped to a common grid (origin a multiple of the pixel
  size), so products from the RSLC and Level-2 pipelines, and from L- and
  S-band, overlay pixel for pixel;
* angular products (HH-VV phase) use nearest-neighbour resampling, because
  bilinear interpolation averages across the +/-180 degree wrap.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import rasterio
import rasterio.windows
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import calculate_default_transform, reproject, transform as transform_coords

from .io import float32_profile, quiet_georef

PathLike = Union[str, Path]
CrsLike = Union[str, int, CRS, None]


# ------------------------------------------------------------------ helpers
def copy_georef(target: PathLike, reference: PathLike, *, gcp_half_pixel_shift: bool = False) -> str:
    """Copy georeferencing from ``reference`` to ``target`` in place.

    GCPs (with their CRS) if the reference has them, otherwise CRS + transform.
    Both rasters must share the same pixel grid. Returns ``"gcps"`` or ``"transform"``.

    ``gcp_half_pixel_shift`` adds 0.5 to each GCP's row/col. LS-ASAR Level-1 GeoTIFFs
    store GCP positions as pixel-centre indices while GDAL reads them as pixel corners;
    the shift removes that half-pixel offset (verified against the RSLC geolocation grid).
    """
    with quiet_georef():
        with rasterio.open(reference) as ref:
            gcps, gcp_crs = ref.gcps
            crs, tr, shape = ref.crs, ref.transform, (ref.height, ref.width)
        with rasterio.open(target, "r+") as dst:
            if (dst.height, dst.width) != shape:
                raise ValueError(
                    f"{target} is {dst.height}x{dst.width} but reference {reference} is "
                    f"{shape[0]}x{shape[1]}; they are not on the same grid"
                )
            if gcps:
                if gcp_half_pixel_shift:
                    from rasterio.control import GroundControlPoint
                    gcps = [GroundControlPoint(row=g.row + 0.5, col=g.col + 0.5, x=g.x, y=g.y, z=g.z,
                                               id=g.id, info=g.info) for g in gcps]
                dst.gcps = (gcps, gcp_crs)
                return "gcps"
            if crs is None:
                raise ValueError(f"{reference} has neither GCPs nor a CRS")
            dst.crs = crs
            dst.transform = tr
            return "transform"


def _georef_of(ds):
    """(src_crs, gcps or None) for an open dataset."""
    gcps, gcp_crs = ds.gcps
    if ds.crs is not None:
        return ds.crs, None
    if gcps:
        return gcp_crs, gcps
    raise ValueError(f"{ds.name} is not georeferenced (no CRS or GCPs)")


def scene_center_lonlat(path: PathLike) -> Tuple[float, float]:
    """Longitude/latitude of the raster centre (works for GCP- or transform-referenced rasters)."""
    with quiet_georef(), rasterio.open(path) as ds:
        crs, gcps = _georef_of(ds)
        if gcps:
            xs = np.array([g.x for g in gcps]); ys = np.array([g.y for g in gcps])
            x, y = float(xs.mean()), float(ys.mean())
        else:
            b = ds.bounds
            x, y = (b.left + b.right) / 2, (b.bottom + b.top) / 2
    lon, lat = transform_coords(crs, "EPSG:4326", [x], [y])
    return float(lon[0]), float(lat[0])


def utm_crs(lon: float, lat: float) -> CRS:
    """WGS84 / UTM CRS of the zone containing (lon, lat)."""
    zone = int(math.floor((lon + 180.0) / 6.0)) % 60 + 1
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def resolve_crs(crs: CrsLike, like: Optional[PathLike] = None) -> CRS:
    """``"auto"`` -> UTM zone of ``like``'s centre; ints/strings -> CRS."""
    if crs is None or (isinstance(crs, str) and crs.lower() == "auto"):
        if like is None:
            raise ValueError("crs='auto' needs a georeferenced raster to pick the UTM zone from")
        return utm_crs(*scene_center_lonlat(like))
    if isinstance(crs, CRS):
        return crs
    if isinstance(crs, int):
        return CRS.from_epsg(crs)
    return CRS.from_user_input(crs)


def _snap(transform: Affine, width: int, height: int, res: float):
    """Expand the output grid so its edges fall on multiples of ``res`` (like gdalwarp -tap)."""
    left, top = transform.c, transform.f
    right, bottom = left + width * transform.a, top + height * transform.e
    l2 = math.floor(left / res) * res
    t2 = math.ceil(top / res) * res
    r2 = math.ceil(right / res) * res
    b2 = math.floor(bottom / res) * res
    w2 = int(round((r2 - l2) / res))
    h2 = int(round((t2 - b2) / res))
    return Affine(res, 0.0, l2, 0.0, -res, t2), w2, h2


# --------------------------------------------------------------------- warp
def warp(
    src: PathLike,
    dst: PathLike,
    dst_crs: CrsLike = "auto",
    resolution: Optional[float] = 2.0,
    resampling: str = "bilinear",
    *,
    align: bool = True,
    gcp_method: str = "tps",
    overviews: bool = True,
) -> str:
    """Reproject a transform- or GCP-referenced raster with square pixels.

    Parameters
    ----------
    dst_crs : ``"auto"`` (UTM zone of the scene centre), an EPSG code or any CRS string.
        The paper used EPSG:32607 for all Beaufort Sea scenes.
    resolution : output pixel size in CRS units (metres for UTM); 2 m in the paper.
    resampling : ``"bilinear"`` (paper) or ``"nearest"`` (use for angles such as the phase).
    align : snap the grid to multiples of ``resolution`` so separate products overlay exactly.
    gcp_method : ``"tps"`` (thin-plate spline through every GCP; default) or
        ``"polynomial"`` (GDAL's global polynomial; on a
        116 km LS-ASAR strip it displaced products by 1-28 m, varying along the strip).
        Only used when the source is GCP-referenced.
    overviews : add internal overviews (2, 4, 8, 16) for fast display.
    """
    rs = Resampling[resampling]
    with quiet_georef(), rasterio.open(src) as s:
        src_crs, gcps = _georef_of(s)
        target = resolve_crs(dst_crs, src)
        kw = {"gcps": gcps} if gcps else dict(
            left=s.bounds.left, bottom=s.bounds.bottom, right=s.bounds.right, top=s.bounds.top)
        res = (resolution, resolution) if resolution else None
        tr, width, height = calculate_default_transform(src_crs, target, s.width, s.height, resolution=res, **kw)
        if align and resolution:
            tr, width, height = _snap(tr, width, height, float(resolution))
        extra = {}
        if gcps and gcp_method.lower() == "tps":
            extra["SRC_METHOD"] = "GCP_TPS"
        prof = float32_profile(width, height, {"crs": target, "transform": tr})
        with rasterio.open(dst, "w", **prof) as d:
            reproject(
                source=rasterio.band(s, 1),
                destination=rasterio.band(d, 1),
                src_crs=src_crs,
                src_transform=None if gcps else s.transform,
                gcps=gcps,
                dst_transform=tr,
                dst_crs=target,
                src_nodata=s.nodata if s.nodata is not None else np.nan,
                dst_nodata=np.nan,
                resampling=rs,
                warp_mem_limit=512,
                num_threads=os.cpu_count() or 1,
                **extra,
            )
    if overviews:
        build_overviews(dst)
    return str(dst)


def linear_to_db_inplace(path: PathLike, block_rows: int = 2048) -> None:
    """Convert a linear-power raster to dB in place (<= 0 -> NaN). Drops stale overviews."""
    with quiet_georef(), rasterio.open(path, "r+") as d:
        for r0 in range(0, d.height, block_rows):
            w = rasterio.windows.Window(0, r0, d.width, min(block_rows, d.height - r0))
            a = d.read(1, window=w).astype(np.float64)
            out = np.full(a.shape, np.nan)
            ok = np.isfinite(a) & (a > 0)
            out[ok] = 10.0 * np.log10(a[ok])
            d.write(out.astype(np.float32), 1, window=w)


def build_overviews(path: PathLike, levels: Sequence[int] = (2, 4, 8, 16), resampling: str = "average") -> None:
    """Add internal overviews (pyramids) for fast display in GIS."""
    with quiet_georef(), rasterio.open(path, "r+") as d:
        lv = [l for l in levels if min(d.width, d.height) // l >= 1]
        if lv:
            d.build_overviews(lv, Resampling[resampling])
            d.update_tags(ns="rio_overview", resampling=resampling)
