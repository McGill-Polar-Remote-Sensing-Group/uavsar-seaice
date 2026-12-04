"""Raster I/O helpers: block iteration and float32 GeoTIFF profiles."""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import Iterator, Optional, Tuple

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window


def row_blocks(n_rows: int, block: int, halo: int = 0) -> Iterator[Tuple[int, int, int, int]]:
    """Yield ``(r0, r1, h0, h1)``: output rows ``[r0, r1)`` and rows to read ``[h0, h1)`` incl. halo."""
    if block < 1:
        raise ValueError("block must be >= 1")
    for r0 in range(0, n_rows, block):
        r1 = min(n_rows, r0 + block)
        yield r0, r1, max(0, r0 - halo), min(n_rows, r1 + halo)


def float32_profile(width: int, height: int, base: Optional[dict] = None) -> dict:
    """Single-band float32 GeoTIFF profile with NaN nodata, LZW, tiles when large."""
    prof = dict(base or {})
    for k in ("blockxsize", "blockysize", "tiled", "interleave", "photometric"):
        prof.pop(k, None)
    prof.update(
        driver="GTiff", dtype="float32", count=1, width=int(width), height=int(height),
        nodata=np.nan, compress="lzw", BIGTIFF="IF_SAFER",
    )
    if width >= 512 and height >= 512:
        prof.update(tiled=True, blockxsize=512, blockysize=512)
    return prof


def row_window(r0: int, r1: int, width: int) -> Window:
    return Window(0, r0, width, r1 - r0)


@contextmanager
def quiet_georef():
    """Silence NotGeoreferencedWarning (RSLC outputs live on the native slant-range grid)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        yield


def progress(iterable, total=None, desc=None, enabled=True):
    if not enabled:
        return iterable
    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover
        return iterable
    return tqdm(iterable, total=total, desc=desc)


def open_float_writer(path, width, height, base_profile=None):
    with quiet_georef():
        return rasterio.open(path, "w", **float32_profile(width, height, base_profile))
