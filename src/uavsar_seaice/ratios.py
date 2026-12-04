"""Polarization ratios from sigma0 (dB) rasters."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import rasterio

from .io import open_float_writer, quiet_georef, row_blocks, row_window

PathLike = Union[str, Path]


def polarization_ratios(
    hh_db: PathLike,
    vv_db: Optional[PathLike],
    hv_db: Optional[PathLike],
    out_dir: PathLike,
    *,
    prefix: str = "",
    block_rows: int = 2048,
) -> Dict[str, str]:
    """Co-pol ratio ``R_co = VV/HH`` and cross-pol ratio ``R_cross = HV/HH``, in dB.

    Inputs are sigma0 GeoTIFFs in dB on the same grid. Outputs copy the HH georeferencing.
    """
    os.makedirs(out_dir, exist_ok=True)
    jobs = {}
    if vv_db:
        jobs["co_pol_ratio_dB"] = vv_db
    if hv_db:
        jobs["cross_pol_ratio_dB"] = hv_db
    written = {}
    with quiet_georef(), rasterio.open(hh_db) as hh:
        for name, other_path in jobs.items():
            out = str(Path(out_dir) / f"{prefix}{name}.tif")
            with rasterio.open(other_path) as other:
                if (other.width, other.height) != (hh.width, hh.height):
                    raise ValueError(f"{other_path} does not match {hh_db} in shape")
                with open_float_writer(out, hh.width, hh.height, hh.profile) as dst:
                    for r0, r1, _, _ in row_blocks(hh.height, block_rows):
                        w = row_window(r0, r1, hh.width)
                        a = hh.read(1, window=w).astype(np.float64)
                        b = other.read(1, window=w).astype(np.float64)
                        if hh.nodata is not None and np.isfinite(hh.nodata):
                            a[a == hh.nodata] = np.nan
                        if other.nodata is not None and np.isfinite(other.nodata):
                            b[b == other.nodata] = np.nan
                        dst.write((b - a).astype(np.float32), 1, window=w)
                    if hh.gcps[0] and not hh.crs:
                        dst.gcps = hh.gcps
            written[name] = out
    return written
