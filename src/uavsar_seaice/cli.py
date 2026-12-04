"""uavsar-seaice command-line interface.

Most users only need one command per band folder:

    uavsar-seaice scene <product folder> --season winter -o <output folder>
    uavsar-seaice scene <product folder> --season winter -p backscatter span -o <output folder>
    uavsar-seaice scene --list-products
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional


def _kv(items: List[str]):
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"expected KEY=PATH, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def _crs(value: str):
    v = value.strip()
    if v.lower() == "none":
        return None
    if v.lower() == "auto":
        return "auto"
    return int(v) if v.isdigit() else v


def _add_georef_args(s, what="outputs"):
    s.add_argument("--crs", type=_crs, default="auto",
                   help=f"CRS of the {what}: 'auto' (UTM zone of the scene, default), an EPSG code "
                        "such as 32607 (used in the paper), or 'none' to skip warping")
    s.add_argument("--res", type=float, default=2.0, help="output pixel size in metres (default 2)")


def main(argv: Optional[List[str]] = None) -> int:
    from . import (
        RSLC_PRODUCTS, __version__, copy_georef, inspect_rslc,
        polarization_ratios, process_l2_backscatter, process_rslc, process_scene, warp,
    )
    from .pipelines import (
        DEFAULT_RSLC_PRODUCTS, PRODUCT_GROUPS, PRODUCTS, find_scene_files, resolve_products,
    )

    p = argparse.ArgumentParser(prog="uavsar-seaice", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scene", help="process a product folder (RSLC and/or Level-2), georeferenced",
                       description="Make the chosen products for one band of one product folder. "
                                   "Defaults are the settings of Mahboob et al. (2026).")
    s.add_argument("folder", nargs="?", help="folder holding one band's ASAR_<L|S>_... RSLC / LEVEL1 / LEVEL2 files")
    s.add_argument("-o", "--out-dir", help="output folder (required unless --dry-run / --list-products)")
    s.add_argument("-p", "--products", nargs="+", default=["all"], metavar="NAME",
                   help="products and/or groups, e.g. 'backscatter span' or 'paper' (default: all). "
                        "See --list-products")
    s.add_argument("--list-products", action="store_true", help="show every product and group, then exit")
    s.add_argument("--season", choices=["winter", "summer"], help="selects the Eq. (2) incidence slopes")
    s.add_argument("--slope", type=float, help="incidence slope in dB/deg (negative) instead of --season")
    s.add_argument("--theta-ref", type=float, default=35.0, help="reference incidence angle (default 35)")
    s.add_argument("--band", choices=["L", "S"], help="only needed if the folder holds both bands")
    s.add_argument("--window", type=int, default=5, help="polarimetric multilook window (default 5)")
    s.add_argument("--no-filter", action="store_true", help="no speckle filter on the backscatter")
    s.add_argument("--filter-window", type=int, default=5, help="speckle filter window (default 5)")
    s.add_argument("--sigma-v", type=float, help="speckle CV (default L=0.10, S=0.05)")
    s.add_argument("--reference", default="auto",
                   help="how to georeference RSLC products: 'auto' (the .h5 geolocation grid, else the "
                        "Level-1 GeoTIFF GCPs), 'geolocation', or a GeoTIFF path to use its GCPs")
    s.add_argument("--gcp-method", choices=["tps", "polynomial"], default="tps",
                   help="warp method when GCPs are used (default tps)")
    s.add_argument("--workers", type=int, help="processes for the RSLC computation (default: CPUs, max 8)")
    s.add_argument("--rows", type=int, nargs=2, metavar=("START", "STOP"),
                   help="RSLC products for these azimuth lines only (quick test on part of the strip)")
    s.add_argument("--dry-run", action="store_true", help="only list the files that would be used")
    _add_georef_args(s)

    s = sub.add_parser("inspect", help="check RSLC HDF5 files for the datasets this package needs")
    s.add_argument("paths", nargs="+")
    s.add_argument("--band", choices=["L", "S"])

    s = sub.add_parser("polsar", help="RSLC -> H, A, alpha, SPAN, Freeman-Durden, rho, HH-VV phase")
    s.add_argument("h5")
    s.add_argument("-o", "--out-dir", required=True)
    s.add_argument("--band", choices=["L", "S"])
    s.add_argument("--products", nargs="+", default=list(DEFAULT_RSLC_PRODUCTS), choices=RSLC_PRODUCTS)
    s.add_argument("--window", type=int, default=5)
    s.add_argument("--block-rows", type=int, default=256)
    s.add_argument("--k-db", type=float, help="calibration constant in dB (default: from the RSLC LUT)")
    s.add_argument("--reference", default="auto",
                   help="'auto' (the .h5 geolocation grid, else *_LEVEL1_HH_*.tif GCPs), 'geolocation', "
                        "a GeoTIFF path to use its GCPs, or 'none' to keep slant range")
    s.add_argument("--gcp-method", choices=["tps", "polynomial"], default="tps")
    s.add_argument("--workers", type=int, help="processes for the computation (default: CPUs, max 8)")
    s.add_argument("--rows", type=int, nargs=2, metavar=("START", "STOP"),
                   help="process only these azimuth lines (quick test on part of the strip)")
    s.add_argument("--keep-slant-range", action="store_true")
    s.add_argument("--prefix", default="")
    _add_georef_args(s)

    s = sub.add_parser("backscatter", help="Level-2 DN GeoTIFFs -> calibrated, normalized, filtered sigma0 (dB)")
    s.add_argument("--dn", nargs="+", required=True, metavar="POL=PATH", help="e.g. LHH=... LHV=... LVV=...")
    s.add_argument("--incidence", required=True)
    s.add_argument("--band-meta", required=True, help="*_BAND_META*.txt from the same product")
    s.add_argument("-o", "--out-dir", required=True)
    g = s.add_mutually_exclusive_group()
    g.add_argument("--season", choices=["winter", "summer"])
    g.add_argument("--slope", type=float, help="incidence slope in dB/deg (negative)")
    s.add_argument("--theta-ref", type=float, default=35.0)
    s.add_argument("--no-filter", action="store_true", help="skip speckle filtering")
    s.add_argument("--window", type=int, default=5)
    s.add_argument("--sigma-v", type=float, help="speckle CV (default L=0.10, S=0.05)")
    s.add_argument("--garbage-db", type=float, default=-140.0)
    s.add_argument("--keep-native", action="store_true")
    s.add_argument("--prefix", default="")
    _add_georef_args(s)

    s = sub.add_parser("ratios", help="co-pol (VV/HH) and cross-pol (HV/HH) ratios from sigma0 dB rasters")
    s.add_argument("--hh", required=True)
    s.add_argument("--vv")
    s.add_argument("--hv")
    s.add_argument("-o", "--out-dir", required=True)
    s.add_argument("--prefix", default="")

    s = sub.add_parser("georef", help="copy georeferencing (GCPs or transform) from a reference raster")
    s.add_argument("reference")
    s.add_argument("targets", nargs="+")

    s = sub.add_parser("warp", help="reproject a raster (default: UTM zone of the scene, 2 m, aligned grid)")
    s.add_argument("src")
    s.add_argument("dst")
    s.add_argument("--resampling", default="bilinear", choices=["bilinear", "nearest", "cubic", "average"])
    s.add_argument("--gcp-method", choices=["tps", "polynomial"], default="tps")
    _add_georef_args(s, "output")

    a = p.parse_args(argv)

    if a.cmd == "inspect":
        recs = inspect_rslc(a.paths, band=a.band)
        print(json.dumps(recs, indent=2, default=str))
        return 0 if all(r.get("ok") for r in recs) else 1
    if a.cmd == "scene":
        if a.list_products:
            print("Products:")
            for k, (src, desc) in PRODUCTS.items():
                print(f"  {k:<16} [{src:5}] {desc}")
            print("Groups:")
            for k, v in PRODUCT_GROUPS.items():
                print(f"  {k:<16} {' '.join(v)}")
            print("Aliases: span, entropy, anisotropy, phase, ps, pd, pv, copol, crosspol")
            return 0
        if not a.folder:
            p.error("scene: folder is required")
        try:
            resolve_products(a.products)
        except ValueError as e:
            p.error(str(e))
        if a.dry_run:
            print(json.dumps(find_scene_files(a.folder, a.band), indent=2))
            return 0
        if not a.out_dir:
            p.error("scene: -o/--out-dir is required")
        res = process_scene(a.folder, a.out_dir, products=a.products, season=a.season, slopes=a.slope,
                            band=a.band, crs=a.crs, resolution=a.res, window=a.window,
                            speckle_filter=not a.no_filter, filter_window=a.filter_window,
                            sigma_v=a.sigma_v, theta_ref=a.theta_ref, gcp_method=a.gcp_method,
                            workers=a.workers, rows=a.rows,
                            reference=None if a.reference.lower() == "none" else a.reference)
    elif a.cmd == "polsar":
        ref = None if a.reference.lower() == "none" else a.reference
        res = process_rslc(a.h5, a.out_dir, band=a.band, products=a.products, window=a.window,
                           block_rows=a.block_rows, k_db=a.k_db, prefix=a.prefix, reference=ref,
                           crs=a.crs, resolution=a.res, gcp_method=a.gcp_method,
                           keep_slant_range=a.keep_slant_range, workers=a.workers, rows=a.rows)
    elif a.cmd == "backscatter":
        res = process_l2_backscatter(
            _kv(a.dn), a.incidence, a.band_meta, a.out_dir, season=a.season, slopes=a.slope,
            theta_ref=a.theta_ref, speckle_filter=not a.no_filter, window=a.window,
            sigma_v=a.sigma_v, garbage_db=a.garbage_db, prefix=a.prefix,
            crs=a.crs, resolution=a.res, keep_native=a.keep_native,
        )
    elif a.cmd == "ratios":
        res = polarization_ratios(a.hh, a.vv, a.hv, a.out_dir, prefix=a.prefix)
    elif a.cmd == "georef":
        res = {t: copy_georef(t, a.reference) for t in a.targets}
    elif a.cmd == "warp":
        res = {"output": warp(a.src, a.dst, a.crs or "auto", a.res, a.resampling, gcp_method=a.gcp_method)}
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
