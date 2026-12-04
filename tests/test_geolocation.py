"""Geocoding with the RSLC geolocation grid; parallel block processing."""

import warnings

import numpy as np
import pytest
import rasterio
from rasterio.warp import transform as tc

from conftest import geo_truth
from uavsar_seaice import copy_georef, process_rslc
from uavsar_seaice.geolocation import geocode_rslc_products, read_geolocation_grid

RES = 5.0


def _slant(path, arr):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(path, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0],
                           count=1, dtype="float32", nodata=np.nan) as d:
            d.write(arr.astype("float32"), 1)


def test_grid_reader(rslc_geo_file):
    g = read_geolocation_grid(rslc_geo_file)
    assert g["height"] == 0.0 and g["shape"] == (300, 90)
    assert g["rows"][1] == pytest.approx(8.0) and g["cols"][1] == pytest.approx(8.0)
    lon, lat = geo_truth(8.0, 16.0)
    assert g["lon"][1, 2] == pytest.approx(lon) and g["lat"][1, 2] == pytest.approx(lat)


def test_geocoding_puts_pixels_in_the_right_place(rslc_geo_file, tmp_path):
    rr, cc = np.mgrid[0:300, 0:90].astype(float)
    lon, lat = geo_truth(rr, cc)
    # encode true position in metres east/north (smooth enough for bilinear interpolation)
    _slant(tmp_path / "lat.tif", lat)
    _slant(tmp_path / "lon.tif", lon)
    out = geocode_rslc_products({"lat": str(tmp_path / "lat.tif"), "lon": str(tmp_path / "lon.tif")},
                                rslc_geo_file, tmp_path / "g", "auto", RES, show_progress=False)
    errs = []
    for name in ("lat", "lon"):
        with rasterio.open(out[name]) as d:
            a = d.read(1); t = d.transform; crs = d.crs
        assert crs.to_epsg() == 32604
        # skip a one-source-pixel border (~35 m here): edge pixels repeat their own value
        from scipy.ndimage import binary_erosion
        inner = binary_erosion(np.isfinite(a), iterations=int(40 / RES))
        rr_, cc_ = np.nonzero(inner)
        xs, ys = rasterio.transform.xy(t, rr_, cc_)
        lo, la = tc(crs, "EPSG:4326", xs, ys)
        truth = np.asarray(la if name == "lat" else lo)
        scale = 111_320.0 if name == "lat" else 111_320.0 * np.cos(np.deg2rad(73.55))
        errs.append(np.abs(a[rr_, cc_] - truth) * scale)
    # sub-metre: no half-pixel bias, follows the curved track
    assert max(np.median(e) for e in errs) < 0.3
    assert max(np.percentile(e, 99) for e in errs) < 1.0


def test_geocoding_chunks_join_without_gaps(rslc_geo_file, tmp_path):
    rng = np.random.default_rng(0)
    _slant(tmp_path / "v.tif", rng.random((300, 90)))
    a = geocode_rslc_products({"v": str(tmp_path / "v.tif")}, rslc_geo_file, tmp_path / "a", "auto", RES,
                              chunk_rows=7, show_progress=False)["v"]
    b = geocode_rslc_products({"v": str(tmp_path / "v.tif")}, rslc_geo_file, tmp_path / "b", "auto", RES,
                              chunk_rows=1000, show_progress=False)["v"]
    with rasterio.open(a) as da, rasterio.open(b) as db:
        assert np.allclose(da.read(1), db.read(1), equal_nan=True, atol=1e-6)


def test_rslc_uses_grid_without_level1_file(rslc_geo_file, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)        # no fallback warning expected
        out = process_rslc(rslc_geo_file, tmp_path / "o", products=("H", "SPAN_dB", "phase_HHVV_deg"),
                           resolution=RES, show_progress=False)
    for p in out.values():
        with rasterio.open(p) as d:
            assert d.crs.to_epsg() == 32604 and d.res == (RES, RES)
            assert np.isfinite(d.read(1)).mean() > 0.2
            assert d.overviews(1) or min(d.width, d.height) < 2 * 16
    assert not (tmp_path / "o" / "slant_range").exists()


def test_parallel_equals_serial(rslc_file, tmp_path):
    kw = dict(products=("H", "alpha", "SPAN_dB", "rho"), reference=None, block_rows=40, show_progress=False)
    a = process_rslc(rslc_file, tmp_path / "a", workers=1, **kw)
    b = process_rslc(rslc_file, tmp_path / "b", workers=3, **kw)
    for k in a:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with rasterio.open(a[k]) as da, rasterio.open(b[k]) as db:
                assert np.array_equal(da.read(1), db.read(1), equal_nan=True)


def test_level1_gcp_half_pixel_shift(scene_dir, tmp_path):
    from uavsar_seaice import find_scene_files
    ref = find_scene_files(scene_dir)["reference"]
    _slant(tmp_path / "t.tif", np.zeros((300, 90)))
    copy_georef(tmp_path / "t.tif", ref, gcp_half_pixel_shift=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(ref) as r, rasterio.open(tmp_path / "t.tif") as t:
            assert [g.row + 0.5 for g in r.gcps[0]] == [g.row for g in t.gcps[0]]


def test_row_subset_matches_full_run(rslc_geo_file, tmp_path):
    kw = dict(products=("SPAN_dB", "H"), resolution=RES, workers=1, show_progress=False)
    full = process_rslc(rslc_geo_file, tmp_path / "full", **kw)
    part = process_rslc(rslc_geo_file, tmp_path / "part", rows=(100, 200), **kw)
    for k in full:
        with rasterio.open(full[k]) as F, rasterio.open(part[k]) as P:
            assert P.height < F.height                       # smaller output for a subset
            win = rasterio.windows.from_bounds(*P.bounds, transform=F.transform)
            f = F.read(1, window=win.round_offsets().round_lengths(), boundless=True, fill_value=np.nan)
            p = P.read(1)
        both = np.isfinite(f) & np.isfinite(p)
        assert both.sum() > 1000
        assert np.allclose(f[both], p[both], atol=1e-4)      # same values where both exist


def test_coarse_inverse_is_exact_enough(rslc_geo_file):
    """The interpolated inverse must match the exact per-pixel inverse to << 0.01 pixel."""
    from rasterio.warp import transform as tcoords
    from uavsar_seaice.geolocation import _interp_grid, _invert, read_geolocation_grid
    g = read_geolocation_grid(rslc_geo_file)
    x, y = tcoords("EPSG:4326", "EPSG:32604", g["lon"].ravel(), g["lat"].ravel())
    NX, NY = np.asarray(x).reshape(g["lon"].shape), np.asarray(y).reshape(g["lon"].shape)
    res, k = 2.0, 16
    left, top = np.floor(NX.min()), np.ceil(NY.max())
    W, H = int((NX.max() - left) / res), int((top - NY.min()) / res)
    ci = np.arange(0, W - 1 + k, k, dtype=float); ri = np.arange(0, H - 1 + k, k, dtype=float)
    X, Y = np.meshgrid(left + (ci + 0.5) * res, top - (ri + 0.5) * res)
    Rc, Cc = (v.reshape(X.shape) for v in _invert(NX, NY, g["rows"], g["cols"], X.ravel(), Y.ravel()))
    rng = np.random.default_rng(0)
    pr, pc = rng.uniform(0, H - 1, 4000), rng.uniform(0, W - 1, 4000)
    Ri = np.array([_interp_grid(Rc, ri, ci, np.array([a]), np.array([b]))[0, 0] for a, b in zip(pr, pc)])
    Ci = np.array([_interp_grid(Cc, ri, ci, np.array([a]), np.array([b]))[0, 0] for a, b in zip(pr, pc)])
    Re, Ce = _invert(NX, NY, g["rows"], g["cols"], left + (pc + 0.5) * res, top - (pr + 0.5) * res)
    inside = (Re > 0) & (Re < 299) & (Ce > 0) & (Ce < 89)
    assert np.abs(Ri - Re)[inside].max() < 0.01 and np.abs(Ci - Ce)[inside].max() < 0.01


def test_fast_geocoder_matches_gdal_reference(rslc_geo_file, tmp_path):
    """New inverse-mapping geocoder vs the GDAL geolocation-array reference implementation."""
    from uavsar_seaice.geolocation import _geocode_gdal_geoloc
    rng = np.random.default_rng(1)
    from scipy.ndimage import gaussian_filter
    _slant(tmp_path / "v.tif", gaussian_filter(rng.random((300, 90)), 2))
    a = geocode_rslc_products({"v": str(tmp_path / "v.tif")}, rslc_geo_file, tmp_path / "fast", "auto", RES,
                              show_progress=False)["v"]
    b = _geocode_gdal_geoloc({"v": str(tmp_path / "v.tif")}, rslc_geo_file, tmp_path / "gdal", "auto", RES,
                             show_progress=False)["v"]
    with rasterio.open(a) as A, rasterio.open(b) as B:
        win = rasterio.windows.from_bounds(*A.bounds, transform=B.transform).round_offsets().round_lengths()
        bb = B.read(1, window=win, boundless=True, fill_value=np.nan); aa = A.read(1)
    both = np.isfinite(aa) & np.isfinite(bb)
    assert both.sum() > 0.9 * np.isfinite(aa).sum()
    d = np.abs(aa[both] - bb[both])
    assert np.median(d) < 1e-3 and np.percentile(d, 99) < 0.02
