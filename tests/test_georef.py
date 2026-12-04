"""Georeferencing: reference discovery, UTM choice, grid alignment, phase resampling, scenes."""

import json
import warnings

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from uavsar_seaice import (
    copy_georef, find_scene_files, process_l2_backscatter, process_rslc, process_scene, utm_crs, warp,
)
from uavsar_seaice.cli import main as cli_main

RES = 10.0


def aligned(path, res=RES):
    with rasterio.open(path) as d:
        t = d.transform
        return (abs(t.a - res) < 1e-9 and abs(t.e + res) < 1e-9
                and abs(t.c / res - round(t.c / res)) < 1e-6 and abs(t.f / res - round(t.f / res)) < 1e-6)


def test_utm_zone_choice():
    assert utm_crs(-158.8, 73.5).to_epsg() == 32604     # summer scene centre (zone 4)
    assert utm_crs(-138.2, 75.2).to_epsg() == 32607     # winter scene centre (zone 7, as in the paper)
    assert utm_crs(-138.0, -70.0).to_epsg() == 32708


def test_scene_file_discovery(scene_dir):
    f = find_scene_files(scene_dir)
    assert f["band"] == "L"
    assert f["rslc"].endswith("LEVEL1_RSLC_V1.3.B.h5")
    assert f["reference"].endswith("LEVEL1_HH_V1.3.B.tif")
    assert set(f["dn"]) == {"LHH", "LHV", "LVV"} and all(p.endswith(".tif") for p in f["dn"].values())
    assert f["incidence"].endswith("LEVEL2_INC_MAP_V1.3.B.tif")
    assert "HDF5" not in f["band_meta"]


def test_rslc_georeferenced_by_default(scene_dir, tmp_path):
    h5 = find_scene_files(scene_dir)["rslc"]
    out = process_rslc(h5, tmp_path / "o", products=("H", "rho", "phase_HHVV_deg"),
                       resolution=RES, show_progress=False)
    for p in out.values():
        with rasterio.open(p) as d:
            assert d.crs.to_epsg() == 32604
            a = d.read(1)
        assert np.isfinite(a).mean() > 0.3
        assert aligned(p)
    assert not (tmp_path / "o" / "slant_range").exists()


def test_phase_uses_nearest_neighbour(scene_dir, tmp_path):
    h5 = find_scene_files(scene_dir)["rslc"]
    out = process_rslc(h5, tmp_path / "o", products=("phase_HHVV_deg",), resolution=RES,
                       keep_slant_range=True, show_progress=False)
    with rasterio.open(out["phase_HHVV_deg"]) as d:
        warped = d.read(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(tmp_path / "o" / "slant_range" / "L_phase_HHVV_deg.tif") as d:
            slant = d.read(1)
    w = np.unique(warped[np.isfinite(warped)])
    assert np.isin(w, np.unique(slant[np.isfinite(slant)])).all()   # no interpolated values


def test_bilinear_would_break_phase_wrap(tmp_path):
    a = np.where(np.indices((40, 40)).sum(0) % 2 == 0, 179.0, -179.0).astype(np.float32)
    p = tmp_path / "ph.tif"
    with rasterio.open(p, "w", driver="GTiff", width=40, height=40, count=1, dtype="float32",
                       crs="EPSG:32604", transform=from_origin(500000, 8000000, 2, 2)) as d:
        d.write(a, 1)
    near = warp(p, tmp_path / "n.tif", 32604, 3.0, "nearest", overviews=False)
    bil = warp(p, tmp_path / "b.tif", 32604, 3.0, "bilinear", overviews=False)
    with rasterio.open(near) as n, rasterio.open(bil) as b:
        assert np.nanmin(np.abs(n.read(1))) == pytest.approx(179.0)
        assert np.nanmin(np.abs(b.read(1))) < 90     # averaging across the wrap -> wrong


def test_l2_warped_to_scene_crs(l2_scene, tmp_path):
    out = process_l2_backscatter(l2_scene["dn"], l2_scene["inc"], l2_scene["meta"], tmp_path / "bs",
                                 season="winter", resolution=RES, show_progress=False)
    for p in out.values():
        with rasterio.open(p) as d:
            assert d.crs.to_epsg() == 32604
        assert aligned(p)
    assert not (tmp_path / "bs" / "native").exists()


def test_process_scene_everything_on_one_grid(scene_dir, tmp_path):
    out = process_scene(scene_dir, tmp_path / "scene", season="winter", resolution=RES,
                        show_progress=False)
    for k in ("H", "alpha", "rho", "phase_HHVV_deg", "SPAN_dB", "Ps_dB",
              "HH", "HV", "VV", "co_pol_ratio", "cross_pol_ratio"):
        assert k in out, k
    crs = set()
    for p in out.values():
        with rasterio.open(p) as d:
            crs.add(d.crs.to_epsg())
        assert aligned(p), p
    assert crs == {32604}


def test_explicit_epsg_like_the_paper(scene_dir, tmp_path):
    out = process_scene(scene_dir, tmp_path / "s", season="winter", crs=32607, resolution=RES,
                        products=("H",), show_progress=False)
    for p in out.values():
        with rasterio.open(p) as d:
            assert d.crs.to_epsg() == 32607


def test_copy_georef_refuses_other_grid(scene_dir, l2_scene):
    ref = find_scene_files(scene_dir)["reference"]
    with pytest.raises(ValueError, match="same grid"):
        copy_georef(l2_scene["inc"], ref)


def test_cli_scene(scene_dir, tmp_path, capsys):
    assert cli_main(["scene", str(scene_dir), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["band"] == "L"
    assert cli_main(["scene", str(scene_dir), "-o", str(tmp_path / "c"), "--season", "winter",
                     "--res", "20", "--products", "H", "rho"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert set(res) == {"H", "rho"}
    assert cli_main(["scene", "--list-products"]) == 0
    assert "co_pol_ratio" in capsys.readouterr().out


@pytest.mark.parametrize("method", ["polynomial", "tps"])
def test_georeferencing_puts_pixels_in_the_right_place(scene_dir, tmp_path, method):
    """Encode each slant-range pixel's true lat/lon as its value, warp, and check positions."""
    from rasterio.warp import transform as tc
    ref = find_scene_files(scene_dir)["reference"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(ref) as r:
            rows, cols = r.height, r.width
    i, j = np.mgrid[0:rows, 0:cols] + 0.5
    lat = 73.60 - 0.10 * i / rows
    lon = -158.90 + 0.10 * j / cols + 0.002 * (i / rows) ** 2
    errs = []
    for name, val in (("lat", lat), ("lon", lon)):
        p = tmp_path / f"{name}.tif"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with rasterio.open(p, "w", driver="GTiff", width=cols, height=rows, count=1, dtype="float64") as d:
                d.write(val, 1)
        copy_georef(p, ref)
        out = warp(p, tmp_path / f"{name}_utm.tif", "auto", RES, gcp_method=method, overviews=False)
        with rasterio.open(out) as d:
            a = d.read(1); t = d.transform; crs = d.crs
        rr, cc = np.nonzero(np.isfinite(a))
        rr, cc = rr[::50], cc[::50]
        xs, ys = rasterio.transform.xy(t, rr, cc)
        lon_c, lat_c = tc(crs, "EPSG:4326", xs, ys)
        truth = np.array(lat_c if name == "lat" else lon_c)
        scale = 111_320.0 if name == "lat" else 111_320.0 * np.cos(np.deg2rad(73.55))
        errs.append(np.abs(a[rr, cc] - truth) * scale)
    # position error in metres must stay below one output pixel
    assert max(np.percentile(e, 95) for e in errs) < RES


def test_choose_products_backscatter_and_span(scene_dir, tmp_path):
    out = process_scene(scene_dir, tmp_path / "o", products=["backscatter", "span"], season="winter",
                        resolution=RES, show_progress=False)
    assert list(out) == ["HH", "HV", "VV", "SPAN_dB"]
    written = sorted(p.name for p in (tmp_path / "o").glob("*.tif"))
    assert written == ["LHH_sigma0_dB.tif", "LHV_sigma0_dB.tif", "LVV_sigma0_dB.tif", "L_SPAN_dB.tif"]


def test_backscatter_only_never_opens_rslc(scene_dir, tmp_path, monkeypatch):
    import uavsar_seaice.pipelines as pl
    monkeypatch.setattr(pl, "process_rslc", lambda *a, **k: (_ for _ in ()).throw(AssertionError("RSLC read")))
    out = process_scene(scene_dir, tmp_path / "o", products=["HV"], resolution=RES, show_progress=False)
    assert list(out) == ["HV"]        # HV needs no season (not normalized)


def test_ratio_only_cleans_up_inputs(scene_dir, tmp_path):
    out = process_scene(scene_dir, tmp_path / "o", products=["copol"], season="winter",
                        resolution=RES, show_progress=False)
    assert list(out) == ["co_pol_ratio"]
    assert sorted(p.name for p in (tmp_path / "o").glob("*.tif")) == ["L_co_pol_ratio_dB.tif"]


def test_cloude_group_and_aliases():
    from uavsar_seaice import resolve_products
    assert resolve_products(["cloude"]) == ["H", "A", "alpha"]
    assert resolve_products(["Entropy", "SPAN", "phase", "hh"]) == ["H", "SPAN_dB", "phase_HHVV_deg", "HH"]
    assert len(resolve_products(["all"])) == 14
    with pytest.raises(ValueError, match="Unknown product"):
        resolve_products(["sigma_nought"])


def test_missing_inputs_are_reported_before_processing(scene_dir, tmp_path):
    with pytest.raises(ValueError, match="season"):
        process_scene(scene_dir, tmp_path / "o", products=["HH"], show_progress=False)


def test_unfiltered_and_custom_settings(scene_dir, tmp_path):
    a = process_scene(scene_dir, tmp_path / "a", products=["HH"], season="winter", resolution=RES,
                      speckle_filter=False, show_progress=False)
    b = process_scene(scene_dir, tmp_path / "b", products=["HH"], season="winter", resolution=RES,
                      show_progress=False)
    with rasterio.open(a["HH"]) as da, rasterio.open(b["HH"]) as db:
        assert np.nanstd(da.read(1)) > np.nanstd(db.read(1))     # filter reduces speckle


def test_power_products_are_interpolated_in_linear_units(scene_dir, tmp_path):
    """Warped SPAN_dB must equal 10*log10(warp of linear SPAN), not the warp of dB values."""
    from uavsar_seaice.georef import linear_to_db_inplace
    h5 = find_scene_files(scene_dir)["rslc"]
    out = process_rslc(h5, tmp_path / "o", products=("SPAN_dB",), resolution=RES,
                       keep_slant_range=True, show_progress=False)
    slant_db = tmp_path / "o" / "slant_range" / "L_SPAN_dB.tif"
    # rebuild: linear from the kept (dB) slant product, warp, convert
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(slant_db) as d:
            prof, arr, gcps = d.profile, d.read(1), d.gcps
        lin = tmp_path / "lin.tif"
        with rasterio.open(lin, "w", **prof) as d:
            d.write((10 ** (arr / 10)).astype("float32"), 1)
            d.gcps = gcps
    ref = warp(lin, tmp_path / "ref.tif", "auto", RES, overviews=False)
    linear_to_db_inplace(ref)
    with rasterio.open(out["SPAN_dB"]) as a, rasterio.open(ref) as b:
        x, y = a.read(1), b.read(1)
        assert a.overviews(1)                        # overviews rebuilt after the dB conversion
    ok = np.isfinite(x) & np.isfinite(y)
    assert np.allclose(x[ok], y[ok], atol=1e-3)
