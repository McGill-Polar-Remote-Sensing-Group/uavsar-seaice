"""End-to-end tests on small synthetic RSLC and Level-2 products."""

import json
import warnings

import numpy as np
import pytest
import rasterio
from rasterio.errors import NotGeoreferencedWarning

from uavsar_seaice import (
    copy_georef, inspect_rslc, polarization_ratios, process_l2_backscatter, process_rslc, warp,
)
from uavsar_seaice.cli import main as cli_main


def read(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as d:
            return d.read(1)


def test_inspect(rslc_file):
    rec = inspect_rslc([rslc_file])[0]
    assert rec["ok"] and rec["band"] == "L" and rec["shapes_match"] and rec["has_sigma0_lut"]


def test_process_rslc_products_and_ranges(rslc_file, tmp_path):
    out = process_rslc(rslc_file, tmp_path / "out", block_rows=64, show_progress=False, reference=None,
                       products=("SPAN_dB", "H", "A", "alpha", "Ps_dB", "Pd_dB", "Pv_dB",
                                 "fs", "fd", "fv", "rho", "phase_HHVV_deg"))
    H, A, al, rho = (read(out[k]) for k in ("H", "A", "alpha", "rho"))
    assert H.shape == (300, 90)
    # margins outside validSamples are NaN, interior is complete (no missing stripe rows)
    assert np.isnan(H[:, 0]).all() and np.isfinite(H[:, 10:80]).all()
    for arr, lo, hi in ((H, 0, 1), (A, 0, 1), (al, 0, 90), (rho, 0, 1)):
        v = arr[np.isfinite(arr)]
        assert v.min() >= lo - 1e-6 and v.max() <= hi + 1e-6
    # class contrasts follow the synthetic design: smooth/correlated -> high rho, low H
    assert np.nanmean(rho[:, 10:25]) > np.nanmean(rho[:, 65:80]) + 0.3
    assert np.nanmean(H[:, 10:25]) < np.nanmean(H[:, 65:80])
    # fractions sum to 1 where not clipped
    fsum = read(out["fs"]) + read(out["fd"]) + read(out["fv"])
    assert np.nanmedian(np.abs(fsum - 1)) < 1e-5


def test_process_rslc_independent_of_block_size(rslc_file, tmp_path):
    a = process_rslc(rslc_file, tmp_path / "a", products=("alpha", "SPAN_dB"), block_rows=37,
                     reference=None, show_progress=False)
    b = process_rslc(rslc_file, tmp_path / "b", products=("alpha", "SPAN_dB"), block_rows=300,
                     reference=None, show_progress=False)
    for k in a:
        assert np.allclose(read(a[k]), read(b[k]), equal_nan=True, atol=1e-5)


def test_rslc_calibration_uses_db_lut(rslc_file, tmp_path):
    k42 = process_rslc(rslc_file, tmp_path / "k", products=("SPAN_dB",), reference=None, show_progress=False)
    k0 = process_rslc(rslc_file, tmp_path / "z", products=("SPAN_dB",), k_db=0.0, reference=None,
                      show_progress=False)
    d = read(k0["SPAN_dB"]) - read(k42["SPAN_dB"])
    assert np.nanmedian(d) == pytest.approx(42.0, abs=1e-3)   # not 10*log10(42) = 16.2


def test_l2_backscatter_flattens_incidence_trend(l2_scene, tmp_path):
    out = process_l2_backscatter(l2_scene["dn"], l2_scene["inc"], l2_scene["meta"], tmp_path / "bs",
                                 season="winter", block_rows=37, crs=None, show_progress=False)
    hh = read(out["LHH"])
    assert np.isnan(hh[:, :3]).all()                       # DN fill -> NaN
    near, far = np.nanmean(hh[:, 5:40]), np.nanmean(hh[:, 120:155])
    assert abs(far - near) < 0.3                           # trend removed (raw trend is ~5 dB)
    assert np.nanmean(hh[:, 5:155]) == pytest.approx(l2_scene["true_db"]["HH"], abs=0.5)
    with rasterio.open(out["LHH"]) as d:
        assert d.crs.to_epsg() == 32604                    # georeferencing kept


def test_l2_blockwise_equals_single_block(l2_scene, tmp_path):
    a = process_l2_backscatter(l2_scene["dn"], l2_scene["inc"], l2_scene["meta"], tmp_path / "a",
                               season="winter", block_rows=23, crs=None, show_progress=False)
    b = process_l2_backscatter(l2_scene["dn"], l2_scene["inc"], l2_scene["meta"], tmp_path / "b",
                               season="winter", block_rows=1000, crs=None, show_progress=False)
    for k in a:
        assert np.allclose(read(a[k]), read(b[k]), equal_nan=True, atol=1e-4)


def test_ratios(l2_scene, tmp_path):
    bs = process_l2_backscatter(l2_scene["dn"], l2_scene["inc"], l2_scene["meta"], tmp_path / "bs",
                                season="winter", speckle_filter=False, crs=None, show_progress=False)
    r = polarization_ratios(bs["LHH"], bs["LVV"], bs["LHV"], tmp_path / "r", prefix="L_")
    co = read(r["co_pol_ratio_dB"])
    assert np.allclose(co, read(bs["LVV"]) - read(bs["LHH"]), equal_nan=True, atol=1e-5)


def test_copy_georef_and_warp(rslc_file, gcp_reference, tmp_path):
    out = process_rslc(rslc_file, tmp_path / "o", products=("H",), reference=None, show_progress=False)
    assert copy_georef(out["H"], gcp_reference) == "gcps"
    dst = warp(out["H"], tmp_path / "H_utm.tif", "EPSG:32607", resolution=5.0)
    with rasterio.open(dst) as d:
        assert d.crs.to_epsg() == 32607 and d.res == (5.0, 5.0)
        assert np.isfinite(d.read(1)).any()


def test_cli(rslc_file, l2_scene, tmp_path, capsys):
    assert cli_main(["inspect", str(rslc_file)]) == 0
    capsys.readouterr()
    assert cli_main(["polsar", str(rslc_file), "-o", str(tmp_path / "c"), "--products", "H", "rho",
                     "--reference", "none"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert set(res) == {"H", "rho"}
    dn = [f"{k}={v}" for k, v in l2_scene["dn"].items()]
    assert cli_main(["backscatter", "--dn", *dn, "--incidence", l2_scene["inc"],
                     "--band-meta", l2_scene["meta"], "-o", str(tmp_path / "bs"), "--season", "winter",
                     "--res", "10"]) == 0
