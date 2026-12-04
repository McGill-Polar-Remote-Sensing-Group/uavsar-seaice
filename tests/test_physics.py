"""Unit tests against analytic targets and textbook formulas."""

from pathlib import Path

import numpy as np
import pytest

from uavsar_seaice import (
    box_mean_masked, cloude_pottier, coherency_from_covariance, copol_correlation,
    copol_phase_deg, freeman_durden, incidence_slope, lee_sigma_filter,
    normalize_incidence_db, normalize_incidence_linear, read_band_meta, sigma0_from_dn, span,
)
from uavsar_seaice.filters import lee_sigma_halo
from uavsar_seaice.io import row_blocks

DATA = Path(__file__).parent / "data"


def C(hh2, hv2, vv2, hhvv, hhhv=0j, hvvv=0j):
    a = lambda v: np.atleast_1d(np.asarray(v))
    return {"hh2": a(hh2).astype(float), "hv2": a(hv2).astype(float), "vv2": a(vv2).astype(float),
            "hhvv": a(hhvv).astype(complex), "hhhv": a(hhhv).astype(complex), "hvvv": a(hvvv).astype(complex)}


def textbook_alpha(T):
    w, V = np.linalg.eigh(T)
    o = np.argsort(w)[::-1]
    w, V = np.clip(w[o], 0, None), V[:, o]
    p = w / w.sum()
    return np.degrees((p * np.arccos(np.clip(np.abs(V[0, :]), 0, 1))).sum())


# ---------------------------------------------------------------- box filter
def test_box_mean_is_centred_and_same_shape():
    x = np.zeros((9, 9)); x[4, 4] = 9.0
    out = box_mean_masked(x, np.ones_like(x, bool), 3)
    assert out.shape == x.shape
    nz = np.argwhere(out > 0)
    assert nz.min(0).tolist() == [3, 3] and nz.max(0).tolist() == [5, 5]
    assert out[4, 4] == pytest.approx(1.0)


def test_box_mean_ignores_masked_and_nan():
    x = np.full((5, 5), 2.0); x[2, 2] = np.nan
    m = np.ones_like(x, bool); m[0, :] = False; x[0, :] = 1000
    out = box_mean_masked(x, m, 3)
    assert np.allclose(out[1:], 2.0)


# ---------------------------------------------------------------- calibration
def test_sigma0_from_dn_eq1():
    dn, inc, N, K = np.array([100.0]), np.array([30.0]), 2.0, 42.0
    expect = 10 * np.log10(100**2 - 2) + 10 * np.log10(np.sin(np.deg2rad(30))) - 42
    assert sigma0_from_dn(dn, inc, N, K, db=True)[0] == pytest.approx(expect)


def test_sigma0_below_noise_and_fill_are_nan():
    out = sigma0_from_dn(np.array([1.0, 0.0, 50.0, 50.0]), np.array([30, 30, 0, 30.0]), 2.0, 42.0)
    assert np.isnan(out[:3]).all() and np.isfinite(out[3])


def test_band_meta_parse():
    m = read_band_meta(DATA / "summer_L2_BAND_META.txt")
    assert m.noise("L", "HH") == pytest.approx(2.554003)
    assert m.noise("S", "HV") == pytest.approx(19.643306)
    assert m.k_db("S", "VV") == pytest.approx(42.0)
    assert m.product_type == "L2-GEOREF"


# ---------------------------------------------------------------- normalization
def test_normalization_sign_raises_far_range():
    slope = incidence_slope("winter", "L")
    assert slope < 0
    out = normalize_incidence_db(np.array([-20.0, -20.0]), np.array([30.0, 50.0]), slope)
    assert out[1] > -20.0 > out[0]  # far range raised, near range lowered (paper, Eq. 2)


def test_normalization_removes_trend_and_linear_matches_db():
    inc = np.linspace(27, 53, 50)
    slope = -0.19
    sig_db = -18 + slope * (inc - 35)
    flat = normalize_incidence_db(sig_db, inc, slope)
    assert np.allclose(flat, -18)
    lin = normalize_incidence_linear(10 ** (sig_db / 10), inc, slope)
    assert np.allclose(10 * np.log10(lin), -18)


def test_positive_slope_warns():
    with pytest.warns(UserWarning, match="positive"):
        normalize_incidence_db(np.zeros(2), np.array([30.0, 40.0]), +0.255)


# ---------------------------------------------------------------- Cloude-Pottier
def _T_from_dict(t, i=0):
    return np.array([[t["T11"][i], t["T12"][i], t["T13"][i]],
                     [np.conj(t["T12"][i]), t["T22"][i], t["T23"][i]],
                     [np.conj(t["T13"][i]), np.conj(t["T23"][i]), t["T33"][i]]])


def test_alpha_matches_textbook_on_random_matrices():
    rng = np.random.default_rng(0)
    for _ in range(200):
        z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        T = z @ z.conj().T
        t = {"T11": np.array([T[0, 0].real]), "T22": np.array([T[1, 1].real]), "T33": np.array([T[2, 2].real]),
             "T12": np.array([T[0, 1]]), "T13": np.array([T[0, 2]]), "T23": np.array([T[1, 2]])}
        cp = cloude_pottier(t)
        assert cp["alpha"][0] == pytest.approx(textbook_alpha(T), abs=1e-6)
        w = np.sort(np.linalg.eigvalsh(T))[::-1]; p = w / w.sum()
        assert cp["H"][0] == pytest.approx(-(p * np.log(p)).sum() / np.log(3), abs=1e-9)
        assert cp["A"][0] == pytest.approx((w[1] - w[2]) / (w[1] + w[2]), abs=1e-9)


def test_alpha_with_crosspol_eigenvalue_second():
    # reflection-symmetric T with the cross-pol eigenvalue in second place
    c = C(hh2=1.0, hv2=0.2, vv2=0.3, hhvv=0.35)
    t = coherency_from_covariance(c)
    assert cloude_pottier(t)["alpha"][0] == pytest.approx(textbook_alpha(_T_from_dict(t)), abs=1e-9)


def test_canonical_targets():
    surf = cloude_pottier(coherency_from_covariance(C(1, 0, 1, 1)))         # sphere/plate
    dihed = cloude_pottier(coherency_from_covariance(C(1, 0, 1, -1)))       # dihedral
    rnd = cloude_pottier(coherency_from_covariance(C(1, 1 / 3, 1, 1 / 3)))  # random dipole cloud
    assert surf["H"][0] == pytest.approx(0, abs=1e-6) and surf["alpha"][0] == pytest.approx(0, abs=1e-6)
    assert dihed["alpha"][0] == pytest.approx(90, abs=1e-6)
    assert rnd["alpha"][0] == pytest.approx(45, abs=0.5)


def test_coherency_matches_direct_pauli():
    rng = np.random.default_rng(3)
    s = rng.normal(size=(3, 500)) + 1j * rng.normal(size=(3, 500))
    hh, hv, vv = s
    k = np.stack([hh + vv, hh - vv, 2 * hv]) / np.sqrt(2)
    Tdir = (k[:, None, :] * k[None, :, :].conj()).mean(-1)
    c = C(np.mean(abs(hh) ** 2), np.mean(abs(hv) ** 2), np.mean(abs(vv) ** 2),
          np.mean(hh * vv.conj()), np.mean(hh * hv.conj()), np.mean(hv * vv.conj()))
    assert np.allclose(_T_from_dict(coherency_from_covariance(c)), Tdir)


# ---------------------------------------------------------------- Freeman-Durden
def test_fd_pure_surface_double_volume():
    beta = 0.6
    s = freeman_durden(C(beta**2, 0, 1, beta))              # Bragg surface
    assert s["Ps"][0] == pytest.approx(1 + beta**2) and s["Pd"][0] == pytest.approx(0, abs=1e-12)
    d = freeman_durden(C(0.64, 0, 1, -0.8))                 # dihedral, alpha = -0.8
    assert d["Pd"][0] == pytest.approx(1.64) and d["Ps"][0] == pytest.approx(0, abs=1e-12)
    v = freeman_durden(C(1, 1 / 3, 1, 1 / 3))               # random volume
    assert v["Pv"][0] == pytest.approx(8 / 3) and v["Ps"][0] == pytest.approx(0, abs=1e-12)


def test_fd_conserves_span():
    rng = np.random.default_rng(1)
    n = 2000
    fs, fd, fv = rng.uniform(0.05, 1, (3, n))
    beta = rng.uniform(0, 0.9, n) * np.exp(1j * rng.uniform(-0.3, 0.3, n))
    alpha = -rng.uniform(0.2, 1.0, n) * np.exp(1j * rng.uniform(-0.3, 0.3, n))
    # each pixel is either surface-dominant (alpha=-1) or dihedral-dominant (beta=1)
    surf = rng.random(n) < 0.5
    alpha = np.where(surf, -1.0, alpha); beta = np.where(surf, beta, 1.0)
    c = C(fs * abs(beta) ** 2 + fd * abs(alpha) ** 2 + fv, fv / 3, fs + fd + fv,
          fs * beta + fd * alpha + fv / 3)
    out = freeman_durden(c)
    ok = ~out["clipped"]
    assert ok.mean() > 0.9
    assert np.allclose(out["Ps"][ok] + out["Pd"][ok] + out["Pv"][ok], span(c)[ok])
    assert np.allclose(out["Pv"], 8 * fv / 3)


# ---------------------------------------------------------------- rho / phase
def test_rho_and_phase():
    c = C(1, 0.1, 4, 2 * np.exp(1j * np.deg2rad(30)))
    assert copol_correlation(c)[0] == pytest.approx(1.0)
    assert copol_phase_deg(c)[0] == pytest.approx(30.0)
    assert copol_correlation(C(1, 0, 1, 0.25))[0] == pytest.approx(0.25)


# ---------------------------------------------------------------- speckle filter
def test_lee_filter_reduces_variance_and_keeps_mean():
    rng = np.random.default_rng(5)
    x = rng.exponential(1.0, size=(200, 200))
    y = lee_sigma_filter(x, 5, sigma_v=0.10)
    assert y.var() < x.var() and abs(y.mean() - x.mean()) < 0.02


def test_lee_filter_blockwise_equals_whole():
    rng = np.random.default_rng(6)
    x = rng.exponential(1.0, size=(97, 40)); x[10:13, 5:9] = np.nan
    whole = lee_sigma_filter(x, 5, 0.1)
    halo = lee_sigma_halo(5)
    pieces = np.empty_like(x)
    for r0, r1, h0, h1 in row_blocks(x.shape[0], 16, halo):
        pieces[r0:r1] = lee_sigma_filter(x[h0:h1], 5, 0.1)[r0 - h0:r1 - h0]
    assert np.allclose(pieces, whole, equal_nan=True)
