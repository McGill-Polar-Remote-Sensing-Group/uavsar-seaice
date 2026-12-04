"""Polarimetric parameters from multilooked covariance / coherency matrices.

All functions take *already multilooked* second-order terms (see
:func:`covariance_terms`), so they can run block by block on large scenes.

Conventions (monostatic, S_HV = S_VH):

* lexicographic  C3 = < [HH, sqrt2 HV, VV] [...]^H >
* Pauli          k = (1/sqrt2) [HH+VV, HH-VV, 2 HV],  T3 = < k k^H >
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .filters import box_mean_masked, box_mean_masked_complex

_SQRT2 = np.sqrt(2.0)


# --------------------------------------------------------------------------- terms
def covariance_terms(
    shh: np.ndarray,
    shv: np.ndarray,
    svv: np.ndarray,
    window: int,
    mask: Optional[np.ndarray] = None,
    scale: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Multilooked second-order terms from single-look complex HH, HV, VV.

    Returns a dict with real ``hh2 = <|HH|^2>``, ``hv2 = <|HV|^2>``, ``vv2 = <|VV|^2>``
    and complex ``hhvv = <HH VV*>``, ``hhhv = <HH HV*>``, ``hvvv = <HV VV*>``.
    ``scale`` multiplies every power (use :func:`rslc_power_scale` to calibrate).
    """
    if mask is None:
        mask = np.isfinite(shh) & np.isfinite(shv) & np.isfinite(svv)
    s = float(scale)
    return {
        "hh2": s * box_mean_masked(np.abs(shh) ** 2, mask, window),
        "hv2": s * box_mean_masked(np.abs(shv) ** 2, mask, window),
        "vv2": s * box_mean_masked(np.abs(svv) ** 2, mask, window),
        "hhvv": s * box_mean_masked_complex(shh * np.conj(svv), mask, window),
        "hhhv": s * box_mean_masked_complex(shh * np.conj(shv), mask, window),
        "hvvv": s * box_mean_masked_complex(shv * np.conj(svv), mask, window),
    }


def coherency_from_covariance(c: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Pauli coherency elements T11..T33 (and T12, T13, T23) from :func:`covariance_terms`."""
    hh2, hv2, vv2 = c["hh2"], c["hv2"], c["vv2"]
    hhvv, hhhv, hvvv = c["hhvv"], c["hhhv"], c["hvvv"]
    return {
        "T11": 0.5 * (hh2 + vv2 + 2.0 * hhvv.real),
        "T22": 0.5 * (hh2 + vv2 - 2.0 * hhvv.real),
        "T33": 2.0 * hv2,
        "T12": 0.5 * (hh2 - vv2) - 1j * hhvv.imag,
        "T13": hhhv + np.conj(hvvv),
        "T23": hhhv - np.conj(hvvv),
    }


def span(c: Dict[str, np.ndarray]) -> np.ndarray:
    """Total power |HH|^2 + 2|HV|^2 + |VV|^2 (Eq. 4)."""
    return c["hh2"] + 2.0 * c["hv2"] + c["vv2"]


# ------------------------------------------------------------------ Cloude-Pottier
def cloude_pottier(t: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Entropy H, anisotropy A and mean alpha angle (degrees), Eqs. (11)-(15).

    alpha_i = arccos(|u_{1,i}|), the first (Pauli surface) component of eigenvector i,
    and alpha_bar = sum_i p_i alpha_i.
    """
    shape = t["T11"].shape
    n = t["T11"].size
    tm = np.zeros((n, 3, 3), dtype=np.complex128)
    tm[:, 0, 0] = t["T11"].ravel()
    tm[:, 1, 1] = t["T22"].ravel()
    tm[:, 2, 2] = t["T33"].ravel()
    tm[:, 0, 1] = t["T12"].ravel()
    tm[:, 0, 2] = t["T13"].ravel()
    tm[:, 1, 2] = t["T23"].ravel()
    tm[:, 1, 0] = np.conj(tm[:, 0, 1])
    tm[:, 2, 0] = np.conj(tm[:, 0, 2])
    tm[:, 2, 1] = np.conj(tm[:, 1, 2])

    trace = (tm[:, 0, 0] + tm[:, 1, 1] + tm[:, 2, 2]).real
    valid = np.isfinite(tm.reshape(n, -1)).all(axis=1) & (trace > 0)

    H = np.full(n, np.nan)
    A = np.full(n, np.nan)
    alpha = np.full(n, np.nan)
    if valid.any():
        w, v = np.linalg.eigh(tm[valid])            # ascending eigenvalues, eigenvectors in columns
        w = np.clip(w[:, ::-1], 0.0, None)          # descending
        v = v[:, :, ::-1]
        p = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
        with np.errstate(divide="ignore", invalid="ignore"):
            plogp = np.where(p > 0, p * np.log(p), 0.0)
        H[valid] = -plogp.sum(axis=1) / np.log(3.0)
        den = w[:, 1] + w[:, 2]
        A[valid] = np.divide(w[:, 1] - w[:, 2], den, out=np.zeros_like(den), where=den > 0)
        alpha_i = np.arccos(np.clip(np.abs(v[:, 0, :]), 0.0, 1.0))   # first component of each eigenvector
        alpha[valid] = np.degrees((p * alpha_i).sum(axis=1))
    return {"H": H.reshape(shape), "A": A.reshape(shape), "alpha": alpha.reshape(shape)}


# ------------------------------------------------------------------ Freeman-Durden
def freeman_durden(c: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Three-component Freeman-Durden (1998) decomposition.

    Model (reflection symmetry):
        <|HH|^2> = fs |beta|^2 + fd |alpha|^2 + fv
        <|VV|^2> = fs + fd + fv
        <HH VV*> = fs beta + fd alpha + fv/3
        <|HV|^2> = fv / 3
    with alpha = -1 if Re<HH VV*> - fv/3 >= 0 (surface dominant) else beta = 1.

    Returns ``Ps = fs(1+|beta|^2)``, ``Pd = fd(1+|alpha|^2)``, ``Pv = 8 fv / 3``
    (linear power, same units as the input) so that ``Ps + Pd + Pv = SPAN``, plus a
    boolean ``clipped`` map where the inversion gave a negative component. On clipped
    pixels, negative powers are set to 0 and, if the volume term alone exceeds what
    the co-pol channels allow, all power is assigned to ``Pv``.
    """
    hh2, hv2, vv2, hhvv = c["hh2"], c["hv2"], c["vv2"], c["hhvv"]
    fv = 3.0 * hv2
    a = hh2 - fv                    # <|HH|^2> after volume removal
    b = vv2 - fv                    # <|VV|^2> after volume removal
    cc = hhvv - fv / 3.0            # <HH VV*> after volume removal
    total = span(c)

    finite = np.isfinite(a) & np.isfinite(b) & np.isfinite(cc)
    ps = np.full(a.shape, np.nan)
    pd = np.full(a.shape, np.nan)
    pv = np.full(a.shape, np.nan)
    clipped = np.zeros(a.shape, dtype=bool)

    surf = finite & (cc.real >= 0)
    dbl = finite & (cc.real < 0)
    det = a * b - np.abs(cc) ** 2

    with np.errstate(divide="ignore", invalid="ignore"):
        # surface dominant: alpha = -1
        fd_s = det / (a + b + 2.0 * cc.real)
        fs_s = b - fd_s
        beta = (cc + fd_s) / fs_s
        ps_s = fs_s * (1.0 + np.abs(beta) ** 2)
        pd_s = 2.0 * fd_s
        # double-bounce dominant: beta = 1
        fs_d = det / (a + b - 2.0 * cc.real)
        fd_d = b - fs_d
        alph = (cc - fs_d) / fd_d
        ps_d = 2.0 * fs_d
        pd_d = fd_d * (1.0 + np.abs(alph) ** 2)

    ps[surf], pd[surf] = ps_s[surf], pd_s[surf]
    ps[dbl], pd[dbl] = ps_d[dbl], pd_d[dbl]
    pv[finite] = (8.0 / 3.0) * fv[finite]

    # degenerate / negative solutions
    vol_over = finite & ((a <= 0) | (b <= 0))
    bad = finite & ~vol_over & ~(np.isfinite(ps) & np.isfinite(pd))
    neg = finite & ~vol_over & ((ps < 0) | (pd < 0))
    clipped |= vol_over | bad | neg

    ps[vol_over] = 0.0
    pd[vol_over] = 0.0
    pv[vol_over] = total[vol_over]

    ps[bad] = 0.0
    pd[bad] = 0.0
    ps = np.where(neg & (ps < 0), 0.0, ps)
    pd = np.where(neg & (pd < 0), 0.0, pd)
    return {"Ps": ps, "Pd": pd, "Pv": pv, "clipped": clipped}


# ----------------------------------------------------------------- co-pol products
def copol_correlation(c: Dict[str, np.ndarray]) -> np.ndarray:
    """|rho_HHVV| = |<HH VV*>| / sqrt(<|HH|^2><|VV|^2>), in [0, 1] (Eq. 5)."""
    den = np.sqrt(c["hh2"] * c["vv2"])
    out = np.full(den.shape, np.nan)
    ok = np.isfinite(den) & (den > 0)
    out[ok] = np.clip(np.abs(c["hhvv"][ok]) / den[ok], 0.0, 1.0)
    return out


def copol_phase_deg(c: Dict[str, np.ndarray]) -> np.ndarray:
    """HH-VV phase difference arg<HH VV*> in degrees, [-180, 180]."""
    z = c["hhvv"]
    out = np.full(z.shape, np.nan)
    ok = np.isfinite(z)
    out[ok] = np.degrees(np.angle(z[ok]))
    return out
