"""Radiometric calibration (Eq. 1 of Mahboob et al., 2026).

Level-2 MLGRD GeoTIFFs store digital numbers (DN). sigma0 is

    sigma0 = max(DN^2 - N, eps) * sin(theta_i) / K          (linear)
    sigma0_dB = 10 log10(DN^2 - N) + 10 log10(sin theta_i) - K_dB

with N the image noise bias and K the calibration constant from BAND_META.
The product description warns that ``DN^2 - N`` can be negative; such pixels lie at
or below the noise floor and are returned as NaN rather than clamped to a tiny value.
"""

from __future__ import annotations

import numpy as np


def sigma0_from_dn(
    dn: np.ndarray,
    incidence_deg: np.ndarray,
    noise_bias: float,
    k_db: float,
    *,
    db: bool = False,
) -> np.ndarray:
    """Calibrate Level-2 DN to sigma0 with Eq. (1).

    Parameters
    ----------
    dn : DN array (any real dtype).
    incidence_deg : local incidence angle (degrees), same shape as ``dn``.
    noise_bias : N from BAND_META (``Image_Noise_Bias_<band>_<pol>``).
    k_db : K from BAND_META (``Calibration_Constant_<band>_<pol>``), in dB.
    db : return dB instead of linear power.

    Returns
    -------
    sigma0 as float64. NaN where DN is non-finite or zero, DN^2 <= N,
    or the incidence angle is outside (0, 90) degrees (fill values).
    """
    dn = np.asarray(dn, dtype=np.float64)
    inc = np.asarray(incidence_deg, dtype=np.float64)
    power = dn * dn - float(noise_bias)
    valid = np.isfinite(power) & (power > 0) & (dn != 0) & np.isfinite(inc) & (inc > 0) & (inc < 90)
    out = np.full(dn.shape, np.nan, dtype=np.float64)
    lin = power[valid] * np.sin(np.deg2rad(inc[valid])) * 10.0 ** (-float(k_db) / 10.0)
    out[valid] = 10.0 * np.log10(lin) if db else lin
    return out


def rslc_power_scale(k_db: float) -> float:
    """Factor that converts RSLC ``|S|^2`` to calibrated power: ``10**(-K_dB/10)``.

    The LS-ASAR RSLC look-up table ``metadata/calibrationInformation/geometry/sigma0``
    stores K in **dB** (42 dB for every L- and S-band scene checked). Applying it as a
    linear factor offsets SPAN and the Freeman-Durden powers by
    ``42 - 10*log10(42) = 25.77 dB``.

    No sin(theta) or noise term is applied to the SLC, so SLC-derived SPAN sits a few
    dB above the sum of calibrated MLGRD channels (about +3.6 dB at L-band and +4.5 dB
    at S-band in Mahboob et al., 2026). The offset is near-constant within a band and
    cancels in H, A, alpha, rho, the HH-VV phase and the Freeman-Durden fractions.
    """
    return 10.0 ** (-float(k_db) / 10.0)
