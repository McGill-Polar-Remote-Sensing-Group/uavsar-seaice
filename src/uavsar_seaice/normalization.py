"""Incidence-angle normalization (Eq. 2 of Mahboob et al., 2026).

    sigma0_norm_dB = sigma0_dB - theta_d * (theta_i - theta_ref)

``theta_d`` is the empirical backscatter-vs-incidence slope in dB/deg. Sea-ice
backscatter falls with incidence angle, so ``theta_d`` is **negative**, and the
correction raises far-range (theta_i > theta_ref) and lowers near-range values.
Slopes are signed; a positive slope triggers a warning, because with the minus sign in
the formula it would double the across-swath gradient instead of removing it.
"""

from __future__ import annotations

import warnings
from typing import Dict

import numpy as np

#: Band- and season-specific slopes (dB/deg) used in Mahboob et al. (2026).
#: winter: Mahmud et al. (2018), ref. [41] in the paper.
#: summer: ref. [43] in the paper.
INCIDENCE_SLOPES: Dict[str, Dict[str, float]] = {
    "winter": {"L": -0.255, "S": -0.190},
    "summer": {"L": -0.1675, "S": -0.215},
}

DEFAULT_THETA_REF = 35.0


def incidence_slope(season: str, band: str) -> float:
    """Look up the published slope (dB/deg) for ``season`` ('winter'/'summer') and band."""
    s = season.lower().strip()
    if s not in INCIDENCE_SLOPES:
        raise ValueError(f"season must be one of {sorted(INCIDENCE_SLOPES)}, got {season!r}")
    b = band.upper()[0]
    if b not in INCIDENCE_SLOPES[s]:
        raise ValueError(f"band must be 'L' or 'S', got {band!r}")
    return INCIDENCE_SLOPES[s][b]


def _check_slope(slope: float) -> None:
    if slope > 0:
        warnings.warn(
            f"Incidence slope {slope:+.4f} dB/deg is positive. Sea-ice backscatter normally "
            "decreases with incidence angle (negative slope); a positive value will amplify "
            "the across-swath gradient rather than remove it.",
            stacklevel=3,
        )


def normalize_incidence_db(
    sigma0_db: np.ndarray,
    incidence_deg: np.ndarray,
    slope_db_per_deg: float,
    theta_ref: float = DEFAULT_THETA_REF,
) -> np.ndarray:
    """Apply Eq. (2) in dB. NaN propagates from either input."""
    _check_slope(slope_db_per_deg)
    s = np.asarray(sigma0_db, dtype=np.float64)
    inc = np.asarray(incidence_deg, dtype=np.float64)
    return s - float(slope_db_per_deg) * (inc - float(theta_ref))


def normalize_incidence_linear(
    sigma0_lin: np.ndarray,
    incidence_deg: np.ndarray,
    slope_db_per_deg: float,
    theta_ref: float = DEFAULT_THETA_REF,
) -> np.ndarray:
    """Apply Eq. (2) to linear power: ``sigma0 * 10**(-theta_d (theta_i - theta_ref) / 10)``."""
    _check_slope(slope_db_per_deg)
    s = np.asarray(sigma0_lin, dtype=np.float64)
    inc = np.asarray(incidence_deg, dtype=np.float64)
    return s * 10.0 ** (-float(slope_db_per_deg) * (inc - float(theta_ref)) / 10.0)
