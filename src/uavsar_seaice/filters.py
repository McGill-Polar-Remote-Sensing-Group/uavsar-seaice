"""Mask-aware boxcar averaging and the adaptive speckle filter."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def _check_window(window: int) -> int:
    window = int(window)
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd integer, got {window}")
    return window


def _box_sum(a: np.ndarray, window: int) -> np.ndarray:
    """Sum over a centred ``window x window`` box; ``a`` is already padded by window//2."""
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.float64)
    np.cumsum(np.cumsum(a, axis=0, dtype=np.float64), axis=1, out=s[1:, 1:])
    w = window
    return s[w:, w:] - s[:-w, w:] - s[w:, :-w] + s[:-w, :-w]


def box_mean_masked(x: np.ndarray, mask: np.ndarray, window: int) -> np.ndarray:
    """Centred boxcar mean of ``x`` over pixels where ``mask`` is True.

    Output has the same shape as ``x``; NaN where the window holds no valid pixel.
    Works for real arrays only. For complex data, call on ``.real`` and ``.imag``.
    The output is centred (not shifted) and covers every row and column.
    """
    window = _check_window(window)
    x = np.asarray(x)
    if np.iscomplexobj(x):
        raise TypeError("box_mean_masked expects real input; filter .real and .imag separately")
    mask = np.asarray(mask, dtype=bool) & np.isfinite(x)
    pad = window // 2
    xs = np.pad(np.where(mask, x, 0.0).astype(np.float64), pad)
    ms = np.pad(mask.astype(np.float64), pad)
    sx = _box_sum(xs, window)
    sm = _box_sum(ms, window)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    ok = sm > 0.5
    out[ok] = sx[ok] / sm[ok]
    return out


def box_mean_masked_complex(z: np.ndarray, mask: np.ndarray, window: int) -> np.ndarray:
    """Complex version of :func:`box_mean_masked`."""
    return box_mean_masked(z.real, mask, window) + 1j * box_mean_masked(z.imag, mask, window)


def lee_sigma_filter(
    intensity: np.ndarray,
    window: int = 5,
    sigma_v: float = 0.10,
    threshold: float = 0.5,
) -> np.ndarray:
    """Adaptive speckle filter on **linear** intensity, as used in Mahboob et al. (2026).

    For each pixel, with local mean ``mu`` and coefficient of variation ``Cv`` over the
    window::

        k = max(0, 1 - sigma_v**2 / Cv**2)       (halved where Cv > threshold)
        out = k * x + (1 - k) * mu

    This is the Lee-type MMSE weighting that the paper calls "Lee-Sigma". It is not the
    full Lee et al. (2009) sigma filter, which also selects pixels within a sigma range.
    ``sigma_v`` is the speckle coefficient of variation (ENL ~ 1/sigma_v**2). The paper
    uses 0.10 at L-band and 0.05 at S-band on 5x5 windows.

    NaNs are treated as missing: they are in-filled with the local mean for the
    statistics and are NaN again in the output.
    """
    window = _check_window(window)
    x = np.asarray(intensity, dtype=np.float64)
    nan_mask = ~np.isfinite(x)
    if nan_mask.all():
        return x.copy()

    work = x
    if nan_mask.any():
        finite = ~nan_mask
        lm = uniform_filter(np.where(finite, x, 0.0), size=window, mode="reflect")
        lc = uniform_filter(finite.astype(np.float64), size=window, mode="reflect")
        lm = np.divide(lm, lc, out=np.zeros_like(lm), where=lc > 0)
        work = np.where(finite, x, lm)

    mu = uniform_filter(work, size=window, mode="reflect")
    mu2 = uniform_filter(work * work, size=window, mode="reflect")
    var = np.maximum(mu2 - mu * mu, 1e-30)
    cv2 = var / np.maximum(mu * mu, 1e-30)

    k = np.maximum(0.0, 1.0 - float(sigma_v) ** 2 / np.maximum(cv2, 1e-30))
    k = np.where(np.sqrt(cv2) > threshold, 0.5 * k, k)

    out = k * work + (1.0 - k) * mu
    out[nan_mask] = np.nan
    return out


def lee_sigma_halo(window: int) -> int:
    """Rows of context needed above/below a block so blockwise filtering equals whole-image filtering."""
    return 2 * (_check_window(window) // 2)
