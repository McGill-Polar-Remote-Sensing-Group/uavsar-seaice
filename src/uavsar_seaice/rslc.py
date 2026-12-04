"""Reader for LS-ASAR / UAVSAR Level-1 RSLC HDF5 products (NISAR RSLC layout).

Expected layout (``<B>`` is ``L`` or ``S``)::

    science/<B>SAR/RSLC/swaths/frequencyA/{HH,HV,VV}            complex64 (rows, cols)
    science/<B>SAR/RSLC/swaths/frequencyA/validSamplesSubSwath1 (rows, 2)
    science/<B>SAR/RSLC/metadata/calibrationInformation/geometry/sigma0   LUT (dB)
    science/<B>SAR/RSLC/metadata/calibrationInformation/{zeroDopplerTime,slantRange}
    science/<B>SAR/RSLC/metadata/calibrationInformation/frequencyA/<pol>/nes0   (optional)
"""

from __future__ import annotations

import glob
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import h5py
import numpy as np

POLS = ("HH", "HV", "VV")


def _base(band: str) -> str:
    return f"science/{band.upper()[0]}SAR/RSLC"


def detect_band(f: h5py.File) -> str:
    bands = [b for b in ("L", "S") if f"{_base(b)}/swaths" in f]
    if len(bands) != 1:
        raise ValueError(f"Cannot infer band: found {bands or 'no'} RSLC groups; pass band='L' or 'S'")
    return bands[0]


class RSLC:
    """Open RSLC file with validSamples-aware stripe reading.

    Use as a context manager::

        with RSLC("ASAR_L_..._RSLC_V1.3.B.h5") as r:
            shh = r.read_stripe("HH", 0, 256)
    """

    def __init__(self, path: Union[str, Path], band: Optional[str] = None):
        self.path = str(path)
        self.f = h5py.File(self.path, "r")
        try:
            self.band = (band or detect_band(self.f)).upper()[0]
            self.base = _base(self.band)
            self.swath = f"{self.base}/swaths/frequencyA"
            for pol in POLS:
                if f"{self.swath}/{pol}" not in self.f:
                    raise KeyError(f"{self.path}: missing {self.swath}/{pol}")
            self.shape = tuple(self.f[f"{self.swath}/HH"].shape)
            self.starts, self.stops = self._valid_samples()
        except Exception:
            self.f.close()
            raise

    # ------------------------------------------------------------------ helpers
    def _valid_samples(self):
        rows, width = self.shape
        key = f"{self.swath}/validSamplesSubSwath1"
        if key not in self.f:
            warnings.warn(f"{key} not found; treating every sample as valid")
            return np.zeros(rows, np.int64), np.full(rows, width, np.int64)
        v = self.f[key][...].astype(np.int64).reshape(rows, -1)
        first, second = v[:, 0], v[:, 1]
        # NISAR documents (first, last+1); some readers use (first, count).
        # (first, count) can never run past the width, so an overflow identifies (first, last+1).
        # Either way, exact-zero samples are also masked in read_stripe.
        stops = second if np.any(first + second > width) else first + second
        starts = np.clip(first, 0, width)
        stops = np.clip(stops, 0, width)
        return starts, stops

    @property
    def rows(self) -> int:
        return self.shape[0]

    @property
    def cols(self) -> int:
        return self.shape[1]

    def read_stripe(self, pol: str, r0: int, r1: int) -> np.ndarray:
        """Rows ``[r0, r1)`` of ``pol`` as complex64; NaN outside the valid samples and at exact zeros."""
        ds = self.f[f"{self.swath}/{pol.upper()}"]
        r0, r1 = max(0, r0), min(self.rows, r1)
        block = ds[r0:r1, :].astype(np.complex64, copy=False)
        cols = np.arange(self.cols)
        inside = (cols[None, :] >= self.starts[r0:r1, None]) & (cols[None, :] < self.stops[r0:r1, None])
        inside &= block != 0
        out = np.full(block.shape, np.nan + 1j * np.nan, dtype=np.complex64)
        out[inside] = block[inside]
        return out

    def calibration_db(self, default: Optional[float] = None) -> float:
        """Median of the sigma0 LUT, which LS-ASAR stores in dB (42 dB for checked scenes)."""
        key = f"{self.base}/metadata/calibrationInformation/geometry/sigma0"
        if key in self.f:
            lut = np.asarray(self.f[key][...], dtype=np.float64)
            lut = lut[np.isfinite(lut)]
            if lut.size:
                val = float(np.median(lut))
                if not (10.0 <= val <= 80.0):
                    warnings.warn(
                        f"sigma0 LUT median {val:g} does not look like a dB calibration constant; "
                        "pass k_db explicitly if the LUT is linear"
                    )
                return val
        if default is None:
            raise KeyError(f"{key} not found; pass k_db explicitly")
        warnings.warn(f"{key} not found; using K = {default} dB")
        return float(default)

    # --------------------------------------------------------------- lifecycle
    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ------------------------------------------------------------------- inspection
def _exists(f, path):
    return path in f


def inspect_rslc(paths: Union[str, Sequence[Union[str, Path]]], band: Optional[str] = None) -> List[Dict]:
    """Check that RSLC files contain the datasets this package needs.

    ``paths`` may be a list or a glob pattern. Returns one dict per file; wrap in
    ``pandas.DataFrame`` for a table.
    """
    if isinstance(paths, (str, Path)):
        s = str(paths)
        paths = sorted(glob.glob(s, recursive=True)) if any(ch in s for ch in "*?[") else [s]
    out = []
    for p in map(Path, paths):
        rec: Dict = {"path": str(p), "ok": True, "error": ""}
        if not p.exists():
            rec.update(ok=False, error="missing file")
            out.append(rec)
            continue
        try:
            with h5py.File(p, "r") as f:
                b = (band or detect_band(f)).upper()[0]
                base = _base(b)
                sw = f"{base}/swaths/frequencyA"
                cal = f"{base}/metadata/calibrationInformation"
                rec["band"] = b
                shapes = []
                for pol in POLS:
                    k = f"{sw}/{pol}"
                    rec[f"has_{pol}"] = _exists(f, k)
                    if rec[f"has_{pol}"]:
                        ds = f[k]
                        rec[f"{pol}_shape"] = tuple(ds.shape)
                        rec[f"{pol}_complex"] = bool(np.issubdtype(ds.dtype, np.complexfloating))
                        shapes.append(tuple(ds.shape))
                    else:
                        rec["ok"] = False
                rec["shapes_match"] = len(set(shapes)) == 1 and len(shapes) == 3
                rec["has_validSamples"] = _exists(f, f"{sw}/validSamplesSubSwath1")
                for name, key in (
                    ("zeroDopplerTime", f"{cal}/zeroDopplerTime"),
                    ("slantRange", f"{cal}/slantRange"),
                    ("sigma0_lut", f"{cal}/geometry/sigma0"),
                ):
                    rec[f"has_{name}"] = _exists(f, key)
                for pol in POLS:
                    rec[f"has_nes0_{pol}"] = _exists(f, f"{cal}/frequencyA/{pol}/nes0")
                if not (rec["shapes_match"] and rec["has_validSamples"]):
                    rec["ok"] = False
        except Exception as e:  # pragma: no cover - reported, not raised
            rec.update(ok=False, error=repr(e))
        out.append(rec)
    return out
