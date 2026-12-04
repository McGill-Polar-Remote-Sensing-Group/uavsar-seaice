"""Read LS-ASAR / UAVSAR ``*_BAND_META*.txt`` files.

Each product ships a ``KEY=VALUE`` text file holding, per band and polarization,
the calibration constant ``K`` (dB) and the image noise bias ``N`` that enter Eq. (1):

    Calibration_Constant_L_HH=42.000000
    Image_Noise_Bias_L_HH=2.554003

The noise bias differs between flight lines and dates, so read it from the BAND_META
file that ships with the scene being processed rather than hard-coding it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Union

_NOISE_RE = re.compile(r"^Image_Noise_Bias_([LS])_(HH|HV|VH|VV)$", re.IGNORECASE)
_CAL_RE = re.compile(r"^Calibration_Constant_([LS])_(HH|HV|VH|VV)$", re.IGNORECASE)


def _key(band: str, pol: str) -> str:
    return f"{band.upper()[0]}{pol.upper()}"


@dataclass
class BandMeta:
    """Parsed BAND_META file.

    Attributes
    ----------
    fields : every ``KEY=VALUE`` pair, as strings.
    noise_bias : ``{"LHH": N, ...}``, the image noise bias N of Eq. (1).
    calibration_db : ``{"LHH": K_dB, ...}``, the calibration constant K in dB.
    """

    fields: Dict[str, str] = field(default_factory=dict)
    noise_bias: Dict[str, float] = field(default_factory=dict)
    calibration_db: Dict[str, float] = field(default_factory=dict)
    path: Optional[str] = None

    def noise(self, band: str, pol: str) -> float:
        k = _key(band, pol)
        if k not in self.noise_bias:
            raise KeyError(f"No Image_Noise_Bias for {k} in {self.path or 'BAND_META'}")
        return self.noise_bias[k]

    def k_db(self, band: str, pol: str) -> float:
        k = _key(band, pol)
        if k not in self.calibration_db:
            raise KeyError(f"No Calibration_Constant for {k} in {self.path or 'BAND_META'}")
        return self.calibration_db[k]

    @property
    def product_type(self) -> Optional[str]:
        return self.fields.get("ProductType")

    @property
    def incidence_range(self) -> Optional[tuple]:
        try:
            return (float(self.fields["NearIncidenceAngle"]), float(self.fields["FarIncidenceAngle"]))
        except (KeyError, ValueError):
            return None


def read_band_meta(path: Union[str, Path]) -> BandMeta:
    """Parse a ``*_BAND_META*.txt`` file."""
    path = Path(path)
    meta = BandMeta(path=str(path))
    for line in path.read_text(errors="replace").splitlines():
        if "=" not in line:
            continue
        key, value = (s.strip() for s in line.split("=", 1))
        meta.fields[key] = value
        for regex, target in ((_NOISE_RE, meta.noise_bias), (_CAL_RE, meta.calibration_db)):
            m = regex.match(key)
            if m:
                try:
                    target[_key(m.group(1), m.group(2))] = float(value)
                except ValueError:
                    pass
    if not meta.noise_bias and not meta.calibration_db:
        raise ValueError(f"{path} has no Image_Noise_Bias_* or Calibration_Constant_* entries")
    return meta
