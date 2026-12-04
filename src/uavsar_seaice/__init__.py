"""uavsar-seaice: L- and S-band UAVSAR / LS-ASAR polarimetric processing for sea ice.

Implements the processing chain of Mahboob et al. (2026), "Discrimination of Arctic
Sea Ice Types From L- and S-Band Fully Polarimetric UAVSAR: A NISAR Baseline Study",
IEEE JSTARS, doi:10.1109/JSTARS.2026.3754265.

Main entry points
-----------------
process_scene           one product folder -> every product below, georeferenced
                        to one CRS / pixel grid
process_rslc            RSLC (HDF5) -> H, A, alpha, SPAN, Freeman-Durden, rho,
                        HH-VV phase GeoTIFFs (georeferenced via the L1 GeoTIFF GCPs)
process_l2_backscatter  Level-2 DN GeoTIFFs -> calibrated, incidence-normalized,
                        speckle-filtered sigma0 (dB) GeoTIFFs
polarization_ratios     co-pol (VV/HH) and cross-pol (HV/HH) ratios from sigma0 (dB)
copy_georef, warp       lower-level georeferencing helpers
"""

from ._version import __version__
from .metadata import BandMeta, read_band_meta
from .calibration import sigma0_from_dn, rslc_power_scale
from .normalization import (
    INCIDENCE_SLOPES,
    incidence_slope,
    normalize_incidence_db,
    normalize_incidence_linear,
)
from .filters import box_mean_masked, lee_sigma_filter
from .polarimetry import (
    covariance_terms,
    coherency_from_covariance,
    cloude_pottier,
    freeman_durden,
    copol_correlation,
    copol_phase_deg,
    span,
)
from .rslc import RSLC, inspect_rslc
from .pipelines import (
    PRODUCT_GROUPS,
    PRODUCTS,
    RSLC_PRODUCTS,
    resolve_products,
    find_level1_reference,
    find_scene_files,
    process_l2_backscatter,
    process_rslc,
    process_scene,
)
from .ratios import polarization_ratios
from .georef import build_overviews, copy_georef, resolve_crs, utm_crs, warp

__all__ = [
    "__version__",
    "BandMeta",
    "read_band_meta",
    "sigma0_from_dn",
    "rslc_power_scale",
    "INCIDENCE_SLOPES",
    "incidence_slope",
    "normalize_incidence_db",
    "normalize_incidence_linear",
    "box_mean_masked",
    "lee_sigma_filter",
    "covariance_terms",
    "coherency_from_covariance",
    "cloude_pottier",
    "freeman_durden",
    "copol_correlation",
    "copol_phase_deg",
    "span",
    "RSLC",
    "inspect_rslc",
    "process_scene",
    "process_rslc",
    "process_l2_backscatter",
    "find_scene_files",
    "find_level1_reference",
    "RSLC_PRODUCTS",
    "PRODUCTS",
    "PRODUCT_GROUPS",
    "resolve_products",
    "polarization_ratios",
    "copy_georef",
    "warp",
    "resolve_crs",
    "utm_crs",
    "build_overviews",
]
