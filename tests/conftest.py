import numpy as np
import pytest
import h5py
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS
from rasterio.transform import from_origin


def _speckled_scene(rows, cols, rng):
    """Three ice types in vertical bands with distinct polarimetric signatures."""
    shh = np.empty((rows, cols), np.complex64)
    shv = np.empty_like(shh)
    svv = np.empty_like(shh)
    third = cols // 3
    # (|HH| scale, |HV| scale, |VV| scale, HH-VV correlation)
    classes = [(0.05, 0.005, 0.06, 0.95), (0.2, 0.03, 0.2, 0.7), (0.6, 0.25, 0.55, 0.3)]
    for i, (ah, ax, av, corr) in enumerate(classes):
        sl = slice(i * third, cols if i == 2 else (i + 1) * third)
        n = (rows, sl.stop - sl.start)
        g = lambda: (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
        z1, z2, z3 = g(), g(), g()
        shh[:, sl] = ah * z1
        svv[:, sl] = av * (corr * z1 + np.sqrt(1 - corr**2) * z2)
        shv[:, sl] = ax * z3
    return shh, shv, svv


@pytest.fixture
def rslc_file(tmp_path):
    rng = np.random.default_rng(42)
    rows, cols = 300, 90
    shh, shv, svv = _speckled_scene(rows, cols, rng)
    # invalid margins via validSamples (first, count) like the LS-ASAR files
    starts = np.full(rows, 4)
    counts = np.full(rows, cols - 10)
    for a in (shh, shv, svv):
        a[:, :4] = 0
        a[:, cols - 6:] = 0
    path = tmp_path / "ASAR_L_TEST_RSLC.h5"
    base = "science/LSAR/RSLC"
    with h5py.File(path, "w") as f:
        for pol, arr in (("HH", shh), ("HV", shv), ("VV", svv)):
            f[f"{base}/swaths/frequencyA/{pol}"] = arr
        f[f"{base}/swaths/frequencyA/validSamplesSubSwath1"] = np.stack([starts, counts], 1).astype(np.int32)
        cal = f"{base}/metadata/calibrationInformation"
        f[f"{cal}/zeroDopplerTime"] = np.linspace(0, 10, 5)
        f[f"{cal}/slantRange"] = np.linspace(1e4, 2e4, 4)
        f[f"{cal}/geometry/sigma0"] = np.full((5, 4), 42.0)
    return path


@pytest.fixture
def l2_scene(tmp_path):
    """Synthetic Level-2 DN GeoTIFFs (HH, HV, VV) + incidence map with a known angular trend."""
    rng = np.random.default_rng(7)
    rows, cols = 200, 160
    inc = np.tile(np.linspace(28.0, 52.0, cols), (rows, 1))
    slope = -0.255
    k_db, noise = 42.0, {"HH": 2.0, "HV": 1.3, "VV": 1.4}
    true_db = {"HH": -15.0, "HV": -25.0, "VV": -14.0}
    transform = from_origin(500000, 8000000, 2, 2)
    paths = {}
    for pol in ("HH", "HV", "VV"):
        trend = slope * (inc - 35.0) if pol != "HV" else 0.0
        sig = 10 ** ((true_db[pol] + trend) / 10)
        speckle = rng.gamma(shape=4.0, scale=1 / 4.0, size=inc.shape)  # 4-look intensity
        # invert Eq. 1: DN^2 = sigma0 * K / sin(theta) + N
        dn2 = sig * speckle * 10 ** (k_db / 10) / np.sin(np.deg2rad(inc)) + noise[pol]
        dn = np.sqrt(dn2).astype(np.float32)
        dn[:, :3] = 0  # fill
        p = tmp_path / f"ASAR_L_JOINT_TEST_LEVEL2_{pol}_V1.3.B.tif"
        with rasterio.open(p, "w", driver="GTiff", width=cols, height=rows, count=1, dtype="float32",
                           crs="EPSG:32604", transform=transform) as d:
            d.write(dn, 1)
        paths[f"L{pol}"] = str(p)
    incp = tmp_path / "INC_MAP.tif"
    with rasterio.open(incp, "w", driver="GTiff", width=cols, height=rows, count=1, dtype="float32",
                       crs="EPSG:32604", transform=transform) as d:
        d.write(inc.astype(np.float32), 1)
    meta = tmp_path / "BAND_META.txt"
    meta.write_text(
        "ProductType=L2-GEOREF\n"
        + "".join(f"Calibration_Constant_L_{p}={k_db:.6f}\n" for p in ("HH", "HV", "VH", "VV"))
        + "".join(f"Image_Noise_Bias_L_{p}={noise.get(p, 1.0):.6f}\n" for p in ("HH", "HV", "VH", "VV"))
    )
    return {"dn": paths, "inc": str(incp), "meta": str(meta), "true_db": true_db, "slope": slope}


@pytest.fixture
def gcp_reference(tmp_path):
    """A 300x90 reference GeoTIFF referenced by GCPs (like the L1 GeoTIFFs)."""
    rows, cols = 300, 90
    p = tmp_path / "L1_ref.tif"
    gcps = [
        GroundControlPoint(row=0, col=0, x=-158.0, y=74.0),
        GroundControlPoint(row=0, col=cols, x=-157.99, y=74.0),
        GroundControlPoint(row=rows, col=0, x=-158.0, y=73.99),
        GroundControlPoint(row=rows, col=cols, x=-157.99, y=73.99),
    ]
    import warnings
    from rasterio.errors import NotGeoreferencedWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(p, "w", driver="GTiff", width=cols, height=rows, count=1, dtype="float32") as d:
            d.write(np.ones((rows, cols), np.float32), 1)
            d.gcps = (gcps, CRS.from_epsg(4326))
    return p


@pytest.fixture
def scene_dir(tmp_path, rslc_file, l2_scene):
    """A product folder named like the real LS-ASAR deliveries (L-band, Beaufort Sea)."""
    import shutil
    import warnings
    from rasterio.errors import NotGeoreferencedWarning

    d = tmp_path / "ASAR_L_JOINT_FP_ID00001_LINE01_RUN01_141219_V1.3.B"
    d.mkdir()
    stem = "ASAR_L_JOINT_FP_ID00001_LINE01_RUN01_141219"
    joint = "ASAR_L_S_JOINT_FP_ID00001_LINE01_RUN01_141219"
    shutil.copy(rslc_file, d / f"{stem}_LEVEL1_RSLC_V1.3.B.h5")
    # L1 HH GeoTIFF on the RSLC grid (300 x 90), referenced by a 5x5 lat/lon GCP grid
    rows, cols = 300, 90
    gcps = []
    for i in np.linspace(0, rows, 5):
        for j in np.linspace(0, cols, 5):
            lat = 73.60 - 0.10 * i / rows
            lon = -158.90 + 0.10 * j / cols + 0.002 * (i / rows) ** 2   # slight curvature
            gcps.append(GroundControlPoint(row=i, col=j, x=lon, y=lat))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(d / f"{stem}_LEVEL1_HH_V1.3.B.tif", "w", driver="GTiff", width=cols,
                           height=rows, count=1, dtype="float32") as ds:
            ds.write(np.ones((rows, cols), np.float32), 1)
            ds.gcps = (gcps, CRS.from_epsg(4326))
    for key, src in l2_scene["dn"].items():
        shutil.copy(src, d / f"{stem}_LEVEL2_{key[1:]}_V1.3.B.tif")
    shutil.copy(l2_scene["inc"], d / f"{joint}_LEVEL2_INC_MAP_V1.3.B.tif")
    shutil.copy(l2_scene["meta"], d / f"{joint}_LEVEL2_BAND_META_V1.3.B.txt")
    (d / f"{stem}_LEVEL2_HH_V1.3.B.jpg").write_bytes(b"not a tif")   # decoys that must be ignored
    (d / f"{joint}_LEVEL1_BAND_META_HDF5_V1.3.B.txt").write_text("x=1\n")
    return d


def geo_truth(r, c, rows=300, cols=90):
    """Lon/lat of the centre of pixel (r, c) for the synthetic curved flight line."""
    lat = 73.60 - 0.10 * r / rows + 0.0004 * np.sin(r / 40.0)            # wobble along track
    lon = -158.90 + 0.10 * c / cols + 0.002 * (r / rows) ** 2 + 0.0006 * np.sin(r / 25.0)
    return lon, lat


@pytest.fixture
def rslc_geo_file(tmp_path, rslc_file):
    """RSLC with swath timing and a geolocation grid (nodes every 8 px, 3 height layers)."""
    import shutil
    p = tmp_path / "ASAR_L_JOINT_FP_ID00002_LINE01_RUN01_230721_LEVEL1_RSLC_V1.3.B.h5"
    shutil.copy(rslc_file, p)
    rows, cols = 300, 90
    t0, dt, r0, dr = 1.0e6, 0.005, 13000.0, 1.8
    nr = np.arange(0, rows + 8, 8.0)           # nodes run one step past the image, as in the real files
    nc = np.arange(0, cols + 8, 8.0)
    R, Cc = np.meshgrid(nr, nc, indexing="ij")
    lon, lat = geo_truth(R, Cc)
    X = np.zeros((3,) + lon.shape); Y = np.zeros_like(X)
    X[1], Y[1] = lon, lat                      # only the 0 m layer is filled
    base = "science/LSAR/RSLC"
    g = f"{base}/metadata/geolocationGrid"
    with h5py.File(p, "a") as f:
        f[f"{base}/swaths/zeroDopplerTime"] = t0 + dt * np.arange(rows)
        f[f"{base}/swaths/frequencyA/slantRange"] = r0 + dr * np.arange(cols)
        f[f"{g}/zeroDopplerTime"] = t0 + dt * nr
        f[f"{g}/slantRange"] = r0 + dr * nc
        f[f"{g}/coordinateX"] = X
        f[f"{g}/coordinateY"] = Y
        f[f"{g}/heightAboveEllipsoid"] = np.array([-500.0, 0.0, 500.0])
        f[f"{g}/epsg"] = np.int32(4326)
    return p
