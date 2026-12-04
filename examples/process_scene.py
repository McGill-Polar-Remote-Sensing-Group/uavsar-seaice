"""Process the LS-ASAR / UAVSAR scenes of Mahboob et al. (2026). Edit ROOT to your data.

    python examples/process_scene.py

Folder layout as delivered:
  Winter: one folder per band, each with the RSLC .h5, LEVEL1 GeoTIFFs and LEVEL2 GeoTIFFs.
  Summer: one folder with the LEVEL2 GeoTIFFs of both bands (pass band=...).
"""

import uavsar_seaice as us

ROOT = "/mnt/h/ASAR/Originals"
OUT = "/mnt/h/ASAR/processed"
CRS = 32607          # UTM 7N for every scene, as in the paper, so all outputs share one grid

jobs = [
    # (output name, folder, season, band)
    ("winter_L", f"{ROOT}/Winter/L_tb_extracted_all files/ASAR_L_JOINT_FP_ID01118_LINE01_RUN01_141219_V1.3.B", "winter", "L"),
    ("winter_S", f"{ROOT}/Winter/S/ASAR_S_JOINT_FP_ID01118_LINE01_RUN01_141219_V1.3.B", "winter", "S"),
    ("summer_L", f"{ROOT}/Summer", "summer", "L"),
    ("summer_S", f"{ROOT}/Summer", "summer", "S"),
]

for name, folder, season, band in jobs:
    print(name, us.find_scene_files(folder, band))           # what will be used
    out = us.process_scene(folder, f"{OUT}/{name}", season=season, band=band, crs=CRS, resolution=2.0)
    print(name, "->", sorted(out))
