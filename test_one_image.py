import pandas as pd
import pystac_client
import planetary_computer
import rasterio
from rasterio.windows import Window
from pyproj import Transformer
import numpy as np
import os
import re

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

CSV_PATH = "dataset/selected_300_unique.csv"
OUTPUT_DIR = "dataset/test"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------
# LOAD FIRST PATCH
# ---------------------------------------------------------

df = pd.read_csv(CSV_PATH)
record = df.iloc[0]

patch_id = record["patch_id"]
latitude = float(record["latitude"])
longitude = float(record["longitude"])

print("\nSelected patch:")
print("Patch ID :", patch_id)
print("Latitude :", latitude)
print("Longitude:", longitude)

# ---------------------------------------------------------
# PARSE PATCH ID
# ---------------------------------------------------------

match = re.search(
    r"S2[AB]_MSIL2A_(\d{8})T\d+_N\d+_R\d+_(T\d{2}[A-Z]{3})_",
    patch_id
)

if not match:
    raise RuntimeError(
        f"Could not parse patch ID: {patch_id}"
    )

date_string = match.group(1)
target_tile = match.group(2)

date = (
    f"{date_string[:4]}-"
    f"{date_string[4:6]}-"
    f"{date_string[6:8]}"
)

print("Date      :", date)
print("Target MGRS:", target_tile)

# ---------------------------------------------------------
# CONNECT TO STAC
# ---------------------------------------------------------

print("\nConnecting to Planetary Computer...")

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

# ---------------------------------------------------------
# SEARCH BY LOCATION + DATE
# ---------------------------------------------------------

print("Searching Sentinel-2 scenes...")

search = catalog.search(
    collections=["sentinel-2-l2a"],
    intersects={
        "type": "Point",
        "coordinates": [longitude, latitude]
    },
    datetime=f"{date}T00:00:00Z/{date}T23:59:59Z"
)

items = list(search.items())

print("Scenes found:", len(items))

if not items:
    raise RuntimeError(
        "No Sentinel-2 scenes found."
    )

# ---------------------------------------------------------
# SELECT CORRECT TILE
# ---------------------------------------------------------

matching_items = []

for item in items:

    tile = item.properties.get(
        "s2:mgrs_tile"
    )

    print(
        "Found:",
        item.id,
        "| MGRS:",
        tile,
        "| Cloud:",
        item.properties.get("eo:cloud_cover")
    )

    if tile == target_tile.replace("T", ""):
    	matching_items.append(item)

if not matching_items:

    raise RuntimeError(
        f"No scene found for target MGRS tile "
        f"{target_tile}"
    )

# Lowest cloud cover
matching_items.sort(
    key=lambda x: x.properties.get(
        "eo:cloud_cover",
        999
    )
)

item = matching_items[0]

print("\nMATCH FOUND!")
print("Scene ID:", item.id)
print(
    "Cloud cover:",
    item.properties.get("eo:cloud_cover")
)

# ---------------------------------------------------------
# SIGN ASSETS
# ---------------------------------------------------------

item = planetary_computer.sign(item)

# ---------------------------------------------------------
# GET RGB ASSETS
# ---------------------------------------------------------

red_href = item.assets["B04"].href
green_href = item.assets["B03"].href
blue_href = item.assets["B02"].href

print("\nOpening B04 / B03 / B02...")

# ---------------------------------------------------------
# READ RED BAND
# ---------------------------------------------------------

with rasterio.open(red_href) as src:

    print("CRS:", src.crs)
    print("Resolution:", src.res)

    transformer = Transformer.from_crs(
        "EPSG:4326",
        src.crs,
        always_xy=True
    )

    x, y = transformer.transform(
        longitude,
        latitude
    )

    col, row_pixel = src.index(x, y)

    # 1200m x 1200m at 10m resolution
    size = 120
    half = size // 2

    window = Window(
        col - half,
        row_pixel - half,
        size,
        size
    )

    red = src.read(
        1,
        window=window,
        boundless=True,
        fill_value=0
    )

    output_transform = src.window_transform(
        window
    )

    output_crs = src.crs

# ---------------------------------------------------------
# READ GREEN
# ---------------------------------------------------------

with rasterio.open(green_href) as src:

    green = src.read(
        1,
        window=window,
        boundless=True,
        fill_value=0
    )

# ---------------------------------------------------------
# READ BLUE
# ---------------------------------------------------------

with rasterio.open(blue_href) as src:

    blue = src.read(
        1,
        window=window,
        boundless=True,
        fill_value=0
    )

# ---------------------------------------------------------
# CREATE RGB
# ---------------------------------------------------------

rgb = np.stack(
    [red, green, blue],
    axis=0
)

# Sentinel-2 reflectance -> display RGB
rgb = np.clip(
    rgb,
    0,
    3000
)

rgb = (
    rgb / 3000.0 * 255
).astype(np.uint8)

# ---------------------------------------------------------
# SAVE TIFF
# ---------------------------------------------------------

output_path = os.path.join(
    OUTPUT_DIR,
    "test_image_001.tif"
)

with rasterio.open(
    output_path,
    "w",
    driver="GTiff",
    height=rgb.shape[1],
    width=rgb.shape[2],
    count=3,
    dtype="uint8",
    crs=output_crs,
    transform=output_transform,
    compress="deflate"
) as dst:

    dst.write(rgb)

    dst.set_band_description(
        1,
        "Red - Sentinel-2 B04"
    )

    dst.set_band_description(
        2,
        "Green - Sentinel-2 B03"
    )

    dst.set_band_description(
        3,
        "Blue - Sentinel-2 B02"
    )

# ---------------------------------------------------------
# FINISHED
# ---------------------------------------------------------

print("\n========================================")
print("SUCCESS!")
print("========================================")
print("Output:", output_path)
print("Size:", rgb.shape[2], "x", rgb.shape[1])
print("Bands: RGB")
print("Resolution: approximately 10m")
print("Patch area: approximately 1200m x 1200m")
print("\nONLY ONE IMAGE WAS RETRIEVED.")
print("No full dataset was downloaded.")