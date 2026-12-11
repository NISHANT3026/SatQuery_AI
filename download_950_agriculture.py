import os
import re
import time
import pandas as pd
import numpy as np
import rasterio
from rasterio.windows import Window
from pyproj import Transformer
import planetary_computer
from pystac_client import Client

# ============================================================
# CONFIGURATION
# ============================================================

CSV_FILE = r"dataset\agriculture\samples.csv"
OUTPUT_DIR = r"dataset\agriculture"

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

IMAGE_SIZE = 120
RGB_MAX = 3000

# Wait between API requests
REQUEST_DELAY = 1.0

# Only download images that are missing
START_IMAGE = 51
END_IMAGE = 1000

# ============================================================
# HELPERS
# ============================================================

def parse_patch_id(patch_id):
    """
    Extract acquisition date and MGRS tile from BigEarthNet S2 patch ID.

    Example:
    S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57
    """

    date_match = re.search(r"_(\d{8})T\d{6}_", patch_id)

    tile_match = re.search(r"_T([0-9]{2}[A-Z]{3})_", patch_id)

    if not date_match:
        raise ValueError(f"Could not extract date from: {patch_id}")

    if not tile_match:
        raise ValueError(f"Could not extract MGRS tile from: {patch_id}")

    date_str = date_match.group(1)

    date = pd.to_datetime(date_str, format="%Y%m%d")

    # Planetary Computer uses tile without initial T
    tile = tile_match.group(1)

    return date, tile


def connect_stac():
    print("\nConnecting to Microsoft Planetary Computer STAC...")

    catalog = Client.open(STAC_URL)

    print("STAC connection successful.")

    return catalog


def find_scene(catalog, latitude, longitude, target_date, target_tile):
    """
    Search Sentinel-2 L2A scenes around the exact acquisition date,
    then select the scene matching the required MGRS tile.
    """

    collection = "sentinel-2-l2a"

    start = target_date.strftime("%Y-%m-%dT00:00:00Z")
    end = target_date.strftime("%Y-%m-%dT23:59:59Z")

    search = catalog.search(
        collections=[collection],
        intersects={
            "type": "Point",
            "coordinates": [float(longitude), float(latitude)]
        },
        datetime=f"{start}/{end}",
        max_items=50
    )

    items = list(search.items())

    if not items:
        return None

    matching = []

    for item in items:

        mgrs = item.properties.get("s2:mgrs_tile")

        if mgrs == target_tile:
            matching.append(item)

    if not matching:
        return None

    # Lowest cloud cover first
    matching.sort(
        key=lambda x: x.properties.get(
            "eo:cloud_cover",
            999999
        )
    )

    return matching[0]


def create_rgb_tiff(item, latitude, longitude, output_path):
    """
    Download B04/B03/B02 and create a 120x120 RGB GeoTIFF.
    """

    signed_item = planetary_computer.sign(item)

    red_url = signed_item.assets["B04"].href
    green_url = signed_item.assets["B03"].href
    blue_url = signed_item.assets["B02"].href

    with rasterio.open(red_url) as red_src:

        transformer = Transformer.from_crs(
            "EPSG:4326",
            red_src.crs,
            always_xy=True
        )

        x, y = transformer.transform(
            float(longitude),
            float(latitude)
        )

        row, col = red_src.index(x, y)

        half = IMAGE_SIZE // 2

        window = Window(
            col - half,
            row - half,
            IMAGE_SIZE,
            IMAGE_SIZE
        )

        red = red_src.read(
            1,
            window=window,
            boundless=True,
            fill_value=0
        )

        profile = red_src.profile.copy()

    with rasterio.open(green_url) as green_src:
        green = green_src.read(
            1,
            window=window,
            boundless=True,
            fill_value=0
        )

    with rasterio.open(blue_url) as blue_src:
        blue = blue_src.read(
            1,
            window=window,
            boundless=True,
            fill_value=0
        )

    # Convert reflectance values to 8-bit RGB
    red = np.clip(red, 0, RGB_MAX)
    green = np.clip(green, 0, RGB_MAX)
    blue = np.clip(blue, 0, RGB_MAX)

    red = (red / RGB_MAX * 255).astype(np.uint8)
    green = (green / RGB_MAX * 255).astype(np.uint8)
    blue = (blue / RGB_MAX * 255).astype(np.uint8)

    profile.update(
        driver="GTiff",
        height=IMAGE_SIZE,
        width=IMAGE_SIZE,
        count=3,
        dtype="uint8",
        compress="deflate",
        tiled=True
    )

    profile["transform"] = rasterio.windows.transform(
        window,
        profile["transform"]
    )

    with rasterio.open(output_path, "w", **profile) as dst:

        dst.write(red, 1)
        dst.write(green, 2)
        dst.write(blue, 3)

        dst.set_band_description(1, "Red - B04")
        dst.set_band_description(2, "Green - B03")
        dst.set_band_description(3, "Blue - B02")


def process_image(catalog, row, output_path):

    patch_id = str(row["patch_id"])

    latitude = float(row["latitude"])
    longitude = float(row["longitude"])

    target_date, target_tile = parse_patch_id(patch_id)

    print("\n" + "-" * 70)

    print(f"Image       : {row['image_filename']}")
    print(f"Patch ID    : {patch_id}")
    print(f"Date        : {target_date.date()}")
    print(f"MGRS tile   : T{target_tile}")
    print(f"Coordinates : {latitude}, {longitude}")

    scene = find_scene(
        catalog,
        latitude,
        longitude,
        target_date,
        target_tile
    )

    if scene is None:

        print("NO MATCHING SENTINEL-2 SCENE FOUND")

        return False

    print(f"Scene found : {scene.id}")

    cloud = scene.properties.get(
        "eo:cloud_cover",
        "unknown"
    )

    print(f"Cloud cover : {cloud}")

    try:

        create_rgb_tiff(
            scene,
            latitude,
            longitude,
            output_path
        )

        print(f"SUCCESS: {output_path}")

        return True

    except Exception as e:

        print(f"IMAGE ERROR: {repr(e)}")

        return False


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SatQuery AI - Agriculture Satellite Image Downloader")
    print("=" * 70)

    if not os.path.exists(CSV_FILE):
        raise FileNotFoundError(
            f"CSV not found: {CSV_FILE}"
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\nReading: {CSV_FILE}")

    df = pd.read_csv(CSV_FILE)

    print(f"Records in CSV: {len(df)}")

    required_columns = [
        "image_filename",
        "patch_id",
        "latitude",
        "longitude"
    ]

    missing = [
        c for c in required_columns
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    # --------------------------------------------------------
    # Select only image_051 -> image_1000
    # --------------------------------------------------------

    selected = []

    for _, row in df.iterrows():

        filename = str(row["image_filename"])

        match = re.match(
            r"image_(\d+)\.tif",
            filename
        )

        if not match:
            continue

        number = int(match.group(1))

        if START_IMAGE <= number <= END_IMAGE:
            selected.append(row)

    print(
        f"Images scheduled for download: "
        f"{len(selected)}"
    )

    # --------------------------------------------------------
    # Connect once
    # --------------------------------------------------------

    catalog = connect_stac()

    successful = 0
    skipped = 0
    failed = 0

    failed_images = []

    # --------------------------------------------------------
    # Download
    # --------------------------------------------------------

    for index, row in enumerate(selected, start=1):

        filename = str(row["image_filename"])

        output_path = os.path.join(
            OUTPUT_DIR,
            filename
        )

        # Never overwrite existing image
        if os.path.exists(output_path):

            print(
                f"\n[{index}/{len(selected)}] "
                f"SKIP: {filename} already exists"
            )

            skipped += 1

            continue

        print(
            f"\n[{index}/{len(selected)}] "
            f"Processing {filename}"
        )

        try:

            success = process_image(
                catalog,
                row,
                output_path
            )

            if success:
                successful += 1
            else:
                failed += 1
                failed_images.append(filename)

        except Exception as e:

            print(
                f"ERROR processing {filename}: "
                f"{repr(e)}"
            )

            failed += 1
            failed_images.append(filename)

        # Give the API a small break
        time.sleep(REQUEST_DELAY)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("DOWNLOAD SUMMARY")
    print("=" * 70)

    print(f"Successful : {successful}")
    print(f"Skipped    : {skipped}")
    print(f"Failed     : {failed}")

    total_tifs = len([
        f for f in os.listdir(OUTPUT_DIR)
        if f.lower().endswith(".tif")
    ])

    print(f"\nTotal TIFF files currently in agriculture/: {total_tifs}")

    if failed_images:

        print("\nFailed images:")

        for filename in failed_images:
            print(" ", filename)

    print("\nNo full BigEarthNet archive was downloaded.")

    print("=" * 70)


if __name__ == "__main__":
    main()