import os
import re
import time
import pandas as pd
import numpy as np
import pystac_client
import planetary_computer
import rasterio
from rasterio.windows import Window
from pyproj import Transformer


# =========================================================
# CONFIGURATION
# =========================================================

DATASET_DIR = "dataset"

CATEGORIES = [
    "agriculture",
    "forest",
    "mixed",
    "roads_infrastructure",
    "urban",
    "water"
]

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

IMAGE_SIZE = 120

# Sentinel-2 reflectance values above ~3000 are clipped
# for normal RGB visualization.
RGB_MAX = 3000

# Pause between requests
REQUEST_DELAY = 1.0


# =========================================================
# CONNECT TO STAC
# =========================================================

print("\n==============================================")
print("SatQuery AI - 300 Satellite Image Downloader")
print("==============================================")

print("\nConnecting to Planetary Computer...")

catalog = pystac_client.Client.open(STAC_URL)

print("STAC connection successful.")


# =========================================================
# PARSE PATCH ID
# =========================================================

def parse_patch_id(patch_id):

    match = re.search(
        r"S2[AB]_MSIL2A_(\d{8})T\d+_N\d+_R\d+_(T\d{2}[A-Z]{3})_",
        patch_id
    )

    if not match:
        raise ValueError(
            f"Unable to parse patch ID: {patch_id}"
        )

    date_string = match.group(1)

    tile_with_t = match.group(2)

    date = (
        f"{date_string[:4]}-"
        f"{date_string[4:6]}-"
        f"{date_string[6:8]}"
    )

    # Planetary Computer reports MGRS without T
    target_tile = tile_with_t.replace("T", "", 1)

    return date, target_tile


# =========================================================
# FIND SENTINEL-2 SCENE
# =========================================================

def find_scene(patch_id, latitude, longitude):

    date, target_tile = parse_patch_id(patch_id)

    print(f"  Date: {date}")
    print(f"  Target tile: {target_tile}")

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        intersects={
            "type": "Point",
            "coordinates": [
                longitude,
                latitude
            ]
        },
        datetime=(
            f"{date}T00:00:00Z/"
            f"{date}T23:59:59Z"
        )
    )

    items = list(search.items())

    if not items:
        return None

    matching_items = []

    for item in items:

        tile = item.properties.get(
            "s2:mgrs_tile"
        )

        if tile == target_tile:
            matching_items.append(item)

    if not matching_items:
        return None

    # Choose lowest cloud cover
    matching_items.sort(
        key=lambda item:
        item.properties.get(
            "eo:cloud_cover",
            999
        )
    )

    return matching_items[0]


# =========================================================
# DOWNLOAD / CREATE RGB TIFF
# =========================================================

def create_rgb_tiff(item, latitude, longitude, output_path):

    print("  Signing satellite assets...")

    item = planetary_computer.sign(item)

    red_href = item.assets["B04"].href
    green_href = item.assets["B03"].href
    blue_href = item.assets["B02"].href

    # -----------------------------------------------------
    # RED BAND
    # -----------------------------------------------------

    with rasterio.open(red_href) as src:

        transformer = Transformer.from_crs(
            "EPSG:4326",
            src.crs,
            always_xy=True
        )

        x, y = transformer.transform(
            longitude,
            latitude
        )

        col, row = src.index(x, y)

        half = IMAGE_SIZE // 2

        window = Window(
            col - half,
            row - half,
            IMAGE_SIZE,
            IMAGE_SIZE
        )

        red = src.read(
            1,
            window=window,
            boundless=True,
            fill_value=0
        )

        output_transform = (
            src.window_transform(window)
        )

        output_crs = src.crs

    # -----------------------------------------------------
    # GREEN BAND
    # -----------------------------------------------------

    with rasterio.open(green_href) as src:

        green = src.read(
            1,
            window=window,
            boundless=True,
            fill_value=0
        )

    # -----------------------------------------------------
    # BLUE BAND
    # -----------------------------------------------------

    with rasterio.open(blue_href) as src:

        blue = src.read(
            1,
            window=window,
            boundless=True,
            fill_value=0
        )

    # -----------------------------------------------------
    # STACK RGB
    # -----------------------------------------------------

    rgb = np.stack(
        [
            red,
            green,
            blue
        ],
        axis=0
    )

    # -----------------------------------------------------
    # CONVERT TO 8-BIT RGB
    # -----------------------------------------------------

    rgb = np.clip(
        rgb,
        0,
        RGB_MAX
    )

    rgb = (
        rgb /
        RGB_MAX *
        255
    ).astype(np.uint8)

    # -----------------------------------------------------
    # WRITE TIFF
    # -----------------------------------------------------

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=IMAGE_SIZE,
        width=IMAGE_SIZE,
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


# =========================================================
# PROCESS ONE CATEGORY
# =========================================================

def process_category(category):

    category_dir = os.path.join(
        DATASET_DIR,
        category
    )

    csv_path = os.path.join(
        category_dir,
        "samples.csv"
    )

    print("\n")
    print("==============================================")
    print(f"CATEGORY: {category}")
    print("==============================================")

    df = pd.read_csv(csv_path)

    print(f"Records in CSV: {len(df)}")

    # Add filename column if missing
    if "image_filename" not in df.columns:
        df["image_filename"] = ""

    success_count = 0
    skip_count = 0
    fail_count = 0

    for index, record in df.iterrows():

        patch_id = str(record["patch_id"])

        image_number = index + 1

        filename = (
            f"image_{image_number:03d}.tif"
        )

        output_path = os.path.join(
            category_dir,
            filename
        )

        print("\n----------------------------------------------")
        print(
            f"{category} "
            f"[{image_number}/50]"
        )
        print("Patch:", patch_id)

        # -------------------------------------------------
        # SKIP EXISTING IMAGE
        # -------------------------------------------------

        if os.path.exists(output_path):

            print("Already exists - SKIPPING")

            df.at[
                index,
                "image_filename"
            ] = filename

            skip_count += 1

            continue

        latitude = float(
            record["latitude"]
        )

        longitude = float(
            record["longitude"]
        )

        try:

            print(
                f"  Coordinates: "
                f"{latitude}, {longitude}"
            )

            # ---------------------------------------------
            # FIND SCENE
            # ---------------------------------------------

            item = find_scene(
                patch_id,
                latitude,
                longitude
            )

            if item is None:

                print(
                    "  ERROR: Matching "
                    "Sentinel-2 scene not found."
                )

                fail_count += 1
                continue

            print(
                "  Scene:",
                item.id
            )

            print(
                "  Cloud:",
                item.properties.get(
                    "eo:cloud_cover"
                )
            )

            # ---------------------------------------------
            # CREATE TIFF
            # ---------------------------------------------

            create_rgb_tiff(
                item,
                latitude,
                longitude,
                output_path
            )

            # ---------------------------------------------
            # UPDATE CSV
            # ---------------------------------------------

            df.at[
                index,
                "image_filename"
            ] = filename

            success_count += 1

            print(
                "  SUCCESS:",
                filename
            )

            # Save CSV after every successful image
            df.to_csv(
                csv_path,
                index=False
            )

            time.sleep(REQUEST_DELAY)

        except Exception as e:

            print(
                "  ERROR:",
                repr(e)
            )

            fail_count += 1

    # Save one final time
    df.to_csv(
        csv_path,
        index=False
    )

    print("\n==============================================")
    print(f"Finished category: {category}")
    print("Successful:", success_count)
    print("Skipped:", skip_count)
    print("Failed:", fail_count)
    print("==============================================")


# =========================================================
# MAIN
# =========================================================

for category in CATEGORIES:

    process_category(category)


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n\n")
print("################################################")
print("#              DOWNLOAD COMPLETE              #")
print("################################################")

total_images = 0

for category in CATEGORIES:

    category_dir = os.path.join(
        DATASET_DIR,
        category
    )

    tif_files = [
        f for f in os.listdir(category_dir)
        if f.lower().endswith(".tif")
    ]

    print(
        f"{category:25s}: "
        f"{len(tif_files)} TIFF images"
    )

    total_images += len(tif_files)

print("\nTOTAL TIFF IMAGES:", total_images)

if total_images == 300:

    print("\nSUCCESS!")
    print("Exactly 300 TIFF images are present.")

else:

    print("\nWARNING!")
    print(
        "Expected 300 images but found",
        total_images
    )

print("\nNo full BigEarthNet archive was downloaded.")