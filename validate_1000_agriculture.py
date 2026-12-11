import os
import pandas as pd
import rasterio

DATASET_DIR = r"dataset\agriculture"
CSV_FILE = os.path.join(DATASET_DIR, "samples.csv")

print("=" * 70)
print("SatQuery AI - 1,000 Agriculture Dataset Validation")
print("=" * 70)

# ---------------------------------------------------------
# 1. CSV CHECK
# ---------------------------------------------------------

df = pd.read_csv(CSV_FILE)

print("\nCSV validation")
print("-" * 40)

print(f"Records              : {len(df):,}")
print(f"Unique patch IDs     : {df['patch_id'].nunique():,}")
print(f"Unique image names   : {df['image_filename'].nunique():,}")

# ---------------------------------------------------------
# 2. TEXT CHECK
# ---------------------------------------------------------

print("\nText validation")
print("-" * 40)

print(f"Missing questions    : {df['input'].isna().sum():,}")
print(f"Missing answers      : {df['output'].isna().sum():,}")
print(f"Missing patch IDs    : {df['patch_id'].isna().sum():,}")
print(f"Missing latitude     : {df['latitude'].isna().sum():,}")
print(f"Missing longitude    : {df['longitude'].isna().sum():,}")

# ---------------------------------------------------------
# 3. IMAGE FILE CHECK
# ---------------------------------------------------------

print("\nImage validation")
print("-" * 40)

tif_files = [
    f for f in os.listdir(DATASET_DIR)
    if f.lower().endswith(".tif")
]

print(f"TIFF files found     : {len(tif_files):,}")

missing_images = []
unreadable_images = []
wrong_size = []
wrong_bands = []

for i in range(1, 1001):

    filename = f"image_{i:03d}.tif"
    path = os.path.join(DATASET_DIR, filename)

    if not os.path.exists(path):
        missing_images.append(filename)
        continue

    try:
        with rasterio.open(path) as src:

            if src.width != 120 or src.height != 120:
                wrong_size.append(
                    (filename, src.width, src.height)
                )

            if src.count != 3:
                wrong_bands.append(
                    (filename, src.count)
                )

            # Actually read the data
            src.read()

    except Exception as e:
        unreadable_images.append(
            (filename, str(e))
        )

print(f"Missing images       : {len(missing_images)}")
print(f"Unreadable images    : {len(unreadable_images)}")
print(f"Wrong dimensions     : {len(wrong_size)}")
print(f"Wrong band count     : {len(wrong_bands)}")

# ---------------------------------------------------------
# 4. IMAGE ↔ CSV MAPPING
# ---------------------------------------------------------

print("\nImage ↔ CSV mapping")
print("-" * 40)

csv_images = set(
    df["image_filename"].astype(str)
)

disk_images = set(tif_files)

missing_from_disk = csv_images - disk_images
extra_on_disk = disk_images - csv_images

print(f"CSV image records    : {len(csv_images):,}")
print(f"Images on disk       : {len(disk_images):,}")
print(f"CSV images missing   : {len(missing_from_disk):,}")
print(f"Extra disk images    : {len(extra_on_disk):,}")

# ---------------------------------------------------------
# 5. SAMPLE IMAGES
# ---------------------------------------------------------

print("\nChecking sample images")
print("-" * 40)

samples = [
    "image_001.tif",
    "image_100.tif",
    "image_250.tif",
    "image_500.tif",
    "image_750.tif",
    "image_900.tif",
    "image_1000.tif",
]

for filename in samples:

    path = os.path.join(DATASET_DIR, filename)

    try:
        with rasterio.open(path) as src:

            data = src.read()

            print(
                f"{filename:<18} "
                f"{src.width}x{src.height} | "
                f"Bands={src.count} | "
                f"CRS={src.crs}"
            )

    except Exception as e:

        print(f"{filename:<18} ERROR: {e}")

# ---------------------------------------------------------
# 6. FINAL RESULT
# ---------------------------------------------------------

success = True

if len(df) != 1000:
    success = False

if df["patch_id"].nunique() != 1000:
    success = False

if df["image_filename"].nunique() != 1000:
    success = False

if len(tif_files) != 1000:
    success = False

if missing_images:
    success = False

if unreadable_images:
    success = False

if wrong_size:
    success = False

if wrong_bands:
    success = False

if missing_from_disk:
    success = False

if extra_on_disk:
    success = False

if df["input"].isna().sum() > 0:
    success = False

if df["output"].isna().sum() > 0:
    success = False

print("\n" + "=" * 70)

if success:
    print("SUCCESS: DATASET VALIDATION PASSED")
    print("=" * 70)
    print("""
1,000 images       ✓
1,000 text records ✓
1,000 unique patches ✓
All images readable ✓
All images 120x120  ✓
All images RGB      ✓
Image/text mapping  ✓
""")
else:
    print("WARNING: DATASET VALIDATION FOUND PROBLEMS")
    print("=" * 70)

    if missing_images:
        print("Missing images:", missing_images[:10])

    if unreadable_images:
        print("Unreadable:", unreadable_images[:10])

    if wrong_size:
        print("Wrong dimensions:", wrong_size[:10])

    if wrong_bands:
        print("Wrong bands:", wrong_bands[:10])

    if missing_from_disk:
        print("CSV images missing from disk:",
              list(missing_from_disk)[:10])

print("=" * 70)