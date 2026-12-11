import os
import re
import pandas as pd

PARQUET_FILE = "BigEarthNet.txt.parquet"

AGRICULTURE_DIR = r"dataset\agriculture"
OLD_CSV = os.path.join(AGRICULTURE_DIR, "samples.csv")
NEW_CSV = os.path.join(AGRICULTURE_DIR, "samples_1000_final.csv")
ROOT_CSV = r"dataset\selected_1000_agriculture.csv"

TARGET_TOTAL = 1000

AGRICULTURE_TERMS = [
    "arable land",
    "pastures",
    "permanent crops",
    "complex cultivation patterns",
    "land principally occupied by agriculture",
]

print("=" * 70)
print("SatQuery AI - Build Final 1,000 Agriculture Dataset")
print("=" * 70)

# ---------------------------------------------------------
# 1. READ EXISTING 50-IMAGE CSV
# ---------------------------------------------------------

if not os.path.exists(OLD_CSV):
    raise FileNotFoundError(
        f"\nExisting CSV not found:\n{OLD_CSV}\n"
        "Make sure you are running this from the SatQuery_AI folder."
    )

print("\nReading existing agriculture samples.csv...")

old = pd.read_csv(OLD_CSV)

print(f"Existing CSV records: {len(old)}")

if "patch_id" not in old.columns:
    raise ValueError("Existing CSV does not contain 'patch_id'.")

if "image_filename" not in old.columns:
    raise ValueError("Existing CSV does not contain 'image_filename'.")

# ---------------------------------------------------------
# 2. CHECK EXISTING TIFF FILES
# ---------------------------------------------------------

existing_files = []

for filename in old["image_filename"]:
    path = os.path.join(AGRICULTURE_DIR, str(filename))

    if os.path.exists(path):
        existing_files.append(filename)

print(f"Existing TIFF files found: {len(existing_files)}")

if len(existing_files) != 50:
    print("\nWARNING:")
    print("Expected approximately 50 existing TIFF images.")
    print(f"Found: {len(existing_files)}")

# Keep only records whose images actually exist
old_existing = old[
    old["image_filename"].astype(str).isin(
        [str(x) for x in existing_files]
    )
].copy()

print(f"Records preserved: {len(old_existing)}")

# ---------------------------------------------------------
# 3. LOAD BIGEARTHNET.TXT
# ---------------------------------------------------------

print("\nLoading BigEarthNet.txt.parquet...")
df = pd.read_parquet(PARQUET_FILE)

print(f"Total annotation rows: {len(df):,}")

required = ["patch_id", "s1_name", "input", "output"]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# ---------------------------------------------------------
# 4. FIND AGRICULTURE RECORDS
# ---------------------------------------------------------

print("\nSearching agriculture annotations...")

df["search_text"] = (
    df["input"].fillna("").astype(str)
    + " "
    + df["output"].fillna("").astype(str)
).str.lower()

mask = False

for term in AGRICULTURE_TERMS:
    current = df["search_text"].str.contains(
        re.escape(term),
        regex=True,
        na=False
    )

    mask = mask | current

agri = df[mask].copy()

print(f"Agriculture annotation rows: {len(agri):,}")

# ---------------------------------------------------------
# 5. REMOVE PATCHES ALREADY IN THE EXISTING 50
# ---------------------------------------------------------

existing_patch_ids = set(
    old_existing["patch_id"].astype(str)
)

agri["patch_id"] = agri["patch_id"].astype(str)

new_candidates = agri[
    ~agri["patch_id"].isin(existing_patch_ids)
].copy()

# One record per unique patch
new_candidates = new_candidates.drop_duplicates(
    subset="patch_id"
)

print(
    f"New unique agriculture candidates available: "
    f"{len(new_candidates):,}"
)

needed = TARGET_TOTAL - len(old_existing)

print(f"New patches required: {needed}")

if len(new_candidates) < needed:
    raise RuntimeError(
        f"Not enough new agriculture patches. "
        f"Need {needed}, found {len(new_candidates)}."
    )

# ---------------------------------------------------------
# 6. SELECT NEW PATCHES
# ---------------------------------------------------------

new_records = (
    new_candidates
    .sort_values("patch_id")
    .head(needed)
    .copy()
)

# ---------------------------------------------------------
# 7. NORMALIZE IMAGE FILENAMES
# ---------------------------------------------------------

new_records["image_filename"] = [
    f"image_{i:03d}.tif"
    for i in range(
        len(old_existing) + 1,
        TARGET_TOTAL + 1
    )
]

# ---------------------------------------------------------
# 8. MAKE SURE OLD FILES KEEP THEIR ORIGINAL NAMES
# ---------------------------------------------------------

old_existing["image_filename"] = (
    old_existing["image_filename"].astype(str)
)

# ---------------------------------------------------------
# 9. COMBINE OLD + NEW
# ---------------------------------------------------------

final = pd.concat(
    [old_existing, new_records],
    ignore_index=True
)

# ---------------------------------------------------------
# 10. FINAL VALIDATION
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("VALIDATING FINAL DATASET")
print("=" * 70)

print(f"Total records       : {len(final):,}")
print(f"Unique patch IDs    : {final['patch_id'].nunique():,}")
print(
    f"Unique image names  : "
    f"{final['image_filename'].nunique():,}"
)

if len(final) != 1000:
    raise RuntimeError(
        f"ERROR: Final dataset has {len(final)} records, "
        "not 1,000."
    )

if final["patch_id"].nunique() != 1000:
    raise RuntimeError(
        "ERROR: Duplicate patch IDs detected."
    )

if final["image_filename"].nunique() != 1000:
    raise RuntimeError(
        "ERROR: Duplicate image filenames detected."
    )

# ---------------------------------------------------------
# 11. REORDER IMAGE NAMES
# ---------------------------------------------------------

# Existing 50 remain image_001 ... image_050.
# New records become image_051 ... image_1000.

final = final.sort_values(
    by="image_filename",
    key=lambda s: s.str.extract(r"(\d+)")[0].astype(int)
).reset_index(drop=True)

# ---------------------------------------------------------
# 12. SAVE
# ---------------------------------------------------------

final.to_csv(NEW_CSV, index=False)

# Also replace the working agriculture samples.csv
final.to_csv(OLD_CSV, index=False)

# Root-level master CSV
final.to_csv(ROOT_CSV, index=False)

# ---------------------------------------------------------
# 13. CHECK EXISTING 50 FILES
# ---------------------------------------------------------

print("\nChecking existing image files...")

missing_existing = []

for i in range(1, 51):
    filename = f"image_{i:03d}.tif"
    path = os.path.join(AGRICULTURE_DIR, filename)

    if not os.path.exists(path):
        missing_existing.append(filename)

if missing_existing:
    print("WARNING - missing existing files:")
    for f in missing_existing:
        print(" ", f)
else:
    print("Existing image_001.tif through image_050.tif: OK")

# ---------------------------------------------------------
# 14. FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("SUCCESS - FINAL 1,000 AGRICULTURE RECORDS CREATED")
print("=" * 70)

print(f"""
Existing images preserved : {len(old_existing)}
New records added         : {len(new_records)}
Total records             : {len(final)}

Existing images:
    image_001.tif
    ...
    image_050.tif

New images to download:
    image_051.tif
    ...
    image_1000.tif

Files created:
    {NEW_CSV}
    {ROOT_CSV}

The existing 50 TIFF images were NOT deleted.
Only 950 additional images are required.
""")