import os
import re
import pandas as pd

PARQUET_FILE = "BigEarthNet.txt.parquet"
OUTPUT_FILE = r"dataset\selected_1000_agriculture.csv"
AGRICULTURE_CSV = r"dataset\agriculture\samples.csv"

TARGET_PATCHES = 1000

# Agriculture-related BigEarthNet land-cover classes
AGRICULTURE_TERMS = [
    "arable land",
    "pastures",
    "permanent crops",
    "complex cultivation patterns",
    "land principally occupied by agriculture",
]

print("=" * 60)
print("SatQuery AI - 1,000 Agriculture Patch Selector")
print("=" * 60)

print("\nLoading BigEarthNet.txt.parquet...")
df = pd.read_parquet(PARQUET_FILE)

print(f"Total annotation rows: {len(df):,}")

# Make sure required columns exist
required = ["patch_id", "s1_name", "input", "output"]
missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Combine text fields for agriculture search
df["search_text"] = (
    df["input"].fillna("").astype(str)
    + " "
    + df["output"].fillna("").astype(str)
).str.lower()

print("\nSearching for agriculture-related annotations...")

mask = False

for term in AGRICULTURE_TERMS:
    current = df["search_text"].str.contains(
        re.escape(term),
        regex=True,
        na=False
    )

    count = current.sum()
    print(f"{term:<45} {count:,}")

    mask = mask | current

agri = df[mask].copy()

print(f"\nAgriculture-related annotation rows: {len(agri):,}")

# One record per unique satellite patch
agri = agri.drop_duplicates(subset="patch_id")

print(f"Unique agriculture candidate patches: {len(agri):,}")

if len(agri) < TARGET_PATCHES:
    raise RuntimeError(
        f"Only {len(agri)} unique agriculture candidates found. "
        f"Cannot select {TARGET_PATCHES}."
    )

# Deterministic selection
agri = agri.sort_values("patch_id").head(TARGET_PATCHES).copy()

# Add image names
agri["image_filename"] = [
    f"image_{i:03d}.tif"
    for i in range(1, len(agri) + 1)
]

# Keep useful columns
columns = [
    "image_filename",
    "patch_id",
    "s1_name",
    "input",
    "output",
    "split",
    "latitude",
    "longitude",
    "country",
    "season",
    "climate_zone",
    "search_text",
]

columns = [c for c in columns if c in agri.columns]

agri = agri[columns]

# Save master CSV
os.makedirs("dataset", exist_ok=True)
os.makedirs(r"dataset\agriculture", exist_ok=True)

agri.to_csv(OUTPUT_FILE, index=False)
agri.to_csv(AGRICULTURE_CSV, index=False)

print("\n" + "=" * 60)
print("SELECTION COMPLETE")
print("=" * 60)

print(f"Selected records       : {len(agri):,}")
print(f"Unique patch IDs       : {agri['patch_id'].nunique():,}")
print(f"Output                 : {OUTPUT_FILE}")
print(f"Agriculture CSV        : {AGRICULTURE_CSV}")

print("\nFirst 5 records:")
print(
    agri[
        ["image_filename", "patch_id", "input", "output"]
    ].head(5).to_string(index=False)
)

print("\nSUCCESS: 1,000 agriculture patches selected.")