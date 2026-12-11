import pyarrow.parquet as pq
import pandas as pd
import re
from pathlib import Path

FILE = "BigEarthNet.txt.parquet"

OUTPUT_DIR = Path("dataset")
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("SATQUERY AI - 300 SAMPLE SELECTOR")
print("=" * 70)

print("\nReading required columns...")

table = pq.read_table(
    FILE,
    columns=[
        "patch_id",
        "s1_name",
        "input",
        "output",
        "type",
        "category",
        "split",
        "latitude",
        "longitude",
        "country",
        "season",
        "climate_zone",
    ],
)

df = table.to_pandas()

print("Total annotation rows:", len(df))
print("Unique patches:", df["patch_id"].nunique())


# ---------------------------------------------------------
# LAND-COVER KEYWORDS
# ---------------------------------------------------------

categories = {
    "urban": [
        "urban fabric",
        "industrial or commercial units",
        "construction sites",
        "continuous urban fabric",
        "discontinuous urban fabric",
    ],

    "agriculture": [
        "arable land",
        "pastures",
        "permanent crops",
        "complex cultivation patterns",
        "land principally occupied by agriculture",
    ],

    "forest": [
        "broad-leaved forest",
        "coniferous forest",
        "mixed forest",
        "forest",
    ],

    "water": [
        "inland waters",
        "coastal waters",
        "water bodies",
        "sea and ocean",
        "water",
    ],

    "roads_infrastructure": [
        "road and rail networks",
        "roads",
        "railways",
        "airports",
        "port areas",
        "industrial",
    ],
}


# ---------------------------------------------------------
# SEARCH TEXT
# ---------------------------------------------------------

df["search_text"] = (
    df["input"].fillna("").astype(str)
    + " "
    + df["output"].fillna("").astype(str)
).str.lower()


# ---------------------------------------------------------
# SELECT UNIQUE PATCHES
# ---------------------------------------------------------

selected = {}

for name, keywords in categories.items():

    print(f"\nSearching for {name} samples...")

    pattern = "|".join(re.escape(k) for k in keywords)

    matches = df[df["search_text"].str.contains(
        pattern,
        regex=True,
        na=False
    )]

    # Unique patches only
    unique = matches.drop_duplicates("patch_id")

    # Take 50
    samples = unique.head(50).copy()

    selected[name] = samples

    print("Matching unique patches:", len(unique))
    print("Selected:", len(samples))


# ---------------------------------------------------------
# MIXED LANDSCAPE
# ---------------------------------------------------------

print("\nSearching for mixed landscapes...")

# Count how many different requested categories are associated
# with each patch.

patch_category_counts = {}

for name, keywords in categories.items():

    pattern = "|".join(re.escape(k) for k in keywords)

    matches = df[df["search_text"].str.contains(
        pattern,
        regex=True,
        na=False
    )]

    for patch in matches["patch_id"].drop_duplicates():

        if patch not in patch_category_counts:
            patch_category_counts[patch] = set()

        patch_category_counts[patch].add(name)


mixed_patches = [
    patch
    for patch, cats in patch_category_counts.items()
    if len(cats) >= 3
]

mixed = df[
    df["patch_id"].isin(mixed_patches)
].drop_duplicates("patch_id").head(50).copy()

selected["mixed"] = mixed

print("Mixed landscape candidates:", len(mixed_patches))
print("Selected:", len(mixed))


# ---------------------------------------------------------
# SAVE EACH CATEGORY
# ---------------------------------------------------------

print("\nSaving selected datasets...")

all_samples = []

for category_name, samples in selected.items():

    folder = OUTPUT_DIR / category_name
    folder.mkdir(exist_ok=True)

    output_file = folder / "samples.csv"

    samples.drop(
        columns=["search_text"],
        errors="ignore"
    ).to_csv(output_file, index=False)

    print(
        f"{category_name:25s} -> "
        f"{len(samples):3d} samples -> {output_file}"
    )

    all_samples.append(
        samples.assign(selected_category=category_name)
    )


# ---------------------------------------------------------
# COMBINE
# ---------------------------------------------------------

combined = pd.concat(all_samples, ignore_index=True)

combined = combined.drop_duplicates(
    subset=["selected_category", "patch_id"]
)

combined.to_csv(
    OUTPUT_DIR / "selected_300_samples.csv",
    index=False
)


# ---------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

for category_name, samples in selected.items():
    print(f"{category_name:25s}: {len(samples)}")

print("-" * 70)
print("Total selected records:", len(combined))
print(
    "Unique satellite patches:",
    combined["patch_id"].nunique()
)

print("\nFiles created inside:")
print(OUTPUT_DIR.resolve())

print("\nSelection complete.")