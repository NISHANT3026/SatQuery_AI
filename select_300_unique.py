import os
import re
import random
import pandas as pd
import pyarrow.parquet as pq

# ============================================================
# CONFIGURATION
# ============================================================

PARQUET_FILE = "BigEarthNet.txt.parquet"
OUTPUT_DIR = "dataset"

SAMPLES_PER_CATEGORY = 50
TOTAL_REQUIRED = 300

RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# ============================================================
# CATEGORY KEYWORDS
# ============================================================

CATEGORY_KEYWORDS = {
    "urban": [
        "urban fabric",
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
    ],

    "water": [
        "inland waters",
        "coastal waters",
        "marine waters",
        "inland wetlands",
    ],

    "roads_infrastructure": [
        "industrial or commercial units",
        "urban fabric",
    ],
}


# ============================================================
# LOAD ONLY REQUIRED COLUMNS
# ============================================================

print("\nLoading BigEarthNet.txt.parquet...")

columns = [
    "s1_name",
    "patch_id",
    "input",
    "output",
    "split",
    "latitude",
    "longitude",
    "country",
    "season",
    "climate_zone",
]

table = pq.read_table(
    PARQUET_FILE,
    columns=columns
)

df = table.to_pandas()

print(f"Annotation rows loaded: {len(df):,}")

# ============================================================
# BUILD SEARCH TEXT
# ============================================================

df["search_text"] = (
    df["input"].fillna("").astype(str)
    + " "
    + df["output"].fillna("").astype(str)
).str.lower()

# ============================================================
# CREATE ONE RECORD PER UNIQUE PATCH
# ============================================================

print("\nCreating unique patch metadata...")

patch_df = (
    df.sort_values("patch_id")
      .drop_duplicates(subset=["patch_id"])
      .copy()
)

print(f"Unique BigEarthNet patches: {len(patch_df):,}")

# ============================================================
# FIND PATCHES FOR EACH CATEGORY
# ============================================================

category_candidates = {}

for category, keywords in CATEGORY_KEYWORDS.items():

    pattern = "|".join(
        re.escape(keyword)
        for keyword in keywords
    )

    mask = df["search_text"].str.contains(
        pattern,
        regex=True,
        na=False
    )

    matching_patch_ids = set(
        df.loc[mask, "patch_id"]
    )

    candidates = patch_df[
        patch_df["patch_id"].isin(matching_patch_ids)
    ].copy()

    candidates = candidates.sample(
        frac=1,
        random_state=RANDOM_SEED
    )

    category_candidates[category] = candidates

    print(
        f"{category:25s}: "
        f"{len(candidates):,} candidate patches"
    )

# ============================================================
# MIXED LANDSCAPE
# ============================================================

print("\nFinding mixed-landscape patches...")

category_masks = {}

for category, keywords in CATEGORY_KEYWORDS.items():

    pattern = "|".join(
        re.escape(keyword)
        for keyword in keywords
    )

    category_masks[category] = df["search_text"].str.contains(
        pattern,
        regex=True,
        na=False
    )

patch_category_map = {}

for category, mask in category_masks.items():

    ids = set(df.loc[mask, "patch_id"])

    for patch_id in ids:
        patch_category_map.setdefault(
            patch_id,
            set()
        ).add(category)

mixed_ids = {
    patch_id
    for patch_id, categories in patch_category_map.items()
    if len(categories) >= 3
}

mixed_candidates = patch_df[
    patch_df["patch_id"].isin(mixed_ids)
].copy()

mixed_candidates = mixed_candidates.sample(
    frac=1,
    random_state=RANDOM_SEED
)

category_candidates["mixed"] = mixed_candidates

print(
    f"{'mixed':25s}: "
    f"{len(mixed_candidates):,} candidate patches"
)

# ============================================================
# SELECT 300 UNIQUE PATCHES
# ============================================================

selected = {}
used_patch_ids = set()

for category in [
    "urban",
    "agriculture",
    "forest",
    "water",
    "roads_infrastructure",
    "mixed",
]:

    candidates = category_candidates[category]

    selected_rows = []

    for _, row in candidates.iterrows():

        patch_id = row["patch_id"]

        if patch_id in used_patch_ids:
            continue

        selected_rows.append(row)
        used_patch_ids.add(patch_id)

        if len(selected_rows) == SAMPLES_PER_CATEGORY:
            break

    selected[category] = pd.DataFrame(selected_rows)

    print(
        f"{category:25s}: "
        f"{len(selected_rows)} selected"
    )

# ============================================================
# VALIDATION
# ============================================================

print("\nValidating selection...")

combined = pd.concat(
    selected.values(),
    ignore_index=True
)

unique_count = combined["patch_id"].nunique()

print(f"\nTotal records:        {len(combined)}")
print(f"Unique patch IDs:     {unique_count}")

if len(combined) != TOTAL_REQUIRED:
    raise RuntimeError(
        f"ERROR: Expected {TOTAL_REQUIRED} records "
        f"but obtained {len(combined)}."
    )

if unique_count != TOTAL_REQUIRED:
    raise RuntimeError(
        f"ERROR: Expected {TOTAL_REQUIRED} unique patches "
        f"but obtained {unique_count}."
    )

print("\nSUCCESS: 300 UNIQUE patches selected!")

# ============================================================
# SAVE FILES
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

for category, category_df in selected.items():

    category_dir = os.path.join(
        OUTPUT_DIR,
        category
    )

    os.makedirs(category_dir, exist_ok=True)

    output_file = os.path.join(
        category_dir,
        "samples.csv"
    )

    category_df.to_csv(
        output_file,
        index=False
    )

# Combined manifest
combined_file = os.path.join(
    OUTPUT_DIR,
    "selected_300_unique.csv"
)

combined.to_csv(
    combined_file,
    index=False
)

print("\nFiles created:")

print(
    f"  {combined_file}"
)

for category in selected:

    print(
        f"  {OUTPUT_DIR}\\{category}\\samples.csv"
    )

print("\nDone.")