import pyarrow.parquet as pq
import pandas as pd

FILE = "BigEarthNet.txt.parquet"

print("Reading dataset categories...")

pf = pq.ParquetFile(FILE)

# Read only the columns we need
table = pf.read(columns=["category", "type", "split", "input", "output", "patch_id"])
df = table.to_pandas()

print("\n" + "=" * 70)
print("CATEGORY COUNTS")
print("=" * 70)

print(df["category"].value_counts())

print("\n" + "=" * 70)
print("QUESTION TYPES")
print("=" * 70)

print(df["type"].value_counts())

print("\n" + "=" * 70)
print("UNIQUE PATCHES")
print("=" * 70)

print("Total rows:", len(df))
print("Unique patch IDs:", df["patch_id"].nunique())

print("\n" + "=" * 70)
print("SAMPLE QUESTIONS")
print("=" * 70)

for category in df["category"].dropna().unique():
    print(f"\n--- {category} ---")

    samples = df[df["category"] == category]["input"].drop_duplicates().head(3)

    for q in samples:
        print("•", q)

print("\nAnalysis complete.")