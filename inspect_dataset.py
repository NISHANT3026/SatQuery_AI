import pyarrow.parquet as pq

FILE = "BigEarthNet.txt.parquet"

print("=" * 70)
print("BIGEARTHNET.TXT DATASET INSPECTION")
print("=" * 70)

print("\nOpening dataset...")

parquet_file = pq.ParquetFile(FILE)

print("\nNumber of rows:")
print(parquet_file.metadata.num_rows)

print("\nNumber of row groups:")
print(parquet_file.metadata.num_row_groups)

print("\nColumns:")
for column in parquet_file.schema.names:
    print(" -", column)

print("\nReading first 5 records...")

table = parquet_file.read_row_group(0)
df = table.to_pandas()

print("\nFirst records:")
print(df.head(5).to_string())

print("\nData types:")
print(df.dtypes)

print("\n" + "=" * 70)
print("INSPECTION COMPLETE")
print("=" * 70)