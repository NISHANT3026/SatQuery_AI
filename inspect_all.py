"""Inspect BigEarthNet.txt, your pilot CSV, and the remote GEO-Bench file.
Run:  python inspect_all.py > inspect_output.txt 2>&1
"""
import traceback
import pandas as pd
import pyarrow.dataset as pads
import pyarrow.compute as pc

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 120)
PARQUET = "BigEarthNet.txt.parquet"


def counts(df, cols):
    for c in cols:
        if c in df.columns:
            print(f"\n--- {c} ---")
            print(df[c].value_counts().head(30).to_string())


print("=" * 60 + "\nPART 1: BigEarthNet.txt\n" + "=" * 60)
try:
    df = pd.read_parquet(PARQUET, columns=["patch_id", "output", "type", "category",
                                            "split", "country", "season"])
    print("Rows:", len(df), "| Distinct patches:", df["patch_id"].nunique())
    counts(df, ["type", "category", "split", "country", "season"])
    b = df[df["type"] == "binary"]
    print("\n--- yes/no balance (binary) ---")
    print(b["output"].astype(str).str.lower().value_counts(normalize=True).head(5).round(3).to_string())
    types = df["type"].unique().tolist()
    del df, b

    print("\n--- one example per type ---")
    dset = pads.dataset(PARQUET)
    for t in types:
        r = dset.scanner(columns=["type", "category", "input", "output"],
                         filter=pc.field("type") == t).head(1).to_pandas().iloc[0]
        print(f"\n[{r['type']} / {r['category']}]")
        print("Q:", str(r["input"])[:300])
        print("A:", str(r["output"])[:300])
except Exception:
    traceback.print_exc()

print("\n" + "=" * 60 + "\nPART 2: Your pilot CSV\n" + "=" * 60)
try:
    mine = pd.read_csv("dataset/selected_1000_agriculture.csv")
    print("Rows:", len(mine), "| Distinct patches:", mine["patch_id"].nunique())
    counts(mine, ["type", "category", "split", "country", "season"])
    mb = mine[mine["type"] == "binary"]
    print("\n--- yes/no balance (binary) ---")
    print(mb["output"].astype(str).str.lower().value_counts(normalize=True).round(3).to_string())
except Exception:
    traceback.print_exc()

print("\n" + "=" * 60 + "\nPART 3: GEO-Bench benv2 (remote, index only)\n" + "=" * 60)
try:
    import tacoreader
    print("tacoreader version:", getattr(tacoreader, "__version__", "unknown"))
    URL = "https://huggingface.co/datasets/aialliance/benv2/resolve/main/geobench_benv2.tortilla"
    ds = tacoreader.load(URL)
    print("Type:", type(ds))
    print("Samples:", len(ds))
    print("Columns:", list(ds.columns))
    print(ds.head(3).T)
    for c in ds.columns:
        try:
            n = ds[c].nunique()
            if 1 < n < 30:
                print(f"\n--- {c} ({n} values) ---")
                print(ds[c].value_counts().to_string())
        except Exception:
            pass
    print("\nReading sample 0 ...")
    s = ds.read(0)
    print("read(0) returned:", type(s))
    print(s.T if hasattr(s, "T") else s)
except Exception:
    traceback.print_exc()