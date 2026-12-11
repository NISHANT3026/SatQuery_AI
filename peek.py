import traceback
import pandas as pd
import tacoreader

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 120)

URL = "https://huggingface.co/datasets/aialliance/benv2/resolve/main/geobench_benv2.tortilla"
ds = tacoreader.load(URL)
df = pd.DataFrame(ds)  # plain copy, avoids the .T crash

print("Samples:", len(df))
print("Columns:", list(df.columns))

for i in range(3):
    print(f"\n--- row {i} ---")
    print(df.iloc[i].to_string())

for c in df.columns:
    try:
        n = df[c].nunique()
        if 1 < n < 30:
            print(f"\n--- {c} ({n} values) ---")
            print(df[c].value_counts().to_string())
    except Exception:
        pass

print("\nReading sample 0 ...")
try:
    s = ds.read(0)
    print("type:", type(s))
    if hasattr(s, "columns"):
        s2 = pd.DataFrame(s)
        print("Columns:", list(s2.columns))
        for i in range(len(s2)):
            print(f"\n--- part {i} ---")
            print(s2.iloc[i].to_string())
    else:
        print(s)
except Exception:
    traceback.print_exc()