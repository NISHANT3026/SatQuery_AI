"""
build_dataset.py - SatQuery_AI dataset builder (SIH 26167)

What it does
  1. Reads the GEO-Bench-2 BigEarthNet index (28,000 patches, metadata only).
  2. Picks ~6,300 cloud-free patches spread across countries and seasons:
       train 5,500 + val 300  -> from 7 countries
       test  500              -> from Belgium, Switzerland, Luxembourg (never seen in training)
  3. Downloads ONLY those patches (optical S2 + SAR S1, about 2 GB) using
     byte-range requests. Resumable: if it stops, just run it again.
  4. Builds train / val / test JSONL from BigEarthNet.txt, 5 rows per patch:
       1 caption, 1 yes + 1 no question, 1 multiple-choice, 1 bounding box
  5. Merges your 1,000-patch pilot set into train (same recipe, rebalanced).

Usage (from the project folder, with .venv active)
  python build_dataset.py --dry-run     # shows the plan and size, downloads nothing
  python build_dataset.py               # full run
"""
import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pads
import requests
import tacoreader
from tqdm import tqdm

URL = "https://huggingface.co/datasets/aialliance/benv2/resolve/main/geobench_benv2.tortilla"
PARQUET = "BigEarthNet.txt.parquet"
PILOT_CSV = "dataset/selected_1000_agriculture.csv"
PILOT_IMG_DIR = "dataset/agriculture"
OUT = Path("dataset/benv2_subset")
TEST_COUNTRIES = ["Belgium", "Switzerland", "Luxembourg"]
SEED = 42


# ---------------------------------------------------------------- selection
def allocate(avail, total):
    """Share `total` across countries as evenly as availability allows."""
    alloc, remaining = {}, total
    keys = sorted(avail, key=avail.get)
    for i, k in enumerate(keys):
        take = min(avail[k], remaining // (len(keys) - i))
        alloc[k] = take
        remaining -= take
    return alloc


def pick_spread_seasons(df_c, n, seed):
    """Take n patches from one country, rotating through seasons."""
    groups = [g.sample(frac=1, random_state=seed) for _, g in df_c.groupby("season")]
    order, i = [], 0
    while len(order) < n and any(i < len(g) for g in groups):
        for g in groups:
            if i < len(g) and len(order) < n:
                order.append(g.index[i])
        i += 1
    return df_c.loc[order]


def select(pool, n, seed):
    alloc = allocate(pool["country"].value_counts().to_dict(), n)
    parts = [pick_spread_seasons(pool[pool["country"] == c], k, seed)
             for c, k in alloc.items() if k > 0]
    return pd.concat(parts)


# ---------------------------------------------------------------- download
_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def download_range(offset, length, dest):
    if dest.exists():
        return
    tmp = dest.with_suffix(".part")
    for attempt in range(5):
        try:
            r = session().get(URL, headers={"Range": f"bytes={offset}-{offset + length - 1}"},
                              timeout=180)
            if r.status_code != 206:
                raise RuntimeError(f"HTTP {r.status_code}, expected 206")
            if len(r.content) != length:
                raise RuntimeError(f"got {len(r.content)} bytes, expected {length}")
            tmp.write_bytes(r.content)
            tmp.replace(dest)  # atomic: a file only exists once it is complete
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def fetch_patch(ds, pos, pid):
    s1, s2 = OUT / "s1" / f"{pid}.tif", OUT / "s2" / f"{pid}.tif"
    if s1.exists() and s2.exists():
        return pid
    for attempt in range(3):
        try:
            inner = pd.DataFrame(ds.read(pos))
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    for _, r in inner.iterrows():
        name = r["tortilla:id"]
        if name in ("s1", "s2"):
            download_range(int(r["tortilla:offset"]), int(r["tortilla:length"]),
                           OUT / name / f"{pid}.tif")
    return pid


def self_test(ds, row):
    """Download one patch and open it with rasterio before the bulk run."""
    import rasterio
    pid = row.patch_id
    fetch_patch(ds, int(row.pos), pid)
    for name in ("s1", "s2"):
        with rasterio.open(OUT / name / f"{pid}.tif") as src:
            print(f"  self-test {name}: {src.count} bands, {src.width}x{src.height}, {src.dtypes[0]}")


# ---------------------------------------------------------------- QA rows
def rows_for_patch(g, rng):
    def take(df, k):
        if len(df) == 0:
            return df
        return df.sample(n=min(k, len(df)), random_state=rng.randint(0, 10**6))

    b = g[g["type"] == "binary"]
    lo = b["output"].astype(str).str.lower()
    return pd.concat([
        take(g[g["type"] == "captioning"], 1),
        take(b[lo == "yes"], 1),
        take(b[lo == "no"], 1),
        take(g[g["type"] == "mcq"], 1),
        take(g[g["type"] == "bounding box"], 1),
    ])


def summarize(name, recs):
    df = pd.DataFrame(recs)
    print(f"\n=== {name}: {len(df):,} rows, {df['patch_id'].nunique():,} patches ===")
    print("tasks:   ", df["task"].value_counts().to_dict())
    b = df[df["task"] == "binary"]["answer"].astype(str).str.lower()
    print("yes/no:  ", b.value_counts(normalize=True).round(3).to_dict())
    print("countries:", df["country"].value_counts().to_dict())
    print("seasons: ", df["season"].value_counts().to_dict())


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n-train", type=int, default=5500)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    print("1) Loading GEO-Bench index (metadata only)...")
    ds = tacoreader.load(URL)
    idx = pd.DataFrame(ds).reset_index(drop=True)
    idx["pos"] = range(len(idx))
    idx = idx[~idx["contains_cloud_or_shadow"].astype(bool)]

    pilot = pd.read_csv(PILOT_CSV)
    pilot_ids = set(pilot["patch_id"])

    wanted = set(idx["patch_id"]) | pilot_ids
    print(f"2) Reading BigEarthNet.txt rows for {len(wanted):,} patches (a few minutes)...")
    text = pads.dataset(PARQUET).to_table(
        columns=["ID", "patch_id", "input", "output", "type", "category", "season", "country"],
        filter=pc.field("patch_id").isin(pa.array(sorted(wanted))),
    ).to_pandas()

    season = text.groupby("patch_id")["season"].first()
    idx = idx[idx["patch_id"].isin(season.index) & ~idx["patch_id"].isin(pilot_ids)].copy()
    idx["season"] = idx["patch_id"].map(season)

    print("3) Selecting patches...")
    test_sel = select(idx[idx["country"].isin(TEST_COUNTRIES)], args.n_test, SEED)
    tv_sel = select(idx[~idx["country"].isin(TEST_COUNTRIES)], args.n_train + args.n_val, SEED)
    val_sel = tv_sel.sample(n=min(args.n_val, len(tv_sel)), random_state=SEED)
    train_sel = tv_sel.drop(val_sel.index)
    sel = pd.concat([train_sel.assign(our_split="train"),
                     val_sel.assign(our_split="val"),
                     test_sel.assign(our_split="test")])

    print("\nPatches per split and country:")
    print(pd.crosstab(sel["country"], sel["our_split"]).to_string())
    print("\nPatches per split and season:")
    print(pd.crosstab(sel["season"], sel["our_split"]).to_string())
    est_gb = sel["tortilla:length"].sum() / 1e9
    print(f"\nTotal: {len(sel):,} GEO-Bench patches + {len(pilot_ids):,} pilot patches")
    print(f"Estimated download: {est_gb:.2f} GB")

    if args.dry_run:
        print("\nDry run only. Nothing downloaded. Run without --dry-run to build.")
        return

    (OUT / "s1").mkdir(parents=True, exist_ok=True)
    (OUT / "s2").mkdir(parents=True, exist_ok=True)

    print("\n4) Self-test on one patch...")
    self_test(ds, sel.iloc[0])

    print(f"\n5) Downloading {len(sel):,} patches with {args.workers} workers (resumable)...")
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_patch, ds, int(r.pos), r.patch_id): r.patch_id
                for r in sel.itertuples()}
        for f in tqdm(as_completed(futs), total=len(futs)):
            try:
                f.result()
            except Exception as e:
                failed.append((futs[f], repr(e)))
    if failed:
        print(f"  {len(failed)} patches failed (rerun the script to retry). First: {failed[0]}")

    print("\n6) Building QA rows...")
    meta = {}
    for r in sel.itertuples():
        s1, s2 = OUT / "s1" / f"{r.patch_id}.tif", OUT / "s2" / f"{r.patch_id}.tif"
        if s1.exists() and s2.exists():
            meta[r.patch_id] = dict(split=r.our_split, source="geobench",
                                    s1_path=s1.as_posix(), s2_path=s2.as_posix())
    for r in pilot.itertuples():
        meta[r.patch_id] = dict(split="train", source="pilot", s1_path=None,
                                s2_path=f"{PILOT_IMG_DIR}/{r.image_filename}")

    rng = random.Random(SEED)
    out = {"train": [], "val": [], "test": []}
    for pid, g in text[text["patch_id"].isin(meta)].groupby("patch_id"):
        m = meta[pid]
        for r in rows_for_patch(g, rng).itertuples():
            out[m["split"]].append({
                "id": f"ben_{int(r.ID)}", "patch_id": pid, "source": m["source"],
                "s2_path": m["s2_path"], "s1_path": m["s1_path"],
                "task": r.type, "category": r.category,
                "question": r.input, "answer": r.output,
                "country": r.country, "season": r.season,
            })

    for split, recs in out.items():
        random.Random(SEED).shuffle(recs)
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        summarize(split, recs)

    patches = sel[sel["patch_id"].isin(meta)][
        ["patch_id", "our_split", "country", "season", "lat", "lon", "labels"]].copy()
    patches["labels"] = patches["labels"].apply(lambda x: "; ".join(map(str, x)))
    patches.to_csv(OUT / "patches.csv", index=False)

    print(f"\nDone. Files are in {OUT}: train.jsonl, val.jsonl, test.jsonl, patches.csv, s1/, s2/")


if __name__ == "__main__":
    main()