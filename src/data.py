from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "dataset"


def project_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def read_jsonl(path: str | Path) -> list[dict]:
    full = project_path(path)
    with full.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: str | Path) -> Iterable[dict]:
    full = project_path(path)
    with full.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_json(path: str | Path, data: object) -> None:
    full = project_path(path)
    full.parent.mkdir(parents=True, exist_ok=True)
    with full.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def load_patches(path: str | Path = "dataset/benv2_subset/patches.csv") -> dict[str, dict]:
    full = project_path(path)
    with full.open(newline="", encoding="utf-8") as f:
        return {row["patch_id"]: row for row in csv.DictReader(f)}


def patch_id_from_path(path: str | Path) -> str:
    return Path(path).stem


def pair_id_from_path(path: str | Path) -> str:
    stem = Path(path).stem
    return stem.rsplit("_", 1)[0]


@dataclass
class DatasetIndex:
    ben_rows: list[dict]
    ben_eval_rows: list[dict]
    cdvqa_rows: list[dict]
    cdvqa_eval_rows: list[dict]
    router_train: list[dict]
    router_test: list[dict]
    patches: dict[str, dict]
    ben_by_patch: dict[str, list[dict]]
    cdvqa_by_pair: dict[str, list[dict]]

    @classmethod
    def load(cls) -> "DatasetIndex":
        ben_rows: list[dict] = []
        ben_eval_rows: list[dict] = []
        for split in ["train", "val"]:
            path = DATASET_ROOT / "benv2_subset" / f"{split}.jsonl"
            if path.exists():
                ben_rows.extend(read_jsonl(path))
        test_path = DATASET_ROOT / "benv2_subset" / "test.jsonl"
        if test_path.exists():
            ben_eval_rows = read_jsonl(test_path)

        cdvqa_rows: list[dict] = []
        cdvqa_eval_rows: list[dict] = []
        train_path = DATASET_ROOT / "cdvqa" / "cdvqa_train.jsonl"
        test_path = DATASET_ROOT / "cdvqa" / "cdvqa_test.jsonl"
        if train_path.exists():
            cdvqa_rows = read_jsonl(train_path)
        if test_path.exists():
            cdvqa_eval_rows = read_jsonl(test_path)

        router_train = read_jsonl("dataset/router/router_train.jsonl")
        router_test = read_jsonl("dataset/router/router_test.jsonl")
        patches = load_patches()

        ben_by_patch: dict[str, list[dict]] = defaultdict(list)
        for row in ben_rows:
            ben_by_patch[row["patch_id"]].append(row)

        cdvqa_by_pair: dict[str, list[dict]] = defaultdict(list)
        for row in cdvqa_rows:
            cdvqa_by_pair[row["pair_id"]].append(row)

        return cls(
            ben_rows=ben_rows,
            ben_eval_rows=ben_eval_rows,
            cdvqa_rows=cdvqa_rows,
            cdvqa_eval_rows=cdvqa_eval_rows,
            router_train=router_train,
            router_test=router_test,
            patches=patches,
            ben_by_patch=dict(ben_by_patch),
            cdvqa_by_pair=dict(cdvqa_by_pair),
        )


def dataset_summary() -> dict:
    files = {
        "ben_train": "dataset/benv2_subset/train.jsonl",
        "ben_val": "dataset/benv2_subset/val.jsonl",
        "ben_test": "dataset/benv2_subset/test.jsonl",
        "cdvqa_train": "dataset/cdvqa/cdvqa_train.jsonl",
        "cdvqa_test": "dataset/cdvqa/cdvqa_test.jsonl",
        "router_train": "dataset/router/router_train.jsonl",
        "router_test": "dataset/router/router_test.jsonl",
    }
    counts = {}
    for name, path in files.items():
        full = project_path(path)
        counts[name] = sum(1 for _ in full.open(encoding="utf-8")) if full.exists() else 0

    dirs = {
        "s2_images": "dataset/benv2_subset/s2",
        "s1_images": "dataset/benv2_subset/s1",
        "cdvqa_images": "dataset/cdvqa/images",
        "spot_checks": "dataset/spot_check",
    }
    for name, path in dirs.items():
        full = project_path(path)
        counts[name] = len([p for p in full.iterdir() if p.is_file()]) if full.exists() else 0

    task_counts = Counter(row.get("task", "unknown") for row in iter_jsonl("dataset/benv2_subset/train.jsonl"))
    counts["ben_train_tasks"] = dict(sorted(task_counts.items()))
    return counts


def load_rgb(path: str | Path):
    import numpy as np
    import rasterio

    full = project_path(path)
    with rasterio.open(full) as src:
        if src.count >= 12:
            arr = src.read([4, 3, 2]).astype("float32")
        elif src.count >= 3:
            arr = src.read([1, 2, 3]).astype("float32")
        else:
            arr = np.repeat(src.read(1).astype("float32")[None], 3, axis=0)

    bands = []
    for band in arr:
        lo, hi = np.nanpercentile(band, (2, 98))
        bands.append(np.clip((band - lo) / (hi - lo + 1e-9), 0, 1))
    return np.nan_to_num(np.dstack(bands), nan=0, posinf=1, neginf=0)


def load_sar(path: str | Path):
    import numpy as np
    import rasterio

    full = project_path(path)
    with rasterio.open(full) as src:
        band = src.read(1).astype("float32")
    lo, hi = np.nanpercentile(band, (2, 98))
    return np.clip((band - lo) / (hi - lo + 1e-9), 0, 1)

