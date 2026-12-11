from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_rgb, load_sar


def save_png(array: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if array.ndim == 2:
        data = (array * 255).clip(0, 255).astype("uint8")
        image = Image.fromarray(data, mode="L").convert("RGB")
    else:
        data = (array * 255).clip(0, 255).astype("uint8")
        image = Image.fromarray(data, mode="RGB")
    image = image.resize((360, 360), Image.Resampling.BICUBIC)
    image.save(out_path, "PNG", optimize=True)


def export_folder(source: Path, target: Path, kind: str, limit: int | None) -> int:
    files = sorted(source.glob("*.tif"))
    if limit is not None:
        files = files[:limit]
    count = 0
    for tif in files:
        out = target / f"{tif.stem}.png"
        if out.exists():
            count += 1
            continue
        rel = tif.relative_to(ROOT)
        if kind == "s1":
            save_png(load_sar(rel), out)
        else:
            save_png(load_rgb(rel), out)
        count += 1
        if count % 250 == 0:
            print(f"{kind}: {count}/{len(files)} previews ready", flush=True)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PNG previews for Sentinel GeoTIFF files.")
    parser.add_argument("--limit", type=int, default=None, help="Only export the first N S1 and S2 images.")
    args = parser.parse_args()

    s2_count = export_folder(
        ROOT / "dataset" / "benv2_subset" / "s2",
        ROOT / "previews" / "benv2_subset" / "s2",
        "s2",
        args.limit,
    )
    s1_count = export_folder(
        ROOT / "dataset" / "benv2_subset" / "s1",
        ROOT / "previews" / "benv2_subset" / "s1",
        "s1",
        args.limit,
    )
    print(f"Done. Exported/verified {s2_count} S2 previews and {s1_count} S1 previews.")
    print("Open PNG previews from:")
    print(str(ROOT / "previews" / "benv2_subset" / "s2"))
    print(str(ROOT / "previews" / "benv2_subset" / "s1"))


if __name__ == "__main__":
    main()
