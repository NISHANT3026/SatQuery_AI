"""
spot_check.py - saves random samples as PNGs in dataset/spot_check/
with the question and answer underneath. Bounding boxes drawn in red.
"""
import json
import random
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

OUT = Path("dataset/spot_check")
rng = random.Random()


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def stretch(a):
    lo, hi = np.nanpercentile(a, (2, 98))
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


def load_rgb(path):
    with rasterio.open(path) as src:
        n = src.count
        if n >= 4:
            a = src.read([4, 3, 2]).astype("float32")
        elif n == 3:
            a = src.read([1, 2, 3]).astype("float32")
        else:
            a = np.repeat(src.read(1).astype("float32")[None], 3, 0)
    return np.dstack([stretch(b) for b in a])


def load_sar(path):
    with rasterio.open(path) as src:
        return stretch(src.read(1).astype("float32"))


def draw_box(ax, answer, w, h):
    try:
        (x1, y1), (x2, y2) = [map(float, p.split()) for p in answer.strip("[] ").split(",")]
        ax.add_patch(plt.Rectangle((x1 * w, y1 * h), (x2 - x1) * w, (y2 - y1) * h,
                                   fill=False, edgecolor="red", linewidth=2))
    except Exception:
        pass


def caption(fig, r):
    txt = f"[{r['task']}] Q: {r['question']}\nA: {r['answer']}"
    fig.text(0.02, 0.02, "\n".join(textwrap.wrap(txt, 110))[:900], fontsize=8, va="bottom")


def ben_sample(r, name):
    panels = [("optical (S2)", load_rgb(r["s2_path"]))]
    if r.get("s1_path"):
        panels.append(("SAR VV (S1)", load_sar(r["s1_path"])))
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 6.5))
    axes = np.atleast_1d(axes)
    for ax, (t, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(f"{t} | {r['country']}, {r['season']}", fontsize=9)
        ax.axis("off")
        if r["task"] == "bounding box":
            draw_box(ax, str(r["answer"]), img.shape[1], img.shape[0])
    fig.subplots_adjust(bottom=0.3)
    caption(fig, r)
    fig.savefig(OUT / name, dpi=110)
    plt.close(fig)


def cdvqa_sample(r, name):
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.5))
    for ax, key, t in zip(axes, ("image_t1", "image_t2"), ("before", "after")):
        ax.imshow(plt.imread(r[key]))
        ax.set_title(t)
        ax.axis("off")
    fig.subplots_adjust(bottom=0.3)
    caption(fig, r)
    fig.savefig(OUT / name, dpi=110)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ben = read_jsonl("dataset/benv2_subset/train.jsonl")
    for task in ("binary", "mcq", "captioning", "bounding box"):
        for i, r in enumerate(rng.sample([x for x in ben if x["task"] == task], 2)):
            ben_sample(r, f"ben_{task.replace(' ', '_')}_{i}.png")
    pilot = [x for x in ben if x["source"] == "pilot"]
    ben_sample(rng.choice(pilot), "ben_pilot.png")
    cd = read_jsonl("dataset/cdvqa/cdvqa_train.jsonl")
    for i, r in enumerate(rng.sample(cd, 3)):
        cdvqa_sample(r, f"cdvqa_{i}.png")
    print(f"Saved {len(list(OUT.iterdir()))} images to {OUT}")


if __name__ == "__main__":
    main()