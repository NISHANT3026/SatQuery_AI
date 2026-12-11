"""
build_cdvqa.py - change-VQA data for SatQuery_AI (SIH 26167)

Source: TEOChatlas eval/CDVQA.json (questions, already downloaded)
        eval/External_images.tar.gz (6.1 GB archive holding the images)

What it does
  1. Reads CDVQA.json and splits image PAIRS into train / test
     (a pair is never in both, so the test is honest).
  2. Picks a balanced set of questions per pair (yes/no 50/50 + other answer types).
  3. Streams the archive and saves ONLY the CDVQA images it needs.
     Nothing else is written to disk, and it stops as soon as all images are found.
  4. Writes dataset/cdvqa/cdvqa_train.jsonl and cdvqa_test.jsonl.

Usage (project folder, .venv active)
  python build_cdvqa.py --dry-run     # stats and plan only, downloads nothing
  python build_cdvqa.py               # full run
"""
import argparse
import json
import random
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import requests
from tqdm import tqdm

QJSON = Path("dataset/teochat/eval/CDVQA.json")
TAR_URL = ("https://huggingface.co/datasets/jirvin16/TEOChatlas/resolve/main/"
           "eval/External_images.tar.gz")
OUT = Path("dataset/cdvqa")
IMG = OUT / "images"
SEED = 42


def clean_question(text):
    # drop the "This is a pair of satellite images ... <video>\n" prefix
    return text.split("\n", 1)[1].strip() if "\n" in text else text.replace("<video>", "").strip()


def load_items():
    data = json.load(open(QJSON, encoding="utf-8"))
    items = []
    for d in data:
        t1, t2 = d["video"][0], d["video"][1]
        items.append({
            "qid": d["id"],
            "pair_id": Path(t1).stem.rsplit("_", 1)[0],  # 07308_1.png -> 07308
            "t1": Path(t1).name, "t2": Path(t2).name,
            "question": clean_question(d["conversations"][0]["value"]),
            "answer": str(d["conversations"][1]["value"]).strip(),
        })
    return items


def pick_rows(rows, rng, k_bin, k_other):
    yes = [r for r in rows if r["answer"].lower() == "yes"]
    no = [r for r in rows if r["answer"].lower() == "no"]
    other = [r for r in rows if r["answer"].lower() not in ("yes", "no")]
    for lst in (yes, no, other):
        rng.shuffle(lst)
    k = min(k_bin, len(yes), len(no))  # equal yes and no per pair -> 50/50
    return yes[:k] + no[:k] + other[:k_other]


class Progress:
    def __init__(self, raw, bar):
        self.raw, self.bar = raw, bar

    def read(self, n=-1):
        b = self.raw.read(n)
        self.bar.update(len(b))
        return b


def stream_extract(wanted):
    IMG.mkdir(parents=True, exist_ok=True)
    need = {n for n in wanted if not (IMG / n).exists()}
    print(f"Images needed: {len(wanted):,}  already on disk: {len(wanted) - len(need):,}")
    if not need:
        return
    with requests.get(TAR_URL, stream=True, timeout=300) as r:
        r.raise_for_status()
        r.raw.decode_content = False
        bar = tqdm(total=int(r.headers.get("content-length", 0)), unit="B",
                   unit_scale=True, desc="archive")
        with tarfile.open(fileobj=Progress(r.raw, bar), mode="r|gz") as tf:
            for m in tf:
                name = Path(m.name).name
                if m.isfile() and "CDVQA/" in m.name and name in need:
                    tmp = IMG / (name + ".part")
                    tmp.write_bytes(tf.extractfile(m).read())
                    tmp.replace(IMG / name)
                    need.discard(name)
                    bar.set_postfix(left=len(need))
                    if not need:
                        break
        bar.close()
    if need:
        print(f"WARNING: {len(need)} images not found in archive, e.g. {sorted(need)[:3]}")
    else:
        print("All images found. Stopped streaming early.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--k-bin", type=int, default=4, help="yes AND no questions per pair")
    ap.add_argument("--k-other", type=int, default=3, help="non yes/no questions per pair")
    args = ap.parse_args()

    items = load_items()
    by_pair = defaultdict(list)
    for it in items:
        by_pair[it["pair_id"]].append(it)
    answers = Counter(it["answer"].lower() for it in items)

    print(f"Questions: {len(items):,}   Image pairs: {len(by_pair):,}")
    print("Top answers:", answers.most_common(12))
    yn = answers["yes"] + answers["no"]
    print(f"yes/no balance in source: yes {answers['yes'] / yn:.3f}  no {answers['no'] / yn:.3f}")

    pairs = sorted(by_pair)
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    n_test = max(100, int(len(pairs) * args.test_frac))
    split_of = {p: ("test" if i < n_test else "train") for i, p in enumerate(pairs)}

    out = {"train": [], "test": []}
    for p in pairs:
        for r in pick_rows(by_pair[p], rng, args.k_bin, args.k_other):
            out[split_of[p]].append(r)

    for s, rows in out.items():
        a = Counter(r["answer"].lower() for r in rows)
        n_yn = a["yes"] + a["no"]
        print(f"\n{s}: {len({r['pair_id'] for r in rows}):,} pairs, {len(rows):,} rows, "
              f"yes {a['yes'] / max(n_yn, 1):.2f} / no {a['no'] / max(n_yn, 1):.2f}, "
              f"other answers {len(rows) - n_yn:,}")

    wanted = {r[k] for rows in out.values() for r in rows for k in ("t1", "t2")}
    print(f"\nImages to keep: {len(wanted):,} (archive is 6.1 GB; only these are saved)")

    if args.dry_run:
        print("\nDry run only. Nothing downloaded.")
        return

    stream_extract(wanted)

    OUT.mkdir(parents=True, exist_ok=True)
    for s, rows in out.items():
        rng.shuffle(rows)
        kept = 0
        with open(OUT / f"cdvqa_{s}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                p1, p2 = IMG / r["t1"], IMG / r["t2"]
                if not (p1.exists() and p2.exists()):
                    continue
                f.write(json.dumps({
                    "id": f"cdvqa_{r['qid']}", "pair_id": r["pair_id"], "source": "cdvqa",
                    "image_t1": p1.as_posix(), "image_t2": p2.as_posix(),
                    "task": "change_vqa", "question": r["question"], "answer": r["answer"],
                }, ensure_ascii=False) + "\n")
                kept += 1
        print(f"Wrote {OUT / f'cdvqa_{s}.jsonl'}: {kept:,} rows")


if __name__ == "__main__":
    main()