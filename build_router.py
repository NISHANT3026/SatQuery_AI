"""
build_router.py - training data for the agent router (SIH 26167)

Labels:
  vqa        single-image question (yes/no, count, area, class)
  caption    describe / summarise the scene
  grounding  locate something, give a box
  change     compare two dates (bi-temporal)
  fusion     needs SAR / radar, or optical + SAR together

Half of each label comes from real dataset questions, half from
user-style templates. Test uses templates never seen in training.

Usage:  python build_router.py
Output: dataset/router/router_train.jsonl
        dataset/router/router_test.jsonl
"""
import json
import random
from pathlib import Path

SEED = 42
N_TRAIN = 100   # per label -> 500 train rows
N_TEST = 20     # per label -> 100 test rows
OUT = Path("dataset/router")
BEN = Path("dataset/benv2_subset")
CDV = Path("dataset/cdvqa")

LAND = [
    "arable land", "pastures", "coniferous forest",
    "broad-leaved forest", "mixed forest", "water bodies",
    "urban fabric", "wetlands", "orchards", "industrial units",
    "beaches", "marine waters", "farmland", "crop fields",
]
CHANGE = [
    "buildings", "trees", "water", "low vegetation",
    "bare ground", "roads", "farmland",
]
YEARS = [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]

# The LAST 3 templates of every label are used ONLY for test.
T = {
    "vqa": [
        "Is there any {c} in this image?",
        "How much of the area is covered by {c}?",
        "Does {c} border {c2} here?",
        "Are there more than {n} patches of {c} in this scene?",
        "Which land cover type dominates this patch?",
        "Can you tell me if {c} is present?",
        "What is the main land use in this tile?",
        "Is {c} located in the top left part of the image?",
        "Roughly what fraction of this scene is {c}?",
        # test only
        "Do you see {c} anywhere in the picture?",
        "Is {c} the largest class here?",
        "Count how many {c} areas appear.",
    ],
    "caption": [
        "Describe this satellite image.",
        "Give me a summary of what this scene shows.",
        "Write a short caption for this tile.",
        "What does this image show overall?",
        "Generate a detailed description of the landscape here.",
        "Summarize the land cover in this patch in a few sentences.",
        "Explain what's visible in this satellite photo.",
        "Provide an overview of this area.",
        "Caption this image.",
        # test only
        "Tell me about this scene.",
        "Write a paragraph describing this region.",
        "What would you say this image depicts?",
    ],
    "grounding": [
        "Draw a box around the {c}.",
        "Where exactly is the {c} in this image?",
        "Locate the {c} and give its bounding box.",
        "Highlight the {c} region.",
        "Mark the area covered by {c}.",
        "Give coordinates of the {c} patch.",
        "Point out the {c} on the image.",
        "Find the {c} and outline it.",
        "Show me where {c} is.",
        # test only
        "Which part of the image contains {c}? Give a box.",
        "Put a bounding box on the {c}.",
        "Can you localize the {c}?",
    ],
    "change": [
        "What changed between the two images?",
        "Has {k} increased between {y1} and {y2}?",
        "Compare these before and after images.",
        "Did any new {k} appear over time?",
        "How much of the area changed between the two dates?",
        "Was {k} lost between the first and second image?",
        "Describe the differences between these two captures.",
        "Did the {k} area shrink from {y1} to {y2}?",
        "Detect changes in this image pair.",
        # test only
        "Is there any construction between the two dates?",
        "What is different now compared to {y1}?",
        "Show the change in {k} over time.",
    ],
    "fusion": [
        "Use the radar image to check for {c} under the clouds.",
        "Combine SAR and optical data to classify this patch.",
        "The optical image is cloudy; what does the SAR show?",
        "Using Sentinel-1 and Sentinel-2 together, is there {c}?",
        "Is there flooding visible in the radar data?",
        "Fuse the optical and SAR bands and tell me the land cover.",
        "Check the VV and VH backscatter for {c}.",
        "Can radar help identify {c} at night?",
        "With both SAR and multispectral inputs, describe this scene.",
        # test only
        "Clouds cover the scene; use SAR to find {c}.",
        "Does the Sentinel-1 image show {c}?",
        "Merge radar with optical to detect {c}.",
    ],
}

BEN_TASK = {
    "binary": "vqa",
    "mcq": "vqa",
    "captioning": "caption",
    "bounding box": "grounding",
}

# Openings / endings that make templates sound like real users
PRE_ANY = ["", "", "", "Hey, ", "Quick question: ",
           "For the farm report: "]
PRE_CMD = ["Please ", "Can you ", "Could you "]
SUF = ["", "", "", " for my report", " in simple words",
       " for this area", " please", " briefly"]


def fill(tpl, rng):
    c, c2 = rng.sample(LAND, 2)
    y1 = rng.choice(YEARS[:-1])
    y2 = rng.choice([y for y in YEARS if y > y1])
    return tpl.format(c=c, c2=c2, n=rng.randint(1, 6),
                      k=rng.choice(CHANGE), y1=y1, y2=y2)


def augment(q, rng):
    end = q[-1] if q[-1] in "?." else ""
    core = q[:-1] if end else q
    choices = PRE_ANY + (PRE_CMD if end != "?" else [])
    pre = rng.choice(choices)
    if pre:
        core = core[0].lower() + core[1:]
    if pre in PRE_CMD:
        end = "." if pre == "Please " else "?"
    return pre + core + rng.choice(SUF) + (end or ".")


def from_templates(label, part, n, rng, seen):
    if part == "train":
        tpls = T[label][:-3]
    else:
        tpls = T[label][-3:]
    out, tries = [], 0
    while len(out) < n and tries < n * 200:
        q = augment(fill(rng.choice(tpls), rng), rng)
        tries += 1
        if q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out


def read_jsonl(path):
    if not path.exists():
        print(f"  (missing {path}, skipping)")
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def dataset_questions(part):
    qs = {k: [] for k in T}
    name = "train.jsonl" if part == "train" else "test.jsonl"
    for r in read_jsonl(BEN / name):
        lab = BEN_TASK.get(r["task"])
        if lab:
            qs[lab].append(r["question"])
    for r in read_jsonl(CDV / f"cdvqa_{part}.jsonl"):
        qs["change"].append(r["question"])
    return qs


def build(part, n_per_class, rng, seen):
    real = dataset_questions(part)
    rows = []
    for label in T:
        pool = list({q for q in real[label]
                     if q.lower() not in seen})
        pool.sort()
        rng.shuffle(pool)
        n_real = 0 if label == "fusion" else n_per_class // 2
        picked = pool[:n_real]
        seen.update(q.lower() for q in picked)
        need = n_per_class - len(picked)
        picked += from_templates(label, part, need, rng, seen)
        n_ds = min(n_real, len(pool))
        for i, q in enumerate(picked):
            src = "dataset" if i < n_ds else "template"
            rows.append({"query": q, "label": label,
                         "source": src})
    rng.shuffle(rows)
    return rows


def main():
    rng = random.Random(SEED)
    seen = set()  # shared: no query in both train and test
    OUT.mkdir(parents=True, exist_ok=True)
    for part, n in (("train", N_TRAIN), ("test", N_TEST)):
        rows = build(part, n, rng, seen)
        path = OUT / f"router_{part}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts = {k: sum(r["label"] == k for r in rows)
                  for k in T}
        print(f"router_{part}.jsonl: {len(rows)} rows  {counts}")
        for r in rows[:8]:
            print(f"   [{r['label']:9}] {r['query']}")


if __name__ == "__main__":
    main()