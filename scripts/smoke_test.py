from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import SatQueryAgent
from src.data import dataset_summary, read_jsonl


def main() -> None:
    summary = dataset_summary()
    print("Dataset summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    agent = SatQueryAgent()
    ben_rows = read_jsonl("dataset/benv2_subset/train.jsonl")
    caption_row = next(row for row in ben_rows if row["task"] == "captioning")
    grounding_row = next(row for row in ben_rows if row["task"] == "bounding box")
    fusion_image = caption_row["s2_path"]
    examples = [
        ("Describe this satellite image.", [caption_row["s2_path"]]),
        (grounding_row["question"] + " Give a box.", [grounding_row["s2_path"]]),
        ("What changed between these two images?", ["dataset/cdvqa/images/02457_1.png", "dataset/cdvqa/images/02457_2.png"]),
        ("Use SAR and optical data to tell me the land cover.", [fusion_image]),
    ]
    print("\nAgent examples:")
    for query, images in examples:
        result = agent.answer(query, images)
        print(f"  query: {query}")
        print(f"  route: {result['route']}")
        print(f"  answer: {result['answer']}")


if __name__ == "__main__":
    main()

