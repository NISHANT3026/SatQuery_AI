from __future__ import annotations

from .data import read_jsonl


def sample_cases() -> list[dict]:
    ben_rows = read_jsonl("dataset/benv2_subset/train.jsonl")
    cdvqa_rows = read_jsonl("dataset/cdvqa/cdvqa_train.jsonl")

    caption = next(row for row in ben_rows if row["task"] == "captioning")
    binary = next(row for row in ben_rows if row["task"] == "binary")
    ground = next(row for row in ben_rows if row["task"] == "bounding box")
    mcq = next(row for row in ben_rows if row["task"] == "mcq")
    change = cdvqa_rows[0]

    return [
        {
            "title": "Caption",
            "query": "Describe this satellite image.",
            "image_paths": [caption["s2_path"]],
        },
        {
            "title": "VQA",
            "query": binary["question"],
            "image_paths": [binary["s2_path"]],
        },
        {
            "title": "Grounding",
            "query": ground["question"] + " Give a box.",
            "image_paths": [ground["s2_path"]],
        },
        {
            "title": "Multiple choice",
            "query": mcq["question"],
            "image_paths": [mcq["s2_path"]],
        },
        {
            "title": "Change",
            "query": change["question"],
            "image_paths": [change["image_t1"], change["image_t2"]],
        },
        {
            "title": "Fusion",
            "query": "Use SAR and optical data to tell me the land cover.",
            "image_paths": [caption["s2_path"], caption["s1_path"]],
        },
    ]

