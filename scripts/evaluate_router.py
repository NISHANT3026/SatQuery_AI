from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import read_jsonl, write_json
from src.router import evaluate, load_model, train_router


def main() -> None:
    model = load_model()
    if model is None:
        model = train_router(read_jsonl("dataset/router/router_train.jsonl"))
    rows = read_jsonl("dataset/router/router_test.jsonl")
    metrics = evaluate(model, rows)
    write_json("results/router.json", metrics)
    print(f"accuracy: {metrics['accuracy']:.4f}")
    print(f"macro_f1: {metrics['macro_f1']:.4f}")
    print("saved results/router.json")


if __name__ == "__main__":
    main()

