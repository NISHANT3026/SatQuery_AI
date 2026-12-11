from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import read_jsonl
from src.router import save_model, train_router


def main() -> None:
    rows = read_jsonl("dataset/router/router_train.jsonl")
    model = train_router(rows)
    save_model(model)
    print(f"trained router on {len(rows)} rows")
    print("saved checkpoints/router_model.json")


if __name__ == "__main__":
    main()

