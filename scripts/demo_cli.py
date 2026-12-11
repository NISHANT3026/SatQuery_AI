from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import SatQueryAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the local SatQuery_AI baseline agent.")
    parser.add_argument("--query", required=True)
    parser.add_argument("--image", action="append", default=[])
    args = parser.parse_args()

    result = SatQueryAgent().answer(args.query, args.image)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
