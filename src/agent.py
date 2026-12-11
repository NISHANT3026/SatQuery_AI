from __future__ import annotations

from .data import DatasetIndex
from .router import heuristic_route, load_model, predict
from .tools import BaselineTools


class SatQueryAgent:
    def __init__(self):
        self.router_model = load_model()
        self.index = DatasetIndex.load()
        self.tools = BaselineTools(self.index)

    def route(self, query: str) -> tuple[str, dict[str, float]]:
        if self.router_model:
            return predict(self.router_model, query)
        label = heuristic_route(query)
        return label, {label: 1.0}

    def answer(self, query: str, image_paths: list[str] | None = None) -> dict:
        label, scores = self.route(query)
        import re
        if image_paths and len(image_paths) == 1 and all(re.search(r"\b"+c+r"\s*[).:]", query.lower()) for c in "abcd"):
            label = "vqa"
        if image_paths and len(image_paths) == 1 and str(image_paths[0]).lower().endswith(".pdf"):
            label = "vqa"
        elif image_paths and len(image_paths) == 2 and label == "vqa" and any(word in query.lower() for word in ("changed", "change", "before", "after")):
            label = "change"
        elif label == "grounding" and any(word in query.lower().split() for word in ("country", "season", "region", "location")) and "box" not in query.lower():
            label = "vqa"
        result = self.tools.answer(label, query, image_paths)
        result["route"] = label
        result["router_scores"] = scores
        return result


def answer(query: str, image_paths: list[str] | None = None) -> dict:
    return SatQueryAgent().answer(query, image_paths)

