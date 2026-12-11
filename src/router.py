from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from .data import project_path, read_jsonl, write_json


TOKEN_RE = re.compile(r"[a-z0-9]+")
LABELS = ["vqa", "caption", "grounding", "change", "fusion"]


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def train_router(rows: list[dict]) -> dict:
    docs = [(row["label"], tokenize(row["query"])) for row in rows]
    df = Counter()
    for _, tokens in docs:
        df.update(set(tokens))

    n_docs = max(len(docs), 1)
    idf = {term: math.log((1 + n_docs) / (1 + count)) + 1.0 for term, count in df.items()}

    sums: dict[str, Counter] = defaultdict(Counter)
    label_counts = Counter()
    priors = Counter()
    for label, tokens in docs:
        label_counts[label] += 1
        priors[label] += 1
        tf = Counter(tokens)
        for term, count in tf.items():
            sums[label][term] += (1.0 + math.log(count)) * idf[term]

    centroids = {}
    for label, vec in sums.items():
        denom = max(label_counts[label], 1)
        avg = {term: value / denom for term, value in vec.items()}
        norm = math.sqrt(sum(value * value for value in avg.values())) or 1.0
        centroids[label] = {term: value / norm for term, value in avg.items()}

    return {
        "kind": "tfidf_centroid_router",
        "labels": sorted(label_counts),
        "idf": idf,
        "centroids": centroids,
        "priors": {label: priors[label] / n_docs for label in sorted(label_counts)},
    }


def vectorize(query: str, idf: dict[str, float]) -> dict[str, float]:
    tf = Counter(tokenize(query))
    vec = {}
    for term, count in tf.items():
        if term in idf:
            vec[term] = (1.0 + math.log(count)) * idf[term]
    norm = math.sqrt(sum(value * value for value in vec.values())) or 1.0
    return {term: value / norm for term, value in vec.items()}


def predict(model: dict, query: str) -> tuple[str, dict[str, float]]:
    rule_label = rule_route(query)
    if rule_label is not None:
        return rule_label, {rule_label: 1.0}

    vec = vectorize(query, model["idf"])
    scores = {}
    for label, centroid in model["centroids"].items():
        score = sum(value * centroid.get(term, 0.0) for term, value in vec.items())
        scores[label] = score + 0.01 * model.get("priors", {}).get(label, 0.0)
    if not scores or max(scores.values()) <= 0:
        label = heuristic_route(query)
        return label, {label: 1.0}
    label = max(scores, key=scores.get)
    return label, scores


def rule_route(query: str) -> str | None:
    q = query.lower()
    if any(word in q for word in ["sar", "radar", "sentinel-1", "s1", "fuse", "fusion", "multisensor"]):
        return "fusion"
    if any(phrase in q for phrase in ["between the two dates", "two dates", "before and after", "pre-change", "post-change"]):
        return "change"
    if any(word in q for word in ["changed", "change", "different now", "compared to"]):
        return "change"
    if any(word in q for word in ["localize", "locate", "bounding", "box"]):
        return "grounding"
    if any(phrase in q for phrase in ["which part", "what part", "where is", "where are"]):
        return "grounding"
    if any(word in q for word in ["describe", "caption", "overview", "summarize", "summary"]):
        return "caption"
    if any(phrase in q for phrase in ["tell me about this scene", "about this scene"]):
        return "caption"
    if q.startswith(("is ", "are ", "do ", "does ", "can you tell me if", "how much", "count ")):
        return "vqa"
    return None


def heuristic_route(query: str) -> str:
    label = rule_route(query)
    if label is not None:
        return label
    q = query.lower()
    if any(word in q for word in ["sar", "radar", "fusion", "sentinel-1", "s1"]):
        return "fusion"
    if any(word in q for word in ["change", "changed", "before", "after", "between", "compare"]):
        return "change"
    if any(word in q for word in ["where", "locate", "box", "bounding", "region"]):
        return "grounding"
    if any(word in q for word in ["describe", "caption", "overview", "summarize", "summary"]):
        return "caption"
    return "vqa"


def save_model(model: dict, path: str | Path = "checkpoints/router_model.json") -> None:
    write_json(path, model)


def load_model(path: str | Path = "checkpoints/router_model.json") -> dict | None:
    import json

    full = project_path(path)
    if not full.exists():
        return None
    with full.open(encoding="utf-8") as f:
        return json.load(f)


def train_from_files(path: str | Path = "dataset/router/router_train.jsonl") -> dict:
    return train_router(read_jsonl(path))


def evaluate(model: dict, rows: list[dict]) -> dict:
    labels = sorted({row["label"] for row in rows} | set(model.get("labels", [])) | set(LABELS))
    confusion = {gold: {pred: 0 for pred in labels} for gold in labels}
    correct = 0
    for row in rows:
        pred, _ = predict(model, row["query"])
        gold = row["label"]
        confusion.setdefault(gold, {label: 0 for label in labels})
        confusion[gold][pred] = confusion[gold].get(pred, 0) + 1
        correct += int(pred == gold)

    per_label = {}
    f1_values = []
    for label in labels:
        tp = confusion.get(label, {}).get(label, 0)
        fp = sum(confusion.get(gold, {}).get(label, 0) for gold in labels if gold != label)
        fn = sum(count for pred, count in confusion.get(label, {}).items() if pred != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1}
        f1_values.append(f1)

    return {
        "accuracy": correct / len(rows) if rows else 0.0,
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else 0.0,
        "per_label": per_label,
        "confusion": confusion,
        "n": len(rows),
    }

