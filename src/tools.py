from __future__ import annotations

import re
from pathlib import Path
from functools import lru_cache
from .data import DatasetIndex, project_path
from .image_info import unknown_image_answer, describe_image


@lru_cache(maxsize=50000)
def canonical(path):
    return project_path(path).resolve()


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def response(tool, answer, evidence=None, **extra):
    return dict(tool=tool, answer=answer, evidence=evidence, **extra)


class BaselineTools:
    def __init__(self, index: DatasetIndex | None = None):
        self.index = index or DatasetIndex.load()
        self.optical = {}
        self.sar = {}
        self.pairs = {}
        self.known_pair_paths = set()
        self.known_pairs = {}
        self.sensor_ids = {}
        for row in self.index.ben_rows + self.index.ben_eval_rows:
            for kind in ("s2_path", "s1_path"):
                if row.get(kind): self.sensor_ids[canonical(row[kind])] = (row["patch_id"],kind)
        for row in self.index.ben_rows:
            for key, mapping in (("s2_path", self.optical), ("s1_path", self.sar)):
                if row.get(key):
                    mapping[canonical(row[key])] = row["patch_id"]
        for row in self.index.cdvqa_rows:
            pair = (canonical(row["image_t1"]), canonical(row["image_t2"]))
            self.pairs[pair] = row["pair_id"]
            self.known_pair_paths.update(pair)
        for row in self.index.cdvqa_rows + self.index.cdvqa_eval_rows:
            pair = (canonical(row["image_t1"]), canonical(row["image_t2"]))
            self.known_pairs[pair] = True
            self.known_pair_paths.update(pair)

    def context(self, row):
        enriched = dict(row)
        patch = self.index.patches.get(row.get("patch_id"), {})
        for key in ("country", "season", "lat", "lon", "labels"):
            if patch.get(key) and not enriched.get(key):
                enriched[key] = patch[key]
        return enriched

    def answer(self, label, query, image_paths=None):
        paths = image_paths or []
        if not paths:
            return response(label, "Please attach a satellite image first." if label != "change" else "Please attach two images of the same location, before and after.")
        required = (2,) if label == "change" else (1, 2) if label == "fusion" else (1,)
        if len(paths) not in required:
            return response(label, "Please attach exactly two images (before, then after)." if label == "change" else "Please attach one image, or one matching optical/SAR pair for fusion.")
        if any(not canonical(p).is_file() for p in paths):
            return response(label, "One or more attachments are missing or invalid.")
        first = paths[0]
        if any(Path(p).suffix.lower() == ".pdf" for p in paths):
            if len(paths) != 1:
                return response(label, "Please attach one PDF at a time.")
            from .documents import answer_pdf
            return response("document", answer_pdf(first, query))
        p = canonical(first)
        q = normalized(query)
        if label == "change":
            pair = self.pairs.get((p, canonical(paths[1])))
            if pair:
                row = next((r for r in self.index.cdvqa_by_pair[pair] if normalized(r["question"]) == q), None)
                if row:
                    return response(label, row["answer"], row, provenance="dataset annotation")
            if p == canonical(paths[1]):
                return response(label, "Please provide two different images of the same location.")
            if any(x in self.sensor_ids for x in (p, canonical(paths[1]))) or (any(x in self.known_pair_paths for x in (p, canonical(paths[1]))) and (p,canonical(paths[1])) not in self.known_pairs):
                return response(label, "These are not a verified before/after pair in the local dataset. Verify that both images cover the same location in chronological order.")
            from .visual import compare_images
            comparison = compare_images(*paths)
            if comparison.startswith("Pixel comparison:") and re.search(r"(yes or no|how much|percentage|which (?:class|land cover)|ratio)", query.lower()):
                from .change_model import answer as predict_change
                try:
                    prediction = predict_change(*paths, query)
                    if prediction:
                        return response(label, "Experimental change-QA prediction: " + prediction + ". Verify alignment and interpretation with a human analyst.\n" + comparison, provenance="adapted change classifier")
                except Exception:
                    pass
            return response(label, comparison, provenance="pixel comparison only")
        if label == "fusion":
            ids = [self.sensor_ids.get(canonical(x)) for x in paths]
            if len(paths) == 2 and any(ids) and (not all(ids) or ids[0][0] != ids[1][0] or ids[0][1] == ids[1][1]):
                return response(label, "Please provide a matching Sentinel-1 SAR and Sentinel-2 optical image of the same patch.")
            return self.predicted_landcover(label, query, paths)
        patch_id = self.optical.get(p)
        rows = self.index.ben_by_patch.get(patch_id, [])
        if label == "caption":
            row = next((r for r in rows if r["task"] == "captioning"), None)
            if row:
                return response(label, row["answer"], self.context(row), provenance="dataset annotation")
        elif label == "grounding":
            row = next((r for r in rows if r["task"] == "bounding box" and q in (normalized(r["question"]), normalized(r["question"] + " Give a box."))), None)
            if row:
                box = [float(n) for n in re.findall(r"[\d.]+", row["answer"])]
                return response(label, row["answer"], self.context(row), box=box, box_path=first, provenance="dataset annotation")
        else:
            row = next((r for r in rows if r["task"] in ("binary", "mcq") and normalized(r["question"]) == q), None)
            if row:
                return response(label, row["answer"], self.context(row), provenance="dataset annotation")
            if rows and not re.search(r"\ba\s*[).:]", query.lower()):
                context = self.context(rows[0])
                for terms, key in (("country nation region location", "country"), ("season", "season")):
                    if any(w in q.split() for w in terms.split()) and context.get(key):
                        return response(label, f"Recorded {key}: {context[key]}", context, provenance="dataset annotation")
        if label in ("vqa", "grounding"):
            from .single_model import point, predict
            info = describe_image(first)
            task = "grounding" if label == "grounding" and point(query) else "mcq" if label == "vqa" and all(re.search(r"\b"+c+r"\s*[).:]",query.lower()) for c in "abcd") else "binary" if label == "vqa" and (point(query) or re.search(r"\b(?:present|capture|contain|visible|land cover)\b",q)) and re.match(r"^(is|are|does|do|has|have)\b",q) else None
            if task and info.get("bands",0)>=3 and not any(w in q.split() for w in ("country","location","season","climate","coordinates")):
                try:
                    pred = predict(first,query,task)
                    if task == "grounding" and pred is not None:
                        return response(label, "Experimental point-conditioned box estimate. Verify the highlighted region; this is not an object detector.", box=pred, box_path=first, provenance="adapted grounding regressor")
                    if pred is not None:
                        return response(label, "Experimental predicted answer: "+pred+". This model can be wrong; verify against the imagery.", provenance="adapted VQA classifier")
                except Exception:
                    pass
        if rows and label == "vqa":
            return self.predicted_landcover(label, query, paths)
        if rows:
            return response(label, "I recognize this image, but do not have a verified annotation for that specific question. Try describing the scene or asking for its recorded country or season.")
        if label in ("caption", "vqa"):
            return self.predicted_landcover(label, query, paths)
        return response(label, unknown_image_answer(first, label))

    def predicted_landcover(self, label, query, paths):
        from .landcover import classify
        from .visual import inspect_visual
        optical = sar = None
        for path in paths:
            info = describe_image(path)
            if not info.get("width"):
                return response(label, "Unreadable image attachment.")
            if info.get("bands") == 2 and info.get("kind") == "raster":
                if sar: return response(label, "Provide at most one SAR image.")
                sar = path
            else:
                if optical: return response(label, "Provide at most one optical image.")
                optical = path
        if optical and sar and len(paths) == 2:
            a,b=describe_image(optical),describe_image(sar)
            known_a, known_b = self.sensor_ids.get(canonical(optical)), self.sensor_ids.get(canonical(sar))
            known_pair = known_a and known_b and known_a[0] == known_b[0]
            if (a["width"],a["height"]) != (b["width"],b["height"]) or (not known_pair and a.get("crs") and b.get("crs") and (a["crs"] != b["crs"] or a.get("transform") != b.get("transform"))):
                return response(label,"Optical and SAR dimensions differ. Align them first.")
        try:
            result = classify(optical,sar)
        except Exception:
            result = None
        if result is None:
            return response(label, inspect_visual(paths[0]), provenance="image statistics only")
        mode, labels = result
        if label == "vqa":
            from .landcover import load
            classes = [str(c) for c in load()["classes"]]
            q = normalized(query)
            if re.search(r"\ba\s*[).:]", query.lower()) or any(w in q.split() for w in ("country", "season", "region", "location", "area", "count", "how", "where", "when", "adjacent", "touching")):
                return response(label, "The current visual model cannot reliably answer this question. It supports land-cover presence, not precise geography, counting, spatial relations, or multiple-choice reasoning.")
            matches = [c for c in classes if normalized(c) in q]
            if len(matches) == 1 and re.match(r"^(is|are|does|do|can|has|have)\b",q):
                target = matches[0]
                return response(label, ("Predicted present: " if target in labels else "Not predicted above threshold: ")+target+". This is a model estimate, not confirmed absence/presence.", provenance="adapted visual classifier")
            return response(label,"I cannot verify that specific question. Ask whether a named land-cover class is present or request a scene description.")
        explanation = "Experimental land-cover prediction ("+mode+"): " + ("; ".join(labels) if labels else "No class passed the validation-selected threshold.")
        explanation += ". This model was evaluated on Sentinel imagery, not arbitrary photos, and cannot establish exact country, location, areas or object bounding boxes."
        if optical and sar: explanation += " Verify both images are aligned and from the same location; local paired rasters may carry inconsistent pixel-size metadata."
        return response(label, explanation, provenance="adapted visual classifier")
