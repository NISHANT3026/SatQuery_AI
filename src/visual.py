"""Deterministic pixel measurements; never claim semantic detection from differences."""
from PIL import Image
import numpy as np
from .data import project_path, load_rgb


def rgb(path, size=128):
    p = project_path(path)
    if p.suffix.lower() in {".tif", ".tiff"}:
        arr = (np.nan_to_num(load_rgb(p)) * 255).astype("uint8")
        im = Image.fromarray(arr)
    else:
        with Image.open(p) as source:
            im = source.convert("RGB")
    return np.asarray(im.resize((size, size)), dtype=np.float32) / 255


def inspect_visual(path):
    from .image_info import describe_image
    info = describe_image(path)
    if not info.get("width"):
        return info.get("message", "Unable to read the image.")
    try:
        a = rgb(path)
        return (f"Image measurements: {info['width']} × {info['height']} pixels, {info['bands']} band(s). "
                f"Mean display brightness: {a.mean():.2f} (0–1). "
                "I cannot reliably identify land cover, location or objects in this unmatched image without a validated semantic model.")
    except Exception:
        return "Unable to decode this image for visual analysis."


def compare_images(before, after):
    from .image_info import describe_image
    a, b = describe_image(before), describe_image(after)
    if not a.get("width") or not b.get("width"):
        return "Both attachments must be readable images."
    if (a['width'], a['height']) != (b['width'], b['height']) or (a.get("crs") and b.get("crs") and (a["crs"] != b["crs"] or a.get("transform") != b.get("transform"))):
        return "Images have different dimensions. Align and resample them before comparison."
    try:
        delta = np.abs(rgb(before) - rgb(after)).mean(axis=2)
        return (f"Pixel comparison: mean absolute display-color difference {delta.mean():.3f} (0–1); "
                f"{100*(delta > .15).mean():.1f}% of sampled pixels exceed a 0.15 color-difference threshold. "
                "This is not semantic change detection. Confirm spatial alignment, season and illumination before interpreting the result.")
    except Exception:
        return "Unable to decode the before/after images."
