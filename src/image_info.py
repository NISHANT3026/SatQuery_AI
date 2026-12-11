from __future__ import annotations

from pathlib import Path

from .data import project_path


def describe_image(path: str | Path | None) -> dict:
    if not path:
        return {"exists": False, "message": "No image path provided."}

    full = project_path(path)
    if not full.exists():
        return {"exists": False, "path": str(path), "message": "Image path does not exist."}

    suffix = full.suffix.lower()
    try:
        if suffix in {".tif", ".tiff"}:
            import rasterio

            with rasterio.open(full) as src:
                return {
                    "exists": True,
                    "path": str(path),
                    "kind": "raster",
                    "width": src.width,
                    "height": src.height,
                    "bands": src.count,
                    "crs": str(src.crs) if src.crs else None,
                    "transform": tuple(src.transform) if src.crs else None,
                    "dtype": src.dtypes[0] if src.dtypes else None,
                }

        from PIL import Image

        with Image.open(full) as img:
            return {
                "exists": True,
                "path": str(path),
                "kind": "image",
                "width": img.width,
                "height": img.height,
                "bands": len(img.getbands()),
                "mode": img.mode,
            }
    except Exception as exc:
        return {"exists": True, "path": str(path), "message": f"Could not inspect image: {exc}"}


def unknown_image_answer(path: str | Path | None, task: str) -> str:
    info = describe_image(path)
    if not info.get("exists"):
        return info.get("message", "No usable image was provided.")

    if not info.get("width"):
        return info.get("message", "Unable to inspect the file.")
    dims = f"{info.get('width')}x{info.get('height')}"
    bands = info.get("bands", "unknown")
    if task == "caption":
        return (
            f"I can inspect the file ({dims}, {bands} band(s)), but this image is not linked to a known local "
            "dataset row. A semantic caption needs a trained vision-language model."
        )
    if task == "grounding":
        return (
            f"I can inspect the file ({dims}, {bands} band(s)), but no local grounding annotation matches it. "
            "A real detector/grounding model is needed for new imagery."
        )
    if task == "change":
        return (
            f"I can inspect the supplied image file ({dims}, {bands} band(s)), but change answers need a known "
            "before/after pair or a trained change model."
        )
    if task == "fusion":
        return (
            f"I can inspect the file ({dims}, {bands} band(s)), but no local patch metadata matches it. "
            "Fusion labels are available only for known train/val patches in this baseline."
        )
    return (
        f"I can inspect the file ({dims}, {bands} band(s)), but this baseline cannot infer a new visual answer "
        "without a trained VQA model."
    )

