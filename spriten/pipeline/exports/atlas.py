"""Combined sprite atlas (Aseprite/TexturePacker JSON hash) builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from ... import __version__


def build_combined_atlas(
    entries: list[dict[str, Any]],
    out_png: Path,
    out_json: Path,
    *,
    image_name: str | None = None,
    max_width: int = 1024,
) -> dict[str, Any]:
    """Pack entries [{name, image}] into a wrapped atlas + TexturePacker JSON hash."""
    if not entries:
        raise ValueError("no atlas entries")
    image_name = image_name or out_png.name
    # row packing
    rows: list[list[tuple[dict[str, Any], int]]] = [[]]
    row_w = 0
    for entry in entries:
        w = entry["image"].width
        if rows[-1] and row_w + w > max_width:
            rows.append([])
            row_w = 0
        rows[-1].append((entry, w))
        row_w += w

    sheet_w = max(sum(w for _, w in row) for row in rows)
    row_heights = [max(e["image"].height for e, _ in row) for row in rows]
    sheet_h = sum(row_heights)
    sheet = Image.new("RGBA", (sheet_w, sheet_h), (0, 0, 0, 0))

    frames: dict[str, Any] = {}
    y = 0
    placements: dict[str, dict[str, int]] = {}
    for row, row_h in zip(rows, row_heights):
        x = 0
        for entry, w in row:
            img: Image.Image = entry["image"]
            sheet.alpha_composite(img, (x, y + (row_h - img.height)))
            fy = y + (row_h - img.height)
            name = entry["name"]
            placements[name] = {"x": x, "y": fy, "w": img.width, "h": img.height}
            frames[name] = {
                "frame": {"x": x, "y": fy, "w": img.width, "h": img.height},
                "rotated": False,
                "trimmed": False,
                "spriteSourceSize": {"x": 0, "y": 0, "w": img.width, "h": img.height},
                "sourceSize": {"w": img.width, "h": img.height},
                **({"anchor": entry["anchor"]} if entry.get("anchor") else {}),
                **({"durationMs": entry["durationMs"]} if entry.get("durationMs") else {}),
            }
            x += w
        y += row_h

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, format="PNG")
    data = {
        "frames": frames,
        "meta": {
            "app": "spriten",
            "version": __version__,
            "image": image_name,
            "format": "RGBA8888",
            "size": {"w": sheet_w, "h": sheet_h},
            "scale": "1",
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"png": out_png, "json": out_json, "size": {"w": sheet_w, "h": sheet_h}, "placements": placements}
