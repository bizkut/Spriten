"""Variant contact sheet for previews."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def _checker(size: int, sq: int = 12) -> Image.Image:
    tile = Image.new("RGBA", (size, size), (232, 232, 232, 255))
    arr = tile.load()
    for y in range(size):
        for x in range(size):
            if ((x // sq) + (y // sq)) % 2 == 0:
                arr[x, y] = (250, 250, 250, 255)
    return tile


def make_contact_sheet(
    entries: list[dict],
    out_path: Path,
    cell: int = 192,
    pad: int = 12,
    label_h: int = 22,
) -> Path:
    """entries: [{index, path, width, height, selected}] (index 1-based)."""
    if not entries:
        raise ValueError("no variants for contact sheet")
    cell_w = cell + pad * 2
    cell_h = cell + pad * 2 + label_h
    canvas = Image.new("RGB", (cell_w * len(entries), cell_h), (244, 244, 244))
    draw = ImageDraw.Draw(canvas)
    checker = _checker(cell)

    for i, entry in enumerate(entries):
        x0 = i * cell_w + pad
        y0 = pad
        tile = checker.copy()
        try:
            with Image.open(entry["path"]) as src:
                img = src.convert("RGBA")
            scale = max(1, cell // max(img.width, img.height))
            up_w = min(cell, img.width * scale)
            up_h = min(cell, img.height * scale)
            if (img.width, img.height) != (up_w, up_h):
                img = img.resize((up_w, up_h), Image.Resampling.NEAREST)
            ox = (cell - img.width) // 2
            oy = (cell - img.height) // 2
            tile.alpha_composite(img, (ox, oy))
        except Exception:
            pass
        canvas.paste(tile.convert("RGB"), (x0, y0))
        label = f"v{entry.get('index', i + 1)}  {entry.get('width')}x{entry.get('height')}"
        if entry.get("selected"):
            label += "  [selected]"
        draw.text((x0, y0 + cell + 4), label, fill=(30, 30, 30))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path
