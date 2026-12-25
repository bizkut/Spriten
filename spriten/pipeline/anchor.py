"""Content crop, optional base strip, aspect-preserving fit and bottom-center anchor."""

from __future__ import annotations

import numpy as np
from PIL import Image


def alpha_bbox(img: Image.Image) -> tuple[int, int, int, int] | None:
    """Return (x0, y0, x1, y1) exclusive for non-transparent pixels."""
    arr = np.asarray(img.convert("RGBA"))
    ys, xs = np.nonzero(arr[:, :, 3] > 0)
    if ys.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def crop_content(img: Image.Image) -> Image.Image | None:
    box = alpha_bbox(img)
    if box is None:
        return None
    return img.crop(box)


def strip_base(img: Image.Image, max_band_frac: float = 0.12, width_frac: float = 0.7) -> Image.Image:
    """Remove a wide, short pedestal/shadow band at the bottom (only for noBase)."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba)
    opaque = arr[:, :, 3] > 0
    rows = np.nonzero(opaque.any(axis=1))[0]
    if rows.size == 0:
        return rgba
    y0, y1 = int(rows.min()), int(rows.max())
    band_h = y1 - y0 + 1
    counts = opaque.sum(axis=1)
    max_count = int(counts[y0 : y1 + 1].max())
    if max_count <= 0:
        return rgba
    band = 0
    y = y1
    while y >= y0 and counts[y] >= width_frac * max_count:
        band += 1
        y -= 1
    if 0 < band <= max(1, int(round(max_band_frac * band_h))) and band < band_h:
        arr[y1 - band + 1 : y1 + 1, :, 3] = 0
        return Image.fromarray(arr, "RGBA")
    return rgba


def threshold_alpha(img: Image.Image, cutoff: int = 128) -> Image.Image:
    arr = np.array(img.convert("RGBA"))
    arr[:, :, 3] = np.where(arr[:, :, 3] >= cutoff, 255, 0).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def fit_anchor(img: Image.Image, target_w: int, target_h: int) -> tuple[Image.Image, dict]:
    """Fit cropped RGBA content into target, preserve aspect, place bottom-center."""
    rgba = img.convert("RGBA")
    box = alpha_bbox(rgba)
    if box is None:
        raise ValueError("no opaque pixels to fit")
    x0, y0, x1, y1 = box
    content = rgba.crop(box)
    bw, bh = content.size
    scale = min(target_w / bw, target_h / bh)
    new_w = max(1, min(target_w, int(round(bw * scale))))
    new_h = max(1, min(target_h, int(round(bh * scale))))
    resized = content.resize((new_w, new_h), Image.Resampling.BOX)
    resized = threshold_alpha(resized, 128)

    canvas = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    px = (target_w - new_w) // 2
    py = target_h - new_h
    canvas.alpha_composite(resized, (px, py))

    final_box = alpha_bbox(canvas)
    if final_box is None:
        raise ValueError("sprite vanished after resize/alpha threshold")
    fx0, fy0, fx1, fy1 = final_box
    info = {
        "scale": round(scale, 6),
        "placed": {"x": px, "y": py, "width": new_w, "height": new_h},
        "bbox": {"x0": fx0, "y0": fy0, "x1": fx1, "y1": fy1},
        "anchor": {"x": (fx0 + fx1) // 2, "y": fy1},
    }
    return canvas, info
