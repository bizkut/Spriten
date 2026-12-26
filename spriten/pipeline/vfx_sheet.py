"""AI-drawn effect sheets: split a grid of frames without cutting loose particles."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage

from .anchor import threshold_alpha
from .palette import quantize_rgba

# frame count -> (rows, cols)
GRIDS: dict[int, tuple[int, int]] = {4: (2, 2), 6: (2, 3), 8: (2, 4), 9: (3, 3), 12: (3, 4), 16: (4, 4)}

_MAX_SPAN = 1.3  # a shape wider than this many cells joins several frames
_PAD = 0.25  # how far a frame's content may reach into its neighbors


@dataclass
class EffectSheet:
    cells: list[Image.Image]
    defects: list[dict] = field(default_factory=list)


def slice_effect_sheet(sheet: Image.Image, frame_count: int) -> EffectSheet:
    """Assign every connected shape to the cell that holds its center.

    All returned cells share one size and origin, so the effect stays in register.
    """
    rows, cols = GRIDS[frame_count]
    arr = np.asarray(sheet.convert("RGBA"))
    h, w = arr.shape[:2]
    cell_h, cell_w = h / rows, w / cols
    labels, n = ndimage.label(arr[:, :, 3] > 0, structure=np.ones((3, 3)))
    index = np.arange(1, n + 1)
    owner = np.full(n + 1, -1)
    joined: set[int] = set()
    if n:
        areas = np.bincount(labels.ravel())[1:]
        centers = np.array(ndimage.center_of_mass(labels > 0, labels, index)).reshape(-1, 2)
        row = np.clip((centers[:, 0] / cell_h).astype(int), 0, rows - 1)
        col = np.clip((centers[:, 1] / cell_w).astype(int), 0, cols - 1)
        keep = areas >= max(4, w * h * 0.000008)
        owner[1:] = np.where(keep, row * cols + col, -1)
        for i, box in enumerate(ndimage.find_objects(labels)):
            if not keep[i]:
                continue
            if (box[0].stop - box[0].start) > _MAX_SPAN * cell_h or (
                box[1].stop - box[1].start
            ) > _MAX_SPAN * cell_w:
                joined.add(int(owner[i + 1]))

    pad_y, pad_x = round(cell_h * _PAD), round(cell_w * _PAD)
    padded = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)))
    owners = np.pad(owner[labels], ((pad_y, pad_y), (pad_x, pad_x)), constant_values=-1)
    out_h, out_w = round(cell_h) + 2 * pad_y, round(cell_w) + 2 * pad_x
    result = EffectSheet(cells=[])
    for i in range(frame_count):
        r, c = divmod(i, cols)
        y, x = round(r * cell_h), round(c * cell_w)
        window = (slice(y, y + out_h), slice(x, x + out_w))
        cell = np.zeros((out_h, out_w, 4), dtype=np.uint8)
        mine = owners[window] == i
        cell[: mine.shape[0], : mine.shape[1]][mine] = padded[window][mine]
        result.cells.append(Image.fromarray(cell, "RGBA"))
        flags = [f for f, bad in (("empty", not mine.any()), ("joined", i in joined)) if bad]
        if flags:
            result.defects.append({"frame": i + 1, "flags": flags})
    return result


def finish_frames(
    cells: list[Image.Image], size: int, palette: list[str] | None, max_colors: int = 16
) -> tuple[list[Image.Image], list[str]]:
    """Scale all cells by one shared crop and lock them to one shared palette."""
    drawn = np.any([np.asarray(c)[:, :, 3] > 0 for c in cells], axis=0)
    ys, xs = np.nonzero(drawn)
    if ys.size == 0:
        raise ValueError("effect sheet is empty")
    cx, cy = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
    half = max(xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()) * 1.04 / 2
    box = tuple(round(float(v)) for v in (cx - half, cy - half, cx + half, cy + half))
    strip = Image.new("RGBA", (size * len(cells), size), (0, 0, 0, 0))
    for i, cell in enumerate(cells):
        strip.paste(cell.crop(box).resize((size, size), Image.Resampling.BOX), (i * size, 0))
    strip, colors = quantize_rgba(threshold_alpha(strip), palette, max_colors)
    return [strip.crop((i * size, 0, (i + 1) * size, size)) for i in range(len(cells))], colors
