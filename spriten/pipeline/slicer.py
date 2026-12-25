"""Pack sheet slicing: connected components, mis-slice flags, item extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

_STRUCT8 = np.ones((3, 3), dtype=np.uint8)


@dataclass
class PackItem:
    index: int
    row: int
    col: int
    bbox: tuple[int, int, int, int] | None = None  # x0, y0, x1, y1 (exclusive)
    flags: list[str] = field(default_factory=list)
    regenerated: bool = False
    label: str = ""
    mask: np.ndarray | None = field(default=None, repr=False)


@dataclass
class PackSlice:
    items: list[PackItem]
    rows: int
    cols: int
    defects: list[dict]
    method: str


def grid_shape(n: int) -> tuple[int, int]:
    """(rows, cols) for n items, preferring exact grids and landscape layout."""
    if n <= 1:
        return (1, 1)
    if n <= 3:
        return (1, n)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    return (rows, cols)


def draw_pack_guide(rows: int, cols: int, path: Path, size: int = 1024) -> Path:
    """White square with light-gray grid lines separating cells (no outer frame)."""
    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for c in range(1, cols):
        x = round(c * size / cols)
        draw.line([(x, 0), (x, size)], fill=(205, 205, 205), width=3)
    for r in range(1, rows):
        y = round(r * size / rows)
        draw.line([(0, y), (size, y)], fill=(205, 205, 205), width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def _bbox_gap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    dx = max(0, ax0 - bx1, bx0 - ax1)
    dy = max(0, ay0 - by1, by0 - ay1)
    return float(math.hypot(dx, dy))


def _union(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _find_items_bbox(mask: np.ndarray, n: int, rows: int, cols: int, min_pixels: int):
    """Return list of component dicts with union labels until len <= n."""
    lbl, count = ndimage.label(mask, structure=_STRUCT8)
    comps: list[dict] = []
    for k in range(1, count + 1):
        sel = lbl == k
        ys, xs = np.nonzero(sel)
        if ys.size < min_pixels:
            continue
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        comps.append(
            {
                "bbox": bbox,
                "labels": {k},
                "area": int(ys.size),
                "centroid": (float(xs.mean()), float(ys.mean())),
            }
        )

    while len(comps) > n:
        best = None
        best_dist = float("inf")
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                dist = _bbox_gap(comps[i]["bbox"], comps[j]["bbox"])
                if dist < best_dist:
                    best_dist = dist
                    best = (i, j)
        if best is None:
            break
        i, j = best
        a, b = comps[i], comps[j]
        area = a["area"] + b["area"]
        cx = (a["centroid"][0] * a["area"] + b["centroid"][0] * b["area"]) / area
        cy = (a["centroid"][1] * a["area"] + b["centroid"][1] * b["area"]) / area
        merged = {
            "bbox": _union(a["bbox"], b["bbox"]),
            "labels": a["labels"] | b["labels"],
            "area": area,
            "centroid": (cx, cy),
        }
        comps = [c for idx, c in enumerate(comps) if idx not in (i, j)]
        comps.append(merged)
    return comps, lbl


def slice_pack(sheet: Image.Image, n: int, rows: int, cols: int, *, dilate_frac: float = 0.004) -> PackSlice:
    """Slice a matted (transparent-bg) pack sheet into n items with defect flags."""
    arr = np.array(sheet.convert("RGBA"))
    alpha = arr[:, :, 3] > 0
    h, w = alpha.shape
    if not alpha.any():
        items = [
            PackItem(index=i + 1, row=i // cols, col=i % cols, bbox=None, flags=["empty"], label=f"item {i + 1}")
            for i in range(n)
        ]
        return PackSlice(items=items, rows=rows, cols=cols, defects=[{"index": it.index, "flags": ["empty"]} for it in items], method="empty")

    iters = max(2, int(round(min(w, h) * dilate_frac)))
    dilated = ndimage.binary_dilation(alpha, iterations=iters)
    min_pixels = max(12, int(0.00005 * w * h))
    comps, lbl = _find_items_bbox(dilated & True, n, rows, cols, min_pixels)

    cell_w = w / float(cols)
    cell_h = h / float(rows)
    tol = max(2.0, 0.08 * min(cell_w, cell_h))

    def _cell_of(cx: float, cy: float) -> tuple[int, int]:
        col = min(cols - 1, max(0, int(cx / cell_w)))
        row = min(rows - 1, max(0, int(cy / cell_h)))
        return row, col

    items: list[PackItem] = []
    method = "components"
    if len(comps) >= n:
        # sort by cell row/col then x
        enriched = []
        for comp in comps:
            row, col = _cell_of(*comp["centroid"])
            enriched.append((row, col, comp["centroid"][0], comp))
        enriched.sort(key=lambda t: (t[0], t[1], t[2]))
        for i, (row, col, _cx, comp) in enumerate(enriched[:n], start=1):
            items.append(
                PackItem(index=i, row=row, col=col, bbox=comp["bbox"], mask=None, label=f"item {i}")
            )
        # attach masks from label sets
        for item, (row, col, _cx, comp) in zip(items, enriched[:n]):
            item.mask = alpha & np.isin(lbl, list(comp["labels"]))
    else:
        method = "grid-fallback"
        # bin components into cells by centroid; merge those sharing a cell
        cells: dict[tuple[int, int], dict] = {}
        for comp in comps:
            row, col = _cell_of(*comp["centroid"])
            key = (row, col)
            if key in cells:
                prev = cells[key]
                merged_labels = prev["labels"] | comp["labels"]
                merged = {
                    "bbox": _union(prev["bbox"], comp["bbox"]),
                    "labels": merged_labels,
                    "area": prev["area"] + comp["area"],
                    "centroid": prev["centroid"],
                    "multi": True,
                }
                cells[key] = merged
            else:
                comp = dict(comp)
                comp["multi"] = False
                cells[key] = comp
        # fill missing cells in row-major order up to n slots
        occupied = sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1]))
        for (row, col), comp in occupied:
            mask = alpha & np.isin(lbl, list(comp["labels"]))
            items.append(
                PackItem(
                    index=0,
                    row=row,
                    col=col,
                    bbox=comp["bbox"],
                    mask=mask,
                    flags=["merged"] if comp.get("multi") else [],
                    label="",
                )
            )
        used = {(it.row, it.col) for it in items}
        for r in range(rows):
            for c in range(cols):
                if len(items) >= n:
                    break
                if (r, c) not in used:
                    items.append(PackItem(index=0, row=r, col=c, bbox=None, flags=["empty"], label=""))
                    used.add((r, c))
        items.sort(key=lambda it: (it.row, it.col))
        for i, it in enumerate(items, start=1):
            it.index = i

    # flag checks
    for it in items:
        if it.bbox is None:
            continue
        x0, y0, x1, y1 = it.bbox
        cx0 = it.col * cell_w
        cx1 = (it.col + 1) * cell_w
        cy0 = it.row * cell_h
        cy1 = (it.row + 1) * cell_h
        flags = set(it.flags)
        if (
            x0 <= 0
            or y0 <= 0
            or x1 >= w
            or y1 >= h
            or x0 < cx0 - tol
            or x1 > cx1 + tol
            or y0 < cy0 - tol
            or y1 > cy1 + tol
        ):
            flags.add("border_crossing")
        if (x1 - x0) > 1.35 * cell_w or (y1 - y0) > 1.35 * cell_h:
            flags.add("merged")
        it.flags = sorted(flags)
        if not it.label:
            it.label = f"item {it.index}"

    defects = [{"index": it.index, "flags": it.flags} for it in items if it.flags]
    return PackSlice(items=items, rows=rows, cols=cols, defects=defects, method=method)


def extract_item_image(sheet: Image.Image, item: PackItem) -> Image.Image:
    """Crop one item from the sheet using its mask (transparent background)."""
    if item.bbox is None or item.mask is None:
        raise ValueError(f"item {item.index} has no pixels")
    rgba = np.array(sheet.convert("RGBA"))
    rgba[~item.mask] = 0
    x0, y0, x1, y1 = item.bbox
    crop = rgba[y0:y1, x0:x1]
    crop[~item.mask[y0:y1, x0:x1]] = 0
    return Image.fromarray(crop, "RGBA")
