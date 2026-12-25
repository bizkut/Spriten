"""Deterministic map composition (BSP rooms / cellular / iso scatter), preview and exports."""

from __future__ import annotations

import math
import random
import xml.sax.saxutils as saxutils
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

LAYOUTS = ("top_down", "isometric")
METHODS = ("bsp", "cellular", "iso_scatter")
MIN_SIZE = 1
MAX_SIZE = 64


def method_for_layout(layout: str) -> str:
    return "bsp" if layout == "top_down" else "iso_scatter"


def _stable_cell_hash(seed: int, x: int, y: int, salt: int = 0) -> int:
    v = (
        (seed & 0xFFFFFFFF) * 2654435761
        + x * 40503
        + y * 9739
        + salt * 2246822519
    ) & 0xFFFFFFFF
    v ^= v >> 13
    return v & 0x7FFFFFFF


def _carve_rect(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int, value: bool = True) -> None:
    h, w = mask.shape
    mask[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)] = value


def _carve_corridor(mask: np.ndarray, a: tuple[int, int], b: tuple[int, int], width: int = 1) -> None:
    """L-shaped one-cell-wide (optionally wider) corridor between cell centers."""
    ax, ay = a
    bx, by = b
    h, w = mask.shape
    x0, x1 = sorted((ax, bx))
    y0, y1 = sorted((ay, by))
    r = max(1, width)
    for x in range(max(0, x0 - (r - 1) // 2), min(w, x1 + 1 + r // 2)):
        for yy in range(max(0, ay - (r - 1) // 2), min(h, ay + 1 + r // 2)):
            mask[yy, x] = True
    for y in range(max(0, y0 - (r - 1) // 2), min(h, y1 + 1 + r // 2)):
        for xx in range(max(0, bx - (r - 1) // 2), min(w, bx + 1 + r // 2)):
            mask[y, xx] = True


def _split_rooms(rng: random.Random, x: int, y: int, w: int, h: int, depth: int, leaves: list) -> None:
    if w < 2 * 4 and h < 2 * 4:
        leaves.append((x, y, w, h))
        return
    if w <= 3 or h <= 3 or depth <= 0:
        leaves.append((x, y, w, h))
        return
    can_h = w >= 2 * 4
    can_v = h >= 2 * 4
    if can_h and can_v:
        split_h = w >= h
        if w == h:
            split_h = rng.random() < 0.5
    else:
        split_h = can_h
    if split_h:
        cut = rng.randint(4, w - 4)
        _split_rooms(rng, x, y, cut, h, depth - 1, leaves)
        _split_rooms(rng, x + cut, y, w - cut, h, depth - 1, leaves)
    else:
        cut = rng.randint(4, h - 4)
        _split_rooms(rng, x, y, w, cut, depth - 1, leaves)
        _split_rooms(rng, x, y + cut, w, h - cut, depth - 1, leaves)


def _compose_bsp(rng: random.Random, h: int, w: int) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    mask = np.zeros((h, w), dtype=bool)
    if h < 5 or w < 5:
        mask[:, :] = True
        return mask, [(0, 0, w, h)]
    leaves: list[tuple[int, int, int, int]] = []
    _split_rooms(rng, 0, 0, w, h, 5, leaves)
    rooms: list[tuple[int, int, int, int]] = []
    for (lx, ly, lw, lh) in leaves:
        rw = max(2, lw - rng.randint(2, 4)) if lw > 4 else lw
        rh = max(2, lh - rng.randint(2, 4)) if lh > 4 else lh
        rw = min(rw, lw - 2) if lw >= 4 else lw
        rh = min(rh, lh - 2) if lh >= 4 else lh
        rw = max(2, rw)
        rh = max(2, rh)
        rx = lx + rng.randint(1, max(1, lw - rw - 1)) if lw > rw + 1 else lx
        ry = ly + rng.randint(1, max(1, lh - rh - 1)) if lh > rh + 1 else ly
        rx = min(rx, lx + lw - rw)
        ry = min(ry, ly + lh - rh)
        _carve_rect(mask, rx, ry, rx + rw, ry + rh, True)
        rooms.append((rx, ry, rw, rh))
    # Connect consecutive rooms with L corridors.
    centers = [(rx + rw // 2, ry + rh // 2) for (rx, ry, rw, rh) in rooms]
    for a, b in zip(centers, centers[1:]):
        _carve_corridor(mask, a, b, width=2 if min(w, h) >= 12 else 1)
    if not mask.any():
        mask[:, :] = True
        rooms = [(0, 0, w, h)]
    return mask, rooms


def _largest_component(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    best: list[tuple[int, int]] = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(y, x)]
            seen[y, x] = True
            comp: list[tuple[int, int]] = []
            while stack:
                cy, cx = stack.pop()
                comp.append((cy, cx))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(comp) > len(best):
                best = comp
    out = np.zeros_like(mask)
    for y, x in best:
        out[y, x] = True
    return out


def _compose_cellular(rng: random.Random, h: int, w: int, *, fill: float = 0.45, iters: int = 4) -> tuple[np.ndarray, list]:
    r = random.Random(rng.randint(0, 2**31 - 1))
    mask = np.zeros((h, w), dtype=bool)
    for y in range(h):
        for x in range(w):
            edge = x in (0, w - 1) or y in (0, h - 1)
            if edge:
                mask[y, x] = True  # border walls
            else:
                mask[y, x] = r.random() > fill
    if h <= 2 or w <= 2:
        mask[:, :] = True
        return mask, [(0, 0, w, h)]
    for _ in range(iters):
        nxt = mask.copy()
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                n = int(mask[y - 1 : y + 2, x - 1 : x + 2].sum()) - int(mask[y, x])
                if mask[y, x]:
                    nxt[y, x] = n >= 4
                else:
                    nxt[y, x] = n >= 5
        nxt[0, :] = False
        nxt[-1, :] = False
        nxt[:, 0] = False
        nxt[:, -1] = False
        mask = nxt
        if not mask.any():
            break
    mask = _largest_component(mask)
    if mask.sum() < 4:
        mask[:, :] = True
    ys, xs = np.nonzero(mask)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    return mask, [bbox]


def _walkable(mask: np.ndarray) -> np.ndarray:
    """A cell is walkable when True; collision layer is the inverse."""
    return mask


def _connected(mask: np.ndarray) -> tuple[int, bool]:
    h, w = mask.shape
    total = int(mask.sum())
    if total == 0:
        return 0, True
    start = None
    for y in range(h):
        for x in range(w):
            if mask[y, x]:
                start = (y, x)
                break
        if start:
            break
    assert start is not None
    seen = np.zeros((h, w), dtype=bool)
    stack = [start]
    seen[start] = True
    count = 0
    while stack:
        cy, cx = stack.pop()
        count += 1
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                stack.append((ny, nx))
    return total, count == total


def compose_map(
    *,
    width: int,
    height: int,
    layout: str,
    seed: int,
    ground_indices: list[int],
    feature_indices: list[int],
    method: str | None = None,
) -> dict[str, Any]:
    """Compose layers deterministically. All layer arrays are [height][width].

    Cell values are tileset entry indices, -1 for empty (collision uses 0/1).
    """
    if not ground_indices:
        raise ValueError("at least one ground tile is required")
    method = method or method_for_layout(layout)
    if method not in METHODS:
        raise ValueError(f"unknown map method: {method}")
    rng = random.Random(
        (seed & 0xFFFFFFFF) ^ (width * 73856093) ^ (height * 19349663) ^ (len(method) * 83492791)
    )
    if method == "bsp":
        walk, rooms = _compose_bsp(rng, height, width)
    elif method == "cellular":
        walk, rooms = _compose_cellular(rng, height, width)
    else:  # iso_scatter: organic clearings + scatter
        walk, rooms = _compose_cellular(rng, height, width, fill=0.35, iters=3)
    # Guarantee walkability on tiny/degenerate grids.
    if not walk.any():
        walk[:, :] = True
        rooms = [(0, 0, width, height)]
    total_walk, conn = _connected(walk)

    # Ground layer with neighbor-aware variant selection (edge autotiling).
    ground = np.full((height, width), int(ground_indices[0]), dtype=np.int32)
    if len(ground_indices) > 1:
        for y in range(height):
            for x in range(width):
                mask_bits = 0
                if y > 0 and walk[y - 1, x]:
                    mask_bits |= 1
                if x < width - 1 and walk[y, x + 1]:
                    mask_bits |= 2
                if y < height - 1 and walk[y + 1, x]:
                    mask_bits |= 4
                if x > 0 and walk[y, x - 1]:
                    mask_bits |= 8
                hval = _stable_cell_hash(seed, x, y, 11 + mask_bits)
                # Boundary cells (low neighbor count) prefer alternate variants.
                pop = bin(mask_bits).count("1")
                if pop < 4 or hval % 7 == 0:
                    choice_idx = ground_indices[(hval + pop) % len(ground_indices)]
                    ground[y, x] = int(choice_idx)
                else:
                    ground[y, x] = int(ground_indices[hval % len(ground_indices)])

    # Decor/overlay feature placement.
    decor = np.full((height, width), -1, dtype=np.int32)
    overlay = np.full((height, width), -1, dtype=np.int32)
    feature_count = 0
    if feature_indices:
        density = 0.05 if method == "iso_scatter" else 0.03
        n_feat = max(0, int(round(total_walk * density)))
        # Deterministic cell ordering via stable hash sort.
        walk_cells = [(y, x) for y in range(height) for x in range(width) if walk[y, x]]
        walk_cells.sort(key=lambda yx: _stable_cell_hash(seed, yx[1], yx[0], 97))
        placed = 0
        for (y, x) in walk_cells:
            if placed >= n_feat:
                break
            if decor[y, x] != -1:
                continue
            # Avoid the exact same cell adjacent to an already placed decor tile.
            adjacent = False
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and decor[ny, nx] != -1:
                    adjacent = True
                    break
            if adjacent:
                continue
            idx = feature_indices[_stable_cell_hash(seed, x, y, 131) % len(feature_indices)]
            decor[y, x] = int(idx)
            placed += 1
        feature_count += placed
        # Overlay: features on blocked boundary cells next to walkable floor.
        blocked_cells = [
            (y, x)
            for y in range(height)
            for x in range(width)
            if not walk[y, x]
        ]
        blocked_cells.sort(key=lambda yx: _stable_cell_hash(seed, yx[1], yx[0], 211))
        n_overlay = max(1, n_feat // 3) if blocked_cells else 0
        placed_o = 0
        for (y, x) in blocked_cells:
            if placed_o >= n_overlay:
                break
            idx = feature_indices[_stable_cell_hash(seed, x, y, 277) % len(feature_indices)]
            overlay[y, x] = int(idx)
            placed_o += 1
        feature_count += placed_o

    collision = np.where(walk, 0, 1).astype(np.int32)
    layers = {
        "ground": ground.tolist(),
        "decor": decor.tolist(),
        "overlay": overlay.tolist(),
        "collision": collision.tolist(),
    }
    meta = {
        "method": method,
        "seed": seed,
        "width": width,
        "height": height,
        "walkableCount": total_walk,
        "walkableConnected": bool(conn),
        "roomCount": len(rooms),
        "featureCount": feature_count,
        "autotile": "neighbor-mask-variant",
        "decorCount": int((decor >= 0).sum()),
        "overlayCount": int((overlay >= 0).sum()),
    }
    return {"layers": layers, "meta": meta}


def build_tileset_sheet(
    entries: list[dict[str, Any]],
    tile_w: int,
    tile_h: int,
    sheet_path: Path,
) -> dict[str, Any]:
    """Pack tile images into a uniform atlas sheet; return entries with col/row."""
    n = max(1, len(entries))
    cols = max(1, int(math.ceil(math.sqrt(n))))
    rows = max(1, int(math.ceil(n / cols)))
    sheet = Image.new("RGBA", (cols * tile_w, rows * tile_h), (0, 0, 0, 0))
    out_entries: list[dict[str, Any]] = []
    for i, entry in enumerate(entries):
        row, col = divmod(i, cols)
        with Image.open(entry["path"]) as src:
            tile_img = src.convert("RGBA")
            if tile_img.size != (tile_w, tile_h):
                tile_img = tile_img.resize((tile_w, tile_h), Image.Resampling.NEAREST)
            sheet.alpha_composite(tile_img, (col * tile_w, row * tile_h))
        out_entries.append({**entry, "index": i, "col": col, "row": row})
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path, format="PNG")
    return {
        "sheetPath": sheet_path,
        "sheetWidth": cols * tile_w,
        "sheetHeight": rows * tile_h,
        "cols": cols,
        "rows": rows,
        "count": len(entries),
        "entries": out_entries,
    }


def render_preview(
    *,
    layers: dict[str, Any],
    entries: list[dict[str, Any]],
    layout: str,
    tile_w: int,
    tile_h: int,
    out_path: Path,
) -> dict[str, Any]:
    """Render an RGBA preview PNG of ground + decor + overlay layers."""
    height = len(layers["ground"])
    width = len(layers["ground"][0])
    images: dict[int, Image.Image] = {}
    for e in entries:
        with Image.open(e["path"]) as src:
            img = src.convert("RGBA")
            if img.size != (tile_w, tile_h):
                img = img.resize((tile_w, tile_h), Image.Resampling.NEAREST)
            images[int(e["index"])] = img

    def stamp(canvas: Image.Image, cell_val: int, x: int, y: int) -> None:
        if cell_val is None or cell_val < 0:
            return
        img = images.get(int(cell_val))
        if img is None:
            return
        if layout == "isometric":
            canvas.alpha_composite(img, (x, y))
        else:
            canvas.alpha_composite(img, (x, y))

    if layout == "isometric":
        half_w, half_h = tile_w // 2, tile_h // 2
        canvas_w = (width + height) * half_w + half_w
        canvas_h = (width + height) * half_h + half_h
        ox = height * half_w
        canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        # Painter order: back (x+y small) to front (x+y large). With x right-down and y left-down.
        for s in range(width + height - 1):
            for y in range(height):
                x = s - y
                if not (0 <= x < width):
                    continue
                px = ox + (x - y) * half_w
                py = (x + y) * half_h
                for layer in ("ground", "decor", "overlay"):
                    val = int(layers[layer][y][x])
                    if val >= 0:
                        stamp(canvas, val, px, py)
    else:
        canvas = Image.new("RGBA", (width * tile_w, height * tile_h), (0, 0, 0, 0))
        for y in range(height):
            for x in range(width):
                for layer in ("ground", "decor", "overlay"):
                    val = int(layers[layer][y][x])
                    if val >= 0:
                        stamp(canvas, val, x * tile_w, y * tile_h)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return {"width": canvas.width, "height": canvas.height, "path": out_path}


def _tmx_gid(val: int) -> int:
    """TMX firstgid is 1; empty is 0."""
    return 0 if val is None or val < 0 else int(val) + 1


def _tmx_csv(layer: list[list[int]]) -> str:
    rows = []
    for row in layer:
        rows.append(",".join(str(_tmx_gid(v)) for v in row))
    return "\n".join(rows)


def export_tmx(
    *,
    map_doc: dict[str, Any],
    tileset: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Write map.tmx + tileset.png (Tiled 1.10 XML)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / "tileset.png"
    sheet = tileset.get("sheet_image")
    if sheet is not None:
        sheet.save(sheet_path, format="PNG")
    width = int(map_doc["width"])
    height = int(map_doc["height"])
    tw = int(map_doc["tileWidth"])
    th = int(map_doc["tileHeight"])
    entries = tileset["entries"]
    cols = int(tileset["cols"])
    count = int(tileset["count"])
    orientation = "isometric" if map_doc["layout"] == "isometric" else "orthogonal"
    layers = map_doc["layers"]
    props = (
        f'  <properties>\n'
        f'    <property name="layout" value="{saxutils.escape(str(map_doc["layout"]))}"/>\n'
        f'    <property name="packId" value="{saxutils.escape(str(map_doc.get("packId") or ""))}"/>\n'
        f'    <property name="seed" type="int" value="{int(map_doc.get("seed", 0))}"/>\n'
        f'  </properties>\n'
    )
    layer_ids = {"ground": 1, "decor": 2, "overlay": 3}
    layer_xml = []
    for name in ("ground", "decor", "overlay"):
        data = _tmx_csv(layers[name])
        layer_xml.append(
            f' <layer id="{layer_ids[name]}" name="{name}" width="{width}" height="{height}">\n'
            f'  <data encoding="csv">\n{data}\n  </data>\n'
            f' </layer>\n'
        )
    # Collision layer as rectangles in objectgroup (one per blocked cell).
    objects = []
    oid = 1
    for y in range(height):
        for x in range(width):
            if int(layers["collision"][y][x]) == 1:
                if map_doc["layout"] == "isometric":
                    half_w, half_h = tw // 2, th // 2
                    ox = height * half_w
                    px = ox + (x - y) * half_w
                    py = (x + y) * half_h
                else:
                    px, py = x * tw, y * th
                objects.append(
                    f'  <object id="{oid}" x="{px}" y="{py}" width="{tw}" height="{th}"/>\n'
                )
                oid += 1
    obj_xml = (
        f' <objectgroup id="4" name="collision">\n' + "".join(objects) + " </objectgroup>\n"
    )
    tmx = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<map version="1.10" tiledversion="1.10.2" orientation="{orientation}" renderorder="right-down" '
        f'width="{width}" height="{height}" tilewidth="{tw}" tileheight="{th}" infinite="0" '
        f'nextlayerid="5" nextobjectid="{oid}">\n'
        + props
        + f' <tileset firstgid="1" name="tileset" tilewidth="{tw}" tileheight="{th}" '
        f'tilecount="{count}" columns="{cols}">\n'
        f'  <image source="tileset.png" width="{int(tileset.get("sheetWidth") or int(tileset["cols"]) * tw)}" height="{int(tileset.get("sheetHeight") or int(tileset["rows"]) * th)}"/>\n'
        f" </tileset>\n"
        + "".join(layer_xml)
        + obj_xml
        + "</map>\n"
    )
    tmx_path = out_dir / "map.tmx"
    tmx_path.write_text(tmx, encoding="utf-8")
    return {
        "tmxPath": tmx_path,
        "sheetPath": sheet_path,
        "layers": ["ground", "decor", "overlay"],
        "collisionObjects": oid - 1,
    }


def export_godot_tileset(
    *,
    map_doc: dict[str, Any],
    tileset: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Write tileset.png + tileset.tres (TileSet with TileSetAtlasSource) + map.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / "tileset.png"
    sheet = tileset.get("sheet_image")
    if sheet is not None:
        sheet.save(sheet_path, format="PNG")
    tw = int(map_doc["tileWidth"])
    th = int(map_doc["tileHeight"])
    cols = int(tileset["cols"])
    count = int(tileset["count"])
    entries = tileset["entries"]
    tile_defs = []
    for e in entries:
        tile_defs.append(f"{int(e['col'])}:{int(e['row'])}/0 = 0")
    tile_defs_sorted = sorted(set(tile_defs))
    tres = (
        '[gd_resource type="TileSet" load_steps=3 format=3]\n\n'
        '[ext_resource type="Texture2D" path="res://tileset.png" id="1_tex"]\n\n'
        '[sub_resource type="TileSetAtlasSource" id="TileSetAtlasSource_1"]\n'
        'texture = ExtResource("1_tex")\n'
        f"texture_region_size = Vector2i({tw}, {th})\n"
        + "\n".join(tile_defs_sorted)
        + "\n\n[resource]\n"
        + ("tile_shape = 1\n" if map_doc["layout"] == "isometric" else "")
        + f"tile_size = Vector2i({tw}, {th})\n"
        + 'sources/0 = SubResource("TileSetAtlasSource_1")\n'
    )
    tres_path = out_dir / "tileset.tres"
    tres_path.write_text(tres, encoding="utf-8")
    import json

    map_json_path = out_dir / "map.json"
    map_json_path.write_text(json.dumps(map_doc, indent=2), encoding="utf-8")
    readme = out_dir / "README.md"
    readme.write_text(
        "# Godot map export\n\n"
        "- `tileset.tres` — TileSet resource referencing `res://tileset.png` (copy this directory into your Godot project as `res://map/`).\n"
        "- `tileset.png` — tile atlas sheet.\n"
        "- `map.json` — map layers (`ground`, `decor`, `overlay`, `collision`), tile entry atlas coordinates and metadata.\n\n"
        "Cells in `ground`/`decor`/`overlay` are tileset entry indices (-1 empty); each entry maps to a tile atlas coordinate\n"
        "(`col`, `row`) in `tileset.png` and a source tile id.\n",
        encoding="utf-8",
    )
    return {
        "tresPath": tres_path,
        "sheetPath": sheet_path,
        "mapJsonPath": map_json_path,
        "readmePath": readme,
        "cols": cols,
        "count": count,
    }
