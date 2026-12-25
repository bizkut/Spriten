"""Seamless tile pipeline: seam fix, isometric 2:1 projection, palette variants."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .palette import derive_palette, hex_to_rgb, quantize_rgba, rgb_to_hex

# Size choices for generated tiles.
TOP_DOWN_SIZES = ("16x16", "32x32", "64x64", "128x128", "256x256")
ISOMETRIC_SIZES = ("32x16", "64x32", "128x64", "256x128")
PROJECTIONS = ("top_down", "isometric")
TILE_KINDS = ("ground", "feature", "object")

# Gate threshold: wrap-edge diff must stay within this factor of interior adjacency diff.
SEAM_FACTOR = 1.5
SEAM_MARGIN = 2.0


def parse_size(size: str, projection: str) -> tuple[int, int]:
    if projection == "isometric" and size not in ISOMETRIC_SIZES:
        raise ValueError(f"invalid isometric tile size: {size}")
    if projection == "top_down" and size not in TOP_DOWN_SIZES:
        raise ValueError(f"invalid top-down tile size: {size}")
    w_s, h_s = size.split("x")
    return int(w_s), int(h_s)


def default_size(projection: str) -> str:
    return "64x32" if projection == "isometric" else "64x64"


def seam_metrics_rgb(arr: np.ndarray, *, factor: float = SEAM_FACTOR) -> dict[str, Any]:
    """Compare wrap-edge pixel differences against interior adjacent-pixel differences."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        a = a[:, :, :3]
    h, w = a.shape[:2]
    if w < 2 or h < 2:
        return {
            "edgeDiff": 0.0,
            "interiorDiff": 0.0,
            "edgeH": 0.0,
            "edgeV": 0.0,
            "interiorH": 0.0,
            "interiorV": 0.0,
            "ratio": 0.0,
            "ok": True,
        }
    interior_h_arr = np.abs(a[:, 1:, :] - a[:, :-1, :])
    interior_v_arr = np.abs(a[1:, :, :] - a[:-1, :, :])
    interior_h = float(interior_h_arr.mean())
    interior_v = float(interior_v_arr.mean())
    edge_h = float(np.abs(a[:, 0, :] - a[:, -1, :]).mean())
    edge_v = float(np.abs(a[0, :, :] - a[-1, :, :]).mean())
    edge = (edge_h + edge_v) / 2.0
    interior = (interior_h + interior_v) / 2.0
    ratio = edge / max(interior, 0.5)
    ok = (edge_h <= max(interior_h * factor, interior_h + SEAM_MARGIN)) and (
        edge_v <= max(interior_v * factor, interior_v + SEAM_MARGIN)
    )
    return {
        "edgeDiff": round(edge, 3),
        "interiorDiff": round(interior, 3),
        "edgeH": round(edge_h, 3),
        "edgeV": round(edge_v, 3),
        "interiorH": round(interior_h, 3),
        "interiorV": round(interior_v, 3),
        "ratio": round(ratio, 3),
        "ok": bool(ok),
    }


def offset_seam_fix(img: Image.Image, palette: list[str], *, band_frac: float = 0.10) -> Image.Image:
    """Offset-wrap by half and cross-fade the center seams, then re-quantize to palette."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    rolled = np.roll(np.roll(arr, h // 2, axis=0), w // 2, axis=1)
    band_x = max(1, int(round(w * band_frac)))
    band_y = max(1, int(round(h * band_frac)))
    # Horizontal seam at x = w // 2.
    a = rolled.copy()
    n = w // 2
    for k in range(band_x):
        wgt = 0.5 * (1.0 - k / band_x)
        xl = (n - 1 - k) % w
        xr = (n + k) % w
        left = a[:, xl, :].copy()
        right = a[:, xr, :].copy()
        a[:, xl, :] = (1.0 - wgt) * left + wgt * right
        a[:, xr, :] = (1.0 - wgt) * right + wgt * left
    # Vertical seam at y = h // 2.
    n = h // 2
    for k in range(band_y):
        wgt = 0.5 * (1.0 - k / band_y)
        yt = (n - 1 - k) % h
        yb = (n + k) % h
        top = a[yt, :, :].copy()
        bottom = a[yb, :, :].copy()
        a[yt, :, :] = (1.0 - wgt) * top + wgt * bottom
        a[yb, :, :] = (1.0 - wgt) * bottom + wgt * top
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(np.round(a), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    quantized, _ = quantize_rgba(Image.fromarray(rgba, "RGBA"), palette)
    return quantized.convert("RGB")


def mirror_tile(img: Image.Image) -> Image.Image:
    """Guaranteed seam-free fallback: mirror both halves (edge columns/rows identical)."""
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    half_h = max(1, h // 2)
    half_w = max(1, w // 2)
    a = arr[:half_h, :half_w]
    top = np.concatenate([a, a[:, ::-1][:, : w - half_w]], axis=1)
    full = np.concatenate([top, top[::-1][: h - half_h, :]], axis=0)
    return Image.fromarray(full, "RGB")


def make_seamless_tile(
    raw_path: Path,
    *,
    size: int,
    palette: list[str] | None = None,
    max_colors: int = 16,
    allow_mirror_fallback: bool = True,
) -> tuple[Image.Image, list[str], dict[str, Any]]:
    """Downscale a raw full-bleed texture to size², enforce palette + seamless edges.

    Returns (RGB image, palette hex list, seam info dict). The image is guaranteed to
    satisfy ``seam_metrics_rgb(... )["ok"]`` unless even the mirror fallback fails
    (it never does for even sizes).
    """
    with Image.open(raw_path) as src:
        raw = src.convert("RGB")
    fitted = ImageOps.fit(raw, (size, size), Image.Resampling.LANCZOS)
    if palette:
        pal = list(palette)
    else:
        small = fitted.resize((min(96, size), min(96, size)), Image.Resampling.BOX)
        pal = [rgb_to_hex(c) for c in derive_palette(np.asarray(small.convert("RGB")), max_colors)]
    q1, pal = quantize_rgba(fitted.convert("RGBA"), pal)
    fixed = offset_seam_fix(q1.convert("RGB"), pal)
    metrics = seam_metrics_rgb(np.asarray(fixed))
    method = "offset-blend"
    if not metrics["ok"] and allow_mirror_fallback:
        fixed = mirror_tile(fixed)
        metrics = seam_metrics_rgb(np.asarray(fixed))
        method = "offset-blend+mirror"
    metrics["method"] = method
    return fixed, pal, metrics


def iso_from_topdown(
    square: Image.Image,
    out_w: int,
    palette: list[str] | None = None,
    *,
    max_colors: int = 16,
) -> Image.Image:
    """Project a seamless top-down square texture to an exact 2:1 diamond canvas (out_w x out_w/2).

    Pixels outside the diamond are transparent. The inverse map wraps in source space so
    opposite diamond edges sample the seamless square's opposite edges.
    """
    sq = square.convert("RGB")
    s = sq.size[0]
    arr = np.asarray(sq, dtype=np.float32)
    w, h = out_w, out_w // 2
    ys, xs = np.mgrid[0:h, 0:w]
    px = xs + 0.5
    py = ys + 0.5
    nx = (px - w / 2) / (w / 2)
    ny = (py - h / 2) / (h / 2)
    inside = (np.abs(nx) + np.abs(ny)) <= 1.0 + 1e-6
    mask = inside.astype(np.float32)
    acc = np.zeros((h, w, 3), dtype=np.float32)
    cnt = np.zeros((h, w), dtype=np.float32)
    # 2x2 supersample each output pixel for smoother downsampling.
    for ox in (-0.25, 0.25):
        for oy in (-0.25, 0.25):
            qx = px + ox
            qy = py + oy
            nx2 = (qx - w / 2) / (w / 2)
            ny2 = (qy - h / 2) / (h / 2)
            u = (nx2 + ny2 + 1.0) / 2.0
            v = (ny2 - nx2 + 1.0) / 2.0
            sx = np.mod(u, 1.0) * s - 0.5
            sy = np.mod(v, 1.0) * s - 0.5
            x0 = np.floor(sx).astype(np.int32)
            y0 = np.floor(sy).astype(np.int32)
            fx = (sx - x0)[..., None]
            fy = (sy - y0)[..., None]

            def at(iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
                return arr[np.mod(iy, s), np.mod(ix, s)]

            c = (
                (1 - fx) * (1 - fy) * at(y0, x0)
                + fx * (1 - fy) * at(y0, x0 + 1)
                + (1 - fx) * fy * at(y0 + 1, x0)
                + fx * fy * at(y0 + 1, x0 + 1)
            )
            acc += c * mask[..., None]
            cnt += mask
    rgb = np.where(cnt[..., None] > 0, acc / np.maximum(cnt, 1.0)[..., None], 0.0)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.where(inside, 255, 0).astype(np.uint8)
    img = Image.fromarray(out, "RGBA")
    q, pal = quantize_rgba(img, palette, max_colors)
    qarr = np.asarray(q)
    # Palette snap only applies to opaque pixels; alpha mask stays exact.
    return Image.fromarray(qarr, "RGBA")


def diamond_mask(out_w: int) -> np.ndarray:
    w, h = out_w, out_w // 2
    ys, xs = np.mgrid[0:h, 0:w]
    nx = (xs + 0.5 - w / 2) / (w / 2)
    ny = (ys + 0.5 - h / 2) / (h / 2)
    return (np.abs(nx) + np.abs(ny)) <= 1.0 + 1e-6


def _palette_index_lut(img: Image.Image, palette: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgba array, nearest palette index map for opaque pixels)."""
    from .palette import _nearest_indices, rgb_to_oklab

    rgba = np.asarray(img.convert("RGBA"))
    pal_arr = np.array([hex_to_rgb(c) for c in palette], dtype=np.uint8)
    out = rgba.copy()
    opaque = rgba[:, :, 3] > 0
    if opaque.any():
        idx = _nearest_indices(rgb_to_oklab(rgba[:, :, :3][opaque]), rgb_to_oklab(pal_arr))
        out[:, :, :3][opaque] = pal_arr[idx]
    return out, pal_arr


def derive_variants(
    img: Image.Image,
    palette: list[str],
    seed: int,
    count: int = 2,
) -> list[tuple[Image.Image, str]]:
    """Deterministic palette-swap / mirrored variants (same palette, same seamlessness)."""
    if count <= 0 or not palette:
        return []
    from .palette import _nearest_indices, rgb_to_oklab

    rgba = np.asarray(img.convert("RGBA"))
    pal_arr = np.array([hex_to_rgb(c) for c in palette], dtype=np.uint8)
    opaque = rgba[:, :, 3] > 0
    out: list[tuple[Image.Image, str]] = []
    variants: list[tuple[str, str, int]] = []
    if count >= 1:
        variants.append(("palette_shift", "palette", 1 + (seed % max(1, len(palette) - 1))))
    if count >= 2:
        variants.append(("mirror_x", "mirror", 0))
    if count >= 3:
        variants.append(("mirror_y", "mirror_y", 0))
    if count >= 4:
        variants.append(("palette_shift_2", "palette", 2 + (seed % max(1, len(palette) - 2))))
    for label, kind, amt in variants[:count]:
        if kind == "palette":
            arr = rgba.copy()
            if opaque.any() and len(pal_arr) > 1:
                idx = _nearest_indices(rgb_to_oklab(rgba[:, :, :3][opaque]), rgb_to_oklab(pal_arr))
                shift = int(amt) % len(pal_arr)
                arr[:, :, :3][opaque] = pal_arr[(idx + shift) % len(pal_arr)]
            out.append((Image.fromarray(arr, "RGBA"), label))
        elif kind == "mirror":
            out.append((Image.fromarray(rgba[:, ::-1, :].copy(), "RGBA"), label))
        else:
            out.append((Image.fromarray(rgba[::-1, :, :].copy(), "RGBA"), label))
    return out


def verify_iso_tiling(tile: Image.Image, cols: int = 3, rows: int = 3) -> dict[str, Any]:
    """Tile a diamond on its 2:1 lattice; every canvas pixel must be covered exactly once."""
    arr = np.asarray(tile.convert("RGBA"))
    h, w = arr.shape[:2]
    if w != h * 2:
        return {"ok": False, "reason": "not a 2:1 tile"}
    half_w, half_h = w // 2, h // 2
    canvas_w, canvas_h = cols * w, rows * h
    cover = np.zeros((canvas_h, canvas_w), dtype=np.int32)
    alpha = arr[:, :, 3] > 0
    span = cols + rows + 4
    for i in range(-span, span + 1):
        for j in range(-span, span + 1):
            # Lattice basis: b1=(W/2, H/2), b2=(-W/2, H/2).
            x0 = (i - j) * half_w
            y0 = (i + j) * half_h
            if x0 + w <= 0 or y0 + h <= 0 or x0 >= canvas_w or y0 >= canvas_h:
                continue
            sx0, sy0 = max(0, -x0), max(0, -y0)
            sx1, sy1 = min(w, canvas_w - x0), min(h, canvas_h - y0)
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            cover[y0 + sy0 : y0 + sy1, x0 + sx0 : x0 + sx1] += alpha[sy0:sy1, sx0:sx1]
    return {
        "overlaps": int((cover > 1).sum()),
        "gaps": int((cover == 0).sum()),
        "covered": int((cover == 1).sum()),
        "maxCount": int(cover.max()) if cover.size else 0,
        "ok": bool((cover > 1).sum() == 0 and (cover == 0).sum() == 0),
    }
