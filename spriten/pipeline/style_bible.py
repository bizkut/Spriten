"""Deterministic style bible + seamless palette-locked material swatches."""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image

from .palette import hex_to_rgb, rgb_to_hex

MATERIAL_NAMES: tuple[str, ...] = ("grass", "stone", "wood", "metal", "cloth", "water")

STYLE_PROFILES: dict[str, dict] = {
    "pixel_art": {
        "outlineStyle": "selective",
        "outlineWidth": 1,
        "shading": "flat3",
        "dither": "none",
        "filter": "none",
        "texelDensity": 1,
        "proportions": "classic game-sprite proportions",
        "descriptor": "pixel art game art, crisp hard-edged pixels, flat cel shading",
    },
    "cartoon": {
        "outlineStyle": "bold",
        "outlineWidth": 2,
        "shading": "cel2",
        "dither": "none",
        "filter": "none",
        "texelDensity": 2,
        "proportions": "stylized cartoon proportions",
        "descriptor": "cartoon game art, bold clean outlines, flat cel shading",
    },
    "anime": {
        "outlineStyle": "clean",
        "outlineWidth": 1,
        "shading": "cel2",
        "dither": "none",
        "filter": "none",
        "texelDensity": 2,
        "proportions": "anime character proportions",
        "descriptor": "anime-style game art, clean line art, cel shading",
    },
    "hand_drawn": {
        "outlineStyle": "ink",
        "outlineWidth": 2,
        "shading": "soft2",
        "dither": "none",
        "filter": "paper_grain",
        "texelDensity": 2,
        "proportions": "natural hand-drawn proportions",
        "descriptor": "hand-drawn game art, expressive ink outlines, textured shading",
    },
    "chibi": {
        "outlineStyle": "bold",
        "outlineWidth": 2,
        "shading": "flat3",
        "dither": "none",
        "filter": "none",
        "texelDensity": 2,
        "proportions": "chibi proportions, large head, small body",
        "descriptor": "chibi game art, bold outlines, flat shading, cute large-head proportions",
    },
}


def _luminance(rgb: tuple[int, int, int]) -> float:
    r, g, b = rgb
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def darkest_hex(palette: list[str]) -> str:
    return min(palette, key=lambda h: _luminance(hex_to_rgb(h)))


def build_style_bible(
    *,
    art_style: str,
    view_angle: str,
    resolution: str,
    palette: list[str],
    source: str,
    description: str = "",
) -> dict:
    prof = STYLE_PROFILES.get(art_style, STYLE_PROFILES["pixel_art"])
    outline_color = darkest_hex(palette)
    view_words = view_angle.replace("_", " ")
    prompt_block = (
        f"{prof['descriptor']}, {prof['proportions']}, {view_words} view, "
        f"{prof['outlineWidth']}px {outline_color} outline, top-left lighting, "
        f"limited {len(palette)}-color palette"
    )
    negative_block = (
        "anti-aliasing, blurry edges, gradients, text, logos, watermark, extra figures, borders, frames"
    )
    out = {
        "artStyle": art_style,
        "viewAngle": view_angle,
        "resolution": resolution,
        "palette": list(palette),
        "maxColors": len(palette),
        "outline": {
            "style": prof["outlineStyle"],
            "color": outline_color,
            "width": prof["outlineWidth"],
        },
        "shading": prof["shading"],
        "dither": prof["dither"],
        "filter": prof["filter"],
        "texelDensity": prof["texelDensity"],
        "proportions": prof["proportions"],
        "light": {"dir": "top-left", "contrast": "medium"},
        "materials": list(MATERIAL_NAMES),
        "promptBlock": prompt_block,
        "negativeBlock": negative_block,
        "source": source,
    }
    if description:
        out["description"] = description
    return out


def material_colors(name: str, palette: list[str]) -> tuple[str, str, str]:
    """Deterministic dark/mid/light palette colors for one material."""
    sorted_pal = sorted(palette, key=lambda h: _luminance(hex_to_rgb(h)))
    n = len(sorted_pal)
    if n == 1:
        return sorted_pal[0], sorted_pal[0], sorted_pal[0]
    digest = hashlib.sha256(f"{name}:{','.join(sorted_pal)}".encode()).digest()
    third = max(1, n // 3)
    dark = sorted_pal[digest[0] % third]
    mid_pool = sorted_pal[third : max(third + 1, 2 * third)] or sorted_pal
    mid = mid_pool[digest[1] % len(mid_pool)]
    light_pool = sorted_pal[2 * third :] or sorted_pal[-1:]
    light = light_pool[digest[2] % len(light_pool)]
    return dark, mid, light


def _periodic_noise(
    xs: np.ndarray, ys: np.ndarray, seed: int, n_terms: int = 6, max_freq: int = 4
) -> np.ndarray:
    rng = np.random.default_rng(seed & 0xFFFFFFFF)
    field = np.zeros_like(xs, dtype=np.float64)
    for _ in range(n_terms):
        kx = int(rng.integers(-max_freq, max_freq + 1))
        ky = int(rng.integers(-max_freq, max_freq + 1))
        if kx == 0 and ky == 0:
            kx = 1
        phase = float(rng.uniform(0, 2 * np.pi))
        amp = float(rng.uniform(0.4, 1.0))
        field += amp * np.sin(2 * np.pi * (kx * xs + ky * ys) + phase)
    lo, hi = float(field.min()), float(field.max())
    if hi - lo < 1e-9:
        return np.full_like(field, 0.5)
    return (field - lo) / (hi - lo)


def _field_for(name: str, xs: np.ndarray, ys: np.ndarray, seed: int) -> np.ndarray:
    base = _periodic_noise(xs, ys, seed)
    fine = _periodic_noise(xs, ys, seed ^ 0x5F3759DF, n_terms=8, max_freq=9)
    if name == "wood":
        grain = 0.5 + 0.5 * np.sin(2 * np.pi * (ys * 8 + 0.25 * np.sin(2 * np.pi * xs * 2)))
        return 0.55 * grain + 0.3 * base + 0.15 * fine
    if name == "stone":
        # brick-like periodic pattern + noise
        bx, by = 4, 4
        row = np.floor(ys * by)
        shift = (row % 2) * 0.5
        u = (xs * bx + shift) % 1.0
        v = (ys * by) % 1.0
        mortar = (u < 0.06) | (v < 0.09)
        bricks = 0.65 + 0.25 * base
        bricks = np.where(mortar, 0.15, bricks)
        return np.clip(bricks + 0.15 * (fine - 0.5), 0.0, 1.0)
    if name == "metal":
        brushed = 0.5 + 0.5 * np.sin(2 * np.pi * (xs * 12 + ys * 2))
        return 0.45 * brushed + 0.35 * base + 0.2 * fine
    if name == "cloth":
        weave = 0.5 + 0.5 * np.sin(2 * np.pi * xs * 8) * np.sin(2 * np.pi * ys * 8)
        return 0.5 * weave + 0.35 * base + 0.15 * fine
    if name == "water":
        waves = 0.5 + 0.3 * np.sin(2 * np.pi * (xs * 2 + ys)) + 0.2 * np.sin(2 * np.pi * (xs * 5 - ys * 3))
        return 0.7 * waves + 0.3 * base
    # grass / default
    blades = _periodic_noise(xs, ys, seed ^ 0xA5A5A5A5, n_terms=8, max_freq=12)
    return 0.55 * base + 0.45 * blades


def make_material_swatch(
    name: str, palette: list[str], seed: int, size: int = 256
) -> Image.Image:
    """Seamless palette-locked material swatch (deterministic, periodic boundary)."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    xs = xs / float(size)
    ys = ys / float(size)
    mixed = seed ^ int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    field = _field_for(name, xs, ys, mixed)
    lo, hi = np.percentile(field, 2), np.percentile(field, 98)
    if hi - lo < 1e-9:
        field = np.full_like(field, 0.5)
    else:
        field = np.clip((field - lo) / (hi - lo), 0.0, 1.0)
    dark, mid, light = (np.array(hex_to_rgb(c), dtype=np.uint8) for c in material_colors(name, palette))
    idx = np.where(field < 0.42, 0, np.where(field < 0.72, 1, 2))
    pal = np.stack([dark, mid, light], axis=0)
    arr = pal[idx].astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def material_hex_list(palette: list[str]) -> list[dict]:
    out = []
    for name in MATERIAL_NAMES:
        dark, mid, light = material_colors(name, palette)
        out.append({"name": name, "colors": [dark, mid, light], "color": rgb_to_hex(hex_to_rgb(mid))})
    return out
