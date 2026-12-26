"""Palette quantization in OKLab with deterministic palette derivation."""

from __future__ import annotations

import re

import numpy as np
from PIL import Image

_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")


class PaletteError(ValueError):
    pass


def normalize_hex(value: str) -> str:
    m = _HEX_RE.match(str(value).strip())
    if not m:
        raise PaletteError(f"invalid hex color: {value!r} (expected #RRGGBB)")
    return "#" + m.group(1).upper()


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    h = normalize_hex(value)[1:]
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def rgb_to_hex(rgb) -> str:
    r, g, b = (int(max(0, min(255, round(float(v))))) for v in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    r = _srgb_to_linear(arr[..., 0])
    g = _srgb_to_linear(arr[..., 1])
    b = _srgb_to_linear(arr[..., 2])
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = np.cbrt(l)
    m_ = np.cbrt(m)
    s_ = np.cbrt(s)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    bb = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, bb], axis=-1)


def oklab_to_rgb(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float64)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l = l_**3
    m = m_**3
    s = s_**3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    out = np.stack([_linear_to_srgb(r), _linear_to_srgb(g), _linear_to_srgb(bb)], axis=-1)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def _nearest_indices(pixels_lab: np.ndarray, palette_lab: np.ndarray, chunk: int = 65536) -> np.ndarray:
    n = pixels_lab.shape[0]
    out = np.empty(n, dtype=np.int64)
    for start in range(0, n, chunk):
        block = pixels_lab[start : start + chunk]
        d = ((block[:, None, :] - palette_lab[None, :, :]) ** 2).sum(axis=2)
        out[start : start + chunk] = d.argmin(axis=1)
    return out


def derive_palette(pixels_rgb: np.ndarray, max_colors: int = 16) -> list[tuple[int, int, int]]:
    """Deterministic palette extraction (k-means in OKLab, most common color first).

    Clusters start far apart and common colors count by their square root, so a large
    dark area takes a few shades and small accents (a lamp, a red cloak) keep theirs.
    """
    pixels = np.asarray(pixels_rgb, dtype=np.uint8).reshape(-1, 3)
    if pixels.shape[0] == 0:
        return []
    uniq, counts = np.unique(pixels, axis=0, return_counts=True)
    order = sorted(
        range(len(uniq)), key=lambda i: (-int(counts[i]), tuple(int(v) for v in uniq[i]))
    )
    if len(uniq) <= max_colors:
        return [tuple(int(v) for v in uniq[i]) for i in order]

    k = max(1, int(max_colors))
    uniq_lab = rgb_to_oklab(uniq)
    weights = np.sqrt(counts)
    seeds = [order[0]]
    dist = ((uniq_lab - uniq_lab[seeds[0]]) ** 2).sum(axis=1)
    while len(seeds) < k:
        seeds.append(int(np.argmax(dist * weights)))
        dist = np.minimum(dist, ((uniq_lab - uniq_lab[seeds[-1]]) ** 2).sum(axis=1))
    centers = uniq_lab[seeds].copy()

    for _ in range(12):
        labels = _nearest_indices(uniq_lab, centers)
        new_centers = centers.copy()
        for j in range(k):
            sel = labels == j
            if sel.any():
                new_centers[j] = np.average(uniq_lab[sel], axis=0, weights=weights[sel])
        if np.allclose(new_centers, centers, atol=1e-6):
            centers = new_centers
            break
        centers = new_centers

    # Snap centers to the nearest real unique color to avoid invented shades.
    idx = _nearest_indices(centers, uniq_lab)
    result: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for i in idx:
        c = tuple(int(v) for v in uniq[i])
        if c not in seen:
            seen.add(c)
            result.append(c)
    # deterministic ordering: frequency desc
    result.sort(key=lambda c: (-int(counts[np.where((uniq == c).all(axis=1))[0][0]]), c))
    return result


def quantize_rgba(
    img: Image.Image, palette: list[str] | None = None, max_colors: int = 16
) -> tuple[Image.Image, list[str]]:
    """Snap opaque pixels to the palette (or a derived <=max_colors palette)."""
    rgba = np.array(img.convert("RGBA"))
    opaque = rgba[:, :, 3] > 0
    if not opaque.any():
        return Image.fromarray(rgba, "RGBA"), [normalize_hex(c) for c in (palette or [])]

    if palette:
        pal_rgb = [hex_to_rgb(c) for c in palette]
        pal_hex = [normalize_hex(c) for c in palette]
    else:
        pal_rgb = derive_palette(rgba[:, :, :3][opaque], max_colors)
        pal_hex = [rgb_to_hex(c) for c in pal_rgb]

    pal_arr = np.array(pal_rgb, dtype=np.uint8)
    pixels = rgba[:, :, :3][opaque]
    idx = _nearest_indices(rgb_to_oklab(pixels), rgb_to_oklab(pal_arr))
    mapped = pal_arr[idx]
    rgba[:, :, :3][opaque] = mapped
    return Image.fromarray(rgba, "RGBA"), pal_hex
