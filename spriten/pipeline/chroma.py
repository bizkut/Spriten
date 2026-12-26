"""Chroma-key backgrounds for art that a subject matte handles badly.

Effects (sparks, smoke, many loose particles) and wide scenery have no single
subject, so the prompt asks for a flat key color and the key is removed here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from .palette import hex_to_rgb, rgb_to_oklab

KEYS: dict[str, tuple[int, int, int]] = {"magenta": (255, 0, 255), "green": (0, 255, 0)}
_PINKISH = re.compile(r"\b(pink|purple|violet|magenta|fuchsia|lilac|lavender|arcane)", re.IGNORECASE)

# RGB distance: how far the painted background may be from the requested key, and
# how far a pixel may be from the painted background to count as background.
_KEY_MATCH = 120.0
_KEY_TOLERANCE = 95.0
# How much stronger the key's channels are than the others in a pixel that still
# carries key color, and how far from the background such pixels are looked for.
_SPILL = 50
_SPILL_REACH = 4
_PLAIN_TOLERANCE = 36.0


@dataclass
class KeyResult:
    image: Image.Image
    method: str  # chroma | border | existing-alpha
    background_rgb: tuple[int, int, int] | None
    background_fraction: float


def choose_key(palette: list[str] | None, text: str = "") -> str:
    """Pick the key color that is farthest from the art's own colors."""
    if palette:
        lab = rgb_to_oklab(np.array([hex_to_rgb(c) for c in palette]))
        return max(
            KEYS,
            key=lambda name: float(
                ((lab - rgb_to_oklab(np.array(KEYS[name]))) ** 2).sum(axis=1).min()
            ),
        )
    return "green" if _PINKISH.search(text) else "magenta"


def key_prompt(key: str) -> str:
    r, g, b = KEYS[key]
    return (
        f"perfectly flat solid pure {key} (#{r:02X}{g:02X}{b:02X}) chroma key background, "
        f"no gradient, no shadow and no glow on the background, no {key} in the artwork itself"
    )


def key_out(img: Image.Image, key: str, *, top_only: bool = False) -> KeyResult:
    """Make the background transparent.

    `top_only` samples the background from the top edge, for scenery that touches
    the other three edges.
    """
    arr = np.array(img.convert("RGBA"))
    transparent = float((arr[:, :, 3] < 128).mean())
    if transparent > 0.01:
        return KeyResult(img.convert("RGBA"), "existing-alpha", None, transparent)

    rgb = arr[:, :, :3].astype(np.float32)
    band = max(2, arr.shape[0] // 100)
    if top_only:
        border = rgb[:band].reshape(-1, 3)
    else:
        border = np.concatenate(
            [e.reshape(-1, 3) for e in (rgb[:band], rgb[-band:], rgb[:, :band], rgb[:, -band:])]
        )
    bg = np.median(border, axis=0)
    dist = np.sqrt(((rgb - bg) ** 2).sum(axis=2))

    if float(np.linalg.norm(bg - np.array(KEYS[key], dtype=np.float32))) <= _KEY_MATCH:
        # The key never appears in the art, so enclosed gaps are background too.
        # Growing the mask removes the blended edge pixels.
        grow = max(1, round(min(arr.shape[:2]) / 600))
        mask = ndimage.binary_dilation(dist <= _KEY_TOLERANCE, iterations=grow)
        # JPEG sources smear the key into thin shapes; drop those tinted edge pixels.
        r, g, b = (rgb[:, :, i] for i in range(3))
        tint = np.minimum(r, b) - g if key == "magenta" else g - np.maximum(r, b)
        mask |= ndimage.binary_dilation(mask, iterations=_SPILL_REACH) & (tint > _SPILL)
        method = "chroma"
    else:
        # The engine painted another plain color: it may occur in the art as well.
        labels, _ = ndimage.label(dist <= _PLAIN_TOLERANCE)
        edges = [labels[0]] if top_only else [labels[0], labels[-1], labels[:, 0], labels[:, -1]]
        touching = np.unique(np.concatenate(edges))
        mask = np.isin(labels, touching[touching > 0])
        method = "border"

    arr[mask] = 0
    arr[~mask, 3] = 255
    return KeyResult(
        Image.fromarray(arr, "RGBA"),
        method,
        tuple(int(round(float(c))) for c in bg),
        float(mask.mean()),
    )
