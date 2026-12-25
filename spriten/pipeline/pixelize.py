"""Pixel-grid cleanup helpers."""

from __future__ import annotations

import numpy as np
from PIL import Image


def remove_orphan_pixels(img: Image.Image) -> Image.Image:
    """Drop opaque pixels with no 4-neighbor opaque pixel (AA specks)."""
    arr = np.array(img.convert("RGBA"))
    mask = arr[:, :, 3] > 0
    if not mask.any():
        return Image.fromarray(arr, "RGBA")
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    neighbors = (
        padded[:-2, 1:-1].astype(np.uint8)
        + padded[2:, 1:-1].astype(np.uint8)
        + padded[1:-1, :-2].astype(np.uint8)
        + padded[1:-1, 2:].astype(np.uint8)
    )
    orphan = mask & (neighbors == 0)
    if orphan.any():
        arr[:, :, 3][orphan] = 0
    return Image.fromarray(arr, "RGBA")


def assert_grid_exact(img: Image.Image, width: int, height: int) -> None:
    if img.size != (width, height):
        raise ValueError(f"image is {img.size}, expected {(width, height)}")
