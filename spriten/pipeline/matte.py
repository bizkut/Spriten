"""Deterministic background removal for opaque plain-background art (v1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

_FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


@dataclass
class MatteResult:
    image: Image.Image
    method: str
    background_rgb: tuple[int, int, int] | None
    background_fraction: float


def remove_background(img: Image.Image, tolerance: float = 36.0) -> MatteResult:
    """Remove a plain paper/white background connected to the border.

    - If the input already has meaningful transparency, keep it.
    - Otherwise estimate background color from the border, mark pixels within
      `tolerance` (RGB Euclidean), and remove only components touching the border
      (flood-fill semantics via connected components).
    """
    rgba = img.convert("RGBA")
    arr = np.array(rgba)
    alpha = arr[:, :, 3]
    if float((alpha < 250).mean()) > 0.01:
        return MatteResult(
            image=rgba,
            method="existing-alpha",
            background_rgb=None,
            background_fraction=float((alpha < 128).mean()),
        )

    rgb = arr[:, :, :3].astype(np.float32)
    border = np.concatenate(
        [
            rgb[:2].reshape(-1, 3),
            rgb[-2:].reshape(-1, 3),
            rgb[:, :2].reshape(-1, 3),
            rgb[:, -2:].reshape(-1, 3),
        ]
    )
    bg = np.median(border, axis=0)
    dist = np.sqrt(((rgb - bg) ** 2).sum(axis=2))
    candidate = dist <= tolerance

    labels, _n = ndimage.label(candidate, structure=_FOUR)
    border_labels: set[int] = set()
    for edge in (labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]):
        border_labels.update(int(v) for v in np.unique(edge))
    border_labels.discard(0)

    if border_labels:
        bg_mask = np.isin(labels, list(border_labels))
    else:
        bg_mask = np.zeros(labels.shape, dtype=bool)

    arr[:, :, 3] = np.where(bg_mask, 0, 255).astype(np.uint8)
    return MatteResult(
        image=Image.fromarray(arr, "RGBA"),
        method="flood-color",
        background_rgb=tuple(int(round(float(v))) for v in bg),
        background_fraction=float(bg_mask.mean()),
    )
