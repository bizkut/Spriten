"""Sprite post-processing orchestrator: matte -> anchor -> pixel grid -> palette."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .anchor import crop_content, fit_anchor, strip_base
from .matte import remove_background
from .palette import quantize_rgba
from .pixelize import remove_orphan_pixels


@dataclass
class SpritePostOptions:
    target_width: int
    target_height: int
    palette: list[str] | None = None
    max_colors: int = 16
    no_base: bool = False
    skip_bg_removal: bool = False


@dataclass
class SpritePostResult:
    image: Image.Image
    palette: list[str]
    anchor_x: int
    anchor_y: int
    bbox: tuple[int, int, int, int]
    matte_method: str
    background_rgb: tuple[int, int, int] | None
    notes: dict = field(default_factory=dict)


def postprocess_rgba(
    working: Image.Image,
    opts: SpritePostOptions,
    *,
    matte_method: str = "existing-alpha",
    background_rgb: tuple[int, int, int] | None = None,
) -> SpritePostResult:
    """Fit/palette-lock an RGBA image that already has transparency (or full scene)."""
    working = working.convert("RGBA")
    if working.getextrema()[3][1] == 0:
        raise ValueError("image is fully transparent")
    canvas, info = fit_anchor(working, opts.target_width, opts.target_height)
    canvas = remove_orphan_pixels(canvas)
    quantized, palette_hex = quantize_rgba(canvas, opts.palette, opts.max_colors)
    quantized = remove_orphan_pixels(quantized)

    arr = np.asarray(quantized)
    ys, xs = np.nonzero(arr[:, :, 3] > 0)
    if ys.size == 0:
        raise ValueError("sprite vanished during palette cleanup")
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return SpritePostResult(
        image=quantized,
        palette=palette_hex,
        anchor_x=(x0 + x1) // 2,
        anchor_y=y1,
        bbox=(x0, y0, x1, y1),
        matte_method=matte_method,
        background_rgb=background_rgb,
        notes={"fit": info, "alphaCutoff": 128, "colors": len(palette_hex)},
    )


def postprocess_sprite(raw_path: Path, opts: SpritePostOptions) -> SpritePostResult:
    with Image.open(raw_path) as src:
        img = src.convert("RGBA")

    matte_method = "existing-alpha"
    background_rgb = None
    working = img
    if not opts.skip_bg_removal:
        matte = remove_background(img)
        matte_method = matte.method
        background_rgb = matte.background_rgb
        working = matte.image
        if opts.no_base:
            working = strip_base(working)
        cropped = crop_content(working)
        if cropped is None:
            raise ValueError("image has no opaque pixels after background removal")
        working = cropped

    return postprocess_rgba(
        working, opts, matte_method=matte_method, background_rgb=background_rgb
    )
