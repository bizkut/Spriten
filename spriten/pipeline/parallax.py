"""Parallax background layers that repeat horizontally without a visible seam."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from PIL import Image

from .anchor import threshold_alpha
from .chroma import key_out
from .palette import quantize_rgba

SIZES = ("320x180", "480x270", "640x360", "960x540")
_OVERLAP = 0.2


class Role(NamedTuple):
    name: str
    scroll: float  # 0 = fixed to the camera, 1 = moves with the world
    prompt: str


ROLES: dict[str, Role] = {
    "sky": Role("sky", 0.1, "the farthest background only: open sky and atmosphere, no ground and no objects in front"),
    "far": Role("far", 0.3, "distant scenery only, low contrast and hazy, filling the lower half of the image"),
    "mid": Role("mid", 0.55, "middle distance scenery only, filling the lower 45 percent of the image"),
    "near": Role("near", 0.8, "near scenery only, strong contrast, filling the lower third of the image"),
    "foreground": Role("foreground", 1.2, "a low dark foreground strip only, filling the lower 20 percent of the image"),
}
STACKS: dict[int, tuple[str, ...]] = {
    2: ("sky", "mid"),
    3: ("sky", "far", "near"),
    4: ("sky", "far", "mid", "near"),
    5: ("sky", "far", "mid", "near", "foreground"),
}


def wrap_horizontal(img: Image.Image, width: int) -> Image.Image:
    """Shorten `img` to `width` so that its right edge continues into its left edge.

    The spare columns are laid over the start and joined along the path where the
    two differ least, so nothing is blended and the pixels stay sharp. The path may
    run sideways, which lets it follow the edge of a cloud or a hill. Pass an image
    that already has its final colors: only differences that remain visible count.
    """
    arr = np.array(img.convert("RGBA"))
    spare = arr.shape[1] - width
    if not 0 < spare <= width:
        raise ValueError("image must be wider than `width` by at most `width`")
    head, tail = arr[:, :spare], arr[:, width:]
    # Colors under transparent pixels do not matter.
    a = head.astype(np.float64)
    b = tail.astype(np.float64)
    a[..., :3] *= a[..., 3:] / 255.0
    b[..., :3] *= b[..., 3:] / 255.0
    cost = np.sqrt(((a - b) ** 2).sum(axis=2)) + 0.5  # the constant prefers short paths
    height = cost.shape[0]
    upto = np.cumsum(cost, axis=1)
    before = upto - cost
    # enter[y, x]: cheapest path that comes down into (y, x), before moving sideways.
    enter = cost.copy()
    for y in range(height):
        if y:
            enter[y] += leave
        from_left = np.minimum.accumulate(enter[y] - upto[y]) + upto[y]
        from_right = np.minimum.accumulate((enter[y] + before[y])[::-1])[::-1] - before[y]
        leave = np.minimum(from_left, from_right)
    cut = np.empty(height, dtype=int)
    x = int(leave.argmin())
    for y in range(height - 1, -1, -1):
        cut[y] = x
        left = enter[y, : x + 1] - upto[y, : x + 1] + upto[y, x]
        right = enter[y, x:] + before[y, x:] - before[y, x]
        x = int(left.argmin()) if left.min() <= right.min() else x + int(right.argmin())
    out = arr[:, :width].copy()
    from_tail = np.arange(spare)[None, :] < cut[:, None]
    out[:, :spare][from_tail] = tail[from_tail]
    return Image.fromarray(out, "RGBA")


def seam_metrics(img: Image.Image) -> dict[str, Any]:
    """Compare the step across the wrap with the steps between neighboring columns."""
    arr = np.asarray(img.convert("RGBA")).astype(np.float64)
    steps = np.abs(np.diff(arr, axis=1)).mean(axis=(0, 2))
    edge = float(np.abs(arr[:, 0] - arr[:, -1]).mean())
    typical, worst = float(steps.mean()), float(np.percentile(steps, 99))
    return {
        "edgeDiff": round(edge, 3),
        "interiorDiff": round(typical, 3),
        "ok": edge <= max(worst, typical * 2.0, 1.0),
    }


def finish_layer(
    raw_path: Path,
    size: tuple[int, int],
    *,
    key: str | None,
    palette: list[str] | None,
    max_colors: int = 16,
) -> tuple[Image.Image, dict[str, Any]]:
    """Raw scene -> exact-size, palette-locked layer. `key=None` means opaque."""
    width, height = size
    with Image.open(raw_path) as src:
        img = src.convert("RGBA")
    method = "opaque"
    if key is not None:
        keyed = key_out(img, key, top_only=True)
        img, method = keyed.image, keyed.method
    # Cover the target. Scenery keeps its bottom edge, the sky keeps its middle.
    full = width + round(width * _OVERLAP)
    scale = max(full / img.width, height / img.height)
    crop_w, crop_h = full / scale, height / scale
    left = (img.width - crop_w) / 2
    top = (img.height - crop_h) * (0.5 if key is None else 1.0)
    img = img.resize((full, height), Image.Resampling.BOX, box=(left, top, left + crop_w, top + crop_h))
    img, colors = quantize_rgba(threshold_alpha(img), palette, max_colors)
    out = wrap_horizontal(img, width)
    coverage = float((np.asarray(out)[:, :, 3] > 0).mean())
    return out, {
        "matteMethod": method,
        "coverage": round(coverage, 4),
        "palette": colors,
        "seam": seam_metrics(out),
    }


def godot_scene(layers: list[dict[str, Any]], width: int, *, pixel_art: bool) -> str:
    """Godot 4.3+ scene with one repeating Parallax2D per layer."""
    lines = [f"[gd_scene load_steps={len(layers) + 1} format=3]", ""]
    for i, layer in enumerate(layers, start=1):
        lines.append(f'[ext_resource type="Texture2D" path="res://godot/{layer["file"]}" id="{i}"]')
    lines += ["", '[node name="Parallax" type="Node2D"]']
    for i, layer in enumerate(layers, start=1):
        name = layer["name"].capitalize()
        lines += [
            "",
            f'[node name="{name}" type="Parallax2D" parent="."]',
            f'scroll_scale = Vector2({layer["scroll"]:g}, 1)',
            f"repeat_size = Vector2({width}, 0)",
            "repeat_times = 3",
            "",
            f'[node name="Sprite" type="Sprite2D" parent="{name}"]',
            *(["texture_filter = 1"] if pixel_art else []),
            f'texture = ExtResource("{i}")',
            "centered = false",
        ]
    return "\n".join(lines) + "\n"
