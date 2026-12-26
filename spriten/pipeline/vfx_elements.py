"""AI-drawn effect elements: clean-up, and rendering any preset with them."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from PIL import Image

from .anchor import crop_content, threshold_alpha
from .chroma import key_out
from .palette import derive_palette, quantize_rgba, rgb_to_hex
from .pixelize import remove_orphan_pixels
from .vfx import PRESETS

ELEMENTS: dict[str, str] = {
    "flame": "one stylized tongue of fire, teardrop shaped, tip pointing straight up",
    "smoke": "one round billowing smoke puff in mid grey tones with a clear outline",
    "shard": "one sharp angular debris shard, pointed, chunky",
    "leaf": "one single leaf seen from above, stem at the bottom",
    "rune": "one flat circular magic rune emblem seen straight on, symmetric glyph inside a ring",
    "spark": "one bright four-pointed spark star, thin sharp rays",
    "droplet": "one liquid droplet, teardrop shaped, tip pointing straight up",
}
DEFAULT_ELEMENTS = ("flame", "smoke", "shard", "leaf", "rune")


class Stamp(NamedTuple):
    """One element drawn on a frame; positions and size are fractions of the frame."""

    element: str
    x: float
    y: float
    size: float
    angle: float = 0.0
    alpha: float = 1.0


def finish_element(
    raw_path: Path, key: str, size: int, palette: list[str] | None, max_colors: int = 16
) -> tuple[Image.Image, list[str], str]:
    """Raw engine image -> centered, palette-locked square element bitmap."""
    with Image.open(raw_path) as src:
        keyed = key_out(src, key)
    content = crop_content(keyed.image)
    if content is None or keyed.background_fraction < 0.05:
        raise ValueError("element was not drawn on a plain background")
    inner = max(1, size - 2 * max(1, size // 32))
    scale = inner / max(content.size)
    fitted = content.resize(
        (max(1, round(content.width * scale)), max(1, round(content.height * scale))),
        Image.Resampling.BOX,
    )
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2))
    out, colors = quantize_rgba(
        remove_orphan_pixels(threshold_alpha(canvas)), palette, max_colors
    )
    return out, colors, keyed.method


def _pick(available: dict[str, Image.Image], *wanted: str) -> str:
    return next((name for name in wanted if name in available), next(iter(available)))


def _ease_out(t: float) -> float:
    return 1.0 - (1.0 - t) ** 2


def _stamps(
    preset: dict[str, Any],
    available: dict[str, Image.Image],
    phase: float,
    loop: bool,
    rng: random.Random,
) -> list[Stamp]:
    """Stamps for one frame. Looping motion uses whole cycles of `phase` so it wraps."""
    family = preset["family"]
    count = min(18, int(preset.get("count", 10)))
    wave = 2.0 * math.pi * phase
    out: list[Stamp] = []

    def life(offset: float) -> float:
        if loop:
            return (phase + offset) % 1.0
        return min(1.0, max(0.0, (phase - 0.25 * offset) / 0.75))

    if family == "flame":
        el = _pick(available, "flame")
        for i in range(5):
            t, x, sway = life(i / 5), rng.uniform(0.3, 0.7), rng.uniform(0, 2 * math.pi)
            out.append(
                Stamp(el, x + 0.04 * math.sin(2 * math.pi * t + sway), 0.6 - 0.5 * t, 0.26 * (1 - 0.6 * t), 0, math.sin(math.pi * t))
            )
        for side in (-1, 1):
            s = 0.5 + 0.05 * math.sin(wave + side * 2.0)
            out.append(Stamp(el, 0.5 + side * 0.17, 0.95 - s / 2, s, -side * 8 + 4 * math.sin(wave + side)))
        s = 0.76 + 0.05 * math.sin(wave)
        out.append(Stamp(el, 0.5, 0.97 - s / 2, s, 4 * math.sin(wave + 1.0)))
    elif family == "particles":
        shape, motion = preset.get("shape"), preset.get("motion", "rise")
        el = _pick(available, *(("leaf",) if shape == "leaf" else ("spark", "shard")))
        drift = 0.12 if preset.get("wind") else 0.05
        for i in range(count):
            offset, x0 = (i + rng.random() * 0.5) / count, rng.uniform(0.12, 0.88)
            s, spin = rng.uniform(0.1, 0.18), rng.choice((-1, 1))
            t = life(offset)
            if motion == "orbit":
                a = 2 * math.pi * (offset + phase)
                out.append(Stamp(el, 0.5 + 0.36 * math.cos(a), 0.5 + 0.36 * math.sin(a), s * (0.8 + 0.2 * math.sin(a))))
            elif motion == "scatter":
                a, r = 2 * math.pi * offset, 0.42 * _ease_out(t) * rng.uniform(0.6, 1.0)
                out.append(Stamp(el, 0.5 + r * math.cos(a), 0.5 + r * math.sin(a), s, -math.degrees(a), 1 - t))
            else:
                y = 1.0 - t if motion == "rise" else t
                sway = math.sin(2 * math.pi * (t + offset))
                angle = spin * 360 * t if shape == "leaf" else 0.0
                out.append(Stamp(el, x0 + drift * sway, y, s, angle, math.sin(math.pi * t)))
    elif family == "puff":
        el = _pick(available, "smoke")
        if preset.get("pulse"):
            out.append(Stamp(el, 0.5, 0.5, 0.74 + 0.1 * math.sin(wave)))
        else:
            for i in range(count):
                t, x0 = life(i / count), rng.uniform(0.36, 0.64)
                drift = 0.16 * t * rng.choice((-1, 1)) if preset.get("drift") else 0.0
                out.append(Stamp(el, x0 + drift, 0.86 - 0.7 * t, 0.2 + 0.26 * t, 0, math.sin(math.pi * t)))
            out.sort(key=lambda s: s.y)
    elif family == "rune":
        out.append(Stamp(_pick(available, "rune"), 0.5, 0.5, 0.88 + 0.05 * math.sin(wave), 360 * phase))
    elif family == "ring":
        el = _pick(available, "rune")
        if loop:
            out.append(Stamp(el, 0.5, 0.5, 0.86 + 0.08 * math.sin(wave)))
        else:
            out.append(Stamp(el, 0.5, 0.5, 0.15 + 0.83 * _ease_out(phase), 0, 1 - phase))
    elif family == "burst":
        smoke, core, debris = (_pick(available, n) for n in ("smoke", "flame", "shard"))
        for i in range(5):
            a, r = 2 * math.pi * (i + rng.random()) / 5, 0.24 * _ease_out(phase)
            t = max(0.0, (phase - 0.25) / 0.75)
            out.append(Stamp(smoke, 0.5 + r * math.cos(a), 0.5 + r * math.sin(a) - 0.1 * t, 0.2 + 0.24 * t, 0, math.sin(math.pi * t)))
        for i in range(8):
            a, r = 2 * math.pi * i / 8, 0.17 * _ease_out(phase)
            grow = 0.14 + 0.32 * _ease_out(min(1.0, phase * 2))
            out.append(Stamp(core, 0.5 + r * math.cos(a), 0.5 + r * math.sin(a), grow, 270 - math.degrees(a), 1 - 1.5 * phase))
        for i in range(min(14, count)):
            a, speed = 2 * math.pi * (i + rng.random()) / min(14, count), rng.uniform(0.28, 0.46)
            r = speed * _ease_out(phase)
            out.append(Stamp(debris, 0.5 + r * math.cos(a), 0.5 + r * math.sin(a) + 0.1 * phase**2, rng.uniform(0.07, 0.14), 270 - math.degrees(a), 1 - phase))
    elif family == "splash":
        el = _pick(available, "droplet", "shard")
        for i in range(count):
            vx, vy, s = rng.uniform(-0.42, 0.42), rng.uniform(0.7, 1.35), rng.uniform(0.08, 0.16)
            x, y = 0.5 + vx * phase, 0.85 - vy * phase + 1.3 * phase**2
            angle = -math.degrees(math.atan2(vx, vy - 2.6 * phase))
            out.append(Stamp(el, x, y, s, angle, 1 - phase**2))
    else:  # streak
        el = _pick(available, *(("droplet",) if preset.get("rain") else ("spark", "shard")))
        for i in range(count):
            offset, x0, y0, s = rng.random(), rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.18)
            if preset.get("jagged"):
                flicker = math.sin(2 * math.pi * (2 * phase + offset))
                out.append(Stamp(el, x0, y0, 0.2 + s, 360 * offset, max(0.0, flicker)))
            else:
                t = life(offset)
                out.append(Stamp(el, x0 - 0.2 * (t - 0.5), 1.2 * t - 0.1, s, -10))
    return out


def _draw(canvas: Image.Image, art: Image.Image, stamp: Stamp, hard: bool) -> None:
    size = canvas.width
    alpha = min(1.0, max(0.0, stamp.alpha))
    if alpha < 0.12:
        return
    # Hard-edged styles have no partial transparency, so they fade by shrinking.
    side = round(size * stamp.size * (0.45 + 0.55 * alpha if hard else 1.0))
    if side < 2:
        return
    img = art.resize((side, side), Image.Resampling.BOX)
    if stamp.angle % 360:
        img = img.rotate(stamp.angle, Image.Resampling.BICUBIC, expand=True)
    if hard:
        img = threshold_alpha(img)
    elif alpha < 1.0:
        img.putalpha(img.getchannel("A").point(lambda v: round(v * alpha)))
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    layer.paste(img, (round(stamp.x * size - img.width / 2), round(stamp.y * size - img.height / 2)))
    canvas.alpha_composite(layer)


def render_element_frames(
    preset: str,
    elements: dict[str, Image.Image],
    *,
    size: int,
    frame_count: int,
    loop: bool,
    seed: int,
    palette: list[str] | None = None,
    hard: bool = True,
) -> dict[str, Any]:
    """Render `preset` by moving the given element bitmaps instead of drawn shapes."""
    if not elements:
        raise ValueError("element pack is empty")
    spec = PRESETS[preset]
    if palette is None:
        opaque = [np.asarray(e)[np.asarray(e)[:, :, 3] > 0][:, :3] for e in elements.values()]
        palette = [rgb_to_hex(c) for c in derive_palette(np.concatenate(opaque), 32)]
    salt = sum(ord(ch) for ch in preset) * 40503
    frames: list[Image.Image] = []
    used: set[str] = set()
    for i in range(frame_count):
        phase = i / frame_count if loop else i / max(1, frame_count - 1)
        # Same random layout on every frame; only `phase` moves.
        rng = random.Random((seed * 2654435761 + salt) & 0x7FFFFFFF)
        frame = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        for stamp in _stamps(spec, elements, phase, loop, rng):
            used.add(stamp.element)
            _draw(frame, elements[stamp.element], stamp, hard)
        frames.append(quantize_rgba(frame, palette)[0])
    return {"frames": frames, "palette": palette, "elementsUsed": sorted(used)}
