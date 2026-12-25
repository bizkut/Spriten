"""Procedural particle/sheet VFX renderer with a Sprixen-style preset catalogue."""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

PRESET_FAMILIES = (
    "flame",
    "particles",
    "puff",
    "rune",
    "burst",
    "ring",
    "splash",
    "streak",
)

# 43 named presets across the families (Sprixen ~43 families parity).
# fields: family, loop, description, colors (hex), plus family params.
PRESETS: dict[str, dict[str, Any]] = {
    "flame": {"family": "flame", "loop": True, "desc": "Rising campfire flame", "colors": ["#FFE08A", "#FF9A2E", "#E8451F", "#8C1D12"]},
    "fireball": {"family": "burst", "loop": False, "desc": "Bursting fireball with embers", "colors": ["#FFF2B0", "#FFB13B", "#F0521C", "#7A1B0C"], "count": 28},
    "ember": {"family": "particles", "loop": True, "desc": "Slow rising glowing embers", "colors": ["#FFE6A0", "#FF9D3C", "#D84A1A"], "motion": "rise", "count": 22, "size": 3, "shape": "circle"},
    "smoke": {"family": "puff", "loop": True, "desc": "Rising grey smoke puffs", "colors": ["#6E7378", "#4A4E53", "#2E3135"], "count": 7, "drift": True},
    "steam": {"family": "puff", "loop": True, "desc": "Soft white steam venting upward", "colors": ["#FFFFFF", "#DCE7EE", "#B8C8D4"], "count": 6, "drift": False},
    "dust": {"family": "particles", "loop": True, "desc": "Floating dust motes", "colors": ["#E8D9B8", "#C7B58E", "#9A8A6C"], "motion": "rise", "count": 18, "size": 2, "shape": "circle"},
    "sand_dust": {"family": "particles", "loop": True, "desc": "Windblown sand particles", "colors": ["#E6C88A", "#C9A265", "#8F6F3E"], "motion": "rise", "count": 26, "size": 2, "shape": "circle", "wind": True},
    "spark": {"family": "particles", "loop": False, "desc": "Sharp radial spark burst", "colors": ["#FFFFFF", "#FFE066", "#FFA726"], "motion": "scatter", "count": 26, "size": 2, "shape": "line"},
    "electric_spark": {"family": "streak", "loop": True, "desc": "Crackling electric arcs", "colors": ["#FFFFFF", "#9BD7FF", "#4A8BFF"], "count": 5, "jagged": True},
    "lightning": {"family": "streak", "loop": True, "desc": "Jagged lightning bolt flicker", "colors": ["#FFFFFF", "#BFE4FF", "#6C9CFF"], "count": 3, "jagged": True, "bolt": True},
    "leaf": {"family": "particles", "loop": True, "desc": "Falling swaying leaves", "colors": ["#A7F070", "#38B764", "#EF7D57", "#B13E53"], "motion": "fall", "count": 14, "size": 6, "shape": "leaf", "wind": True},
    "petal": {"family": "particles", "loop": True, "desc": "Drifting cherry petals", "colors": ["#FFD6E0", "#FF9EB5", "#F26D8D"], "motion": "fall", "count": 16, "size": 5, "shape": "leaf", "wind": True},
    "ash": {"family": "particles", "loop": True, "desc": "Falling dark ash flakes", "colors": ["#8C8C8C", "#5E5E5E", "#3A3A3A"], "motion": "fall", "count": 24, "size": 3, "shape": "rect", "wind": True},
    "snow": {"family": "particles", "loop": True, "desc": "Gentle falling snowflakes", "colors": ["#FFFFFF", "#E8F2FF", "#CFE2F7"], "motion": "fall", "count": 28, "size": 3, "shape": "circle", "wind": True},
    "rain": {"family": "streak", "loop": True, "desc": "Slanted falling rain streaks", "colors": ["#CFE8FF", "#9CC8EF", "#6E9FC9"], "count": 30, "jagged": False, "rain": True},
    "splash": {"family": "splash", "loop": False, "desc": "Water droplets splashing upward", "colors": ["#E6F6FF", "#8FD0FF", "#3E8ED0"], "count": 18, "size": 4},
    "water_drop": {"family": "splash", "loop": False, "desc": "Single droplet impact ripple", "colors": ["#E6F6FF", "#8FD0FF", "#3E8ED0"], "count": 8, "size": 4},
    "bubble": {"family": "particles", "loop": True, "desc": "Rising translucent bubbles", "colors": ["#D6F6FF", "#8FE3F2", "#41A6F6"], "motion": "rise", "count": 12, "size": 6, "shape": "bubble"},
    "poison": {"family": "puff", "loop": True, "desc": "Sickly green poison cloud", "colors": ["#B6E86A", "#6EBB3A", "#356B1E"], "count": 7, "drift": True},
    "acid_splash": {"family": "splash", "loop": False, "desc": "Bubbling acid splatter", "colors": ["#E6FF8A", "#A6E02C", "#4E8A18"], "count": 18, "size": 4},
    "rune": {"family": "rune", "loop": True, "desc": "Rotating glowing rune ring", "colors": ["#D6F6FF", "#73EFF7", "#3B8BFF"], "shape": "circle"},
    "magic_circle": {"family": "rune", "loop": True, "desc": "Arcane rotating magic circle", "colors": ["#F4D8FF", "#C07BFF", "#7B3BFF"], "shape": "pentagram"},
    "glyph_burst": {"family": "rune", "loop": True, "desc": "Pulsing geometric glyph", "colors": ["#FFF2B0", "#FFC94A", "#E88A1A"], "shape": "hexagram"},
    "heal": {"family": "puff", "loop": True, "desc": "Soft rising green healing glow", "colors": ["#F0FFE0", "#A7F070", "#4CAF50"], "count": 8, "drift": False},
    "glow": {"family": "puff", "loop": True, "desc": "Warm pulsing glow", "colors": ["#FFF6D0", "#FFD870", "#FF9E30"], "count": 4, "drift": False, "pulse": True},
    "aura": {"family": "particles", "loop": True, "desc": "Orbiting energy motes", "colors": ["#FFFFFF", "#FFCD75", "#EF7D57"], "motion": "orbit", "count": 12, "size": 4, "shape": "circle"},
    "orb": {"family": "puff", "loop": True, "desc": "Floating glowing orb", "colors": ["#FFFFFF", "#BFE4FF", "#4A8BFF"], "count": 5, "drift": False, "pulse": True},
    "portal": {"family": "rune", "loop": True, "desc": "Swirling portal ring", "colors": ["#E6D0FF", "#9C6BFF", "#3B1E7A"], "shape": "spiral"},
    "star_sparkle": {"family": "particles", "loop": True, "desc": "Twinkling star sparkles", "colors": ["#FFFFFF", "#FFE9A8", "#FFD25A"], "motion": "rise", "count": 18, "size": 4, "shape": "star"},
    "twinkle": {"family": "particles", "loop": True, "desc": "Soft twinkling motes", "colors": ["#FFFFFF", "#D8E8FF", "#8FB8FF"], "motion": "orbit", "count": 16, "size": 3, "shape": "circle"},
    "heart": {"family": "particles", "loop": True, "desc": "Floating pink heart motes", "colors": ["#FFD6E0", "#FF7AA2", "#E8346A"], "motion": "rise", "count": 10, "size": 7, "shape": "heart"},
    "shield": {"family": "ring", "loop": True, "desc": "Pulsing protective ring", "colors": ["#E6F6FF", "#73EFF7", "#3B5DC9"], "count": 2},
    "ring_shock": {"family": "ring", "loop": False, "desc": "Expanding shockwave ring", "colors": ["#FFFFFF", "#FFCD75", "#EF7D57"], "count": 3},
    "explosion": {"family": "burst", "loop": False, "desc": "Fiery explosion with smoke", "colors": ["#FFFFFF", "#FFD25A", "#EF7D57", "#5D275D"], "count": 34},
    "muzzle": {"family": "burst", "loop": False, "desc": "Gun muzzle flash", "colors": ["#FFFFFF", "#FFE066", "#FF9A2E"], "count": 18},
    "confetti": {"family": "particles", "loop": False, "desc": "Celebration confetti burst", "colors": ["#B13E53", "#EF7D57", "#FFCD75", "#A7F070", "#38B764", "#41A6F6", "#73EFF7"], "motion": "scatter", "count": 36, "size": 5, "shape": "rect", "gravity": True},
    "wind": {"family": "streak", "loop": True, "desc": "Swirling wind streaks", "colors": ["#F4F4F4", "#94B0C2", "#566C86"], "count": 10, "jagged": False, "wind": True},
    "mist": {"family": "puff", "loop": True, "desc": "Low drifting mist", "colors": ["#E8F2F4", "#B8CDD4", "#7D99A4"], "count": 6, "drift": True},
    "fog": {"family": "puff", "loop": True, "desc": "Large slow fog bank", "colors": ["#C9D4D8", "#94A6AE", "#5E737D"], "count": 5, "drift": True, "big": True},
    "slime": {"family": "splash", "loop": False, "desc": "Green slime splatter", "colors": ["#D6FFA0", "#7AD04A", "#3B7A1E"], "count": 16, "size": 4},
    "blood": {"family": "splash", "loop": False, "desc": "Red impact splatter", "colors": ["#EF7D57", "#B13E53", "#6A1626"], "count": 14, "size": 4},
    "ghost_wisp": {"family": "puff", "loop": True, "desc": "Pale ghostly wisps", "colors": ["#FFFFFF", "#BFE4FF", "#6C9CFF"], "count": 6, "drift": True},
    "holy_light": {"family": "streak", "loop": True, "desc": "Descending rays of holy light", "colors": ["#FFFFFF", "#FFF2B0", "#FFD25A"], "count": 6, "jagged": False, "rays": True},
}

PRESET_NAMES = tuple(PRESETS.keys())
assert len(PRESET_NAMES) == 43, len(PRESET_NAMES)


def _hex_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def _rgba(c: tuple[int, int, int], a: int) -> tuple[int, int, int, int]:
    return (int(c[0]), int(c[1]), int(c[2]), int(max(0, min(255, a))))


def _lerp_color(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(a[0] + (b[0] - a[0]) * t)),
        int(round(a[1] + (b[1] - a[1]) * t)),
        int(round(a[2] + (b[2] - a[2]) * t)),
    )


def _star_points(cx: float, cy: float, r_out: float, r_in: float, points: int = 5, rot: float = -math.pi / 2) -> list[tuple[float, float]]:
    pts = []
    for i in range(points * 2):
        r = r_out if i % 2 == 0 else r_in
        a = rot + i * math.pi / points
        pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
    return pts


def _draw_soft_circle(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, color: tuple[int, int, int], alpha: float) -> None:
    """A few concentric discs to fake a soft particle without numpy blending."""
    if r <= 0.2 or alpha <= 0.004:
        return
    steps = 3 if r >= 4 else 1
    for i in range(steps):
        rr = r * (1.0 - i * 0.28)
        aa = int(255 * alpha * (0.55 if i == 0 else 0.5 + 0.2 * i))
        if rr >= 0.5:
            draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=_rgba(color, aa))


def _draw_particles(draw: ImageDraw.ImageDraw, size: int, p: dict[str, Any], phase: float, rng: random.Random, loop: bool, colors: list[tuple[int, int, int]]) -> None:
    motion = p.get("motion", "rise")
    count = int(p.get("count", 20))
    psize = float(p.get("size", 3))
    shape = p.get("shape", "circle")
    wind = bool(p.get("wind", False))
    gravity = bool(p.get("gravity", False))
    cx0 = size / 2.0
    for i in range(count):
        r = random.Random(rng.randrange(0, 2**31))
        color = colors[r.randrange(len(colors))]
        ox = r.uniform(-0.42, 0.42)
        oy = r.uniform(-0.42, 0.42)
        speed = r.uniform(0.5, 1.0)
        off = r.random()
        wob = r.uniform(0.0, 2.0 * math.pi)
        s_scale = r.uniform(0.6, 1.2)
        if motion == "rise":
            t = ((phase + off) % 1.0) if loop else (phase + off * 0.3) % 1.0
            x = size * (0.5 + ox * 0.8 + (0.05 * math.sin(wob + t * 6.28) if wind else 0.0))
            y = size * (0.86 - t * 0.78 + oy * 0.08)
            alpha = math.sin(math.pi * t) * speed
        elif motion == "fall":
            t = ((phase + off) % 1.0)
            x = size * (0.5 + ox + 0.12 * math.sin(wob + t * 6.28 + (t * 1.8 if wind else 0.0)))
            y = size * (-0.06 + t * 1.08)
            alpha = math.sin(math.pi * t) * speed
        elif motion == "orbit":
            t = phase if loop else phase
            ang = wob + t * 2 * math.pi
            rad = size * (0.18 + 0.20 * (off if not loop else (0.5 + 0.5 * off)))
            x = cx0 + math.cos(ang) * rad
            y = cx0 + math.sin(ang) * rad * 0.9
            alpha = 0.45 + 0.55 * abs(math.sin(math.pi * (t + off)))
        else:  # scatter
            t = phase
            ease = 1.0 - (1.0 - t) ** 2
            ang = wob
            rad = size * (0.03 + ease * (0.34 + 0.16 * off))
            x = cx0 + math.cos(ang) * rad
            y = cx0 + math.sin(ang) * rad
            if gravity:
                y += size * 0.45 * t * t
            alpha = max(0.0, (1.0 - t) ** 1.3) * speed
        rp = psize * s_scale * (1.0 if shape not in ("circle", "star", "bubble") else 1.0)
        if shape == "circle":
            _draw_soft_circle(draw, x, y, rp, color, alpha)
        elif shape == "bubble":
            rr = rp
            a = int(200 * alpha)
            draw.ellipse([x - rr, y - rr, x + rr, y + rr], outline=_rgba(color, a), width=max(1, int(rp * 0.3)))
            draw.ellipse([x - rr * 0.4, y - rr * 0.4, x - rr * 0.05, y - rr * 0.05], fill=_rgba((255, 255, 255), int(170 * alpha)))
        elif shape == "rect":
            rr = rp
            draw.rectangle([x - rr, y - rr * 0.6, x + rr, y + rr * 0.6], fill=_rgba(color, int(230 * alpha)))
        elif shape == "line":
            ang = r.uniform(0, 2 * math.pi)
            ln = rp * r.uniform(2.0, 4.5) * (0.5 + 0.5 * (1 - phase))
            draw.line([x, y, x + math.cos(ang) * ln, y + math.sin(ang) * ln], fill=_rgba(color, int(240 * alpha)), width=2)
        elif shape == "leaf":
            rr = rp
            draw.ellipse([x - rr, y - rr * 0.55, x + rr, y + rr * 0.55], fill=_rgba(color, int(230 * alpha)))
        elif shape == "star":
            draw.polygon(_star_points(x, y, rp * 1.7, rp * 0.65, 4, wob + phase * 3.0), fill=_rgba(color, int(240 * alpha)))
        elif shape == "heart":
            rr = rp * 0.75
            draw.ellipse([x - rr, y - rr * 1.1, x, y + rr * 0.2], fill=_rgba(color, int(230 * alpha)))
            draw.ellipse([x, y - rr * 1.1, x + rr, y + rr * 0.2], fill=_rgba(color, int(230 * alpha)))
            draw.polygon([(x - rr * 1.2, y - rr * 0.1), (x + rr * 1.2, y - rr * 0.1), (x, y + rr * 1.3)], fill=_rgba(color, int(230 * alpha)))


def _draw_flame(draw: ImageDraw.ImageDraw, size: int, p: dict[str, Any], phase: float, rng: random.Random, colors: list[tuple[int, int, int]]) -> None:
    hot, mid, outer, dark = (colors + colors[-1:] * 4)[:4]
    cx = size * 0.5
    n_tongues = 5
    for i in range(n_tongues):
        off = i / n_tongues + rng.uniform(-0.05, 0.05)
        t = (phase + off) % 1.0
        sway = math.sin(2 * math.pi * (phase + i * 0.37)) * size * 0.055 * (0.4 + t)
        x = cx + (i - (n_tongues - 1) / 2) * size * 0.085 + sway
        base_y = size * 0.92
        height = size * (0.42 + 0.16 * ((i * 7) % 3) / 2.0)
        for j in range(5):
            tj = (t + j * 0.16) % 1.0
            y = base_y - tj * height
            rr = size * (0.15 if i == 2 else 0.11) * (1.0 - tj * 0.72) * (0.8 + 0.2 * math.sin(tj * 8 + i))
            col = _lerp_color(hot, mid, min(1.0, tj * 2.2)) if tj < 0.45 else _lerp_color(mid, outer, (tj - 0.45) / 0.55)
            if tj > 0.78:
                col = _lerp_color(outer, dark, (tj - 0.78) / 0.22)
            alpha = (1.0 - tj) ** 0.7 * (0.9 if i == 2 else 0.75)
            draw.ellipse([x - rr, y - rr * 1.15, x + rr, y + rr * 1.15], fill=_rgba(col, int(230 * alpha)))
    # Rising sparks.
    for i in range(8):
        r = random.Random(rng.randrange(0, 2**31))
        t = (phase + r.random()) % 1.0
        x = cx + r.uniform(-0.18, 0.18) * size + math.sin(t * 9 + i) * 6
        y = size * (0.75 - t * 0.72)
        a = math.sin(math.pi * t) * 0.9
        _draw_soft_circle(draw, x, y, 2.0, hot, a)


def _draw_puff(draw: ImageDraw.ImageDraw, size: int, p: dict[str, Any], phase: float, rng: random.Random, colors: list[tuple[int, int, int]]) -> None:
    count = int(p.get("count", 6))
    drift = bool(p.get("drift", False))
    big = bool(p.get("big", False))
    pulse = bool(p.get("pulse", False))
    for i in range(count):
        r = random.Random(rng.randrange(0, 2**31))
        off = i / count + r.uniform(-0.05, 0.05)
        col = colors[i % len(colors)]
        if pulse:
            t = 0.5 + 0.5 * math.sin(2 * math.pi * (phase + off))
            cx = size * (0.5 + r.uniform(-0.12, 0.12))
            cy = size * (0.5 + r.uniform(-0.12, 0.12))
            rr = size * (0.20 + 0.08 * t) * (1.0 if not big else 1.5)
            _draw_soft_circle(draw, cx, cy, rr, col, 0.35 + 0.45 * t)
            continue
        t = (phase + off) % 1.0
        side = r.uniform(-0.28, 0.28)
        x = size * (0.5 + side * (0.5 + t)) + (math.sin(t * 6.28 + i) * 4 if drift else 0.0)
        base_y = 0.80 if not big else 0.62
        y = size * (base_y - t * (0.58 if not big else 0.32))
        rr = size * (0.09 if not big else 0.17) * (0.5 + 1.3 * t)
        a = math.sin(math.pi * min(1.0, t * 1.15)) * (0.55 if not big else 0.42)
        _draw_soft_circle(draw, x, y, rr, col, a)


def _draw_rune(draw: ImageDraw.ImageDraw, size: int, p: dict[str, Any], phase: float, rng: random.Random, colors: list[tuple[int, int, int]]) -> None:
    bright, mid, dim = (colors + colors[-1:] * 3)[:3]
    cx = cy = size * 0.5
    rot = phase * 2 * math.pi + rng.uniform(0.0, 2.0 * math.pi)
    pulse = 0.72 + 0.28 * math.sin(2 * math.pi * phase * 2)
    r_outer = size * 0.36
    r_inner = size * 0.22
    # Glow rings.
    for k, col in ((3, dim), (2, mid), (1, bright)):
        a = int(60 * pulse * (4 - k) / 3)
        draw.ellipse([cx - r_outer - k, cy - r_outer - k, cx + r_outer + k, cy + r_outer + k], outline=_rgba(col, a), width=3)
    draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], outline=_rgba(bright, int(210 * pulse)), width=2)
    r2 = r_outer * 0.78
    draw.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], outline=_rgba(mid, int(170 * pulse)), width=1)
    shape = p.get("shape", "circle")
    if shape == "pentagram":
        pts = [(cx + math.cos(rot + i * 4 * math.pi / 5 - math.pi / 2) * r_outer * 0.92,
                cy + math.sin(rot + i * 4 * math.pi / 5 - math.pi / 2) * r_outer * 0.92) for i in range(5)]
        draw.line(pts + [pts[0]], fill=_rgba(bright, int(225 * pulse)), width=2)
    elif shape == "hexagram":
        for k in range(2):
            pts = [(cx + math.cos(rot + k * math.pi + i * 2 * math.pi / 3 - math.pi / 2) * r2,
                    cy + math.sin(rot + k * math.pi + i * 2 * math.pi / 3 - math.pi / 2) * r2) for i in range(3)]
            draw.line(pts + [pts[0]], fill=_rgba(bright, int(220 * pulse)), width=2)
    elif shape == "spiral":
        pts = []
        for i in range(60):
            tt = i / 59.0
            ang = rot * (1 + tt * 1.5) + tt * 4 * math.pi
            rad = r_inner + (r_outer - r_inner) * tt
            pts.append((cx + math.cos(ang) * rad, cy + math.sin(ang) * rad))
        draw.line(pts, fill=_rgba(mid, int(220 * pulse)), width=2)
        pts2 = [(cx + math.cos(-rot * 1.5 + tt * 4 * math.pi) * (r_inner + (r_outer - r_inner) * tt),
                 cy + math.sin(-rot * 1.5 + tt * 4 * math.pi) * (r_inner + (r_outer - r_inner) * tt)) for tt in [i / 59.0 for i in range(60)]]
        draw.line(pts2, fill=_rgba(bright, int(150 * pulse)), width=1)
    else:
        # 12 ticks and an inner diamond.
        for i in range(12):
            ang = rot + i * math.pi / 6
            x0, y0 = cx + math.cos(ang) * r2, cy + math.sin(ang) * r2
            x1, y1 = cx + math.cos(ang) * r_outer, cy + math.sin(ang) * r_outer
            draw.line([x0, y0, x1, y1], fill=_rgba(mid, int(200 * pulse)), width=2)
    dia = [(cx + math.cos(rot + i * math.pi / 2) * r_inner * 0.9,
            cy + math.sin(rot + i * math.pi / 2) * r_inner * 0.9) for i in range(4)]
    draw.line(dia + [dia[0]], fill=_rgba(bright, int(200 * pulse)), width=2)
    draw.ellipse([cx - size * 0.03, cy - size * 0.03, cx + size * 0.03, cy + size * 0.03], fill=_rgba((255, 255, 255), int(230 * pulse)))


def _draw_burst(draw: ImageDraw.ImageDraw, size: int, p: dict[str, Any], phase: float, rng: random.Random, colors: list[tuple[int, int, int]]) -> None:
    cx = cy = size * 0.5
    # Expanding ring(s).
    for k in range(2):
        t = min(1.0, phase * (1.15 + 0.25 * k))
        rad = size * (0.06 + 0.38 * (1 - (1 - t) ** 2))
        a = (1 - t) ** 1.5 * 0.85
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=_rgba(colors[-1], int(230 * a)), width=max(1, int(size * 0.025 * (1 - t) + 1)))
    # Core flash early.
    if phase < 0.45:
        t = phase / 0.45
        rr = size * (0.20 * (1 - t) + 0.05)
        _draw_soft_circle(draw, cx, cy, rr, colors[0], 0.9 * (1 - t))
    count = int(p.get("count", 28))
    for i in range(count):
        r = random.Random(rng.randrange(0, 2**31))
        ang = (i / count) * 2 * math.pi + r.uniform(-0.18, 0.18)
        spd = r.uniform(0.55, 1.0)
        dist = size * 0.44 * spd * (1 - (1 - phase) ** 2)
        x = cx + math.cos(ang) * dist
        y = cy + math.sin(ang) * dist + size * 0.12 * phase * phase
        col = colors[i % len(colors)]
        a = max(0.0, 1.0 - phase) ** 1.2
        rr = size * 0.022 * (1 - 0.4 * phase) * r.uniform(0.7, 1.5)
        _draw_soft_circle(draw, x, y, max(1.2, rr), col, a)


def _draw_ring(draw: ImageDraw.ImageDraw, size: int, p: dict[str, Any], phase: float, rng: random.Random, colors: list[tuple[int, int, int]], loop: bool) -> None:
    cx = cy = size * 0.5
    count = int(p.get("count", 2))
    for k in range(count):
        t = (phase + k / count) % 1.0
        rad = size * (0.08 + 0.36 * (1 - (1 - t) ** 2))
        a = (1 - t) ** 1.3
        col = colors[k % len(colors)]
        width = max(1, int(size * 0.03 * (1 - t) + 1))
        for w in range(3):
            rad_w = rad - w * 1.5
            if rad_w <= 1:
                continue
            aa = int(230 * a * (0.35 + 0.65 * (1 - w / 3)))
            draw.ellipse([cx - rad_w, cy - rad_w, cx + rad_w, cy + rad_w], outline=_rgba(col, aa), width=max(1, width - w))


def _draw_streak(draw: ImageDraw.ImageDraw, size: int, p: dict[str, Any], phase: float, rng: random.Random, colors: list[tuple[int, int, int]], loop: bool) -> None:
    count = int(p.get("count", 8))
    if p.get("rain"):
        for i in range(count):
            r = random.Random(rng.randrange(0, 2**31))
            col = colors[r.randrange(len(colors))]
            t = (phase + r.random()) % 1.0
            x = size * (r.uniform(-0.05, 1.05) - t * 0.35)
            y = size * (t * 1.15 - 0.1)
            ln = size * r.uniform(0.12, 0.22)
            a = math.sin(math.pi * t) * 0.8
            draw.line([x, y, x - ln * 0.32, y + ln], fill=_rgba(col, int(220 * a)), width=2)
    elif p.get("rays"):
        cx = size * 0.5
        for i in range(count):
            r = random.Random(rng.randrange(0, 2**31))
            col = colors[i % len(colors)]
            x = size * (0.15 + 0.7 * (i + 0.5) / count)
            w = size * 0.035 * (0.7 + 0.6 * r.random())
            a = (0.25 + 0.35 * abs(math.sin(math.pi * (phase + i * 0.17)))) * 0.8
            pts = [(x - w * 0.3, 0), (x + w * 0.3, 0), (x + w * 1.5, size * 0.95), (x - w * 1.5, size * 0.95)]
            draw.polygon(pts, fill=_rgba(col, int(170 * a)))
    else:
        # Jagged arcs / wind streaks.
        for i in range(count):
            r = random.Random(rng.randrange(0, 2**31))
            col = colors[i % len(colors)]
            if p.get("bolt"):
                t = (phase * 1.0 + i * 0.33) % 1.0
                a = abs(math.sin(math.pi * t * 2)) * 0.95
                x = size * (0.35 + 0.3 * r.random())
                pts = [(x, 0)]
                y = 0.0
                while y < size * 0.95:
                    y += size * r.uniform(0.08, 0.16)
                    pts.append((x + r.uniform(-0.16, 0.16) * size, y))
                draw.line(pts, fill=_rgba(col, int(230 * a)), width=2)
                continue
            t = (phase + r.random()) % 1.0
            if p.get("wind"):
                y = size * r.uniform(0.15, 0.85)
                x = size * (-0.2 + t * 1.4)
                ln = size * r.uniform(0.25, 0.45)
                a = math.sin(math.pi * t) * 0.75
                bend = r.uniform(-0.12, 0.12) * size
                pts = []
                for j in range(9):
                    tt = j / 8.0
                    pts.append((x + ln * tt, y + math.sin(tt * math.pi * 2 + phase * 6.28) * bend * 0.35))
                draw.line(pts, fill=_rgba(col, int(210 * a)), width=2)
            else:
                t = (phase + i / count) % 1.0
                ang = r.uniform(0, 2 * math.pi)
                cx = cy = size * 0.5
                rad = size * 0.12 + size * 0.25 * t
                x0 = cx + math.cos(ang) * rad
                y0 = cy + math.sin(ang) * rad
                pts = [(x0, y0)]
                for _ in range(3):
                    pts.append((x0 + r.uniform(-0.1, 0.1) * size, y0 + r.uniform(-0.1, 0.1) * size))
                a = math.sin(math.pi * t) * 0.9
                draw.line(pts, fill=_rgba(col, int(235 * a)), width=2)


def _draw_splash(draw: ImageDraw.ImageDraw, size: int, p: dict[str, Any], phase: float, rng: random.Random, colors: list[tuple[int, int, int]], loop: bool) -> None:
    cx = size * 0.5
    floor = size * 0.86
    count = int(p.get("count", 16))
    psize = float(p.get("size", 4))
    # Impact ring on the floor.
    for k in range(2):
        t = (phase + k * 0.5) % 1.0 if loop else min(1.0, phase * 1.4)
        rad = size * (0.04 + 0.20 * t)
        a = (1 - t) ** 1.3 * 0.7
        draw.ellipse([cx - rad, floor - rad * 0.35, cx + rad, floor + rad * 0.35], outline=_rgba(colors[1], int(200 * a)), width=2)
    for i in range(count):
        r = random.Random(rng.randrange(0, 2**31))
        col = colors[i % len(colors)]
        off = r.random()
        t = ((phase + off * 0.35) % 1.0) if loop else phase
        ang = r.uniform(-math.pi * 0.85, -math.pi * 0.15)
        spd = r.uniform(0.55, 1.0)
        vx = math.cos(ang) * size * 0.42 * spd
        vy = math.sin(ang) * size * 0.58 * spd
        x = cx + vx * t
        y = floor + vy * t + size * 0.85 * t * t
        if y > floor + size * 0.08:
            continue
        a = (1 - t) ** 1.4 * 0.95
        rr = psize * (0.6 + 0.5 * spd) * (1 - 0.35 * t)
        _draw_soft_circle(draw, x, y, rr, col, a)


def render_frames(
    preset: str,
    *,
    size: int = 128,
    frame_count: int = 16,
    fps: int = 16,
    loop: bool | None = None,
    seed: int = 0,
    colors: list[str] | None = None,
) -> dict[str, Any]:
    if preset not in PRESETS:
        raise ValueError(f"unknown vfx preset: {preset}")
    p = PRESETS[preset]
    fam = p["family"]
    if loop is None:
        loop = bool(p.get("loop", True))
    color_hex = list(colors) if colors else list(p.get("colors", ["#FFFFFF", "#FFD25A", "#EF7D57"]))
    rgb = [_hex_rgb(c) for c in color_hex]
    frames: list[Image.Image] = []
    for t in range(frame_count):
        phase = (t / frame_count) if loop else (t / max(1, frame_count - 1))
        rng = random.Random((seed * 2654435761 + (sum(ord(ch) for ch in preset) * 40503) + 17) & 0x7FFFFFFF)
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img, "RGBA")
        if fam == "flame":
            _draw_flame(draw, size, p, phase, rng, rgb)
        elif fam == "particles":
            _draw_particles(draw, size, p, phase, rng, loop, rgb)
        elif fam == "puff":
            _draw_puff(draw, size, p, phase, rng, rgb)
        elif fam == "rune":
            _draw_rune(draw, size, p, phase, rng, rgb)
        elif fam == "burst":
            _draw_burst(draw, size, p, phase, rng, rgb)
        elif fam == "ring":
            _draw_ring(draw, size, p, phase, rng, rgb, loop)
        elif fam == "streak":
            _draw_streak(draw, size, p, phase, rng, rgb, loop)
        elif fam == "splash":
            _draw_splash(draw, size, p, phase, rng, rgb, loop)
        frames.append(img)
    return {
        "frames": frames,
        "meta": {
            "preset": preset,
            "family": fam,
            "description": p["desc"],
            "size": size,
            "frameCount": frame_count,
            "fps": fps,
            "loop": bool(loop),
            "seed": seed,
            "colors": color_hex,
        },
    }


def smoke_metrics(frames: list[Image.Image]) -> dict[str, Any]:
    """Loop/alpha continuity metrics on rendered frames."""
    n = len(frames)
    if n == 0:
        return {"ok": False}
    arrs = [np.asarray(f, dtype=np.float32) / 255.0 for f in frames]
    alpha_present = any(float(a[:, :, 3].max()) > 0.05 for a in arrs)
    transparent = any(float(a[:, :, 3].min()) < 0.05 for a in arrs)
    diffs = []
    for i in range(n - 1):
        diffs.append(float(np.abs(arrs[i + 1] - arrs[i]).mean()))
    # Wrap continuity: compare wrap diff with typical consecutive diff.
    wrap = float(np.abs(arrs[0] - arrs[-1]).mean())
    mean_step = float(np.mean(diffs)) if diffs else 0.0
    return {
        "alphaPresent": alpha_present,
        "hasTransparency": transparent,
        "meanFrameDiff": round(mean_step, 5),
        "wrapDiff": round(wrap, 5),
        "frameDiffs": [round(d, 5) for d in diffs],
        "ok": bool(alpha_present and transparent),
    }
