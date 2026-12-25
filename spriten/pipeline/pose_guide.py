"""Render normalized rig poses into pose-guide PNGs for the image engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .rig import pose_for_frame

BG = (255, 255, 255)
OUTLINE = (28, 30, 40)
C_HEAD = (245, 165, 55)
C_TORSO = (70, 120, 225)
C_ARM = (60, 185, 125)
C_LEG = (205, 85, 185)
C_WEAPON = (225, 70, 70)
C_SHIELD = (60, 175, 195)
C_WING = (150, 120, 235)
C_BLOB = (240, 120, 130)


def _pt(p: tuple[float, float], size: int) -> tuple[int, int]:
    return (int(round(p[0] * size)), int(round(p[1] * size)))


def _thick_line(draw: ImageDraw.ImageDraw, a, b, width: int, color) -> None:
    draw.line([a, b], fill=OUTLINE, width=width + 6)
    draw.line([a, b], fill=color, width=width)


def _circle(draw: ImageDraw.ImageDraw, c, r: int, color) -> None:
    x, y = c
    draw.ellipse([x - r - 3, y - r - 3, x + r + 3, y + r + 3], fill=OUTLINE)
    draw.ellipse([x - r, y - r, x + r, y + r], fill=color)


def draw_pose(pose: dict[str, Any], size: int = 512) -> Image.Image:
    img = Image.new("RGB", (size, size), BG)
    draw = ImageDraw.Draw(img)
    arch = pose.get("archetype", "humanoid_biped")
    pts = pose.get("points", {})
    meta = pose.get("meta", {})
    lw = max(6, int(size * 0.032))

    if arch == "humanoid_biped" or arch == "winged":
        P = {k: _pt(v, size) for k, v in pts.items()}

        # wings behind body
        if arch == "winged" and "wing_l_tip" in P:
            for side in ("l", "r"):
                poly = [
                    P["chest"],
                    P[f"wing_{side}_mid"],
                    P[f"wing_{side}_tip"],
                    (P["chest"][0] + (-12 if side == "l" else 12), P["chest"][1]),
                ]
                draw.polygon(poly, fill=C_WING, outline=OUTLINE)
                draw.line(poly + [poly[0]], fill=OUTLINE, width=6)
                draw.line(poly + [poly[0]], fill=C_WING, width=max(2, lw // 2))

        # legs
        _thick_line(draw, P["hip_l"], P["knee_l"], lw, C_LEG)
        _thick_line(draw, P["knee_l"], P["foot_l"], lw, C_LEG)
        _thick_line(draw, P["hip_r"], P["knee_r"], lw, C_LEG)
        _thick_line(draw, P["knee_r"], P["foot_r"], lw, C_LEG)
        _circle(draw, P["foot_l"], int(size * 0.028), C_LEG)
        _circle(draw, P["foot_r"], int(size * 0.028), C_LEG)
        # torso
        _thick_line(draw, P["hip_center"], P["chest"], int(lw * 1.5), C_TORSO)
        _thick_line(draw, P["chest"], P["neck"], lw, C_TORSO)
        # arms
        _thick_line(draw, P["shoulder_l"], P["elbow_l"], lw, C_ARM)
        _thick_line(draw, P["elbow_l"], P["hand_l"], lw, C_ARM)
        _thick_line(draw, P["shoulder_r"], P["elbow_r"], lw, C_ARM)
        _thick_line(draw, P["elbow_r"], P["hand_r"], lw, C_ARM)
        _circle(draw, P["hand_l"], int(size * 0.024), C_ARM)
        _circle(draw, P["hand_r"], int(size * 0.024), C_ARM)
        # head
        _circle(draw, P["head"], int(size * 0.075), C_HEAD)
        if meta.get("show_face") and "up" not in str(meta.get("direction", "")):
            face_dir = 1 if meta.get("direction") not in ("left", "up-left", "down-left") else -1
            ex = P["head"][0] + face_dir * int(size * 0.025)
            draw.ellipse([ex - 4, P["head"][1] + int(size * 0.01) - 4, ex + 4, P["head"][1] + int(size * 0.01) + 4], fill=OUTLINE)
        # weapon
        w = pose.get("weapon")
        if w:
            _thick_line(draw, _pt(w["hand"], size), _pt(w["tip"], size), max(5, int(size * 0.022)), C_WEAPON)
        # shield
        sh = pose.get("shield")
        if sh:
            c = _pt(sh["center"], size)
            r = int(sh["radius"] * size)
            _circle(draw, c, r, C_SHIELD)

    elif arch == "quadruped":
        P = {k: _pt(v, size) for k, v in pts.items()}
        # legs
        for leg in ("fl", "fr", "rl", "rr"):
            _thick_line(draw, P[f"{leg}_hip"], P[f"{leg}_knee"], lw, C_LEG)
            _thick_line(draw, P[f"{leg}_knee"], P[f"{leg}_foot"], lw, C_LEG)
            _circle(draw, P[f"{leg}_foot"], int(size * 0.024), C_LEG)
        # body
        _thick_line(draw, P["body_back"], P["body_front"], int(lw * 2.2), C_TORSO)
        _thick_line(draw, P["body_front"], P["neck"], int(lw * 1.4), C_TORSO)
        _thick_line(draw, P["neck"], P["head"], int(lw * 1.2), C_TORSO)
        _circle(draw, P["head"], int(size * 0.065), C_HEAD)
        _thick_line(draw, P["body_back"], P["tail_end"], max(4, lw // 2), C_ARM)
        if "up" not in str(meta.get("direction", "")):
            face_dir = -1 if "left" in str(meta.get("direction", "")) else 1
            ex = P["head"][0] + face_dir * int(size * 0.02)
            draw.ellipse([ex - 4, P["head"][1] - 12, ex + 4, P["head"][1] - 4], fill=OUTLINE)

    elif arch == "amorphous":
        cx, cy = _pt(pts["center"], size)
        rx = int(pts["rx"] * size)
        ry = int(pts["ry"] * size)
        draw.ellipse([cx - rx - 4, cy - ry - 4, cx + rx + 4, cy + ry + 4], fill=OUTLINE)
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=C_BLOB)
        # wobbly nubs
        for wx, wy in pts.get("wobble", [])[:4]:
            c = _pt((wx, wy), size)
            _circle(draw, c, int(size * 0.028), C_BLOB)
        if meta.get("show_face") and "up" not in str(meta.get("direction", "")):
            face_dir = -1 if "left" in str(meta.get("direction", "")) else 1
            for dx in (-0.045, 0.045):
                ex = cx + face_dir * int(dx * size)
                ey = cy - int(size * 0.02)
                draw.ellipse([ex - 6, ey - 6, ex + 6, ey + 6], fill=OUTLINE)

    else:  # serpentine
        chain = [_pt(c, size) for c in pts.get("chain", [])]
        r_base = int(size * 0.050)
        # draw from tail to head so head sits on top
        for i in range(len(chain) - 1, 0, -1):
            r = max(6, int(r_base * (1.0 - 0.10 * i)))
            _circle(draw, chain[i], r, C_TORSO if i % 2 else C_BLOB)
        head = chain[0]
        _circle(draw, head, int(r_base * 1.25), C_HEAD)
        if "up" not in str(meta.get("direction", "")):
            face_dir = -1 if "left" in str(meta.get("direction", "")) else 1
            ex = head[0] + face_dir * int(size * 0.022)
            draw.ellipse([ex - 4, head[1] - 8, ex + 4, head[1]], fill=OUTLINE)

    return img


def render_pose_guide(
    *,
    archetype: str,
    action: str,
    direction: str,
    frame_index: int,
    frame_count: int,
    fps: int = 12,
    idle_preset: str = "breath",
    custom_description: str = "",
    weapon_hand: str | None = None,
    weapon_type: str | None = None,
    has_shield: bool = False,
    size: int = 512,
) -> Image.Image:
    pose = pose_for_frame(
        archetype=archetype,
        action=action,
        direction=direction,
        frame_index=frame_index,
        frame_count=frame_count,
        fps=fps,
        idle_preset=idle_preset,
        custom_description=custom_description,
        weapon_hand=weapon_hand,
        weapon_type=weapon_type,
        has_shield=has_shield,
    )
    return draw_pose(pose, size=size)


def write_pose_guide_frames(
    out_dir: Path,
    *,
    archetype: str,
    action: str,
    direction: str,
    frame_count: int,
    fps: int = 12,
    idle_preset: str = "breath",
    custom_description: str = "",
    weapon_hand: str | None = None,
    weapon_type: str | None = None,
    has_shield: bool = False,
    size: int = 512,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i in range(frame_count):
        img = render_pose_guide(
            archetype=archetype,
            action=action,
            direction=direction,
            frame_index=i,
            frame_count=frame_count,
            fps=fps,
            idle_preset=idle_preset,
            custom_description=custom_description,
            weapon_hand=weapon_hand,
            weapon_type=weapon_type,
            has_shield=has_shield,
            size=size,
        )
        p = out_dir / f"guide-{i + 1:02d}.png"
        img.save(p, format="PNG")
        paths.append(p)
    return paths
