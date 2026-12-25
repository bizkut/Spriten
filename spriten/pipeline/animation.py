"""Animation prompts, frame post-processing, sheet/atlas/GIF assembly, process modes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .. import __version__
from .anchor import alpha_bbox, crop_content, threshold_alpha
from .matte import remove_background
from .palette import derive_palette, quantize_rgba, rgb_to_hex
from .pixelize import remove_orphan_pixels

ANIMATION_TYPES = ("idle", "walk", "run", "attack", "jump", "death", "hurt", "custom")
ARCHETYPES = ("humanoid_biped", "quadruped", "winged", "amorphous", "serpentine")
DIRECTIONS = ("right", "left", "up", "down", "up-right", "up-left", "down-right", "down-left")
CYCLIC_TYPES = {"idle", "walk", "run", "custom"}
IDLE_PRESETS = ("breath", "lively", "looking", "item")
PROCESS_MODES = ("stabilize", "tight", "aggressive")

DIRECTION_PHRASES = {
    "right": "facing right (side view)",
    "left": "facing left (side view)",
    "up": "facing away from the camera (up/back view)",
    "down": "facing toward the camera (down/front view)",
    "up-right": "facing up-right, away from the camera at a three-quarter angle",
    "up-left": "facing up-left, away from the camera at a three-quarter angle",
    "down-right": "facing down-right, toward the camera at a three-quarter angle",
    "down-left": "facing down-left, toward the camera at a three-quarter angle",
}

MOTION_PHRASES = {
    "idle": {
        "breath": "gentle breathing, chest and shoulders subtly rising and falling, arms relaxed",
        "lively": "lively idle, bouncy weight shift, arms swinging slightly",
        "looking": "looking around, head turning left and right",
        "item": "holding an item up slightly, gentle bob",
    },
    "walk": "walking cycle, legs alternating forward strides, arms swinging opposite to the legs, slight body bob",
    "run": "running cycle, knees lifted high, arms pumping, forward lean, body bounce",
    "attack": "attack motion: wind up, strike forward, then recover, with strong body follow-through",
    "jump": "jump: crouch, launch upward, reach the apex, then land",
    "death": "taking a fatal hit and collapsing to the ground",
    "hurt": "taking damage, recoiling backward, then recovering",
    "custom": "expressive custom action cycle",
}


def build_animation_prompt(
    *,
    type: str,
    direction: str,
    frame_index: int,
    frame_count: int,
    archetype: str,
    weapon_hand: str | None = None,
    weapon_type: str | None = None,
    has_shield: bool = False,
    idle_preset: str = "breath",
    custom_description: str | None = None,
) -> str:
    if type == "idle":
        motion = MOTION_PHRASES["idle"].get(idle_preset or "breath", MOTION_PHRASES["idle"]["breath"])
        if custom_description:
            motion = custom_description
    elif type == "custom":
        motion = custom_description or MOTION_PHRASES["custom"]
    else:
        motion = MOTION_PHRASES.get(type, type)
    extras = []
    if weapon_type:
        hand = weapon_hand or "right"
        extras.append(f"holding a {weapon_type} in the {hand} hand")
    if has_shield:
        extras.append("carrying a shield")
    body = f" This character is a {archetype.replace('_', ' ')}." if archetype != "humanoid_biped" else ""
    return (
        f"Draw exactly the same character shown in IMAGE 1, in the pose shown in IMAGE 2. "
        f"This is frame {frame_index + 1} of {frame_count} of a {type} animation, "
        f"{DIRECTION_PHRASES.get(direction, direction)}. Motion: {motion}."
        + ((" " + "; ".join(extras) + ".") if extras else "")
        + body
        + " Match IMAGE 1's character design, palette, outline and shading; use IMAGE 2 only for pose, "
        "limb positions and facing. One single character, full body, centered on a plain solid white "
        "background, no text, no extra figures, no ground, no base, no shadow."
    )


def frame_diff(a: Image.Image, b: Image.Image) -> float:
    aa = np.asarray(a.convert("RGBA"))
    bb = np.asarray(b.convert("RGBA"))
    if aa.shape != bb.shape:
        return 1.0
    return float(np.any(aa != bb, axis=2).mean())


def anchor_variance(frames: list[Any]) -> dict[str, Any]:
    xs = [f.anchor_x if hasattr(f, "anchor_x") else f["anchor"]["x"] for f in frames]
    ys = [f.anchor_y if hasattr(f, "anchor_y") else f["anchor"]["y"] for f in frames]
    return {"x": (max(xs) - min(xs)) if xs else 0, "y": (max(ys) - min(ys)) if ys else 0}


def loop_metrics(images: list[Image.Image], cyclic: bool) -> dict[str, Any]:
    n = len(images)
    diffs = [round(frame_diff(images[i], images[i + 1]), 6) for i in range(n - 1)]
    res: dict[str, Any] = {"cyclic": bool(cyclic), "adjacentDiffs": diffs}
    if cyclic and n > 1:
        wrap = round(frame_diff(images[-1], images[0]), 6)
        med = float(np.median(diffs)) if diffs else 0.0
        res.update(
            {
                "wrapDiff": wrap,
                "adjacentMedianDiff": round(med, 6),
                "ok": bool(wrap > 0 and wrap <= max(0.20, 3.5 * med)),
            }
        )
    else:
        res.update({"wrapDiff": None, "adjacentMedianDiff": round(float(np.median(diffs)), 6) if diffs else 0.0, "ok": True})
    return res


class ProcessedFrame:
    __slots__ = ("index", "image", "bbox", "anchor_x", "anchor_y")

    def __init__(self, index: int, image: Image.Image, bbox: tuple[int, int, int, int]):
        self.index = index
        self.image = image
        self.bbox = bbox
        self.anchor_x = (bbox[0] + bbox[2]) // 2
        self.anchor_y = bbox[3]


def _place_scaled(content: Image.Image, scale: float, tw: int, th: int) -> Image.Image:
    bw, bh = content.size
    nw = max(1, min(tw, int(round(bw * scale))))
    nh = max(1, min(th, int(round(bh * scale))))
    resized = threshold_alpha(content.resize((nw, nh), Image.Resampling.BOX), 128)
    canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    canvas.alpha_composite(resized, ((tw - nw) // 2, th - nh))
    return canvas


def postprocess_animation_frames(
    raw_paths: list[Path],
    *,
    target_w: int,
    target_h: int,
    palette: list[str] | None = None,
    max_colors: int = 16,
) -> tuple[list[ProcessedFrame], list[str]]:
    """Matte+normalize all frames with a shared scale, one palette, bottom-center anchor."""
    cropped: list[Image.Image] = []
    for p in raw_paths:
        with Image.open(p) as src:
            img = src.convert("RGBA")
        matte = remove_background(img)
        crop = crop_content(matte.image)
        if crop is None:
            raise ValueError(f"frame has no opaque pixels after matte: {p}")
        cropped.append(crop)
    max_bw = max(c.size[0] for c in cropped)
    max_bh = max(c.size[1] for c in cropped)
    scale = min(target_w / max_bw, target_h / max_bh)
    placed = [remove_orphan_pixels(_place_scaled(c, scale, target_w, target_h)) for c in cropped]
    if palette:
        pal_hex = list(palette)
    else:
        chunks = [
            np.asarray(p)[:, :, :3][np.asarray(p)[:, :, 3] > 0] for p in placed
        ]
        stacked = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), dtype=np.uint8)
        pal_hex = [rgb_to_hex(c) for c in derive_palette(stacked, max_colors)]
    frames: list[ProcessedFrame] = []
    for i, p in enumerate(placed, start=1):
        q, _used = quantize_rgba(p, pal_hex, max_colors)
        q = remove_orphan_pixels(q)
        arr = np.asarray(q)
        ys, xs = np.nonzero(arr[:, :, 3] > 0)
        if ys.size == 0:
            raise ValueError(f"frame {i} vanished after palette cleanup")
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        frames.append(ProcessedFrame(i, q, bbox))
    return frames, pal_hex


def _stabilize_frame(img: Image.Image) -> Image.Image:
    w, h = img.size
    box = alpha_bbox(img)
    if box is None:
        return img
    x0, y0, x1, y1 = box
    content = img.crop(box)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    nx = max(0, (w - content.width) // 2)
    ny = max(0, h - content.height)
    canvas.paste(content, (nx, ny), content)
    return canvas


def _tight_frame(img: Image.Image) -> Image.Image:
    box = alpha_bbox(img)
    if box is None:
        return img
    return img.crop(box)


def process_animation_frames(frames: list[Image.Image], mode: str) -> list[Image.Image]:
    if mode not in PROCESS_MODES:
        raise ValueError(f"unknown process mode: {mode}")
    out: list[Image.Image] = []
    for img in frames:
        rgba = img.convert("RGBA")
        if mode in ("stabilize", "aggressive"):
            rgba = _stabilize_frame(rgba)
        if mode in ("tight", "aggressive"):
            rgba = _tight_frame(rgba)
        out.append(rgba)
    return out


def assemble_animation(
    frames: list[Any],
    *,
    fps: int,
    out_dir: Path,
    type: str,
    direction: str,
    frame_infos: list[dict[str, Any]] | None = None,
    extra_meta: dict[str, Any] | None = None,
    frames_subdir: str = "frames",
) -> dict[str, Any]:
    """Write frames/, sheet.png, atlas.json, preview.gif; return metadata with paths."""
    imgs: list[Image.Image] = [f.image if hasattr(f, "image") else f for f in frames]
    if not imgs:
        raise ValueError("no frames to assemble")
    n = len(imgs)
    frames_dir = out_dir / frames_subdir
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_paths: list[Path] = []
    for i, img in enumerate(imgs, start=1):
        p = frames_dir / f"frame-{i:02d}.png"
        img.save(p, format="PNG")
        frame_paths.append(p)

    widths = [im.width for im in imgs]
    heights = [im.height for im in imgs]
    sheet_w = sum(widths)
    sheet_h = max(heights)
    sheet = Image.new("RGBA", (sheet_w, sheet_h), (0, 0, 0, 0))
    duration_ms = int(round(1000.0 / max(1, fps)))
    rects: list[dict[str, Any]] = []
    x = 0
    frames_atlas: list[dict[str, Any]] = []
    for i, (img, w, h) in enumerate(zip(imgs, widths, heights), start=1):
        y = sheet_h - h
        sheet.alpha_composite(img, (x, y))
        rects.append({"index": i, "x": x, "y": y, "w": w, "h": h})
        info = frame_infos[i - 1] if frame_infos and i - 1 < len(frame_infos) else {}
        frames_atlas.append(
            {
                "name": f"frame_{i:02d}",
                "index": i,
                "frame": {"x": x, "y": y, "w": w, "h": h},
                "rotated": False,
                "trimmed": False,
                "spriteSourceSize": {"x": 0, "y": 0, "w": w, "h": h},
                "sourceSize": {"w": w, "h": h},
                "durationMs": duration_ms,
                **({"anchor": info["anchor"]} if "anchor" in info else {}),
            }
        )
        x += w
    sheet_path = out_dir / "sheet.png"
    sheet.save(sheet_path, format="PNG")
    atlas = {
        "frames": frames_atlas,
        "meta": {
            "app": "spriten",
            "version": __version__,
            "image": "sheet.png",
            "format": "RGBA8888",
            "size": {"w": sheet_w, "h": sheet_h},
            "scale": "1",
            "fps": fps,
            "frameCount": n,
            "type": type,
            "direction": direction,
            **(extra_meta or {}),
        },
    }
    import json

    atlas_path = out_dir / "atlas.json"
    atlas_path.write_text(json.dumps(atlas, indent=2), encoding="utf-8")

    # GIF preview (composited onto a neutral dark backdrop; previews only)
    max_w = max(widths)
    max_h = max(heights)
    gif_frames: list[Image.Image] = []
    for img in imgs:
        bg = Image.new("RGBA", (max_w, max_h), (34, 36, 44, 255))
        ox = (max_w - img.width) // 2
        oy = max_h - img.height
        bg.alpha_composite(img, (ox, oy))
        gif_frames.append(bg.convert("RGB"))
    gif_path = out_dir / "preview.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=max(20, duration_ms),
        loop=0,
        disposal=2,
    )
    return {
        "framePaths": frame_paths,
        "sheetPath": sheet_path,
        "atlasPath": atlas_path,
        "gifPath": gif_path,
        "atlas": atlas,
        "sheetSize": {"w": sheet_w, "h": sheet_h},
        "frames": rects,
        "durationMs": duration_ms,
    }
