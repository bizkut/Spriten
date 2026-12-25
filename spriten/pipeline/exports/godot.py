"""Godot 4 SpriteFrames `.tres` writer."""

from __future__ import annotations

from typing import Any


def _sanitize_id(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)


def spriteframes_tres(animations: list[dict[str, Any]], *, res_root: str = "godot") -> str:
    """Build a Godot 4 SpriteFrames resource referencing res://<res_root>/animations/*.png.

    animations: [{name, sheetFile, fps, loop, frames: [{x,y,w,h}]}]
    """
    ext_lines: list[str] = []
    sub_lines: list[str] = []
    anim_blocks: list[str] = []
    ext_ids: dict[str, str] = {}

    for ai, anim in enumerate(animations):
        name = anim["name"]
        sheet_file = anim["sheetFile"]
        ext_id = f"{ai + 1}_{_sanitize_id(name)}"
        ext_ids[name] = ext_id
        ext_lines.append(
            f'[ext_resource type="Texture2D" path="res://{res_root}/animations/{sheet_file}" id="{ext_id}"]'
        )

    for ai, anim in enumerate(animations):
        name = anim["name"]
        ext_id = ext_ids[name]
        frame_blocks: list[str] = []
        for fi, fr in enumerate(anim.get("frames", []), start=1):
            sub_id = f"AtlasTexture_{_sanitize_id(name)}_{fi:02d}"
            sub_lines.append(
                "\n".join(
                    [
                        f'[sub_resource type="AtlasTexture" id="{sub_id}"]',
                        f'atlas = ExtResource("{ext_id}")',
                        f"region = Rect2({int(fr['x'])}, {int(fr['y'])}, {int(fr['w'])}, {int(fr['h'])})",
                    ]
                )
            )
            frame_blocks.append(
                "{\n"
                '"duration": 1.0,\n'
                f'"texture": SubResource("{sub_id}")\n'
                "}"
            )
        loop = "true" if anim.get("loop", True) else "false"
        fps = float(anim.get("fps", 12))
        anim_blocks.append(
            "{\n"
            '"frames": [' + ", ".join(frame_blocks) + "],\n"
            f'"loop": {loop},\n'
            f'"name": &"{name}",\n'
            f'"speed": {fps:g}\n'
            "}"
        )

    load_steps = len(ext_lines) + len(sub_lines) + 1
    parts = [
        f'[gd_resource type="SpriteFrames" load_steps={load_steps} format=3]',
        "",
        *ext_lines,
        "",
        *[s + "\n" for s in sub_lines],
        "[resource]",
        "animations = [" + ", ".join(anim_blocks) + "]",
        "",
    ]
    return "\n".join(parts)
