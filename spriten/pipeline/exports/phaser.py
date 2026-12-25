"""Phaser (TexturePacker-style) atlas manifest helpers."""

from __future__ import annotations

from typing import Any


def phaser_animation_manifest(
    animations: list[dict[str, Any]], *, default_frame: str | None = None
) -> dict[str, Any]:
    """Return animation definitions keyed by animation name for Phaser."""
    out: dict[str, Any] = {}
    for anim in animations:
        name = anim["name"]
        frames = [f"{name}_{i:02d}" for i in range(1, len(anim.get("frames", [])) + 1)]
        out[name] = {
            "frames": frames,
            "frameRate": int(anim.get("fps", 12)),
            "repeat": 0 if anim.get("loop", True) else -1,
        }
    if default_frame:
        out.setdefault("default", {"frames": [default_frame], "frameRate": 1, "repeat": 0})
    return out
