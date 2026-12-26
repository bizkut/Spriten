"""Prompt compilation from subject + project style fields (Phase 1 template)."""

from __future__ import annotations

ART_STYLE_HINTS = {
    "pixel_art": "pixel art game sprite, crisp hard-edged pixels, flat shading, limited color palette",
    "cartoon": "cartoon game sprite, bold clean outlines, flat cel shading",
    "anime": "anime-style game sprite, clean line art, cel shading",
    "hand_drawn": "hand-drawn game sprite, ink outlines, textured shading",
    "chibi": "chibi game sprite, large head, small body, bold outlines",
}

VIEW_ANGLE_HINTS = {
    "side_scroll": "side view",
    "top_down": "top-down view",
    "isometric": "2:1 isometric view",
    "front_facing": "front view",
}


def resolution_hint(resolution: str) -> str:
    n = max(int(part) for part in resolution.split("x"))
    if n <= 32:
        return "extremely simple silhouette, minimal detail, no fine textures or text"
    if n <= 64:
        return "simple readable silhouette, minimal detail, no fine textures or text"
    if n <= 128:
        return "clear readable silhouette, moderate detail, no text"
    return "clean detailed game art, no text"


def compile_sprite_prompt(
    subject: str,
    *,
    art_style: str,
    view_angle: str,
    resolution: str,
    palette: list[str] | None = None,
    no_base: bool = False,
    skip_bg_removal: bool = False,
    style_block: str | None = None,
) -> str:
    parts = []
    if style_block:
        parts.append(f"Style lock: {style_block}")
    parts += [
        ART_STYLE_HINTS[art_style],
        VIEW_ANGLE_HINTS[view_angle],
        f"a single game sprite of {subject.strip()}",
        resolution_hint(resolution),
    ]
    if skip_bg_removal:
        parts.append("full scene composition with background, no border or frame, no text, no watermark")
    else:
        parts.append("centered on a plain solid white background, no text, no border, no watermark")
    if no_base:
        parts.append("NO base, NO pedestal, NO ground plane, NO ground shadow")
    if palette:
        parts.append(f"limited palette of {len(palette)} colors")
    return ", ".join(parts) + "."


def compile_tile_prompt(
    subject: str,
    *,
    kind: str,
    projection: str,
    seamless: bool,
    art_style: str,
    palette: list[str] | None = None,
    style_block: str | None = None,
) -> str:
    """Prompt for a seamless tileable texture or a transparent tile object."""
    parts = []
    if style_block:
        parts.append(f"Style lock: {style_block}")
    parts.append(ART_STYLE_HINTS[art_style])
    subj = subject.strip()
    if seamless:
        parts += [
            f"seamless tileable {kind} ground texture for a 2D game: {subj}",
            "flat top-down orthographic view straight from above",
            "the pattern fills the entire square image edge to edge with a uniform repeating surface",
            "no border, no frame, no vignette, no text, no logo, no centered object",
            "even lighting with no directional shadow",
        ]
        if projection == "isometric":
            parts.append("a flat repeating ground pattern that can be projected onto isometric ground")
    else:
        parts += [
            f"a single game tile object: {subj}",
            VIEW_ANGLE_HINTS["top_down"],
            "centered, isolated on a plain solid pure white background",
            "no cast shadow, no ground plane, no border, no text",
            resolution_hint("64x64"),
        ]
    if palette:
        parts.append("limited color palette: " + ", ".join(palette))
    parts.append("The image tool saves the image automatically; do not copy, re-encode or base64 it.")
    return ". ".join(parts) + "."


def _effect_style(art_style: str) -> str:
    return ART_STYLE_HINTS[art_style].replace("game sprite", "game visual effect")


def _palette_note(palette: list[str] | None) -> list[str]:
    if not palette:
        return []
    return [
        "limited color palette, of which only the few colors that naturally suit the subject are used: "
        + ", ".join(palette)
    ]


def compile_element_prompt(
    description: str,
    *,
    theme: str | None,
    background: str,
    art_style: str,
    palette: list[str] | None = None,
    style_block: str | None = None,
) -> str:
    """Prompt for one reusable effect element on a chroma key background."""
    parts = [f"Style lock: {style_block}"] if style_block else []
    parts += [
        _effect_style(art_style),
        f"exactly {description}",
        *([f"theme: {theme.strip()}"] if theme else []),
        "large, centered, simple bold readable shape, nothing else in the image",
        background,
        "no text, no border, no watermark",
        *_palette_note(palette),
    ]
    return ". ".join(parts) + "."


def compile_effect_sheet_prompt(
    subject: str,
    *,
    rows: int,
    cols: int,
    loop: bool,
    background: str,
    art_style: str,
    palette: list[str] | None = None,
    style_block: str | None = None,
) -> str:
    """Prompt for one sheet that holds every frame of an animated effect."""
    timing = (
        "the motion is a seamless loop: the last frame leads straight back into the first frame"
        if loop
        else "the effect starts small, reaches its peak around the middle and has almost faded in the last frame"
    )
    parts = [f"Style lock: {style_block}"] if style_block else []
    parts += [
        _effect_style(art_style),
        f"animation sprite sheet of one visual effect: {subject.strip()}",
        f"exactly {rows * cols} consecutive frames in an even grid of {rows} rows and {cols} columns, "
        "read left to right, then top to bottom",
        "each frame is centered on the same point of its cell at the same scale, stays well inside its cell "
        "and is clearly separated from the other frames",
        timing,
        background,
        "no characters, no text, no numbers, no grid lines, no borders",
        *_palette_note(palette),
    ]
    return ". ".join(parts) + "."


def compile_parallax_prompt(
    scene: str,
    *,
    layer: str,
    background: str | None,
    art_style: str,
    palette: list[str] | None = None,
    style_block: str | None = None,
) -> str:
    """Prompt for one layer of a side-scrolling parallax background."""
    parts = [f"Style lock: {style_block}"] if style_block else []
    parts += [
        ART_STYLE_HINTS[art_style].replace("game sprite", "side-scrolling game background"),
        "wide landscape image, one single layer of a parallax background",
        f"scene: {scene.strip()}",
        f"this layer shows {layer}",
    ]
    if background is None:
        parts.append("the artwork fills the whole image")
    else:
        parts += [
            "the scenery runs unbroken from the left edge to the right edge and touches the bottom edge",
            f"everything above the scenery is a {background}",
        ]
    parts += ["straight side view, no characters, no text, no border, no frame", *_palette_note(palette)]
    return ". ".join(parts) + "."


def compile_pack_prompt(
    subject: str,
    *,
    pack_items: int,
    rows: int,
    cols: int,
    art_style: str,
    view_angle: str,
    resolution: str,
    palette: list[str] | None = None,
    style_block: str | None = None,
) -> str:
    parts = []
    if style_block:
        parts.append(f"Style lock: {style_block}")
    parts += [
        ART_STYLE_HINTS[art_style],
        VIEW_ANGLE_HINTS[view_angle],
        f"a game item pack sheet of exactly {pack_items} distinct {subject.strip()} items",
        f"arranged in a {rows} by {cols} grid, one item per cell, each item centered in its cell, "
        "evenly spaced with clear space around each item, all items the same visual scale",
        resolution_hint(resolution) + " for each item",
        "plain solid white background, no text, no labels, no letters, no numbers, no grid lines, no borders or frames",
    ]
    if palette:
        parts.append(f"limited palette of {len(palette)} colors")
    return ", ".join(parts) + "."
