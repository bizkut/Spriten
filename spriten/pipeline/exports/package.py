"""Character package ZIP builder for multiple game engines."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image

from ... import __version__
from .atlas import build_combined_atlas
from .godot import spriteframes_tres
from .phaser import phaser_animation_manifest

ENGINES = ("godot", "phaser", "unity", "gamemaker", "rpgmaker-mz")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, data: Any) -> None:
    _write_text(path, json.dumps(data, indent=2))


def _zip_tree(stage_dir: Path, zip_path: Path) -> list[str]:
    files = sorted(p for p in stage_dir.rglob("*") if p.is_file())
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            rel = p.relative_to(stage_dir).as_posix()
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, p.read_bytes())
    return [p.relative_to(stage_dir).as_posix() for p in files]


def build_character_package(
    stage_dir: Path,
    zip_path: Path,
    *,
    sprite_id: str,
    engine: str,
    created_at: str,
    sprite_path: Path,
    sprite_width: int,
    sprite_height: int,
    palette: list[str] | None,
    animations: list[dict[str, Any]],
) -> dict[str, Any]:
    if engine not in ENGINES:
        raise ValueError(f"unsupported engine: {engine}")
    stage_dir.mkdir(parents=True, exist_ok=True)
    sp = Path(sprite_path)
    shutil.copy2(sp, _ensure_parent(stage_dir / "sprite" / "selected.png"))
    _write_json(
        stage_dir / "sprite" / "meta.json",
        {
            "spriteId": sprite_id,
            "width": sprite_width,
            "height": sprite_height,
            "palette": palette,
            "source": "sprite/selected.png",
        },
    )

    with Image.open(sp) as im:
        sprite_img = im.convert("RGBA")

    prepared: list[dict[str, Any]] = []
    atlas_entries: list[dict[str, Any]] = [{"name": "default_01", "image": sprite_img}]
    godot_animations: list[dict[str, Any]] = []
    anim_meta_list: list[dict[str, Any]] = []
    manifest_anims: list[dict[str, Any]] = []

    for anim in animations:
        name = anim["name"]
        sheet_src = Path(anim["sheetPath"])
        frames = anim.get("frames", [])
        fps = int(anim.get("fps", 12))
        loop = bool(anim.get("loop", False))
        adir = stage_dir / "animations" / name
        adir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sheet_src, adir / "sheet.png")
        if anim.get("atlasPath") and Path(anim["atlasPath"]).is_file():
            shutil.copy2(anim["atlasPath"], adir / "atlas.json")
        if anim.get("gifPath") and Path(anim["gifPath"]).is_file():
            shutil.copy2(anim["gifPath"], adir / "preview.gif")
        _write_json(
            adir / "meta.json",
            {
                "name": name,
                "type": anim["type"],
                "direction": anim["direction"],
                "fps": fps,
                "frameCount": len(frames),
                "loop": loop,
                "frames": frames,
            },
        )
        with Image.open(sheet_src) as shim:
            sheet_img = shim.convert("RGBA")
        frame_imgs: list[Image.Image] = []
        for fi, fr in enumerate(frames, start=1):
            crop = sheet_img.crop((fr["x"], fr["y"], fr["x"] + fr["w"], fr["y"] + fr["h"]))
            frame_imgs.append(crop)
            atlas_entries.append({"name": f"{name}_{fi:02d}", "image": crop})
        prepared.append(
            {
                "name": name,
                "fps": fps,
                "loop": loop,
                "frames": frames,
                "frame_imgs": frame_imgs,
                "sheet_img": sheet_img,
                "type": anim["type"],
                "direction": anim["direction"],
            }
        )
        godot_animations.append(
            {
                "name": name,
                "sheetFile": f"{name}.png",
                "fps": fps,
                "loop": loop,
                "frames": [{"x": f["x"], "y": f["y"], "w": f["w"], "h": f["h"]} for f in frames],
            }
        )
        anim_meta_list.append(
            {
                "name": name,
                "type": anim["type"],
                "direction": anim["direction"],
                "fps": fps,
                "frameCount": len(frames),
                "loop": loop,
                "sheet": f"animations/{name}/sheet.png",
                "atlas": f"animations/{name}/atlas.json",
            }
        )
        manifest_anims.append({"name": name, "fps": fps, "loop": loop, "frames": frames})

    combined = build_combined_atlas(
        atlas_entries,
        stage_dir / "atlas" / "character.png",
        stage_dir / "atlas" / "character.json",
        image_name="character.png",
    )

    engine_files: list[str] = []
    if engine == "godot":
        gdir = stage_dir / "godot"
        (gdir / "animations").mkdir(parents=True, exist_ok=True)
        shutil.copy2(sp, gdir / "animations" / "default.png")
        for item in prepared:
            shutil.copy2(
                stage_dir / "animations" / item["name"] / "sheet.png",
                gdir / "animations" / f"{item['name']}.png",
            )
        all_godot = [
            {
                "name": "default",
                "sheetFile": "default.png",
                "fps": 1,
                "loop": False,
                "frames": [{"x": 0, "y": 0, "w": sprite_width, "h": sprite_height}],
            }
        ] + godot_animations
        _write_text(gdir / "spriteframes.tres", spriteframes_tres(all_godot, res_root="godot"))
        engine_files = ["godot/spriteframes.tres", "godot/animations/default.png"] + [
            f"godot/animations/{item['name']}.png" for item in prepared
        ]
    else:
        edir = stage_dir / engine
        edir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(stage_dir / "atlas" / "character.png", edir / "atlas.png")
        shutil.copy2(stage_dir / "atlas" / "character.json", edir / "atlas.json")
        anim_manifest = phaser_animation_manifest(
            [{"name": it["name"], "fps": it["fps"], "loop": it["loop"], "frames": it["frames"]} for it in prepared],
            default_frame="default_01",
        )
        _write_json(edir / "animations.json", anim_manifest)
        engine_files = [
            f"{engine}/atlas.png",
            f"{engine}/atlas.json",
            f"{engine}/animations.json",
        ]

    manifest = {
        "spriteId": sprite_id,
        "engine": engine,
        "createdAt": created_at,
        "packageVersion": __version__,
        "sprite": {
            "image": "sprite/selected.png",
            "width": sprite_width,
            "height": sprite_height,
            "frame": "default_01",
            "palette": palette,
        },
        "animations": anim_meta_list,
        "atlas": {"image": "atlas/character.png", "json": "atlas/character.json", "size": combined["size"]},
        "engineFiles": engine_files,
    }
    _write_json(stage_dir / "manifest.json", manifest)

    readme = [
        f"# Spriten character package — {sprite_id} ({engine})",
        "",
        f"Generated: {created_at}",
        "",
        "## Contents",
        "",
        "- `sprite/selected.png` — selected sprite (project resolution, palette-locked, transparent bg).",
        "- `animations/<type>_<direction>/` — `sheet.png` (horizontal strip), `atlas.json` (frame rects), `preview.gif`, `meta.json`.",
        "- `atlas/character.png` + `atlas/character.json` — combined TexturePacker/Aseprite JSON-hash atlas with all frames.",
        "- `manifest.json` — machine-readable summary.",
        "",
        "## Engine import",
        "",
        "### godot",
        "Copy the `godot/` folder into your project root. Load `res://godot/spriteframes.tres` as a `SpriteFrames` resource",
        "(it references `res://godot/animations/*.png`). Animation names: `default`, plus `<type>_<direction>`.",
        "",
        "### phaser",
        "Load `phaser/atlas.png` with `phaser/atlas.json` via `this.load.atlas(key, png, json)`; create animations with",
        "`this.anims.create({ key, frames: manifest[name].frames.map(f => ({ key, frame: f })), frameRate, repeat })` using `phaser/animations.json`.",
        "",
        "### unity / gamemaker / rpgmaker-mz",
        "Use `<engine>/atlas.png` with `<engine>/atlas.json` for slicing and `<engine>/animations.json` for frame order, fps and looping.",
        "",
    ]
    _write_text(stage_dir / "README.md", "\n".join(readme))

    files = _zip_tree(stage_dir, zip_path)
    return {"zipPath": zip_path, "files": files, "sizeBytes": zip_path.stat().st_size}


def _ensure_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
