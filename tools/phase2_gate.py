#!/usr/bin/env python3
"""Phase 2 acceptance gate through the MCP stdio server (real codex-cli engine).

Covers: style preview board -> style lock (bible + 6 swatches), 6-item pack,
6-frame walk animation, process_animation, Godot/Phaser exports (+ Godot headless
load). Takes several minutes; requires `uv run spriten serve`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from mcp import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

PALETTE = [
    "#1A1C2C", "#5D275D", "#B13E53", "#EF7D57", "#FFCD75", "#A7F070", "#38B764",
    "#257179", "#29366F", "#3B5DC9", "#41A6F6", "#73EFF7", "#F4F4F4", "#94B0C2",
    "#566C86", "#333C57",
]
PAL_RGB = {tuple(int(h[i : i + 2], 16) for i in (1, 3, 5)) for h in PALETTE}


def _text(res):
    texts = [c.text for c in res.content if getattr(c, "type", None) == "text"]
    if not texts:
        return None
    try:
        return json.loads(texts[-1])
    except ValueError:
        return {"raw": texts[-1]}


def _has_image(res) -> bool:
    return any(getattr(c, "type", None) == "image" for c in res.content)


def _check_png(path: Path, size: tuple[int, int], palette: set[tuple[int, int, int]]) -> None:
    with Image.open(path) as im:
        assert im.size == size, (path, im.size, size)
        arr = np.array(im.convert("RGBA"))
    alphas = set(np.unique(arr[:, :, 3]).tolist())
    assert alphas <= {0, 255} and 0 in alphas, (path, alphas)
    opaque = arr[:, :, 3] > 0
    colors = {tuple(int(v) for v in px) for px in arr[:, :, :3][opaque]}
    assert colors <= palette, (path, colors - palette)
    ys, xs = np.nonzero(opaque)
    assert int(ys.max()) == size[1] - 1, (path, "not touching bottom")
    center = (int(xs.min()) + int(xs.max()) + 1) // 2
    assert abs(center - size[0] // 2) <= 1, (path, center)


async def run(args: argparse.Namespace) -> int:
    command = args.mcp_command or str(ROOT / ".venv" / "bin" / "spriten-mcp")
    env = {**os.environ, "SPRITEN_CONFIG": str(ROOT / "spriten.toml")}
    params = StdioServerParameters(command=command, args=[], env=env)
    result: dict = {}

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = sorted(t.name for t in (await session.list_tools()).tools)
            required = {
                "preview_project_style", "get_project_style_previews", "set_project_style",
                "get_project_style", "generate_animation", "get_animation", "process_animation",
                "list_sprite_animations", "export_character_package",
            }
            missing = required - set(tools)
            assert not missing, f"missing tools: {sorted(missing)}"
            print(f"tools ok ({len(tools)}): new phase2 tools present", flush=True)

            async def call(name: str, arguments: dict | None = None):
                res = await session.call_tool(name, arguments or {})
                return _text(res), res

            # project
            proj, _ = await call(
                "create_project",
                {
                    "name": "Phase2 Gate",
                    "description": "phase 2 MCP gate",
                    "artStyle": "pixel_art",
                    "resolution": "64x64",
                    "viewAngle": "side_scroll",
                    "pixelPerfect": "auto",
                    "palette": PALETTE,
                },
            )
            pid = proj["id"]
            print("project:", pid, flush=True)

            # 1. style preview board
            req = str(uuid.uuid4())
            batch, _ = await call(
                "preview_project_style",
                {
                    "projectId": pid,
                    "description": "misty forest ruins with stone arches and glowing lanterns",
                    "count": 1,
                    "requestId": req,
                },
            )
            bid = batch["batchId"]
            print("preview batch:", bid, flush=True)
            deadline = time.time() + args.preview_timeout
            board = None
            while time.time() < deadline:
                res = await session.call_tool(
                    "get_project_style_previews", {"projectId": pid, "batchId": bid}
                )
                body = _text(res)
                boards = body.get("boards") or []
                if boards and boards[0]["status"] in ("completed", "failed"):
                    board = boards[0]
                    break
                await asyncio.sleep(3)
            assert board is not None, "preview board did not finish"
            assert board["status"] == "completed", board
            assert _has_image(res), "get_project_style_previews should inline completed board images"
            board_path = Path(board["imagePath"])
            with Image.open(board_path) as im:
                assert im.size == (1024, 576), im.size
            assert isinstance(board["palette"], list) and 1 <= len(board["palette"]) <= 16
            print("style board ok:", board["id"], board_path, flush=True)

            # 2. set project style from the board
            style, _ = await call(
                "set_project_style",
                {"projectId": pid, "previewId": board["id"], "requestId": str(uuid.uuid4())},
            )
            assert style["status"] == "completed" and style["source"] == "preview", style
            bible = style["styleBible"]
            assert bible and bible["promptBlock"] and bible["negativeBlock"]
            mats = style["materials"]
            assert [m["name"] for m in mats] == ["grass", "stone", "wood", "metal", "cloth", "water"]
            for m in mats:
                mp = Path(m["path"])
                assert mp.is_file(), mp
                with Image.open(mp) as im:
                    assert im.size == (256, 256), im.size
                    arr = np.array(im.convert("RGB"))
                colors = {tuple(int(v) for v in px) for px in arr.reshape(-1, 3)}
                assert colors <= PAL_RGB
            assert Path(style["reference"]["path"]).is_file()
            print("style bible + 6 swatches ok", flush=True)
            result["style"] = {
                "projectId": pid,
                "previewId": board["id"],
                "boardPath": str(board_path),
                "materials": [m["path"] for m in mats],
                "styleBible": bible,
            }

            # 3. pack of 6 items
            pack_created, _ = await call(
                "generate_sprite",
                {
                    "projectId": pid,
                    "prompt": "forest treasure items: sword, shield, potion, key, apple, gold coin",
                    "packItems": 6,
                    "packType": "items",
                },
            )
            pgid = pack_created["generationId"]
            print("pack job:", pgid, flush=True)
            deadline = time.time() + args.pack_timeout
            pack_gen = None
            last = None
            while time.time() < deadline:
                gen, _ = await call("get_generation", {"generationId": pgid})
                cur = (gen["status"], gen.get("stage"))
                if cur != last:
                    print(f"  pack [{gen['status']}] {gen.get('stage')} {gen.get('progress')}", flush=True)
                    last = cur
                if gen["status"] in ("succeeded", "failed"):
                    pack_gen = gen
                    break
                await asyncio.sleep(3)
            assert pack_gen and pack_gen["status"] == "succeeded", pack_gen
            assert len(pack_gen["variants"]) == 6, len(pack_gen["variants"])
            for var in pack_gen["variants"]:
                _check_png(Path(var["path"]), (64, 64), PAL_RGB)
            pack_sprite_id = pack_gen["spriteId"]
            first_variant = pack_gen["variants"][0]["path"]
            sprite_dir = Path(first_variant).parent
            pack_meta = json.loads((sprite_dir / "meta.json").read_text())
            pack = pack_meta["pack"]
            assert pack["finalDefects"] == [], pack
            assert pack["grid"] == {"rows": 2, "cols": 3}
            assert "Style lock:" in pack_meta["compiledPrompt"]
            assert (ROOT / "var" / pack["sheetPath"]).is_file()
            print(
                "pack ok: 6 items, finalDefects=0, grid=2x3, attempts="
                f"{pack['attempts']}, regen={sum(1 for it in pack['itemMeta'] if it['regenerated'])}",
                flush=True,
            )
            result["pack"] = {
                "spriteId": pack_sprite_id,
                "variants": [v["path"] for v in pack_gen["variants"]],
                "pack": pack,
            }

            # 4. character sprite for animation
            ch_created, _ = await call(
                "generate_sprite",
                {
                    "projectId": pid,
                    "prompt": "a knight in silver plate armor with a red cape holding a sword and a shield",
                    "variantCount": 1,
                },
            )
            cgid = ch_created["generationId"]
            deadline = time.time() + args.sprite_timeout
            char_gen = None
            last = None
            while time.time() < deadline:
                gen, _ = await call("get_generation", {"generationId": cgid})
                cur = (gen["status"], gen.get("stage"))
                if cur != last:
                    print(f"  char [{gen['status']}] {gen.get('stage')}", flush=True)
                    last = cur
                if gen["status"] in ("succeeded", "failed"):
                    char_gen = gen
                    break
                await asyncio.sleep(3)
            assert char_gen and char_gen["status"] == "succeeded", char_gen
            sprite_id = char_gen["spriteId"]
            for var in char_gen["variants"]:
                _check_png(Path(var["path"]), (64, 64), PAL_RGB)
            print("character sprite ok:", sprite_id, flush=True)

            # 5. 6-frame walk-right animation
            anim_created, _ = await call(
                "generate_animation",
                {
                    "spriteId": sprite_id,
                    "type": "walk",
                    "archetype": "humanoid_biped",
                    "direction": "right",
                    "frameCount": 6,
                    "fps": 8,
                    "requestId": str(uuid.uuid4()),
                },
            )
            aid = anim_created["animationId"]
            print("animation job:", aid, flush=True)
            deadline = time.time() + args.anim_timeout
            anim = None
            last = None
            while time.time() < deadline:
                anim, _ = await call("get_animation", {"animationId": aid})
                cur = (anim["status"], anim.get("stage"))
                if cur != last:
                    print(f"  anim [{anim['status']}] {anim.get('stage')} {anim.get('progress')}", flush=True)
                    last = cur
                if anim["status"] in ("succeeded", "failed"):
                    break
                await asyncio.sleep(4)
            assert anim and anim["status"] == "succeeded", anim
            assert anim["frameCount"] == 6 and len(anim["frames"]) == 6
            for fr in anim["frames"]:
                _check_png(Path(fr["path"]), (64, 64), PAL_RGB)
                assert fr["anchor"]["y"] == 64 and abs(fr["anchor"]["x"] - 32) <= 1
            av = anim["anchorVariance"]
            assert av["x"] <= 1 and av["y"] <= 1, av
            assert all(d > 0 for d in anim["frameDiffs"]), anim["frameDiffs"]
            loop = anim["loopContinuity"]
            assert loop["cyclic"] and loop["ok"] and loop["wrapDiff"] > 0, loop
            with Image.open(anim["sheet"]["path"]) as sh:
                assert sh.size == (384, 64), sh.size
            atlas = json.loads(Path(anim["atlas"]["path"]).read_text())
            assert len(atlas["frames"]) == 6
            print(
                f"animation ok: 6 frames, anchorVariance={av}, frameDiffs={anim['frameDiffs']}, "
                f"loop={loop['ok']}",
                flush=True,
            )
            listed, _ = await call("list_sprite_animations", {"spriteId": sprite_id})
            assert any(a["id"] == aid and a["isLatest"] for a in listed["animations"])

            # 6. process_animation
            orig_bytes = Path(anim["sheet"]["path"]).read_bytes()
            tight1, _ = await call("process_animation", {"animationId": aid, "mode": "tight"})
            tight_bytes_1 = Path(tight1["sheet"]["path"]).read_bytes()
            assert tight1["changed"] is True and tight_bytes_1 != orig_bytes
            tight2, _ = await call("process_animation", {"animationId": aid, "mode": "tight"})
            assert Path(tight2["sheet"]["path"]).read_bytes() == tight_bytes_1
            stab1, _ = await call("process_animation", {"animationId": aid, "mode": "stabilize"})
            stab_bytes_1 = Path(stab1["sheet"]["path"]).read_bytes()
            stab2, _ = await call("process_animation", {"animationId": aid, "mode": "stabilize"})
            assert Path(stab2["sheet"]["path"]).read_bytes() == stab_bytes_1
            assert Path(anim["sheet"]["path"]).read_bytes() == orig_bytes
            print("process_animation ok (tight changes+deterministic; stabilize deterministic)", flush=True)

            # 7. Godot export + headless load
            godot1, _ = await call(
                "export_character_package",
                {"spriteId": sprite_id, "engine": "godot", "animations": [aid]},
            )
            gz = Path(godot1["path"])
            assert gz.is_file()
            with zipfile.ZipFile(gz) as zf:
                names = set(zf.namelist())
                assert {
                    "README.md", "manifest.json", "sprite/selected.png",
                    "godot/spriteframes.tres", "godot/animations/default.png",
                    "godot/animations/walk_right.png",
                    "animations/walk_right/sheet.png", "atlas/character.png", "atlas/character.json",
                } <= names, names
                tres = zf.read("godot/spriteframes.tres").decode()
                assert '[gd_resource type="SpriteFrames"' in tres
                assert '&"default"' in tres and '&"walk_right"' in tres
                manifest = json.loads(zf.read("manifest.json"))
                assert manifest["engine"] == "godot" and len(manifest["animations"]) == 1
                proj_dir = Path(tempfile.mkdtemp(prefix="spriten-godot-gate-"))
                zf.extractall(proj_dir)
            (proj_dir / "project.godot").write_text(
                'config_version=5\n\n[application]\nconfig/name="SpritenPhase2Gate"\n', encoding="utf-8"
            )
            (proj_dir / "check.gd").write_text(
                "extends SceneTree\n"
                "func _init():\n"
                '    var res = load("res://godot/spriteframes.tres")\n'
                "    if res == null:\n"
                '        print("LOAD_FAILED")\n'
                "        quit(1)\n"
                "        return\n"
                '    print("TYPE:", res.get_class())\n'
                "    var names = res.get_animation_names()\n"
                '    print("ANIMS:", names)\n'
                '    if not names.has("walk_right") or not names.has("default"):\n'
                '        print("MISSING_ANIMS")\n'
                "        quit(1)\n"
                "        return\n"
                '    print("FRAMES:", res.get_frame_count("walk_right"))\n'
                '    if res.get_frame_count("walk_right") != 6:\n'
                "        quit(1)\n"
                "        return\n"
                '    print("OK")\n'
                "    quit(0)\n",
                encoding="utf-8",
            )
            godot_bin = shutil.which("godot")
            assert godot_bin, "godot binary not found"
            imp = subprocess.run(
                [godot_bin, "--headless", "--path", str(proj_dir), "--import"],
                capture_output=True, text=True, timeout=120,
            )
            assert imp.returncode == 0, imp.stdout + imp.stderr
            chk = subprocess.run(
                [godot_bin, "--headless", "--path", str(proj_dir), "--script", "res://check.gd"],
                capture_output=True, text=True, timeout=90,
            )
            out = chk.stdout + chk.stderr
            assert "OK" in out and "TYPE:SpriteFrames" in out and "FRAMES:6" in out, out
            print("godot export loads in headless Godot: SpriteFrames 6 frames ok", flush=True)

            # 8. Phaser export
            ph1, _ = await call(
                "export_character_package",
                {"spriteId": sprite_id, "engine": "phaser", "animations": [aid]},
            )
            with zipfile.ZipFile(ph1["path"]) as zf:
                names = set(zf.namelist())
                assert {"phaser/atlas.png", "phaser/atlas.json", "phaser/animations.json"} <= names
                patlas = json.loads(zf.read("phaser/atlas.json"))
                assert "default_01" in patlas["frames"]
                assert all(f"walk_right_{i:02d}" in patlas["frames"] for i in range(1, 7))
                panims = json.loads(zf.read("phaser/animations.json"))
                assert panims["walk_right"]["frameRate"] == 8
                assert panims["walk_right"]["frames"] == [f"walk_right_{i:02d}" for i in range(1, 7)]
            print("phaser export atlas + animations ok", flush=True)

            result.update(
                {
                    "gate": "phase2",
                    "projectId": pid,
                    "style": result.get("style"),
                    "pack": result.get("pack"),
                    "character": {"spriteId": sprite_id, "sprite": char_gen["variants"][0]["path"]},
                    "animation": {
                        "animationId": aid,
                        "sheet": anim["sheet"]["path"],
                        "atlas": anim["atlas"]["path"],
                        "gif": anim["gif"]["path"],
                        "frames": [f["path"] for f in anim["frames"]],
                        "anchorVariance": av,
                        "frameDiffs": anim["frameDiffs"],
                        "loop": loop,
                    },
                    "process": {
                        "tightSheet": tight1["sheet"]["path"],
                        "stabilizeSheet": stab1["sheet"]["path"],
                    },
                    "exports": {
                        "godot": godot1["path"],
                        "phaser": ph1["path"],
                        "godotProjectDir": str(proj_dir),
                    },
                }
            )

    out_path = ROOT / "var" / "phase2-gate.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("PASS phase2 gate")
    print(json.dumps({"result": str(out_path), "projectId": result["projectId"], "animationId": result["animation"]["animationId"]}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mcp-command", default=None)
    parser.add_argument("--preview-timeout", type=float, default=240.0)
    parser.add_argument("--pack-timeout", type=float, default=900.0)
    parser.add_argument("--sprite-timeout", type=float, default=240.0)
    parser.add_argument("--anim-timeout", type=float, default=600.0)
    args = parser.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
