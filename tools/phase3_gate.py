#!/usr/bin/env python3
"""Phase 3 acceptance gate through the MCP stdio server.

Covers: tiles (real codex-cli, project style lock, seam error, iso 64x32 diamond +
tiling lattice), maps (deterministic composer, exports json/tmx/godot, TMX parse,
Godot TileSet load, JSON round-trip, ai-edit), procedural VFX (VP9 alpha WebM,
sheets, ZIP, Godot billboard) and music (16-bar loop seam below click threshold,
FLAC/WAV/OGG + download). Music uses the procedural synth engine (local LLM
skipped per user directive; ACE-Step is not exercised).

Requires `uv run spriten serve` running (port from `spriten.toml`).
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
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from PIL import Image  # noqa: E402
from mcp import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

from spriten.pipeline import mapgen, tile as tile_pipe  # noqa: E402

PALETTE = [
    "#1A1C2C", "#5D275D", "#B13E53", "#EF7D57", "#FFCD75", "#A7F070", "#38B764",
    "#257179", "#29366F", "#3B5DC9", "#41A6F6", "#73EFF7", "#F4F4F4", "#94B0C2",
    "#566C86", "#333C57",
]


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


def _pal_rgb(palette: list[str]) -> set[tuple[int, int, int]]:
    return {tuple(int(h.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)) for h in palette}


def _godot_check(project_dir: Path, script: str) -> str:
    godot_bin = shutil.which("godot") or "/opt/homebrew/bin/godot"
    assert Path(godot_bin).is_file(), "godot binary not found"
    (project_dir / "project.godot").write_text(
        'config_version=5\n[application]\nconfig/name="SpritenPhase3Gate"\n', encoding="utf-8"
    )
    (project_dir / "check.gd").write_text(script, encoding="utf-8")
    imp = subprocess.run(
        [godot_bin, "--headless", "--path", str(project_dir), "--import"],
        capture_output=True, text=True, timeout=120,
    )
    assert imp.returncode == 0, imp.stdout + imp.stderr
    chk = subprocess.run(
        [godot_bin, "--headless", "--path", str(project_dir), "--script", "res://check.gd"],
        capture_output=True, text=True, timeout=90,
    )
    out = chk.stdout + chk.stderr
    assert chk.returncode == 0, out
    return out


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
                "generate_tile", "list_tile_packs",
                "create_map", "list_maps", "get_map", "update_map", "edit_map", "delete_map", "export_map",
                "list_vfx_presets", "get_vfx_capabilities", "create_vfx", "get_vfx", "list_vfx",
                "generate_music", "get_music", "list_music", "download_music",
            }
            missing = required - set(tools)
            assert not missing, f"missing tools: {sorted(missing)}"
            print(f"tools ok ({len(tools)}): all phase3 tools present", flush=True)

            async def call(name: str, arguments: dict | None = None):
                res = await session.call_tool(name, arguments or {})
                return _text(res), res

            # ---- project + style lock ---------------------------------
            proj, _ = await call(
                "create_project",
                {
                    "name": "Phase3 Gate",
                    "description": "phase 3 MCP gate",
                    "artStyle": "pixel_art",
                    "resolution": "64x64",
                    "viewAngle": "isometric",
                    "pixelPerfect": "auto",
                    "palette": PALETTE,
                    "seed": 42,
                },
            )
            pid = proj["id"]
            print("project:", pid, flush=True)
            req = str(uuid.uuid4())
            batch, _ = await call(
                "preview_project_style",
                {
                    "projectId": pid,
                    "description": "mossy forest ruins with sunlit grass and ancient stonework, crisp pixel art",
                    "count": 1,
                    "requestId": req,
                },
            )
            bid = batch["batchId"]
            deadline = time.time() + args.style_timeout
            board = None
            while time.time() < deadline:
                res = await session.call_tool("get_project_style_previews", {"projectId": pid, "batchId": bid})
                body = _text(res)
                boards = body.get("boards") or []
                if boards and boards[0]["status"] in ("completed", "failed"):
                    board = boards[0]
                    break
                await asyncio.sleep(2.0)
            assert board and board["status"] == "completed", board
            style, _ = await call("set_project_style", {"projectId": pid, "previewId": board["id"]})
            assert style["status"] == "completed", style
            project_now, _ = await call("get_project", {"projectId": pid})
            palette = project_now.get("palette") or PALETTE
            pal_rgb = _pal_rgb(palette)
            print("style locked; palette", len(palette), "colors", flush=True)

            # ---- 1. tiles (style-locked real codex) --------------------
            async def gen_tile(timeout: float, **kw):
                t0 = time.time()
                tile, _ = await call("generate_tile", {"projectId": pid, **kw})
                assert time.time() - t0 < timeout + 5, (tile, time.time() - t0)
                return tile

            top = await gen_tile(
                args.tile_timeout,
                prompt="lush mossy grass ground texture with small clover patches",
                projection="top_down",
                kind="ground",
                size="64x64",
                packName="gate-pack",
                variantCount=2,
            )
            assert top["size"] == "64x64" and top["seam"]["ok"] is True, top.get("seam")
            assert top["seam"]["edgeDiff"] <= top["seam"]["interiorDiff"] * tile_pipe.SEAM_FACTOR, top["seam"]
            assert top["meta"]["styleLocked"] is True
            tarr = np.asarray(Image.open(top["imagePath"]).convert("RGB"))
            live_metrics = tile_pipe.seam_metrics_rgb(tarr)
            assert live_metrics["ok"] is True
            assert live_metrics["edgeDiff"] <= live_metrics["interiorDiff"] * tile_pipe.SEAM_FACTOR
            top_colors = {tuple(int(v) for v in px) for px in tarr.reshape(-1, 3)}
            assert top_colors <= pal_rgb, top_colors - pal_rgb
            print(
                "top-down tile:", top["tileId"],
                "seam", {**{k: live_metrics[k] for k in ("edgeDiff", "interiorDiff", "ratio")}, "method": top["seam"].get("method")},
                flush=True,
            )

            iso = await gen_tile(
                args.tile_timeout,
                prompt="ancient moss-covered cobblestone ground",
                projection="isometric",
                kind="ground",
                size="64x32",
                packName="gate-pack",
                variantCount=1,
            )
            assert iso["size"] == "64x32" and iso["seam"]["ok"] is True
            assert iso["meta"]["iso"]["maskExact"] is True
            iso_img = Image.open(iso["imagePath"]).convert("RGBA")
            assert iso_img.size == (64, 32)
            iarr = np.asarray(iso_img)
            assert np.array_equal(iarr[:, :, 3] > 0, tile_pipe.diamond_mask(64))
            assert int((iarr[:, :, 3] > 0).sum()) == 1024
            iso_colors = {tuple(int(v) for v in px) for px in iarr[:, :, :3][iarr[:, :, 3] > 0]}
            assert iso_colors <= pal_rgb, iso_colors - pal_rgb
            tiling = tile_pipe.verify_iso_tiling(iso_img, 3, 3)
            assert tiling["ok"] and tiling["overlaps"] == 0 and tiling["gaps"] == 0, tiling
            print("iso tile:", iso["tileId"], "diamond 1024px exact; lattice tiling", tiling, flush=True)

            obj = await gen_tile(
                args.tile_timeout,
                prompt="small weathered stone lantern overgrown with moss",
                projection="isometric",
                kind="object",
                size="64x32",
                packName="gate-pack",
                variantCount=0,
            )
            oarr = np.asarray(Image.open(obj["imagePath"]).convert("RGBA"))
            assert obj["seamless"] is False and 0 in np.unique(oarr[:, :, 3])

            packs, _ = await call("list_tile_packs", {"projectId": pid})
            by_id = {p["packId"]: p for p in packs["packs"]}
            assert top["packId"] in by_id and len(by_id[top["packId"]]["tiles"]) == 3
            builtin = [p for p in packs["packs"] if p["builtin"]]
            assert builtin and len(builtin[0]["tiles"]) == 6
            assert all(t["seam"]["ok"] for t in builtin[0]["tiles"])
            print("tile packs: custom pack 3 tiles + builtin style materials 6 tiles", flush=True)

            # ---- 2. maps ----------------------------------------------
            pack_id = iso["packId"]
            mp, _ = await call(
                "create_map",
                {
                    "projectId": pid,
                    "name": "Gate Ruins",
                    "width": 8,
                    "height": 6,
                    "layout": "isometric",
                    "seed": 42,
                    "packId": pack_id,
                    "prompt": "mossy forest ruins",
                },
            )
            map_id = mp["mapId"]
            assert mp["width"] == 8 and mp["height"] == 6 and mp["layout"] == "isometric"
            assert mp["tileWidth"] == 64 and mp["tileHeight"] == 32
            assert mp["meta"]["walkableConnected"] is True and mp["meta"]["walkableCount"] > 0
            assert mp["meta"]["featureCount"] > 0
            assert Path(mp["preview"]["path"]).is_file()
            mp2, _ = await call(
                "create_map",
                {"projectId": pid, "width": 8, "height": 6, "layout": "isometric", "seed": 42, "packId": pack_id},
            )
            assert mp2["layers"] == mp["layers"], "same seed must reproduce identical layers"
            assert mp2["tileset"]["entries"] == mp["tileset"]["entries"]

            gm, gmres = await call("get_map", {"mapId": map_id})
            assert _has_image(gmres) and gm["id"] == map_id and gm["layers"] == mp["layers"]

            ed, _ = await call(
                "edit_map",
                {"mapId": map_id, "instruction": "open a small clearing", "x": 1, "y": 1, "width": 4, "height": 3},
            )
            assert ed["meta"]["editCount"] == 1 and ed["meta"]["walkableConnected"] is True
            assert ed["meta"]["lastEdit"]["intent"] == "clear"
            assert ed["meta"]["lastEdit"]["method"] == "semantic:clear"
            for ly in range(1, 4):
                for lx in range(1, 5):
                    assert ed["layers"]["collision"][ly][lx] == 0
                    assert ed["layers"]["decor"][ly][lx] == -1
            w2 = np.array([[c == 0 for c in r] for r in ed["layers"]["collision"]], dtype=bool)
            assert mapgen._connected(w2)[1] is True
            print("map composed + deterministic + ai-edit keeps connected walkability", flush=True)

            ej, _ = await call("export_map", {"mapId": map_id, "format": "json"})
            jpath = Path(next(f["path"] for f in ej["files"] if f["name"] == "map.json"))
            exported = json.loads(jpath.read_text())
            current, _ = await call("get_map", {"mapId": map_id})
            assert exported["layers"] == current["layers"], "json export must round-trip layers"
            assert exported["width"] == current["width"] and exported["height"] == current["height"]
            assert exported["tileset"]["count"] == current["tileset"]["count"]

            et, _ = await call("export_map", {"mapId": map_id, "format": "tmx"})
            tmx_path = Path(next(f["path"] for f in et["files"] if f["name"] == "map.tmx"))
            root = ET.parse(tmx_path).getroot()
            assert root.attrib["width"] == "8" and root.attrib["height"] == "6"
            assert root.attrib["orientation"] == "isometric"
            layers = root.findall("layer")
            assert {l.attrib["name"] for l in layers} == {"ground", "decor", "overlay"}
            for layer in layers:
                rows = [
                    [int(x) for x in row.split(",")]
                    for row in (layer.find("data").text or "").strip().splitlines()
                    if row.strip()
                ]
                assert len(rows) == 6 and all(len(r) == 8 for r in rows)
            coll_objs = root.find("objectgroup").findall("object")
            assert len(coll_objs) == int(sum(sum(r) for r in current["layers"]["collision"]))
            print("TMX parses: 3 layers 8x6, collision objects", len(coll_objs), flush=True)

            eg, _ = await call("export_map", {"mapId": map_id, "format": "godot"})
            gdir = Path(eg["directory"])
            gproj = Path(tempfile.mkdtemp(prefix="spriten-p3-godot-map-"))
            shutil.copytree(gdir, gproj, dirs_exist_ok=True)
            godot_map_out = _godot_check(
                gproj,
                "extends SceneTree\n"
                "func _init():\n"
                '    var ts = load("res://tileset.tres")\n'
                "    if ts == null:\n"
                '        print("LOAD_FAIL"); quit(1); return\n'
                "    var src = ts.get_source(ts.get_source_id(0))\n"
                "    var bad = 0\n"
                "    for i in src.get_tiles_count():\n"
                "        if not src.has_tile(src.get_tile_id(i)):\n"
                "            bad += 1\n"
                '    print("CLASS:", ts.get_class(), " TILE_SIZE:", ts.tile_size, " SHAPE:", ts.tile_shape, " CELLS:", src.get_tiles_count(), " BAD:", bad)\n'
                '    print("OK" if bad == 0 and src.get_tiles_count() == %d else "FAIL")\n'
                "    quit(0)\n" % current["tileset"]["count"],
            )
            assert "CLASS:TileSet" in godot_map_out and "BAD:0" in godot_map_out and "OK" in godot_map_out, godot_map_out
            print("Godot TileSet loads headless:", godot_map_out.strip().splitlines()[-2:], flush=True)

            # ---- 3. VFX -----------------------------------------------
            presets, _ = await call("list_vfx_presets")
            assert presets["count"] == 43
            caps, _ = await call("get_vfx_capabilities")
            assert caps["aiVfx"] is False and caps["alphaSupported"] and caps["loopSupported"]
            vfx, vres = await call(
                "create_vfx",
                {"preset": "flame", "projectId": pid, "size": 64, "frameCount": 12, "fps": 12, "loop": True},
            )
            vid = vfx["vfxId"]
            assert vfx["preset"] == "flame" and vfx["loop"] is True and len(vfx["frames"]) == 12
            assert vfx["webm"]["hasAlpha"] is True
            webm = Path(vfx["webm"]["path"])
            assert webm.is_file()
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(webm)],
                capture_output=True, text=True, timeout=30,
            )
            st = json.loads(probe.stdout)["streams"][0]
            tags = st.get("tags") or {}
            alpha_mode = str(tags.get("alpha_mode", tags.get("ALPHA_MODE", "")))
            assert st["codec_name"] == "vp9" and alpha_mode == "1", (st, tags)
            dec_dir = Path(tempfile.mkdtemp(prefix="spriten-p3-webm-"))
            dec = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-c:v", "libvpx-vp9", "-i", str(webm), "-pix_fmt", "rgba", str(dec_dir / "f-%03d.png")],
                capture_output=True, text=True, timeout=60,
            )
            assert dec.returncode == 0, dec.stderr
            dec_frames = sorted(dec_dir.glob("f-*.png"))
            assert len(dec_frames) == 12
            d0 = np.asarray(Image.open(dec_frames[0]).convert("RGBA"))
            assert int(d0[:, :, 3].min()) == 0 and int(d0[:, :, 3].max()) > 20
            assert int((d0[:, :, 3] < 10).sum()) > 0 and int((d0[:, :, 3] > 30).sum()) > 0
            # Loop continuity computed from the source frames.
            arrs = [np.asarray(Image.open(f).convert("RGBA"), dtype=np.float32) / 255.0 for f in [Path(x["path"]) for x in vfx["frames"]]]
            diffs = [float(np.abs(arrs[i + 1] - arrs[i]).mean()) for i in range(len(arrs) - 1)]
            wrap = float(np.abs(arrs[0] - arrs[-1]).mean())
            mean_step = float(np.mean(diffs))
            assert wrap <= max(mean_step * 2.5, 0.02), (wrap, mean_step)
            assert vfx["metrics"]["ok"] is True and vfx["metrics"]["hasTransparency"] is True
            with zipfile.ZipFile(vfx["zip"]["path"]) as zf:
                names = set(zf.namelist())
            assert {"effect.json", "README.md", "sheet.png", "preview.webm", "godot/effect_billboard.tscn",
                    "godot/effect_frames.tres", "frames/frame-001.png", "frames/frame-012.png"} <= names
            gv, gvres = await call("get_vfx", {"vfxId": vid})
            assert _has_image(gvres)
            gvfx_src = Path(vfx["frames"][0]["path"]).parent.parent / "godot"
            gvfx_proj = Path(tempfile.mkdtemp(prefix="spriten-p3-godot-vfx-"))
            shutil.copytree(gvfx_src, gvfx_proj / "godot")
            vfx_godot_out = _godot_check(
                gvfx_proj,
                "extends SceneTree\n"
                "func _init():\n"
                '    var sf = load("res://godot/effect_frames.tres")\n'
                '    var sc = load("res://godot/effect_billboard.tscn")\n'
                "    if sf == null or sc == null:\n"
                '        print("LOAD_FAIL"); quit(1); return\n'
                '    var node = sc.instantiate()\n'
                '    print("SF:", sf.get_class(), " FRAMES:", sf.get_frame_count("default"), " NODE:", node.get_class(), " BILLBOARD:", node.billboard)\n'
                "    node.free()\n"
                '    print("OK")\n'
                "    quit(0)\n",
            )
            assert "SF:SpriteFrames" in vfx_godot_out and "FRAMES:12" in vfx_godot_out
            assert "NODE:AnimatedSprite3D" in vfx_godot_out and "BILLBOARD:1" in vfx_godot_out and "OK" in vfx_godot_out
            print("VFX: 12 frames, sheet, ZIP, VP9 alpha_mode=1 WebM (decoded alpha verified), loop wrap", round(wrap, 5),
                  "Godot billboard ok", flush=True)

            # ---- 4. music (procedural synth; local LLM skipped) --------
            mus, _ = await call(
                "generate_music",
                {
                    "projectId": pid,
                    "prompt": "upbeat medieval village music, acoustic guitar and flute",
                    "loop": True,
                    "bars": 16,
                    "bpm": 100,
                    "key": "C major",
                    "seed": 3,
                },
            )
            mid = mus["musicId"]
            deadline = time.time() + args.music_timeout
            m = None
            while time.time() < deadline:
                m, _ = await call("get_music", {"musicId": mid})
                if m["status"] in ("succeeded", "failed"):
                    break
                await asyncio.sleep(0.2)
            assert m and m["status"] == "succeeded", m
            seam = m["loopSeam"]
            assert seam["ok"] is True and seam["seamDiff"] <= seam["clickThreshold"], seam
            enc = m.get("encodedLoopSeam")
            assert enc and enc["ok"] is True, enc
            for fmt_key in ("wav", "flac", "ogg"):
                assert enc[fmt_key]["ok"] is True and enc[fmt_key]["seamDiff"] <= enc[fmt_key]["clickThreshold"], enc[fmt_key]
            assert m["loop"] is True and m["bars"] == 16 and m["bpm"] == 100.0
            assert abs(m["durationSeconds"] - 38.4) < 1e-3
            assert m["engine"] == "procedural-synth" and m["model"] is None and m["meta"]["aceStepAvailable"] is False
            info = sf.info(m["formats"]["wav"]["path"])
            assert info.samplerate == 48000 and info.channels == 2 and info.frames == 1843200
            assert sf.info(m["formats"]["flac"]["path"]).format == "FLAC"
            assert sf.info(m["formats"]["ogg"]["path"]).format == "OGG"
            dl, _ = await call("download_music", {"musicId": mid, "format": "flac"})
            assert Path(dl["path"]).is_file() and dl["sizeBytes"] > 1000
            lm, _ = await call("list_music", {"projectId": pid})
            assert lm["count"] >= 1
            print(
                "music loop 16 bars @100 bpm: seamDiff", seam["seamDiff"], "<= threshold", seam["clickThreshold"],
                "(ratio", seam["ratio"], ") encoded ogg seam", enc["ogg"]["seamDiff"], "<= threshold", enc["ogg"]["clickThreshold"],
                "formats wav/flac/ogg ok [engine procedural-synth; local LLM skipped per user directive]",
                flush=True,
            )

            result = {
                "gate": "phase3",
                "projectId": pid,
                "engine": {
                    "tiles": "codex-cli (style-locked)",
                    "vfx": "procedural",
                    "music": "procedural-synth",
                    "musicNote": "local LLM skipped per user directive; ACE-Step 1.5 MLX not executed",
                    "aceStepBlocked": True,
                },
                "style": {"board": board["id"], "paletteColors": len(palette), "styleLocked": True},
                "tiles": {
                    "topDown": {
                        "tileId": top["tileId"], "image": top["imagePath"], "size": top["size"],
                        "seam": live_metrics, "variants": [v["path"] for v in top["variants"]],
                    },
                    "isometric": {
                        "tileId": iso["tileId"], "image": iso["imagePath"], "size": iso["size"],
                        "seam": iso["seam"], "iso": iso["meta"]["iso"], "tiling": tiling,
                    },
                    "object": {"tileId": obj["tileId"], "image": obj["imagePath"]},
                    "builtinPack": builtin[0]["packId"], "builtinTiles": len(builtin[0]["tiles"]),
                    "customPack": top["packId"],
                },
                "maps": {
                    "mapId": map_id,
                    "width": mp["width"], "height": mp["height"], "layout": mp["layout"],
                    "tileSize": mp["tileSize"],
                    "preview": mp["preview"]["path"],
                    "meta": mp["meta"],
                    "deterministic": True,
                    "edited": ed["meta"]["lastEdit"],
                    "editConnected": ed["meta"]["walkableConnected"],
                    "exports": {"json": str(jpath), "tmx": str(tmx_path), "godotTres": str(gdir / "tileset.tres")},
                    "tmxLayers": 3,
                    "tmxCollisionObjects": len(coll_objs),
                    "godotLoad": [line for line in godot_map_out.splitlines() if "CLASS:" in line],
                },
                "vfx": {
                    "vfxId": vid, "preset": "flame", "frameCount": 12, "size": 64, "fps": 12, "loop": True,
                    "sheet": vfx["sheet"]["path"], "webm": str(webm), "webmAlphaMode": alpha_mode,
                    "decodedAlpha": {"min": int(d0[:, :, 3].min()), "max": int(d0[:, :, 3].max())},
                    "loopWrapDiff": round(wrap, 5), "meanFrameDiff": round(mean_step, 5),
                    "zip": vfx["zip"]["path"], "godot": [line for line in vfx_godot_out.splitlines() if "SF:" in line],
                },
                "music": {
                    "musicId": mid, "engine": m["engine"], "aceStepAvailable": False,
                    "loop": True, "bars": 16, "bpm": 100.0, "durationSeconds": m["durationSeconds"],
                    "loopSeam": seam,
                    "encodedLoopSeam": {
                        k: {"seamDiff": enc[k]["seamDiff"], "clickThreshold": enc[k]["clickThreshold"], "ok": enc[k]["ok"]}
                        for k in ("wav", "flac", "ogg")
                    },
                    "formats": {k: v["path"] for k, v in m["formats"].items()},
                    "download": dl["path"],
                },
            }

    out_path = ROOT / "var" / "phase3-gate.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("PASS phase3 gate (music: procedural synth; ACE-Step skipped per user directive)")
    print(json.dumps({"result": str(out_path), "projectId": result["projectId"], "mapId": result["maps"]["mapId"],
                      "vfxId": result["vfx"]["vfxId"], "musicId": result["music"]["musicId"]}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mcp-command", default=None)
    parser.add_argument("--style-timeout", type=float, default=240.0)
    parser.add_argument("--tile-timeout", type=float, default=180.0)
    parser.add_argument("--music-timeout", type=float, default=120.0)
    args = parser.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
