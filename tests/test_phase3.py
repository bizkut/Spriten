from __future__ import annotations

import json
import shutil
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PIL import Image, ImageDraw

from spriten.pipeline import mapgen, music as music_pipe, tile as tile_pipe, vfx as vfx_pipe
from spriten.server.errors import APIError

from .helpers import PALETTE, StubEngine, make_service


def _wait(fn, pred, timeout: float = 30.0, interval: float = 0.03):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = fn()
        if pred(last):
            return last
        time.sleep(interval)
    raise AssertionError(f"condition not met in {timeout}s; last={last}")


def _pal_rgb(palette=PALETTE) -> set[tuple[int, int, int]]:
    return {tuple(int(h[i : i + 2], 16) for i in (1, 3, 5)) for h in palette}


def _new_project(svc, **overrides) -> dict:
    payload = {
        "name": "Phase3 Game",
        "artStyle": "pixel_art",
        "resolution": "64x64",
        "viewAngle": "top_down",
        "palette": list(PALETTE),
        "seed": 11,
    }
    payload.update(overrides)
    return svc.create_project(payload)


# ---------------------------------------------------------------------------
# tile pipeline (pure)
# ---------------------------------------------------------------------------
def _periodic_raw(path: Path, size: int = 512) -> Path:
    ys, xs = np.mgrid[0:size, 0:size]
    cell = size // 8
    cx = (xs % cell) - cell / 2
    cy = (ys % cell) - cell / 2
    r = np.sqrt(cx * cx + cy * cy)
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[:, :] = (64, 112, 72)
    arr[r < 22] = (92, 150, 84)
    arr[r < 12] = (140, 196, 108)
    Image.fromarray(arr, "RGB").save(path, format="PNG")
    return path


def test_tile_pipeline_seam_and_iso_projection(tmp_path):
    pal = list(PALETTE)
    periodic = _periodic_raw(tmp_path / "periodic.png")
    img, used_pal, seam = tile_pipe.make_seamless_tile(periodic, size=64)
    assert seam["ok"] is True
    assert seam["edgeDiff"] <= seam["interiorDiff"] * tile_pipe.SEAM_FACTOR
    assert img.size == (64, 64)
    arr = np.asarray(img.convert("RGB"))
    colors = {tuple(int(v) for v in px) for px in arr.reshape(-1, 3)}
    assert colors <= _pal_rgb(used_pal)

    # Non-periodic raw (sine gradient + block) still passes seam gate.
    g = np.zeros((300, 300, 3), dtype=np.uint8)
    for x in range(300):
        g[:, x] = ((x * 3) % 256, (255 - x * 2) % 256, (x * 5) % 256)
    g[90:210, 90:210] = (235, 30, 30)
    raw2 = tmp_path / "nonperiodic.png"
    Image.fromarray(g).save(raw2, format="PNG")
    img2, _pal2, seam2 = tile_pipe.make_seamless_tile(raw2, size=64, palette=pal)
    assert seam2["ok"] is True
    assert seam2["edgeDiff"] <= seam2["interiorDiff"] * tile_pipe.SEAM_FACTOR
    # Explicit palette lock.
    arr2 = np.asarray(img2.convert("RGB"))
    assert {tuple(int(v) for v in px) for px in arr2.reshape(-1, 3)} <= _pal_rgb(pal)

    # Isometric 2:1 diamond resample: exact canvas, exact diamond mask, tiles cleanly.
    iso = tile_pipe.iso_from_topdown(img, 64, used_pal)
    assert iso.size == (64, 32)
    iarr = np.asarray(iso)
    assert set(np.unique(iarr[:, :, 3]).tolist()) == {0, 255}
    mask = tile_pipe.diamond_mask(64)
    assert np.array_equal(iarr[:, :, 3] > 0, mask)
    assert int((iarr[:, :, 3] > 0).sum()) == 1024  # half of 64*32
    opaque_colors = {tuple(int(v) for v in px) for px in iarr[:, :, :3][iarr[:, :, 3] > 0]}
    assert opaque_colors <= _pal_rgb(used_pal)
    tiling = tile_pipe.verify_iso_tiling(iso, 3, 3)
    assert tiling["ok"] and tiling["overlaps"] == 0 and tiling["gaps"] == 0

    iso128 = tile_pipe.iso_from_topdown(
        tile_pipe.make_seamless_tile(periodic, size=128)[0], 128, used_pal
    )
    assert iso128.size == (128, 64)
    assert int((np.asarray(iso128)[:, :, 3] > 0).sum()) == 4096
    assert tile_pipe.verify_iso_tiling(iso128, 2, 2)["ok"]

    # Deterministic variants (palette swap + mirror) keep palette and seams.
    variants = tile_pipe.derive_variants(img.convert("RGBA"), used_pal, seed=5, count=2)
    assert len(variants) == 2
    for vimg, _label in variants:
        assert vimg.size == (64, 64)
        varr = np.asarray(vimg.convert("RGB"))
        assert {tuple(int(v) for v in px) for px in varr.reshape(-1, 3)} <= _pal_rgb(used_pal)
        assert tile_pipe.seam_metrics_rgb(varr)["ok"]


# ---------------------------------------------------------------------------
# tiles through the service
# ---------------------------------------------------------------------------
def test_generate_tile_style_locked_and_packs(tmp_path):
    cfg, db, store, svc, engine = make_service(tmp_path)
    svc.start()
    try:
        proj = _new_project(svc)
        pid = proj["id"]
        # projectId is required (style lock cannot be bypassed).
        with pytest.raises(APIError) as exc:
            svc.generate_tile({"prompt": "grass"})
        assert exc.value.code == "VALIDATION_FAILED"
        with pytest.raises(APIError) as exc:
            svc.generate_tile({"projectId": "prj_missing", "prompt": "grass"})
        assert exc.value.code == "RESOURCE_NOT_FOUND"
        with pytest.raises(APIError) as exc:
            svc.generate_tile({"projectId": pid, "prompt": "grass", "projection": "isometric", "size": "64x64"})
        assert exc.value.code == "VALIDATION_FAILED"
        with pytest.raises(APIError) as exc:
            svc.generate_tile({"projectId": pid, "prompt": "grass", "projection": "diorama"})
        assert exc.value.code == "VALIDATION_FAILED"

        # Lock the project style so the style block is injected into the tile prompt.
        batch = svc.preview_project_style(pid, {"description": "misty forest village, mossy greens", "count": 1})
        res = _wait(
            lambda: svc.get_project_style_previews(pid, batch["batchId"]),
            lambda b: b["boards"] and b["boards"][0]["status"] in ("completed", "failed"),
        )
        assert res["boards"][0]["status"] == "completed", res
        locked = svc.set_project_style(pid, {"previewId": res["boards"][0]["id"]})
        assert locked["status"] == "completed", locked
        proj_now = svc.get_project(pid)
        proj_palette = proj_now["palette"]
        assert proj_palette and len(proj_palette) >= 4

        ground = svc.generate_tile(
            {"projectId": pid, "prompt": "lush grass ground", "projection": "top_down", "size": "64x64", "packName": "meadow"}
        )
        assert ground["size"] == "64x64"
        assert ground["seamless"] is True and ground["seam"]["ok"] is True
        assert ground["seam"]["edgeDiff"] <= ground["seam"]["interiorDiff"] * tile_pipe.SEAM_FACTOR
        assert "Style lock:" in engine.requests[-1].prompt
        assert ground["meta"]["styleLocked"] is True
        assert len(ground["variants"]) == 2
        gimg = Image.open(ground["imagePath"]).convert("RGBA")
        assert gimg.size == (64, 64)
        garr = np.asarray(gimg)
        assert set(np.unique(garr[:, :, 3]).tolist()) == {255}
        assert {tuple(int(v) for v in px) for px in garr[:, :, :3].reshape(-1, 3)} <= _pal_rgb(proj_palette)
        assert tile_pipe.seam_metrics_rgb(garr[:, :, :3])["ok"] is True

        # Isometric diamond ground into the same pack.
        iso = svc.generate_tile(
            {
                "projectId": pid,
                "prompt": "mossy cobblestone ground",
                "projection": "isometric",
                "size": "64x32",
                "packName": "meadow",
                "variantCount": 1,
            }
        )
        assert iso["size"] == "64x32" and iso["packId"] == ground["packId"]
        iarr = np.asarray(Image.open(iso["imagePath"]).convert("RGBA"))
        assert iarr.shape == (32, 64, 4)
        assert np.array_equal(iarr[:, :, 3] > 0, tile_pipe.diamond_mask(64))
        assert iso["meta"]["iso"]["maskExact"] is True
        assert iso["meta"]["iso"]["opaquePixels"] == 1024
        assert tile_pipe.verify_iso_tiling(Image.open(iso["imagePath"]), 3, 2)["ok"]
        assert {tuple(int(v) for v in px) for px in iarr[:, :, :3][iarr[:, :, 3] > 0]} <= _pal_rgb(proj_palette)

        # Transparent object tile (matte cutout) in iso pack.
        obj = svc.generate_tile(
            {
                "projectId": pid,
                "prompt": "ancient pine tree",
                "projection": "isometric",
                "kind": "object",
                "size": "64x32",
                "packName": "meadow",
                "variantCount": 0,
            }
        )
        oarr = np.asarray(Image.open(obj["imagePath"]).convert("RGBA"))
        assert oarr.shape == (32, 64, 4)
        assert obj["seamless"] is False and obj["seam"]["ok"] is True
        assert set(np.unique(oarr[:, :, 3]).tolist()) <= {0, 255} and 0 in np.unique(oarr[:, :, 3])
        assert {tuple(int(v) for v in px) for px in oarr[:, :, :3][oarr[:, :, 3] > 0]} <= _pal_rgb(proj_palette)

        packs = svc.list_tile_packs(pid)
        by_id = {p["packId"]: p for p in packs["packs"]}
        assert ground["packId"] in by_id and len(by_id[ground["packId"]]["tiles"]) == 3
        builtin = [p for p in packs["packs"] if p["builtin"]]
        assert builtin and builtin[0]["packId"].startswith("builtin:")
        assert len(builtin[0]["tiles"]) == 6
        for t in builtin[0]["tiles"]:
            assert t["size"] == "64x64" and t["seam"]["ok"] is True
            with Image.open(t["imagePath"]) as im:
                assert im.size == (64, 64)
        assert svc.list_tile_packs()["count"] >= 1
    finally:
        svc.stop()


# ---------------------------------------------------------------------------
# maps
# ---------------------------------------------------------------------------
def _parse_tmx(path: Path) -> dict:
    root = ET.parse(path).getroot()
    layers = {}
    for layer in root.findall("layer"):
        data = (layer.find("data").text or "").strip()
        rows = [[int(x) for x in row.split(",")] for row in data.splitlines() if row.strip()]
        layers[layer.attrib["name"]] = rows
    objects = root.find("objectgroup")
    objs = objects.findall("object") if objects is not None else []
    tileset = root.find("tileset")
    image = tileset.find("image") if tileset is not None else None
    return {
        "width": int(root.attrib["width"]),
        "height": int(root.attrib["height"]),
        "orientation": root.attrib["orientation"],
        "tilewidth": int(root.attrib["tilewidth"]),
        "tileheight": int(root.attrib["tileheight"]),
        "layers": layers,
        "collision_objects": len(objs),
        "tileset_count": int(tileset.attrib["tilecount"]),
        "tileset_columns": int(tileset.attrib["columns"]),
        "image": image.attrib if image is not None else None,
    }


def _godot_run(project_dir: Path, script: str) -> str:
    godot_bin = shutil.which("godot") or "/opt/homebrew/bin/godot"
    if not Path(godot_bin).is_file():
        pytest.skip("godot not installed")
    (project_dir / "project.godot").write_text(
        'config_version=5\n[application]\nconfig/name="SpritenPhase3"\n', encoding="utf-8"
    )
    (project_dir / "check.gd").write_text(script, encoding="utf-8")
    imp = subprocess.run(
        [godot_bin, "--headless", "--path", str(project_dir), "--import"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert imp.returncode == 0, imp.stdout + imp.stderr
    proc = subprocess.run(
        [godot_bin, "--headless", "--path", str(project_dir), "--script", "res://check.gd"],
        capture_output=True,
        text=True,
        timeout=90,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, combined
    return combined


def test_map_compose_exports_and_roundtrip(tmp_path):
    cfg, db, store, svc, engine = make_service(tmp_path)
    svc.start()
    try:
        proj = _new_project(svc, viewAngle="isometric")
        pid = proj["id"]
        g = svc.generate_tile(
            {"projectId": pid, "prompt": "cobblestone ground", "projection": "isometric", "size": "64x32", "packName": "dungeon"}
        )
        o = svc.generate_tile(
            {
                "projectId": pid,
                "prompt": "stone pillar",
                "projection": "isometric",
                "kind": "object",
                "size": "64x32",
                "packName": "dungeon",
                "variantCount": 0,
            }
        )
        pack_id = g["packId"]

        # Bounds and validation.
        with pytest.raises(APIError) as exc:
            svc.create_map({"projectId": pid, "width": 0, "height": 4, "packId": pack_id})
        assert exc.value.code == "VALIDATION_FAILED"
        with pytest.raises(APIError) as exc:
            svc.create_map({"projectId": pid, "width": 4, "height": 65, "packId": pack_id})
        assert exc.value.code == "VALIDATION_FAILED"
        with pytest.raises(APIError) as exc:
            svc.create_map({"projectId": pid, "width": 4, "height": 4, "layout": "sideways"})
        assert exc.value.code == "VALIDATION_FAILED"

        m = svc.create_map(
            {
                "projectId": pid,
                "name": "Dungeon Grove",
                "width": 8,
                "height": 6,
                "layout": "isometric",
                "seed": 42,
                "packId": pack_id,
                "prompt": "mossy ruins",
            }
        )
        assert m["width"] == 8 and m["height"] == 6 and m["layout"] == "isometric"
        assert m["tileWidth"] == 64 and m["tileHeight"] == 32
        assert m["meta"]["method"] == "iso_scatter"
        assert m["meta"]["walkableConnected"] is True and m["meta"]["walkableCount"] > 0
        assert m["tileset"]["count"] == len(m["tileset"]["entries"]) >= 4
        for layer in ("ground", "decor", "overlay"):
            grid = m["layers"][layer]
            assert len(grid) == 6 and all(len(r) == 8 for r in grid)
            for row in grid:
                for val in row:
                    assert -1 <= val < m["tileset"]["count"]
        coll = m["layers"]["collision"]
        assert len(coll) == 6 and all(len(r) == 8 for r in coll)
        assert all(v in (0, 1) for row in coll for v in row)
        assert m["meta"]["featureCount"] > 0
        assert Path(m["preview"]["path"]).is_file()
        with Image.open(m["preview"]["path"]) as pim:
            assert pim.size == ((8 + 6) * 32 + 32, (8 + 6) * 16 + 16)
        sheet = Image.open(m["tileset"]["sheetPath"])
        assert sheet.size == (m["tileset"]["cols"] * 64, m["tileset"]["rows"] * 32)

        # Determinism: same seed + pack reproduces identical layers.
        m2 = svc.create_map(
            {"projectId": pid, "width": 8, "height": 6, "layout": "isometric", "seed": 42, "packId": pack_id}
        )
        assert m2["layers"] == m["layers"] and m2["tileset"]["entries"] == m["tileset"]["entries"]
        assert m2["id"] != m["id"]

        # Walkability connectivity independent check.
        walk = np.array([[c == 0 for c in row] for row in m["layers"]["collision"]], dtype=bool)
        total, conn = mapgen._connected(walk)
        assert conn and total == m["meta"]["walkableCount"]

        # Exports: json (round-trip), tmx (XML parses), godot (TileSet loads headless).
        ej = svc.export_map(m["id"], "json")
        jpath = next(f["path"] for f in ej["files"] if f["name"] == "map.json")
        exported = json.loads(Path(jpath).read_text())
        assert exported["width"] == 8 and exported["height"] == 6 and exported["layout"] == "isometric"
        assert exported["layers"] == m["layers"]
        assert exported["tileset"]["count"] == m["tileset"]["count"]
        assert exported["seed"] == 42 and exported["packId"] == pack_id

        etmx = svc.export_map(m["id"], "tmx")
        tmx_path = next(f["path"] for f in etmx["files"] if f["name"] == "map.tmx")
        parsed = _parse_tmx(Path(tmx_path))
        assert parsed["width"] == 8 and parsed["height"] == 6 and parsed["orientation"] == "isometric"
        assert parsed["tilewidth"] == 64 and parsed["tileheight"] == 32
        assert set(parsed["layers"]) == {"ground", "decor", "overlay"}
        assert len(parsed["layers"]["ground"]) == 6 and all(len(r) == 8 for r in parsed["layers"]["ground"])
        # gids: ground gid = index+1; empty = 0
        for gy, gx in ((0, 0), (3, 4)):
            assert parsed["layers"]["ground"][gy][gx] == m["layers"]["ground"][gy][gx] + 1
        assert parsed["collision_objects"] == int(sum(sum(r) for r in coll))
        assert parsed["tileset_count"] == m["tileset"]["count"]
        assert parsed["image"]["source"] == "tileset.png" and parsed["image"]["width"] == str(sheet.width)

        eg = svc.export_map(m["id"], "godot")
        gdir = Path(eg["directory"])
        assert (gdir / "tileset.tres").is_file() and (gdir / "tileset.png").is_file()
        assert (gdir / "map.json").is_file()
        gd_proj = tmp_path / "gd_map"
        shutil.copytree(gdir, gd_proj)
        godot_out = _godot_run(
            gd_proj,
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
            '    print("CLASS:", ts.get_class(), " SHAPE:", ts.tile_shape, " CELLS:", src.get_tiles_count(), " BAD:", bad)\n'
            '    print("OK" if bad == 0 and src.get_tiles_count() == %d else "FAIL")\n'
            "    quit(0)\n" % m["tileset"]["count"],
        )
        assert "CLASS:TileSet" in godot_out and "BAD:0" in godot_out and "OK" in godot_out, godot_out

        # update_map: name + layer edits; invalid layers rejected.
        up = svc.update_map(m["id"], {"name": "Renamed Grove"})
        assert up["name"] == "Renamed Grove" and up["layers"] == m["layers"]
        with pytest.raises(APIError) as exc:
            svc.update_map(m["id"], {"layers": {"ground": [[0]], "decor": [], "overlay": [], "collision": []}})
        assert exc.value.code == "VALIDATION_FAILED"
        bad_layers = json.loads(json.dumps(m["layers"]))
        bad_layers["ground"][0][0] = 999
        with pytest.raises(APIError) as exc:
            svc.update_map(m["id"], {"layers": bad_layers})
        assert exc.value.code == "VALIDATION_FAILED"
        layered = json.loads(json.dumps(m["layers"]))
        layered["decor"][0][0] = -1
        up2 = svc.update_map(m["id"], {"layers": layered})
        assert up2["layers"]["decor"][0][0] == -1

        # edit_map: semantic intent "clear" makes the region walkable and clears decor/overlay.
        ed = svc.edit_map(m["id"], {"instruction": "open a clearing", "x": 1, "y": 1, "width": 4, "height": 3})
        assert ed["meta"]["editCount"] == 1
        assert ed["meta"]["walkableConnected"] is True
        le = ed["meta"]["lastEdit"]
        assert le["region"] == {"x": 1, "y": 1, "width": 4, "height": 3}
        assert le["instruction"] == "open a clearing"
        assert le["intent"] == "clear" and le["method"] == "semantic:clear"
        assert "collisionCleared" in le["applied"] and "decorCleared" in le["applied"]
        for ly in range(1, 4):
            for lx in range(1, 5):
                assert ed["layers"]["collision"][ly][lx] == 0
                assert ed["layers"]["decor"][ly][lx] == -1
                assert ed["layers"]["overlay"][ly][lx] == -1
        w2 = np.array([[c == 0 for c in r] for r in ed["layers"]["collision"]], dtype=bool)
        assert mapgen._connected(w2)[1] is True

        # add_decor scatters feature tiles on walkable cells in the region.
        decor_before = sum(v >= 0 for row in ed["layers"]["decor"] for v in row)
        ed2 = svc.edit_map(m["id"], {"instruction": "add trees", "x": 0, "y": 0, "width": 8, "height": 6})
        assert ed2["meta"]["editCount"] == 2 and ed2["meta"]["walkableConnected"] is True
        le2 = ed2["meta"]["lastEdit"]
        assert le2["intent"] == "add_decor" and le2["method"] == "semantic:add_decor"
        assert le2["applied"]["featuresAdded"] >= 1
        decor_after = sum(v >= 0 for row in ed2["layers"]["decor"] for v in row)
        assert decor_after > decor_before
        assert ed2["layers"]["collision"] == ed["layers"]["collision"]

        # path carves a 1-cell corridor across the region.
        ed3 = svc.edit_map(m["id"], {"instruction": "make a path through the ruins", "x": 0, "y": 0, "width": 8, "height": 6})
        le3 = ed3["meta"]["lastEdit"]
        assert le3["intent"] == "path" and le3["applied"]["orientation"] == "horizontal"
        assert le3["applied"]["pathCells"] == 8
        mid_y = 3
        assert all(ed3["layers"]["collision"][mid_y][x] == 0 for x in range(8))
        assert ed3["meta"]["walkableConnected"] is True

        # block fills the region with collision (water/wall) while staying connected.
        ed4 = svc.edit_map(m["id"], {"instruction": "fill with water", "x": 2, "y": 2, "width": 3, "height": 2})
        le4 = ed4["meta"]["lastEdit"]
        assert le4["intent"] == "block" and le4["method"] == "semantic:block"
        assert le4["applied"]["blockedCells"] >= 1
        for ly in range(2, 4):
            for lx in range(2, 5):
                assert ed4["layers"]["collision"][ly][lx] == 1
        assert ed4["meta"]["walkableConnected"] is True

        # Unknown instruction falls back to deterministic region re-plan.
        ed5 = svc.edit_map(m["id"], {"instruction": "make it mysterious", "x": 1, "y": 1, "width": 4, "height": 3})
        le5 = ed5["meta"]["lastEdit"]
        assert le5["intent"] == "replan" and le5["method"] == "iso_scatter"
        assert ed5["meta"]["walkableConnected"] is True
        # "clear a path" phrasing maps to path.
        assert svc._edit_intent("clear a path to the shrine") == "path"
        assert svc._edit_intent("remove the trees") == "clear"

        # Top-down map from a top-down pack; default pack resolution; tiny map bounds.
        tground = svc.generate_tile(
            {"projectId": pid, "prompt": "grass", "projection": "top_down", "size": "64x64", "packName": "fields"}
        )
        svc.generate_tile(
            {"projectId": pid, "prompt": "wooden sign", "projection": "top_down", "kind": "feature", "size": "64x64", "packName": "fields", "variantCount": 0}
        )
        tm = svc.create_map(
            {"projectId": pid, "name": "Fields", "width": 12, "height": 9, "layout": "top_down", "packId": tground["packId"], "seed": 5}
        )
        assert tm["meta"]["method"] == "bsp" and tm["meta"]["walkableConnected"] is True
        assert tm["tileWidth"] == 64 and tm["tileHeight"] == 64
        assert tm["meta"]["featureCount"] > 0
        with Image.open(tm["preview"]["path"]) as pim:
            assert pim.size == (12 * 64, 9 * 64)
        tiny = svc.create_map({"projectId": pid, "width": 1, "height": 1, "layout": "top_down", "packId": tground["packId"]})
        assert tiny["meta"]["walkableConnected"] is True and tiny["meta"]["walkableCount"] == 1
        # Default pack pick without packId (project has multiple packs; newest compatible chosen).
        auto = svc.create_map({"projectId": pid, "width": 5, "height": 5, "layout": "top_down", "seed": 3})
        assert auto["packId"] in {tground["packId"], f"builtin:{pid}:materials"}
        assert svc.list_maps(pid)["count"] >= 4
        assert svc.get_map(tm["id"])["id"] == tm["id"]

        # delete_map removes row and files.
        map_dir = Path(m["preview"]["path"]).parent
        deleted = svc.delete_map(m["id"])
        assert deleted["deleted"] is True and not map_dir.exists()
        with pytest.raises(APIError) as exc:
            svc.get_map(m["id"])
        assert exc.value.code == "RESOURCE_NOT_FOUND"
        with pytest.raises(APIError) as exc:
            svc.export_map(tm["id"], "yaml")
        assert exc.value.code == "VALIDATION_FAILED"
    finally:
        svc.stop()


# ---------------------------------------------------------------------------
# VFX
# ---------------------------------------------------------------------------
def test_vfx_render_and_webm_alpha(tmp_path):
    # Catalogue shape.
    presets = vfx_pipe.PRESETS
    assert len(presets) == 43
    families = {p["family"] for p in presets.values()}
    assert {"flame", "particles", "puff", "rune", "burst", "ring", "splash", "streak"} <= families
    for name in ("flame", "ember", "smoke", "spark", "leaf", "rune", "dust", "splash", "explosion", "portal"):
        assert name in presets

    # Deterministic periodic frames, transparent background.
    a = vfx_pipe.render_frames("rune", size=64, frame_count=8, fps=12, seed=5)
    b = vfx_pipe.render_frames("rune", size=64, frame_count=8, fps=12, seed=5)
    assert len(a["frames"]) == 8
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a["frames"], b["frames"]))
    c = vfx_pipe.render_frames("rune", size=64, frame_count=8, fps=12, seed=6)
    assert any(not np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a["frames"], c["frames"]))
    m = vfx_pipe.smoke_metrics(a["frames"])
    assert m["ok"] and m["alphaPresent"] and m["hasTransparency"]
    # Loop continuity: wrap diff is comparable to a typical step diff.
    assert m["wrapDiff"] <= max(m["meanFrameDiff"] * 2.5, 0.02)

    cfg, db, store, svc, engine = make_service(tmp_path)
    svc.start()
    try:
        proj = _new_project(svc)
        pid = proj["id"]
        assert svc.list_vfx_presets()["count"] == 43
        cap = svc.get_vfx_capabilities()
        assert cap["aiVfx"] is False and cap["loopSupported"] and cap["alphaSupported"]
        with pytest.raises(APIError) as exc:
            svc.create_vfx({"preset": "not_a_preset"})
        assert exc.value.code == "VALIDATION_FAILED"
        with pytest.raises(APIError) as exc:
            svc.create_vfx({"preset": "flame", "size": 8})
        assert exc.value.code == "VALIDATION_FAILED"

        v = svc.create_vfx({"preset": "flame", "projectId": pid, "size": 64, "frameCount": 8, "fps": 8, "loop": True})
        assert v["preset"] == "flame" and v["family"] == "flame" and v["loop"] is True
        assert v["size"] == 64 and v["frameCount"] == 8 and len(v["frames"]) == 8
        for fr in v["frames"]:
            assert Path(fr["path"]).is_file()
        sheet_path = Path(v["sheet"]["path"])
        assert sheet_path.is_file()
        with Image.open(sheet_path) as sim:
            assert sim.size == (64 * 8, 64)
            sarr = np.asarray(sim.convert("RGBA"))
        assert int((sarr[:, :, 3] > 0).sum()) > 0 and int((sarr[:, :, 3] == 0).sum()) > 0
        assert v["meta"]["styleLocked"] is True  # project palette mapped preset colors

        # WebM: VP9 with alpha_mode=1 tag and decodable transparency.
        webm_path = Path(v["webm"]["path"])
        assert webm_path.is_file() and v["webm"]["hasAlpha"] is True
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(webm_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        st = json.loads(probe.stdout)["streams"][0]
        assert st["codec_name"] == "vp9"
        assert str((st.get("tags") or {}).get("alpha_mode", (st.get("tags") or {}).get("ALPHA_MODE"))) == "1"
        dec_dir = tmp_path / "webm_dec"
        dec_dir.mkdir()
        dec = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-c:v", "libvpx-vp9", "-i", str(webm_path), "-pix_fmt", "rgba", str(dec_dir / "f-%03d.png")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert dec.returncode == 0, dec.stderr
        dec_frames = sorted(dec_dir.glob("f-*.png"))
        assert len(dec_frames) == 8
        darr = np.asarray(Image.open(dec_frames[0]).convert("RGBA"))
        assert int(darr[:, :, 3].min()) == 0 and int(darr[:, :, 3].max()) > 20
        assert int((darr[:, :, 3] < 10).sum()) > 0
        assert int((darr[:, :, 3] > 30).sum()) > 0

        # ZIP package layout.
        with zipfile.ZipFile(v["zip"]["path"]) as zf:
            names = set(zf.namelist())
        assert {"effect.json", "README.md", "sheet.png", "preview.webm", "frames/frame-001.png", "frames/frame-008.png",
                "godot/effect_sheet.png", "godot/effect_frames.tres", "godot/effect_billboard.tscn"} <= names

        # Godot SpriteFrames + billboard scene load headless.
        gdir = Path(v["frames"][0]["path"]).parent.parent / "godot"
        gproj = tmp_path / "gd_vfx"
        shutil.copytree(gdir, gproj / "godot")
        godot_out = _godot_run(
            gproj,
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
        assert "SF:SpriteFrames" in godot_out and "FRAMES:8" in godot_out
        assert "NODE:AnimatedSprite3D" in godot_out and "BILLBOARD:1" in godot_out and "OK" in godot_out

        got = svc.get_vfx(v["id"])
        assert got["id"] == v["id"] and got["sheet"]["url"].endswith("/sheet.png")
        assert svc.list_vfx(pid)["count"] == 1
        with pytest.raises(APIError) as exc:
            svc.get_vfx("vfx_missing")
        assert exc.value.code == "RESOURCE_NOT_FOUND"
    finally:
        svc.stop()


# ---------------------------------------------------------------------------
# music
# ---------------------------------------------------------------------------
def test_music_synth_loop_and_exports(tmp_path):
    bpm, bars = 100.0, 16
    reqs = music_pipe.loop_requirements(bpm, bars)
    target = reqs["targetSamples"]
    assert target == int(round(16 * 4 * 60 / 100 * 48000)) == 1843200
    gen_s = (reqs["requiredSamples"] + 48000) / 48000
    from spriten.engines.music import ProceduralMusicEngine, MusicRequest

    eng = ProceduralMusicEngine()
    raw = eng.generate(
        MusicRequest(
            prompt="upbeat medieval village music, acoustic guitar and flute",
            out_path=tmp_path / "raw.wav",
            duration_s=gen_s,
            bpm=bpm,
            key="C major",
            loop=True,
            bars=bars,
            seed=7,
        )
    )
    assert raw.engine == "procedural-synth" and raw.model is None
    assert raw.meta["aceStepAvailable"] is False
    audio, sr = music_pipe.load_audio(raw.path)
    assert sr == 48000 and audio.shape[1] == 2 and len(audio) >= reqs["requiredSamples"]
    # Deterministic synthesis.
    raw2 = eng.generate(
        MusicRequest(
            prompt="upbeat medieval village music, acoustic guitar and flute",
            out_path=tmp_path / "raw2.wav",
            duration_s=gen_s,
            bpm=bpm,
            key="C major",
            loop=True,
            bars=bars,
            seed=7,
        )
    )
    a2, _ = music_pipe.load_audio(raw2.path)
    assert np.array_equal(audio[: reqs["requiredSamples"]], a2[: reqs["requiredSamples"]])
    raw3 = eng.generate(
        MusicRequest(
            prompt="upbeat medieval village music, acoustic guitar and flute",
            out_path=tmp_path / "raw3.wav",
            duration_s=gen_s,
            bpm=bpm,
            key="C major",
            loop=True,
            bars=bars,
            seed=8,
        )
    )
    a3, _ = music_pipe.load_audio(raw3.path)
    assert not np.array_equal(audio[:1000], a3[:1000])

    loop, seam = music_pipe.make_loop(audio, sr, bpm, bars)
    assert loop.shape == (target, 2)
    assert len(loop) == int(round(bars * music_pipe.bar_duration_s(bpm) * sr))
    # Gate: 16-bar loop seam diff below the click threshold.
    assert seam["ok"] is True
    assert seam["seamDiff"] <= seam["clickThreshold"]
    assert seam["bars"] == 16 and seam["bpm"] == 100.0
    assert seam["fadeSamples"] == int(round(0.5 * 2.4 * 48000))
    assert float(np.max(np.abs(loop))) <= 1.0
    # Loop seam continuity: junction sample step is of the same order as normal steps.
    adj = float(np.abs(np.diff(loop, axis=0)).mean())
    junction = float(np.abs(loop[0] - loop[-1]).mean())
    assert junction <= seam["clickThreshold"]
    # A deliberately broken seam (hard sign flip at wrap) is detected as a click.
    broken = loop.copy()
    broken[0] = np.where(broken[-1] <= 0, 1.0, -1.0)
    assert music_pipe.loop_seam_metrics(broken, sr)["ok"] is False

    formats = music_pipe.write_formats(loop, sr, tmp_path / "out")
    for fmt, path in formats.items():
        info = sf.info(str(path))
        assert info.samplerate == 48000 and info.channels == 2, (fmt, info)
        assert abs(info.frames - target) <= 64, (fmt, info.frames)
        assert path.stat().st_size > 1000
    assert sf.info(str(formats["flac"])).format == "FLAC"
    assert sf.info(str(formats["ogg"])).format == "OGG"
    # FLAC is lossless: exact sample match with the loop.
    back, _ = music_pipe.load_audio(formats["flac"])
    assert back.shape == loop.shape
    assert np.allclose(back, loop, atol=1e-6)


def test_music_service_async_download_and_validation(tmp_path):
    cfg, db, store, svc, engine = make_service(tmp_path)
    svc.start()
    try:
        proj = _new_project(svc)
        pid = proj["id"]
        # Validation.
        with pytest.raises(APIError) as exc:
            svc.generate_music({"projectId": "prj_missing", "prompt": "theme"})
        assert exc.value.code == "RESOURCE_NOT_FOUND"
        for bad in ({"bpm": 500}, {"bpm": True}, {"bars": 99}, {"webhookUrl": "ftp://x"}, {"durationSeconds": 500}):
            body = {"projectId": pid, "prompt": "theme", **bad}
            if "bars" in bad:
                body["loop"] = True
            with pytest.raises(APIError) as exc:
                svc.generate_music(body)
            assert exc.value.code == "VALIDATION_FAILED", bad
        with pytest.raises(APIError) as exc:
            svc.get_music("mus_missing")
        assert exc.value.code == "RESOURCE_NOT_FOUND"

        # Loop: 16 bars @ 100 bpm = 38.4 s (async job).
        rid = str(uuid.uuid4())
        created = svc.generate_music(
            {
                "projectId": pid,
                "prompt": "upbeat medieval village music, acoustic guitar and flute",
                "loop": True,
                "bars": 16,
                "bpm": 100,
                "key": "C major",
                "seed": 3,
                "requestId": rid,
            }
        )
        assert created["status"] == "queued" and created["musicId"].startswith("mus_")
        replay = svc.generate_music(
            {
                "projectId": pid,
                "prompt": "different prompt ignored on replay",
                "loop": True,
                "bars": 16,
                "bpm": 100,
                "requestId": rid,
            }
        )
        assert replay["idempotentReplay"] is True and replay["musicId"] == created["musicId"]

        got = _wait(
            lambda: svc.get_music(created["musicId"]),
            lambda m: m["status"] in ("succeeded", "failed"),
            timeout=40,
        )
        assert got["status"] == "succeeded", got
        assert got["engine"] == "procedural-synth" and got["model"] is None
        assert got["meta"]["aceStepAvailable"] is False
        assert got["loop"] is True and got["bars"] == 16 and got["bpm"] == 100.0
        assert abs(got["durationSeconds"] - 38.4) < 1e-3
        seam = got["loopSeam"]
        assert seam["ok"] is True and seam["seamDiff"] <= seam["clickThreshold"]
        enc = got["encodedLoopSeam"]
        assert enc["ok"] is True
        for fmt in ("wav", "flac", "ogg"):
            assert enc[fmt]["ok"] is True and enc[fmt]["seamDiff"] <= enc[fmt]["clickThreshold"]
        assert enc["wav"]["seamDiff"] == 0.0
        for fmt in ("wav", "flac", "ogg"):
            f = got["formats"][fmt]
            assert Path(f["path"]).is_file() and f["sizeBytes"] > 1000
        wav_info = sf.info(got["formats"]["wav"]["path"])
        assert wav_info.samplerate == 48000 and wav_info.channels == 2
        assert abs(wav_info.frames - 16 * 4 * 60 / 100 * 48000) <= 1
        dl = svc.download_music(created["musicId"], "flac")
        assert dl["format"] == "flac" and dl["contentType"] == "audio/flac"
        assert Path(dl["path"]).is_file() and dl["sizeBytes"] == got["formats"]["flac"]["sizeBytes"]
        assert dl["loop"] is True and dl["loopSeam"]["ok"] is True
        with pytest.raises(APIError) as exc:
            svc.download_music(created["musicId"], "mp3")
        assert exc.value.code == "VALIDATION_FAILED"

        listed = svc.list_music(pid)
        assert listed["count"] == 1 and listed["music"][0]["musicId"] == created["musicId"]
        assert svc.list_music()["count"] == 1

        # Non-loop short track.
        short = svc.generate_music({"projectId": pid, "prompt": "calm cave ambience", "durationSeconds": 2.5, "bpm": 90})
        short_done = _wait(
            lambda: svc.get_music(short["musicId"]),
            lambda m: m["status"] in ("succeeded", "failed"),
            timeout=20,
        )
        assert short_done["status"] == "succeeded"
        assert short_done["loop"] is False and abs(short_done["durationSeconds"] - 2.5) < 1e-3
        assert short_done["loopSeam"] is None and short_done["encodedLoopSeam"] is None

        # Failure path: worker records failed job + error, webhook payload fire.
        import spriten.server.music_api as music_api_mod

        orig = music_api_mod.ProceduralMusicEngine.generate

        def boom(self, req):
            raise RuntimeError("synthetic music failure")

        music_api_mod.ProceduralMusicEngine.generate = boom  # type: ignore[method-assign]
        try:
            fail = svc.generate_music(
                {"projectId": pid, "prompt": "will fail", "loop": True, "bars": 4, "webhookUrl": "http://127.0.0.1:9/hook"}
            )
            failed = _wait(
                lambda: svc.get_music(fail["musicId"]),
                lambda m: m["status"] in ("succeeded", "failed"),
                timeout=20,
            )
            assert failed["status"] == "failed"
            assert failed["error"]["code"] == "ENGINE_ERROR"
            with pytest.raises(APIError) as exc:
                svc.download_music(fail["musicId"])
            assert exc.value.code == "RESOURCE_NOT_FOUND" and exc.value.status_code == 409
        finally:
            music_api_mod.ProceduralMusicEngine.generate = orig  # type: ignore[method-assign]
    finally:
        svc.stop()


# ---------------------------------------------------------------------------
# HTTP routes
# ---------------------------------------------------------------------------
def test_http_phase3_routes(tmp_path):
    from fastapi.testclient import TestClient

    from spriten.server.app import create_app
    from .helpers import make_config

    cfg = make_config(tmp_path)
    app = create_app(cfg, engines={"codex-cli": StubEngine()})
    with TestClient(app) as client:
        pid = client.post(
            "/v1/projects",
            json={"name": "HTTP P3", "resolution": "64x64", "viewAngle": "top_down", "palette": PALETTE},
        ).json()["id"]
        r = client.post(
            "/v1/tile-packs/generate",
            json={"projectId": pid, "prompt": "grass ground", "size": "64x64", "packName": "http-pack"},
        )
        assert r.status_code == 200, r.text
        tile = r.json()
        assert tile["size"] == "64x64" and tile["seam"]["ok"] is True
        packs = client.get(f"/v1/tile-packs?projectId={pid}")
        assert packs.status_code == 200 and packs.json()["count"] == 1
        rel_file = Path(tile["imagePath"]).relative_to(cfg.data_dir).as_posix()
        fresp = client.get("/files/" + rel_file)
        assert fresp.status_code == 200 and fresp.content[:8] == b"\x89PNG\r\n\x1a\n"

        m = client.post(
            "/v1/maps",
            json={"projectId": pid, "name": "HTTP map", "width": 6, "height": 5, "layout": "top_down", "seed": 9, "packId": tile["packId"]},
        )
        assert m.status_code == 201, m.text
        map_id = m.json()["mapId"]
        assert client.get(f"/v1/maps/{map_id}").status_code == 200
        assert client.get(f"/v1/maps").json()["count"] == 1
        up = client.patch(f"/v1/maps/{map_id}", json={"name": "HTTP map 2"})
        assert up.status_code == 200 and up.json()["name"] == "HTTP map 2"
        ed = client.post(f"/v1/maps/{map_id}/ai-edit", json={"instruction": "open a clearing", "x": 1, "y": 1, "width": 3, "height": 3})
        assert ed.status_code == 200 and ed.json()["meta"]["editCount"] == 1
        assert ed.json()["meta"]["lastEdit"]["intent"] == "clear"
        assert all(ed.json()["layers"]["collision"][y][x] == 0 for y in range(1, 4) for x in range(1, 4))
        for fmt, fname in (("json", "map.json"), ("tmx", "map.tmx"), ("godot", "tileset.tres")):
            ex = client.get(f"/v1/maps/{map_id}/export/{fmt}")
            assert ex.status_code == 200, ex.text
            assert any(f["name"] == fname for f in ex.json()["files"])
        assert client.post("/v1/maps", json={"projectId": pid, "width": 0, "height": 4}).status_code == 400
        assert client.delete(f"/v1/maps/{map_id}").json()["deleted"] is True
        assert client.get(f"/v1/maps/{map_id}").status_code == 404

        pres = client.get("/v1/vfx/presets")
        assert pres.status_code == 200 and pres.json()["count"] == 43
        assert client.get("/v1/vfx/capabilities").json()["aiVfx"] is False
        v = client.post("/v1/vfx", json={"preset": "rune", "projectId": pid, "size": 48, "frameCount": 6, "fps": 12})
        assert v.status_code == 200, v.text
        vid = v.json()["vfxId"]
        assert client.get(f"/v1/vfx/{vid}").status_code == 200 and client.get("/v1/vfx").json()["count"] == 1
        assert client.post("/v1/vfx", json={"preset": "nope"}).status_code == 400

        mus = client.post(
            "/v1/music",
            json={"projectId": pid, "prompt": "gentle town theme", "loop": True, "bars": 2, "bpm": 120},
        )
        assert mus.status_code == 202, mus.text
        mid = mus.json()["musicId"]
        deadline = time.time() + 30
        mobj = {}
        while time.time() < deadline:
            mobj = client.get(f"/v1/music/{mid}").json()
            if mobj.get("status") in ("succeeded", "failed"):
                break
            time.sleep(0.03)
        assert mobj.get("status") == "succeeded", mobj
        assert mobj["loopSeam"]["ok"] is True
        assert client.get(f"/v1/music?projectId={pid}").json()["count"] == 1
        dl = client.get(f"/v1/music/{mid}/download?format=flac")
        assert dl.status_code == 200 and dl.headers["content-type"].startswith("audio/flac")
        assert len(dl.content) > 1000
        assert client.get(f"/v1/music/{mid}/download?format=mp3").status_code == 400
        assert client.post("/v1/music", json={"projectId": pid, "prompt": "x", "bpm": 999}).status_code == 400
