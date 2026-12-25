from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from spriten.pipeline.animation import frame_diff
from spriten.pipeline.matte import remove_background
from spriten.pipeline.slicer import grid_shape, slice_pack
from spriten.pipeline.style_bible import MATERIAL_NAMES, make_material_swatch
from spriten.server.errors import APIError

from .helpers import PALETTE, StubEngine, make_service


def _wait(fn, pred, timeout: float = 20.0, interval: float = 0.02):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = fn()
        if pred(last):
            return last
        time.sleep(interval)
    raise AssertionError(f"condition not met in {timeout}s; last={last}")


def _new_project(svc, **overrides) -> dict:
    payload = {
        "name": "Phase2 Game",
        "artStyle": "pixel_art",
        "resolution": "64x64",
        "viewAngle": "side_scroll",
        "palette": list(PALETTE),
    }
    payload.update(overrides)
    return svc.create_project(payload)


def _pal_rgb(palette=PALETTE) -> set[tuple[int, int, int]]:
    return {tuple(int(h[i : i + 2], 16) for i in (1, 3, 5)) for h in palette}


def _assert_sprite_png(path: Path, size: tuple[int, int], palette_rgb: set) -> None:
    with Image.open(path) as im:
        assert im.size == size
        arr = np.array(im.convert("RGBA"))
    alphas = set(np.unique(arr[:, :, 3]).tolist())
    assert alphas <= {0, 255} and 0 in alphas
    opaque = arr[:, :, 3] > 0
    colors = {tuple(int(v) for v in px) for px in arr[:, :, :3][opaque]}
    assert colors <= palette_rgb, colors - palette_rgb
    ys, xs = np.nonzero(opaque)
    assert int(ys.max()) == size[1] - 1
    center = (int(xs.min()) + int(xs.max()) + 1) // 2
    assert abs(center - size[0] // 2) <= 1


def _make_sprite(svc, project_id: str):
    created = svc.generate_sprite({"projectId": project_id, "prompt": "knight with a sword"})
    gen = _wait(
        lambda: svc.get_generation(created["generationId"]),
        lambda g: g["status"] in ("succeeded", "failed"),
    )
    assert gen["status"] == "succeeded", gen
    return gen["spriteId"], gen


# ---------------------------------------------------------------------------
# style previews + style lock
# ---------------------------------------------------------------------------
def test_style_preview_and_lock_flow(tmp_path):
    _cfg, _db, store, svc, _engine = make_service(tmp_path)
    proj = svc.create_project(
        {
            "name": "Style Game",
            "artStyle": "pixel_art",
            "resolution": "64x64",
            "viewAngle": "side_scroll",
        }
    )
    pid = proj["id"]
    assert svc.get_project_style(pid)["status"] == "none"

    req_id = str(uuid.uuid4())
    batch = svc.preview_project_style(
        pid,
        {
            "description": "misty forest ruins with stone arches",
            "count": 2,
            "requestId": req_id,
        },
    )
    assert batch["batchId"].startswith("spb_") and batch["count"] == 2
    replay = svc.preview_project_style(
        pid,
        {
            "description": "misty forest ruins with stone arches",
            "count": 2,
            "requestId": req_id,
        },
    )
    assert replay["batchId"] == batch["batchId"]
    assert replay.get("idempotentReplay") is True

    res = _wait(
        lambda: svc.get_project_style_previews(pid, batch["batchId"]),
        lambda r: len(r["boards"]) == 2
        and all(bd["status"] in ("completed", "failed") for bd in r["boards"]),
    )
    boards = res["boards"]
    assert all(bd["status"] == "completed" for bd in boards), boards
    for bd in boards:
        p = Path(bd["imagePath"])
        assert p.is_file()
        with Image.open(p) as im:
            assert im.size == (1024, 576)
        assert isinstance(bd["palette"], list) and 1 <= len(bd["palette"]) <= 16
        assert all(c.startswith("#") and len(c) == 7 for c in bd["palette"])
        assert bd["summary"]
    board0 = boards[0]

    with pytest.raises(APIError) as exc:
        svc.set_project_style(pid, {})
    assert exc.value.code == "VALIDATION_FAILED"
    with pytest.raises(APIError) as exc:
        svc.set_project_style(pid, {"previewId": board0["id"], "description": "both"})
    assert exc.value.code == "VALIDATION_FAILED"

    set_req = str(uuid.uuid4())
    style = svc.set_project_style(pid, {"previewId": board0["id"], "requestId": set_req})
    assert style["status"] == "completed" and style["source"] == "preview"
    bible = style["styleBible"]
    assert bible["outline"]["width"] >= 1 and bible["promptBlock"] and bible["negativeBlock"]
    palette = style["palette"]
    assert 1 <= len(palette) <= 16 and bible["maxColors"] == len(palette)
    assert Path(style["reference"]["path"]).is_file()
    mats = style["materials"]
    assert [m["name"] for m in mats] == list(MATERIAL_NAMES)
    pal_rgb = _pal_rgb(palette)
    for m in mats:
        mp = Path(m["path"])
        assert mp.is_file()
        with Image.open(mp) as im:
            assert im.size == (256, 256)
            arr = np.asarray(im.convert("RGB"))
        assert {tuple(int(v) for v in px) for px in arr.reshape(-1, 3)} <= pal_rgb
    # style palette persisted to the project
    assert svc.get_project(pid)["palette"] == palette
    replay_style = svc.set_project_style(pid, {"previewId": board0["id"], "requestId": set_req})
    assert replay_style.get("idempotentReplay") is True
    assert svc.get_project_style(pid)["source"] == "preview"

    # refine creates a single-board batch referencing the parent
    ref = svc.preview_project_style(
        pid,
        {"refineFromPreviewId": board0["id"], "instruction": "warmer sunset light"},
    )
    assert ref["count"] == 1 and ref["parentPreviewId"] == board0["id"]
    res2 = _wait(
        lambda: svc.get_project_style_previews(pid, ref["batchId"]),
        lambda r: len(r["boards"]) == 1 and r["boards"][0]["status"] in ("completed", "failed"),
    )
    assert res2["boards"][0]["status"] == "completed"
    assert res2["boards"][0]["parentPreviewId"] == board0["id"]


def test_style_set_from_description_sprite_reference(tmp_path):
    _cfg, _db, _store, svc, _engine = make_service(tmp_path)
    svc.start()
    try:
        proj = _new_project(svc)
        pid = proj["id"]

        # description source draws a board and extracts palette from project palette (given here)
        req = str(uuid.uuid4())
        st = svc.set_project_style(pid, {"description": "neon cyberpunk alley at night", "requestId": req})
        assert st["status"] == "completed" and st["source"] == "description"
        assert st["palette"] == PALETTE
        assert Path(st["reference"]["path"]).is_file()

        # sprite source
        sprite_id, _gen = _make_sprite(svc, pid)
        st2 = svc.set_project_style(pid, {"spriteId": sprite_id})
        assert st2["source"] == "sprite" and st2["status"] == "completed"

        # local reference path source
        ref_path = _gen["variants"][0]["path"]
        st3 = svc.set_project_style(pid, {"referenceImageUrl": ref_path})
        assert st3["source"] == "reference" and st3["status"] == "completed"

        with pytest.raises(APIError) as exc:
            svc.set_project_style(pid, {"spriteId": "spr_missing"})
        assert exc.value.code == "RESOURCE_NOT_FOUND"
        with pytest.raises(APIError) as exc:
            svc.preview_project_style(pid, {"description": "ab"})
        assert exc.value.code == "VALIDATION_FAILED"
    finally:
        svc.stop()


def test_style_preview_in_progress_cap(tmp_path):
    gate = threading.Event()
    engine = StubEngine(gate=gate)
    _cfg, _db, _store, svc, _engine = make_service(tmp_path, engine)
    proj = _new_project(svc)
    pid = proj["id"]
    try:
        b1 = svc.preview_project_style(pid, {"description": "first style board", "count": 1})
        b2 = svc.preview_project_style(pid, {"description": "second style board", "count": 1})
        _wait(
            lambda: svc.get_project_style_previews(pid),
            lambda r: r["inProgressBatches"] >= 2,
        )
        with pytest.raises(APIError) as exc:
            svc.preview_project_style(pid, {"description": "third style board", "count": 1})
        assert exc.value.code == "ACTIVE_GENERATION_LIMIT"
        gate.set()
        for bid in (b1["batchId"], b2["batchId"]):
            _wait(
                lambda bid=bid: svc.get_project_style_previews(pid, bid),
                lambda r: r["boards"] and r["boards"][0]["status"] in ("completed", "failed"),
            )
    finally:
        gate.set()


# ---------------------------------------------------------------------------
# packs
# ---------------------------------------------------------------------------
def test_pack_generation_six_items(tmp_path):
    _cfg, _db, store, svc, _engine = make_service(tmp_path)
    svc.start()
    try:
        proj = _new_project(svc)
        created = svc.generate_sprite(
            {
                "projectId": proj["id"],
                "prompt": "forest treasure items",
                "packItems": 6,
                "packType": "items",
            }
        )
        gen = _wait(
            lambda: svc.get_generation(created["generationId"]),
            lambda g: g["status"] in ("succeeded", "failed"),
        )
        assert gen["status"] == "succeeded", gen
        assert len(gen["variants"]) == 6
        pal_rgb = _pal_rgb()
        for var in gen["variants"]:
            _assert_sprite_png(Path(var["path"]), (64, 64), pal_rgb)
            assert var["selected"] is (var["index"] == 1)
        meta = json.loads((store.sprite_dir(proj["id"], gen["spriteId"]) / "meta.json").read_text())
        pack = meta["pack"]
        assert pack["items"] == 6 and pack["grid"] == {"rows": 2, "cols": 3}
        assert pack["finalDefects"] == []
        assert len(pack["itemMeta"]) == 6
        assert pack["itemMeta"][0]["label"] == "items item 1"
        assert Path(store.abs(pack["sheetPath"])).is_file()
        sprite = svc.get_sprite(gen["spriteId"])
        assert len(sprite["variants"]) == 6
    finally:
        svc.stop()


class MissingItemsEngine(StubEngine):
    """Draws only 4 of 6 pack cells so 2 cells must be regenerated singly."""

    def _generate_pack(self, req, meta) -> "RawImage":  # noqa: F821
        m = dict(meta)
        m["packItems"] = 4
        return super()._generate_pack(req, m)


def test_pack_damaged_cells_regenerated_singly(tmp_path):
    engine = MissingItemsEngine()
    _cfg, _db, store, svc, _engine = make_service(tmp_path, engine)
    svc.start()
    try:
        proj = _new_project(svc)
        created = svc.generate_sprite(
            {
                "projectId": proj["id"],
                "prompt": "forest treasure items",
                "packItems": 6,
                "packType": "items",
            }
        )
        gen = _wait(
            lambda: svc.get_generation(created["generationId"]),
            lambda g: g["status"] in ("succeeded", "failed"),
        )
        assert gen["status"] == "succeeded", gen
        assert len(gen["variants"]) == 6
        pal_rgb = _pal_rgb()
        for var in gen["variants"]:
            _assert_sprite_png(Path(var["path"]), (64, 64), pal_rgb)
        meta = json.loads((store.sprite_dir(proj["id"], gen["spriteId"]) / "meta.json").read_text())
        item_meta = meta["pack"]["itemMeta"]
        assert meta["pack"]["finalDefects"] == []
        regenerated = [it for it in item_meta if it["regenerated"]]
        assert len(regenerated) >= 2
        assert engine.calls > 1  # sheet + single regenerations
    finally:
        svc.stop()


# ---------------------------------------------------------------------------
# animations + processing + export
# ---------------------------------------------------------------------------
def test_animation_flow_process_and_export(tmp_path):
    _cfg, _db, store, svc, _engine = make_service(tmp_path)
    svc.start()
    try:
        proj = _new_project(svc)
        pid = proj["id"]
        sprite_id, _sprite_gen = _make_sprite(svc, pid)

        # invalid params
        with pytest.raises(APIError) as exc:
            svc.generate_animation(sprite_id, {"type": "walk", "idlePreset": "breath"})
        assert exc.value.code == "VALIDATION_FAILED"
        with pytest.raises(APIError) as exc:
            svc.generate_animation(sprite_id, {"type": "walk", "quality": "premium"})
        assert exc.value.code == "FEATURE_DISABLED"

        req_id = str(uuid.uuid4())
        created = svc.generate_animation(
            sprite_id,
            {
                "type": "walk",
                "archetype": "humanoid_biped",
                "direction": "right",
                "frameCount": 6,
                "fps": 8,
                "requestId": req_id,
            },
        )
        assert created["status"] == "queued" and created["animationId"].startswith("anm_")
        replay = svc.generate_animation(
            sprite_id,
            {
                "type": "walk",
                "archetype": "humanoid_biped",
                "direction": "right",
                "frameCount": 6,
                "fps": 8,
                "requestId": req_id,
            },
        )
        assert replay["animationId"] == created["animationId"]
        assert replay.get("idempotentReplay") is True

        anim = _wait(
            lambda: svc.get_animation(created["animationId"]),
            lambda a: a["status"] in ("succeeded", "failed"),
            timeout=30,
        )
        assert anim["status"] == "succeeded", anim
        assert anim["frameCount"] == 6 and anim["fps"] == 8
        assert len(anim["frames"]) == 6
        pal_rgb = _pal_rgb()
        for fr in anim["frames"]:
            _assert_sprite_png(Path(fr["path"]), (64, 64), pal_rgb)
            assert fr["anchor"]["y"] == 64
            assert abs(fr["anchor"]["x"] - 32) <= 1
        av = anim["anchorVariance"]
        assert av["x"] <= 1 and av["y"] <= 1, av
        diffs = anim["frameDiffs"]
        assert len(diffs) == 5 and all(d > 0 for d in diffs), diffs
        loop = anim["loopContinuity"]
        assert loop["cyclic"] is True and loop["ok"] is True and loop["wrapDiff"] > 0, loop
        with Image.open(anim["sheet"]["path"]) as sh:
            assert sh.size == (6 * 64, 64)
        atlas = json.loads(Path(anim["atlas"]["path"]).read_text())
        assert len(atlas["frames"]) == 6
        assert [f["frame"]["x"] for f in atlas["frames"]] == [0, 64, 128, 192, 256, 320]
        assert Path(anim["gif"]["path"]).is_file()

        listed = svc.list_sprite_animations(sprite_id)["animations"]
        assert len(listed) == 1 and listed[0]["isLatest"] is True

        # second animation of the same type/direction -> newest is latest
        second = svc.generate_animation(
            sprite_id,
            {"type": "walk", "direction": "right", "frameCount": 4, "fps": 8},
        )
        anim2 = _wait(
            lambda: svc.get_animation(second["animationId"]),
            lambda a: a["status"] in ("succeeded", "failed"),
            timeout=30,
        )
        assert anim2["status"] == "succeeded"
        listed = svc.list_sprite_animations(sprite_id)["animations"]
        latest = [a for a in listed if a["type"] == "walk" and a["direction"] == "right" and a["isLatest"]]
        assert len(latest) == 1 and latest[0]["id"] == second["animationId"]

        # non-destructive post-processing
        anim_id = created["animationId"]
        orig_sheet = Path(anim["sheet"]["path"]).read_bytes()
        tight = svc.process_animation(anim_id, {"mode": "tight"})
        assert tight["changed"] is True
        tight_bytes_1 = Path(tight["sheet"]["path"]).read_bytes()
        assert tight_bytes_1 != orig_sheet
        tight2 = svc.process_animation(anim_id, {"mode": "tight"})
        assert Path(tight2["sheet"]["path"]).read_bytes() == tight_bytes_1
        stab1 = svc.process_animation(anim_id, {"mode": "stabilize"})
        stab_bytes_1 = Path(stab1["sheet"]["path"]).read_bytes()
        stab2 = svc.process_animation(anim_id, {"mode": "stabilize"})
        assert Path(stab2["sheet"]["path"]).read_bytes() == stab_bytes_1
        assert Path(anim["sheet"]["path"]).read_bytes() == orig_sheet  # original untouched

        # godot export (explicitly the 6-frame animation)
        godot = svc.export_character_package(
            sprite_id, {"engine": "godot", "animations": [created["animationId"]]}
        )
        gz = Path(godot["path"])
        assert gz.is_file()
        with zipfile.ZipFile(gz) as zf:
            names = set(zf.namelist())
            assert {"README.md", "manifest.json", "sprite/selected.png", "godot/spriteframes.tres",
                    "godot/animations/default.png", "godot/animations/walk_right.png",
                    "animations/walk_right/sheet.png", "atlas/character.png", "atlas/character.json"} <= names
            tres = zf.read("godot/spriteframes.tres").decode()
            assert '[gd_resource type="SpriteFrames"' in tres
            assert '&"default"' in tres and '&"walk_right"' in tres
            manifest = json.loads(zf.read("manifest.json"))
            assert manifest["engine"] == "godot" and len(manifest["animations"]) == 1

        # phaser export (explicitly the 6-frame animation)
        phaser = svc.export_character_package(
            sprite_id, {"engine": "phaser", "animations": [created["animationId"]]}
        )
        with zipfile.ZipFile(phaser["path"]) as zf:
            names = set(zf.namelist())
            assert {"phaser/atlas.png", "phaser/atlas.json", "phaser/animations.json"} <= names
            patlas = json.loads(zf.read("phaser/atlas.json"))
            assert "default_01" in patlas["frames"] and "walk_right_01" in patlas["frames"]
            panims = json.loads(zf.read("phaser/animations.json"))
            assert panims["walk_right"]["frameRate"] == 8
            assert panims["walk_right"]["frames"] == [f"walk_right_{i:02d}" for i in range(1, 7)]
            assert panims["walk_right"]["repeat"] == 0
            assert panims["default"]["frames"] == ["default_01"]

        # godot headless load of the exported SpriteFrames
        godot_bin = shutil.which("godot")
        if godot_bin:
            import tempfile

            with zipfile.ZipFile(gz) as zf:
                proj_dir = Path(tempfile.mkdtemp(prefix="spriten-godot-"))
                zf.extractall(proj_dir)
            (proj_dir / "project.godot").write_text(
                'config_version=5\n\n[application]\nconfig/name="SpritenGate"\n', encoding="utf-8"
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
                '    var n = res.get_frame_count("walk_right")\n'
                '    print("FRAMES:", n)\n'
                "    if n != 6:\n"
                "        quit(1)\n"
                "        return\n"
                '    print("OK")\n'
                "    quit(0)\n",
                encoding="utf-8",
            )
            import_proc = subprocess.run(
                [godot_bin, "--headless", "--path", str(proj_dir), "--import"],
                capture_output=True,
                text=True,
                timeout=90,
            )
            assert import_proc.returncode == 0, import_proc.stdout + import_proc.stderr
            proc = subprocess.run(
                [godot_bin, "--headless", "--path", str(proj_dir), "--script", "res://check.gd"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            combined = proc.stdout + proc.stderr
            assert "OK" in combined and "TYPE:SpriteFrames" in combined, combined
            assert proc.returncode == 0, combined
    finally:
        svc.stop()


def test_http_phase2_routes(tmp_path):
    from fastapi.testclient import TestClient

    from spriten.server.app import create_app
    from .helpers import make_config

    cfg = make_config(tmp_path)
    app = create_app(cfg, engines={"codex-cli": StubEngine()})
    with TestClient(app) as client:
        pid = client.post(
            "/v1/projects",
            json={"name": "HTTP P2", "resolution": "64x64", "palette": PALETTE},
        ).json()["id"]
        r = client.post(
            f"/v1/projects/{pid}/style/previews",
            json={"description": "sunny meadow with a cottage", "count": 1},
        )
        assert r.status_code == 202, r.text
        bid = r.json()["batchId"]
        deadline = time.time() + 15
        boards = []
        while time.time() < deadline:
            body = client.get(f"/v1/projects/{pid}/style/previews?batchId={bid}").json()
            boards = body["boards"]
            if boards and boards[0]["status"] in ("completed", "failed"):
                break
            time.sleep(0.02)
        assert boards[0]["status"] == "completed", boards
        st = client.post(f"/v1/projects/{pid}/style", json={"previewId": boards[0]["id"]})
        assert st.status_code == 200, st.text
        assert st.json()["status"] == "completed"
        got = client.get(f"/v1/projects/{pid}/style").json()
        assert got["status"] == "completed" and len(got["materials"]) == 6

        # sprite + animation + export over HTTP
        g = client.post("/v1/generations", json={"projectId": pid, "prompt": "knight"}).json()
        gid = g["generationId"]
        deadline = time.time() + 15
        gen = {}
        while time.time() < deadline:
            gen = client.get(f"/v1/generations/{gid}").json()
            if gen["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.02)
        assert gen["status"] == "succeeded"
        sprite_id = gen["spriteId"]
        a = client.post(
            f"/v1/sprites/{sprite_id}/animations",
            json={"type": "idle", "direction": "right", "frameCount": 4, "fps": 8},
        )
        assert a.status_code == 202, a.text
        aid = a.json()["animationId"]
        deadline = time.time() + 20
        anim = {}
        while time.time() < deadline:
            anim = client.get(f"/v1/animations/{aid}").json()
            if anim["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.02)
        assert anim["status"] == "succeeded", anim
        assert client.get(f"/v1/sprites/{sprite_id}/animations").json()["animations"]
        pr = client.post(f"/v1/animations/{aid}/process", json={"mode": "stabilize"})
        assert pr.status_code == 200 and pr.json()["mode"] == "stabilize"
        pkg = client.post(f"/v1/sprites/{sprite_id}/package", json={"engine": "phaser"})
        assert pkg.status_code == 200 and Path(pkg.json()["path"]).is_file()


def test_material_swatch_seamless_palette():
    img = make_material_swatch("grass", PALETTE, 1234, size=256)
    assert img.size == (256, 256)
    arr = np.asarray(img.convert("RGB")).astype(np.int16)
    assert {tuple(int(v) for v in px) for px in arr.reshape(-1, 3)} <= _pal_rgb()
    horizontal = np.abs(arr[:, 0, :] - arr[:, -1, :]).mean()
    interior_h = np.abs(arr[:, 1:, :] - arr[:, :-1, :]).mean(axis=(0, 2)).mean()
    vertical = np.abs(arr[0, :, :] - arr[-1, :, :]).mean()
    interior_v = np.abs(arr[1:, :, :] - arr[:-1, :, :]).mean(axis=(1, 2)).mean()
    assert horizontal <= interior_h * 3 + 2
    assert vertical <= interior_v * 3 + 2


def _synthetic_pack_sheet(n: int, cols: int, rows: int, size: int = 600) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cw, ch = size / cols, size / rows
    for i in range(n):
        r, c = divmod(i, cols)
        cx, cy = (c + 0.5) * cw, (r + 0.5) * ch
        d.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill=(200, 80, 70, 255))
    return img


def test_slicer_clean_and_damaged_sheets():
    rows, cols = grid_shape(6)
    assert (rows, cols) == (2, 3)
    sheet = _synthetic_pack_sheet(6, cols, rows)
    res = slice_pack(sheet, 6, rows, cols)
    assert len(res.items) == 6 and res.defects == []
    assert all(not it.flags and it.bbox is not None for it in res.items)

    # only 4 items -> missing cells flagged
    sheet4 = _synthetic_pack_sheet(4, cols, rows)
    res4 = slice_pack(sheet4, 6, rows, cols)
    assert len(res4.items) == 6
    flags = [f for it in res4.items for f in it.flags]
    assert "empty" in flags

    # item touching the outer edge -> border_crossing
    edge = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
    d = ImageDraw.Draw(edge)
    cw, ch = 200, 300
    for i in range(6):
        r, c = divmod(i, 3)
        cx, cy = (c + 0.5) * cw, (r + 0.5) * ch
        x0 = 0 if i == 0 else cx - 30
        d.ellipse([x0, cy - 30, x0 + 60, cy + 30], fill=(200, 80, 70, 255))
    res_edge = slice_pack(edge, 6, rows, cols)
    assert any("border_crossing" in it.flags for it in res_edge.items)
