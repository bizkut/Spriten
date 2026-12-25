from __future__ import annotations

import json
import threading
import time
import uuid

import numpy as np
import pytest
from PIL import Image

from spriten.engines.base import EngineError
from spriten.server.errors import APIError

from .helpers import PALETTE, StubEngine, make_service


def _wait_generation(svc, gid: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        gen = svc.get_generation(gid)
        if gen["status"] in ("succeeded", "failed", "cancelled"):
            return gen
        time.sleep(0.02)
    raise AssertionError(f"generation did not finish: {svc.get_generation(gid)}")


def _new_project(svc, **overrides) -> dict:
    payload = {
        "name": "Test Game",
        "artStyle": "pixel_art",
        "resolution": "64x64",
        "viewAngle": "side_scroll",
        "palette": list(PALETTE),
    }
    payload.update(overrides)
    return svc.create_project(payload)


def test_create_project_validation_and_defaults(tmp_path):
    _cfg, _db, _store, svc, _engine = make_service(tmp_path)

    proj = _new_project(svc)
    assert proj["id"].startswith("prj_")
    assert proj["artStyle"] == "pixel_art"
    assert proj["resolution"] == "64x64"
    assert proj["pixelPerfect"] == "auto"
    assert proj["palette"] == PALETTE
    assert proj["engineId"] == "codex-cli"
    assert proj["localOnly"] is False
    assert isinstance(proj["seed"], int)

    with pytest.raises(APIError) as exc:
        _new_project(svc, artStyle="oil_painting")
    assert exc.value.code == "VALIDATION_FAILED"
    assert exc.value.hint["details"]["field"] == "artStyle"

    with pytest.raises(APIError) as exc:
        _new_project(svc, resolution="100x100")
    assert exc.value.code == "VALIDATION_FAILED"
    assert exc.value.hint["details"]["field"] == "resolution"

    with pytest.raises(APIError) as exc:
        _new_project(svc, palette=["red"])
    assert exc.value.code == "VALIDATION_FAILED"

    with pytest.raises(APIError) as exc:
        _new_project(svc, description="x" * 501)
    assert exc.value.code == "VALIDATION_FAILED"

    # localOnly hard deny: codex-cli is remote; no local engine configured in Phase 1
    with pytest.raises(APIError) as exc:
        _new_project(svc, localOnly=True)
    assert exc.value.code == "ENGINE_UNAVAILABLE"


def test_sprite_generation_end_to_end_idempotent_select_and_usage(tmp_path):
    _cfg, db, _store, svc, engine = make_service(tmp_path)
    svc.start()
    try:
        proj = _new_project(svc)
        req_id = str(uuid.uuid4())
        payload = {
            "projectId": proj["id"],
            "prompt": "wooden treasure chest",
            "variantCount": 3,
            "requestId": req_id,
        }
        first = svc.generate_sprite(payload)
        assert first["status"] == "queued"
        assert first["spriteId"] is None

        replay = svc.generate_sprite(payload)
        assert replay["generationId"] == first["generationId"]
        assert replay["idempotentReplay"] is True

        gen = _wait_generation(svc, first["generationId"])
        assert gen["status"] == "succeeded", gen
        assert gen["error"] is None
        assert gen["spriteId"].startswith("spr_")
        assert len(gen["variants"]) == 3
        assert gen["contactSheet"]["path"].endswith("contact.png")
        assert engine.calls == 3

        pal = {tuple(int(h[i : i + 2], 16) for i in (1, 3, 5)) for h in PALETTE}
        for var in gen["variants"]:
            assert var["width"] == 64 and var["height"] == 64
            path = var["path"]
            raw_path = var["rawPath"]
            assert path.endswith(f"v{var['index']}.png")
            assert "/raw/" in raw_path
            with Image.open(path) as im:
                assert im.size == (64, 64)
                arr = np.array(im.convert("RGBA"))
            assert set(np.unique(arr[:, :, 3]).tolist()) <= {0, 255}
            opaque = arr[:, :, 3] > 0
            colors = {tuple(int(v) for v in px) for px in arr[:, :, :3][opaque]}
            assert colors <= pal
            ys, xs = np.nonzero(opaque)
            assert int(ys.max()) == 63
            assert abs((int(xs.min()) + int(xs.max()) + 1) // 2 - 32) <= 1
            assert var["selected"] is (var["index"] == 1)

        # selecting a variant
        chosen = gen["variants"][1]
        sel = svc.select_sprite_variant({"spriteId": gen["spriteId"], "variantId": chosen["id"]})
        assert sel["selectedVariantId"] == chosen["id"]
        assert [v["selected"] for v in sel["variants"]] == [False, True, False]

        sel2 = svc.select_sprite_variant({"generationId": gen["generationId"], "index": 3})
        assert sel2["selectedVariantId"] == gen["variants"][2]["id"]

        assert len(svc.list_sprites(proj["id"])["sprites"]) == 1
        assert svc.list_sprites()["sprites"][0]["id"] == gen["spriteId"]

        usage = svc.get_usage()
        assert usage["totals"]["images"] == 3
        assert usage["totals"]["runs"] == 3
        assert usage["byEngine"]["codex-cli"]["images"] == 3
        assert usage["events"][0]["tokens"] == 123

        model_runs = db.query("SELECT * FROM model_runs WHERE generation_id=?", (first["generationId"],))
        assert len(model_runs) == 3
        assert all(r["tokens"] == 123 and r["session"] == "stub-session" for r in model_runs)

        status = svc.get_status()
        assert status["ok"] is True
        assert status["counts"]["sprites"] == 1
        assert status["usage"]["images"] == 3
        assert status["engines"]["codex-cli"]["ok"] is True
    finally:
        svc.stop()


def test_generation_failure_is_pollable(tmp_path):
    engine = StubEngine(fail_with=EngineError("PROVIDER_AUTH", "not logged in", hint="run codex login"))
    _cfg, _db, _store, svc, _engine = make_service(tmp_path, engine)
    svc.start()
    try:
        proj = _new_project(svc)
        created = svc.generate_sprite({"projectId": proj["id"], "prompt": "chest"})
        gen = _wait_generation(svc, created["generationId"])
        assert gen["status"] == "failed"
        assert gen["error"]["code"] == "PROVIDER_AUTH"
        assert gen["error"]["message"] == "not logged in"
        assert gen["spriteId"] is None
        assert svc.list_sprites(proj["id"])["sprites"] == []
    finally:
        svc.stop()


def test_active_job_limit_and_inflight_idempotency(tmp_path):
    gate = threading.Event()
    engine = StubEngine(gate=gate)
    _cfg, _db, _store, svc, _engine = make_service(tmp_path, engine, max_active_jobs=1)
    svc.start()
    try:
        proj = _new_project(svc)
        req_id = str(uuid.uuid4())
        first = svc.generate_sprite(
            {"projectId": proj["id"], "prompt": "chest", "requestId": req_id}
        )
        # wait for the job to start running so the slot is occupied
        deadline = time.time() + 5
        while time.time() < deadline:
            if svc.get_generation(first["generationId"])["status"] == "running":
                break
            time.sleep(0.01)
        assert svc.get_generation(first["generationId"])["status"] == "running"

        with pytest.raises(APIError) as exc:
            svc.generate_sprite({"projectId": proj["id"], "prompt": "another chest"})
        assert exc.value.code == "ACTIVE_GENERATION_LIMIT"

        replay = svc.generate_sprite(
            {"projectId": proj["id"], "prompt": "chest", "requestId": req_id}
        )
        assert replay["generationId"] == first["generationId"]
        assert replay["idempotentReplay"] is True

        gate.set()
        gen = _wait_generation(svc, first["generationId"])
        assert gen["status"] == "succeeded"
    finally:
        gate.set()
        svc.stop()


def test_invalid_generation_payloads(tmp_path):
    _cfg, _db, _store, svc, _engine = make_service(tmp_path)
    proj = _new_project(svc)

    with pytest.raises(APIError) as exc:
        svc.generate_sprite({"projectId": "prj_missing", "prompt": "chest"})
    assert exc.value.code == "RESOURCE_NOT_FOUND"

    with pytest.raises(APIError) as exc:
        svc.generate_sprite({"projectId": proj["id"], "prompt": "chest", "variantCount": 4})
    assert exc.value.code == "VALIDATION_FAILED"

    with pytest.raises(APIError) as exc:
        svc.generate_sprite({"projectId": proj["id"], "prompt": "chest", "requestId": "not-a-uuid"})
    assert exc.value.code == "VALIDATION_FAILED"

    with pytest.raises(APIError) as exc:
        svc.generate_sprite({"projectId": proj["id"], "prompt": "chest", "packItems": 4, "variantCount": 2})
    assert exc.value.code == "VALIDATION_FAILED"

    with pytest.raises(APIError) as exc:
        svc.generate_sprite({"projectId": proj["id"], "prompt": "chest", "packType": "icons"})
    assert exc.value.code == "VALIDATION_FAILED"

    with pytest.raises(APIError) as exc:
        svc.generate_sprite({"projectId": proj["id"], "prompt": "chest", "chainAnimations": ["walk"]})
    assert exc.value.code == "FEATURE_DISABLED"

    with pytest.raises(APIError) as exc:
        svc.generate_sprite({"projectId": proj["id"], "prompt": "chest", "engine": "nope"})
    assert exc.value.code == "VALIDATION_FAILED"


def test_recover_stale_running_job(tmp_path):
    _cfg, db, _store, svc, _engine = make_service(tmp_path)
    proj = _new_project(svc)
    # simulate a daemon crash mid-job: rows left in 'running'
    created = svc.generate_sprite({"projectId": proj["id"], "prompt": "chest"})
    gid = created["generationId"]
    db.execute(
        "UPDATE jobs SET status='running', started_at='2026-01-01T00:00:00Z', stage='generating' "
        "WHERE generation_id=?",
        (gid,),
    )
    recovered = svc.queue.recover_stale()
    assert recovered == 1
    gen = svc.get_generation(gid)
    assert gen["status"] == "failed"
    assert gen["error"]["code"] == "ENGINE_ERROR"
    assert "interrupted" in gen["error"]["message"]
    assert gen["error"]["hint"]["action"] == "resubmit"

    # queued jobs remain queued and run when the worker starts
    created2 = svc.generate_sprite({"projectId": proj["id"], "prompt": "another chest"})
    svc.start()
    try:
        gen2 = _wait_generation(svc, created2["generationId"])
        assert gen2["status"] == "succeeded"
    finally:
        svc.stop()
