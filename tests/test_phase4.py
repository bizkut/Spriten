from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from spriten.config import ClaudeConfig, EnginesConfig, LocalConfig
from spriten.engines.base import EngineError, ImageRequest
from spriten.engines.mflux_engine import LocalMlxEngine, model_status
from spriten.pipeline import matte as matte_pipe
from spriten.server.db import Database
from spriten.server.errors import APIError
from spriten.server.service import Service
from spriten.server.store import Store

from .helpers import PALETTE, StubEngine, make_config


def _wait(fn, pred, timeout: float = 20.0, interval: float = 0.02):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = fn()
        if pred(last):
            return last
        time.sleep(interval)
    raise AssertionError(f"condition not met in {timeout}s; last={last}")


class LocalStubEngine(StubEngine):
    name = "local-mlx"


class BrokenCodexEngine(StubEngine):
    def health(self) -> dict:
        return {"engine": "codex-cli", "ok": False, "error": "codex login expired"}

    def generate(self, req):
        raise EngineError("PROVIDER_AUTH", "not logged in", hint="run codex login")


class BenchStubEngine(LocalStubEngine):
    def bench(self, *, size=768, steps=None, quant=None, prompt=None, seed=42, warmup_size=512, out_dir=None, **kw):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "engine": self.name,
            "quant": quant or "q4",
            "size": int(size),
            "steps": int(steps or 8),
            "loadSeconds": 1.2,
            "warmupSeconds": 2.0,
            "warmSeconds": 52.7,
            "warmLimitSeconds": 60.0,
            "warmUnder60": True,
            "peakWorkingSetGb": 9.93,
            "maxWorkingSetGb": 18.0,
            "memoryOk": True,
            "pass": True,
            "offline": True,
            "networkUsed": False,
            "images": {"warmup": str(out_dir / "warmup.png"), "bench": str(out_dir / "bench.png")},
        }


def _svc(
    tmp_path: Path,
    *,
    codex=None,
    local=None,
    image=("codex-cli", "local-mlx"),
    fallback=("codex-cli", "local-mlx"),
    local_cfg: LocalConfig | None = None,
    data_dir: Path | None = None,
    db: Database | None = None,
    store: Store | None = None,
):
    cfg = make_config(tmp_path)
    cfg = replace(
        cfg,
        data_dir=data_dir or (tmp_path / "var"),
        models_dir=tmp_path / "models",
        engines=EnginesConfig(
            image=tuple(image),
            fallback=tuple(fallback),
            allow_metered=False,
            remote_engines=("codex-cli", "claude-api", "claude-cli", "fm"),
        ),
        local=local_cfg or LocalConfig(model="q4", steps=8, width=512, height=512, matte_backend="border"),
    )
    cfg.ensure_dirs()
    if db is None:
        db = Database(cfg.data_dir / "spriten.db")
        db.init()
    if store is None:
        store = Store(cfg.data_dir)
    engines = {"codex-cli": codex if codex is not None else StubEngine()}
    if local is not None:
        engines["local-mlx"] = local
    svc = Service(cfg, db, store, engines=engines)
    return cfg, db, store, svc


def _new_project(svc, **overrides):
    payload = {
        "name": "Phase4 Game",
        "artStyle": "pixel_art",
        "resolution": "64x64",
        "viewAngle": "side_scroll",
        "palette": list(PALETTE),
        "seed": 7,
    }
    payload.update(overrides)
    return svc.create_project(payload)


def _gen(svc, project_id: str, **extra):
    body = {"projectId": project_id, "prompt": "wooden treasure chest with gold trim"}
    body.update(extra)
    created = svc.generate_sprite(body)
    return _wait(
        lambda: svc.get_generation(created["generationId"]),
        lambda g: g["status"] in ("succeeded", "failed"),
    )


# ---------------------------------------------------------------------------
# router / localOnly / offline / fallback / audit
# ---------------------------------------------------------------------------
def test_claude_helper_never_reached_by_local_only_or_offline_projects(tmp_path, monkeypatch):
    calls: list[str] = []

    class RecordingClaude:
        def __init__(self, config):
            pass

        def available(self):
            return True

        def probe(self, on_call):
            calls.append("probe")
            return {"ok": True}

        def describe_board(self, image_path, prompt, on_call):
            calls.append("describe_board")
            return {"summary": "misty harbour"}

        def style_bible_hints(self, image_path, base_bible, on_call):
            calls.append("style_bible_hints")
            return {}

    monkeypatch.setattr("spriten.engines.claude_api.ClaudeApiEngine", RecordingClaude)
    monkeypatch.delenv("SPRITEN_OFFLINE", raising=False)
    _cfg, _db, _store, svc = _svc(tmp_path, codex=StubEngine(), local=LocalStubEngine())
    svc.config = replace(svc.config, engines=replace(svc.config.engines, allow_metered=True))

    def lock_style(**overrides) -> list[str]:
        calls.clear()
        pid = _new_project(svc, engine="local-mlx", **overrides)["id"]
        batch = svc.preview_project_style(pid, {"description": "misty harbour at dawn", "count": 1})
        done = _wait(
            lambda: svc.get_project_style_previews(pid, batch["batchId"]),
            lambda r: r["boards"] and r["boards"][0]["status"] in ("completed", "failed"),
        )
        assert done["boards"][0]["status"] == "completed", done
        style = svc.set_project_style(pid, {"previewId": done["boards"][0]["id"]})
        assert style["status"] == "completed", style
        return list(calls)

    svc.start()
    try:
        # First use of the service: not even the probe may leave the machine.
        assert lock_style(localOnly=True) == []
        assert lock_style() == ["probe", "describe_board", "style_bible_hints"]
        # An ordinary project has opened the connection; localOnly must still not use it.
        assert lock_style(localOnly=True) == []
        monkeypatch.setenv("SPRITEN_OFFLINE", "1")
        assert lock_style() == []
    finally:
        svc.stop()


def test_claude_calls_reach_usage_ledger_and_audit_log(tmp_path, monkeypatch):
    import httpx

    replies = [
        httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 8, "output_tokens": 1}}),
        httpx.Response(200, json={"content": [{"type": "text", "text": '{"summary": "misty harbour"}'}], "usage": {"input_tokens": 900, "output_tokens": 30}}),
        httpx.Response(529, json={"error": {"type": "overloaded_error"}}),
    ]

    def fake_post(url, **_kw):
        reply = replies.pop(0)
        reply.request = httpx.Request("POST", url)
        return reply

    monkeypatch.setattr("spriten.engines.claude_api.httpx.post", fake_post)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("SPRITEN_OFFLINE", raising=False)
    monkeypatch.delenv("SPRITEN_CLAUDE_MODEL", raising=False)
    _cfg, _db, _store, svc = _svc(tmp_path, codex=StubEngine(), local=LocalStubEngine())
    svc.config = replace(
        svc.config,
        engines=replace(svc.config.engines, allow_metered=True),
        claude=ClaudeConfig(model="claude-test"),
    )
    svc.start()
    try:
        pid = _new_project(svc, engine="local-mlx")["id"]
        batch = svc.preview_project_style(pid, {"description": "misty harbour at dawn", "count": 1})
        done = _wait(
            lambda: svc.get_project_style_previews(pid, batch["batchId"]),
            lambda r: r["boards"] and r["boards"][0]["status"] in ("completed", "failed"),
        )
        assert done["boards"][0]["summary"] == "misty harbour"
        # The third reply is an error: the style still locks from the built-in template.
        style = svc.set_project_style(pid, {"previewId": done["boards"][0]["id"]})
        assert style["status"] == "completed"
        assert replies == []

        claude = svc.get_usage()["byEngine"]["claude-api"]
        assert claude["runs"] == claude["meteredRuns"] == 2  # a failed call is not billed
        assert claude["images"] == 0 and claude["tokens"] == 9 + 930

        audit = svc.get_audit_log(pid)
        assert audit["summary"]["remoteEngineCalls"] == 3
        calls = [e["detail"] for e in reversed(audit["events"]) if e["engine"] == "claude-api"]
        assert [c["role"] for c in calls] == ["claude_check", "board_summary", "style_hints"]
        assert all(c["remote"] and c["networkUsed"] for c in calls)
        assert "529" in calls[2]["error"] and "error" not in calls[1]
    finally:
        svc.stop()


def test_billed_but_empty_claude_answer_is_counted_and_reported(tmp_path, monkeypatch):
    import httpx

    sent = []

    def fake_post(url, **kw):
        sent.append(kw["json"])
        body = {"content": [{"type": "thinking", "thinking": ""}], "stop_reason": "max_tokens", "usage": {"input_tokens": 10, "output_tokens": 5}}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr("spriten.engines.claude_api.httpx.post", fake_post)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("SPRITEN_OFFLINE", raising=False)
    monkeypatch.delenv("SPRITEN_CLAUDE_MODEL", raising=False)
    _cfg, _db, _store, svc = _svc(tmp_path, codex=StubEngine(), local=LocalStubEngine())
    svc.config = replace(
        svc.config,
        engines=replace(svc.config.engines, allow_metered=True),
        claude=ClaudeConfig(model="claude-test"),
    )
    try:
        pid = _new_project(svc, engine="local-mlx")["id"]
        assert svc.set_project_style(pid, {"description": "misty harbour"})["status"] == "completed"
        assert all(body["thinking"] == {"type": "disabled"} for body in sent)
        assert svc.get_usage()["byEngine"]["claude-api"]["tokens"] == 30  # the check and the request
        errors = [e["detail"].get("error") for e in svc.get_audit_log(pid)["events"] if e["engine"] == "claude-api"]
        assert errors == ["empty answer (stop reason: max_tokens)", None]
    finally:
        svc.stop()


def test_malformed_claude_key_never_reaches_the_audit_log(tmp_path, monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    # A real local server, so the HTTP library itself rejects the header value.
    server = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(
        "spriten.engines.claude_api.ClaudeApiEngine.endpoint", f"http://127.0.0.1:{server.server_port}/"
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-secret-key\n")
    monkeypatch.delenv("SPRITEN_OFFLINE", raising=False)
    monkeypatch.delenv("SPRITEN_CLAUDE_MODEL", raising=False)
    _cfg, _db, _store, svc = _svc(tmp_path, codex=StubEngine(), local=LocalStubEngine())
    svc.config = replace(
        svc.config,
        engines=replace(svc.config.engines, allow_metered=True),
        claude=ClaudeConfig(model="claude-test"),
    )
    try:
        pid = _new_project(svc, engine="local-mlx")["id"]
        assert svc._claude(svc._project_row(pid)) is None
        audit = svc.get_audit_log(pid)
        errors = [e["detail"]["error"] for e in audit["events"] if e["engine"] == "claude-api"]
        assert errors == ["LocalProtocolError"]
        assert "fake-secret-key" not in json.dumps(audit)
    finally:
        server.shutdown()
        server.server_close()
        svc.stop()


def test_router_localonly_offline_and_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("SPRITEN_OFFLINE", raising=False)
    # 1. codex unhealthy + local healthy: default create picks local; explicit pin falls back.
    cfg, db, store, svc = _svc(tmp_path, codex=BrokenCodexEngine(), local=LocalStubEngine())
    svc.start()
    try:
        default = _new_project(svc)
        assert default["engineId"] == "local-mlx"
        local_only = _new_project(svc, localOnly=True)
        assert local_only["engineId"] == "local-mlx" and local_only["localOnly"] is True

        pinned = _new_project(svc, engine="codex-cli")
        assert pinned["engineId"] == "codex-cli" and pinned["localOnly"] is False
        gen = _gen(svc, pinned["id"])
        assert gen["status"] == "succeeded", gen
        assert gen["variants"][0]["engine"] == "local-mlx"
        # Audit: zero remote engine calls, one local call, one router fallback.
        audit = svc.get_audit_log(project_id=pinned["id"])
        assert audit["summary"]["remoteEngineCalls"] == 0
        assert audit["summary"]["localEngineCalls"] == 1
        assert audit["summary"]["routerFallbacks"] == 1
        fb = [e for e in audit["events"] if e["kind"] == "router_fallback"]
        assert fb and fb[0]["detail"]["requested"] == "codex-cli" and fb[0]["detail"]["used"] == "local-mlx"
        calls = [e for e in audit["events"] if e["kind"] == "engine_call"]
        assert calls and calls[0]["engine"] == "local-mlx" and calls[0]["detail"]["remote"] is False
        assert calls[0]["detail"]["networkUsed"] is False

        # localOnly project works with the local engine and records no remote calls.
        lgen = _gen(svc, local_only["id"], variantCount=1)
        assert lgen["status"] == "succeeded"
        assert lgen["variants"][0]["engine"] == "local-mlx"
        la = svc.get_audit_log(project_id=local_only["id"])
        assert la["summary"]["remoteEngineCalls"] == 0 and la["summary"]["localEngineCalls"] == 1

        # remote requested for localOnly project is rejected.
        with pytest.raises(APIError) as exc:
            svc.generate_sprite({"projectId": local_only["id"], "prompt": "x", "engine": "codex-cli"})
        assert exc.value.code == "ENGINE_UNAVAILABLE"
        # unknown engine rejected.
        with pytest.raises(APIError) as exc:
            svc.generate_sprite({"projectId": local_only["id"], "prompt": "x", "engine": "nope"})
        assert exc.value.code == "VALIDATION_FAILED"

        # 2. offline mode filters remote engines even when healthy.
        cfg_off, db_off, store_off, svc_off = _svc(
            tmp_path / "offline",
            codex=StubEngine(),
            local=LocalStubEngine(),
            local_cfg=LocalConfig(model="q4", matte_backend="border", offline=False),
        )
        svc_off.start()
        try:
            off_proj = _new_project(svc_off, engine="codex-cli")
            assert off_proj["engineId"] == "codex-cli"
            monkeypatch.setenv("SPRITEN_OFFLINE", "1")
            # creation with explicit remote engine under offline env is rejected
            with pytest.raises(APIError) as exc:
                svc_off.create_project({"name": "Off remote", "engine": "codex-cli"})
            assert exc.value.code == "ENGINE_UNAVAILABLE"
            gen_off = _gen(svc_off, off_proj["id"])
            assert gen_off["status"] == "succeeded" and gen_off["variants"][0]["engine"] == "local-mlx"
            audit_off = svc_off.get_audit_log(project_id=off_proj["id"])
            assert audit_off["offline"] is True
            assert audit_off["summary"]["remoteEngineCalls"] == 0
            assert audit_off["summary"]["routerFallbacks"] == 1
            auto_off = svc_off.create_project({"name": "Off auto"})
            assert auto_off["engineId"] == "local-mlx"
        finally:
            svc_off.stop()
            monkeypatch.delenv("SPRITEN_OFFLINE", raising=False)
    finally:
        svc.stop()

    # 3. codex-cli disabled in config: a project pinned to codex-cli falls back to local.
    cfg2, db2, store2, svc2 = _svc(tmp_path / "disabled", codex=StubEngine(), local=LocalStubEngine())
    svc2.start()
    try:
        proj2 = _new_project(svc2, engine="codex-cli")
        assert proj2["engineId"] == "codex-cli"
    finally:
        svc2.stop()
    cfg3, db3, store3, svc3 = _svc(
        tmp_path / "disabled",
        codex=StubEngine(),
        local=LocalStubEngine(),
        image=("local-mlx",),
        fallback=("codex-cli", "local-mlx"),
        data_dir=cfg2.data_dir,
        db=db2,
        store=store2,
    )
    svc3.start()
    try:
        assert svc3.get_project(proj2["id"])["engineId"] == "codex-cli"
        gen3 = _gen(svc3, proj2["id"])
        assert gen3["status"] == "succeeded", gen3
        assert gen3["variants"][0]["engine"] == "local-mlx"
        a3 = svc3.get_audit_log(project_id=proj2["id"])
        assert a3["summary"]["remoteEngineCalls"] == 0 and a3["summary"]["routerFallbacks"] == 1
        assert any(e["kind"] == "router_fallback" and e["detail"]["requested"] == "codex-cli" for e in a3["events"])
    finally:
        svc3.stop()

    # 4. all engines unhealthy -> ENGINE_UNAVAILABLE with details.
    cfg4, db4, store4, svc4 = _svc(
        tmp_path / "unhealthy", codex=BrokenCodexEngine(), local=None, image=("codex-cli",)
    )
    svc4.start()
    try:
        with pytest.raises(APIError) as exc:
            svc4.create_project({"name": "No engines"})
        assert exc.value.code == "ENGINE_UNAVAILABLE"
    finally:
        svc4.stop()


# ---------------------------------------------------------------------------
# local model cache, pull_model, engine health, memory guard, bench
# ---------------------------------------------------------------------------
def _fake_local_cache(models_dir: Path, quants=("q4",), lora=True, matte=True) -> None:
    hub = models_dir / "hf" / "hub"
    repos = {"q8": "mflux-community--z-image-turbo-mflux-q8", "q4": "mflux-community--z-image-turbo-mflux-q4"}
    for q in quants:
        snap = hub / f"models--{repos[q]}" / "snapshots" / "rev1"
        for d in ("transformer", "vae", "text_encoder"):
            (snap / d).mkdir(parents=True, exist_ok=True)
        (snap / "transformer" / "model.safetensors").write_bytes(b"x" * 1024)
    if lora:
        lsnap = hub / "models--tarn59--pixel_art_style_lora_z_image_turbo" / "snapshots" / "rev1"
        lsnap.mkdir(parents=True, exist_ok=True)
        (lsnap / "pixel_art_style_z_image_turbo.safetensors").write_bytes(b"y" * 2048)
    if matte:
        msnap = hub / "models--onnx-community--BiRefNet_lite-ONNX" / "snapshots" / "rev1" / "onnx"
        msnap.mkdir(parents=True, exist_ok=True)
        (msnap / "model.onnx").write_bytes(b"z" * 512)


def test_local_models_pull_engine_health_and_memory_guard(tmp_path):
    models = tmp_path / "models"
    _fake_local_cache(models)
    local_cfg = LocalConfig(model="q4", offline=True, enabled=True, matte_backend="border")
    cfg, db, store, svc = _svc(
        tmp_path,
        codex=StubEngine(),
        local=LocalStubEngine(),
        image=("local-mlx",),
        fallback=("local-mlx",),
        local_cfg=local_cfg,
    )
    # Point the service at the fake models dir (replace created cfg.models_dir).
    svc.config = replace(svc.config, models_dir=models)
    svc.start()
    try:
        info = svc.list_models()
        by_quant = {m["quant"]: m for m in info["models"]}
        assert by_quant["q4"]["cached"] is True and by_quant["q4"]["default"] is True
        assert by_quant["q8"]["cached"] is False
        assert info["lora"]["cached"] is True and info["offline"] is True
        assert info["matte"]["model"]["cached"] is True
        assert info["configured"] is True

        pulled = svc.pull_model({"model": "default"})
        assert pulled["offline"] is True
        assert pulled["pulled"] and pulled["pulled"][0]["quant"] == "q4"
        assert pulled["lora"] and pulled["matte"]
        with pytest.raises(APIError) as exc:
            svc.pull_model({"model": "q8"})
        assert exc.value.code == "ENGINE_UNAVAILABLE"
        with pytest.raises(APIError) as exc:
            svc.pull_model({"model": "bogus"})
        assert exc.value.code == "VALIDATION_FAILED"
    finally:
        svc.stop()

    # Engine health (cheap, no model load).
    engine = LocalMlxEngine(local_cfg, models)
    h = engine.health()
    assert h["ok"] is True and h["offline"] is True and h["modelCached"] is True and h["loraCached"] is True
    assert h["loaded"] is False and h["capabilities"]["seed"] is True
    assert h["capabilities"]["negativePrompt"] is False and h["capabilities"]["deterministic"] is True
    assert h["maxWorkingSetGb"] == 18.0

    empty = tmp_path / "empty-models"
    empty.mkdir()
    h2 = LocalMlxEngine(LocalConfig(model="q4", offline=True), empty).health()
    assert h2["ok"] is False and "offline" in h2["error"].lower() and h2["modelCached"] is False

    # Memory guard: estimated working set above max_working_set_gb is refused before loading.
    guard = LocalMlxEngine(LocalConfig(model="q8", offline=True, max_working_set_gb=12.0), models)
    req = ImageRequest(prompt="chest", out_dir=tmp_path / "out", filename="raw.png")
    with pytest.raises(EngineError) as exc:
        guard.generate(req)
    assert exc.value.code == "ENGINE_UNAVAILABLE" and "exceeds max_working_set_gb" in exc.value.message
    guard.close()

    # model_status is cheap and reports defaults/cache state.
    st = model_status(models, local_cfg)
    assert st["defaultQuant"] == "q4" and {m["quant"] for m in st["models"]} == {"q8", "q4"}


def test_bench_service_and_validation(tmp_path):
    cfg, db, store, svc = _svc(
        tmp_path,
        codex=StubEngine(),
        local=BenchStubEngine(),
        image=("local-mlx",),
        fallback=("local-mlx",),
        local_cfg=LocalConfig(model="q4", offline=True, matte_backend="border"),
    )
    svc.start()
    try:
        report = svc.bench({"size": 768, "quant": "q4"})
        assert report["pass"] is True and report["warmUnder60"] is True and report["memoryOk"] is True
        assert report["warmSeconds"] == 52.7 and report["peakWorkingSetGb"] == 9.93
        assert Path(report["outputDir"]).is_dir()
        audit = svc.get_audit_log(kind="bench")
        assert audit["count"] == 1 and audit["events"][0]["detail"]["pass"] is True
        with pytest.raises(APIError) as exc:
            svc.bench({"size": 100})
        assert exc.value.code == "VALIDATION_FAILED"
        with pytest.raises(APIError) as exc:
            svc.bench({"quant": "q3"})
        assert exc.value.code == "VALIDATION_FAILED"
    finally:
        svc.stop()

    # local-mlx not configured -> bench refuses.
    cfg2, db2, store2, svc2 = _svc(
        tmp_path / "nocfg", codex=StubEngine(), local=None, image=("codex-cli",), fallback=("codex-cli",)
    )
    svc2.start()
    try:
        with pytest.raises(APIError) as exc:
            svc2.bench({})
        assert exc.value.code == "ENGINE_UNAVAILABLE"
    finally:
        svc2.stop()


# ---------------------------------------------------------------------------
# matte: BiRefNet with deterministic border fallback
# ---------------------------------------------------------------------------
def _white_bg_shape() -> Image.Image:
    img = Image.new("RGB", (256, 256), (252, 252, 252))
    d = ImageDraw.Draw(img)
    d.ellipse([70, 60, 190, 200], fill=(180, 60, 60), outline=(30, 30, 40), width=5)
    d.rectangle([110, 170, 150, 220], fill=(70, 120, 190))
    return img


def test_matte_birefnet_fallback_and_real(tmp_path):
    img = _white_bg_shape()
    # Missing model + birefnet backend -> deterministic border flood fallback.
    res = matte_pipe.configure_matte("birefnet", tmp_path / "no-models", LocalConfig(matte_backend="birefnet"))
    assert res["available"]["birefnet"] is False and res["model"]["cached"] is False
    out = matte_pipe.remove_background(img)
    assert out.method == "flood-color"
    arr = np.asarray(out.image)
    assert set(np.unique(arr[:, :, 3]).tolist()) <= {0, 255} and 0 in np.unique(arr[:, :, 3])
    assert out.background_fraction > 0.3

    # Real cached BiRefNet_lite (if present on this machine).
    real_models = Path(__file__).resolve().parents[1] / "models"
    status = matte_pipe.configure_matte("birefnet", real_models, LocalConfig(matte_backend="birefnet"))
    try:
        if status["available"]["birefnet"]:
            out2 = matte_pipe.remove_background(img)
            assert out2.method == "birefnet"
            a2 = np.asarray(out2.image)
            assert set(np.unique(a2[:, :, 3]).tolist()) <= {0, 255}
            fg = a2[:, :, 3] > 0
            assert fg.any() and (~fg).any()
            assert out2.background_fraction > 0.3
            # border fallback stays deterministic for the same input
            matte_pipe.configure_matte("border", real_models, LocalConfig(matte_backend="border"))
            b1 = matte_pipe.remove_background(img)
            b2 = matte_pipe.remove_background(img)
            assert b1.method == "flood-color"
            assert np.array_equal(np.asarray(b1.image), np.asarray(b2.image))
        else:
            pytest.skip("BiRefNet model not cached on this machine")
    finally:
        matte_pipe.configure_matte("border", None, None)


# ---------------------------------------------------------------------------
# HTTP routes
# ---------------------------------------------------------------------------
def test_http_phase4_routes(tmp_path):
    from fastapi.testclient import TestClient

    from spriten.server.app import create_app

    cfg = make_config(tmp_path)
    cfg = replace(
        cfg,
        models_dir=tmp_path / "models",
        engines=EnginesConfig(
            image=("codex-cli", "local-mlx"),
            fallback=("codex-cli", "local-mlx"),
            allow_metered=False,
            remote_engines=("codex-cli", "claude-api", "claude-cli", "fm"),
        ),
        local=LocalConfig(model="q4", offline=True, matte_backend="border"),
    )
    app = create_app(cfg, engines={"codex-cli": StubEngine(), "local-mlx": BenchStubEngine()})
    with TestClient(app) as client:
        models = client.get("/v1/models")
        assert models.status_code == 200
        body = models.json()
        assert body["configured"] is True and body["offline"] is True
        assert {m["quant"] for m in body["models"]} == {"q8", "q4"}
        # offline pull of an uncached model fails cleanly (no network attempt)
        pull = client.post("/v1/models/pull", json={"model": "q8"})
        assert pull.status_code == 503 and pull.json()["code"] == "ENGINE_UNAVAILABLE"
        bench = client.post("/v1/bench", json={"size": 768})
        assert bench.status_code == 200 and bench.json()["pass"] is True

        # localOnly project defaults to local-mlx and generates via HTTP.
        proj = client.post(
            "/v1/projects",
            json={"name": "HTTP P4", "resolution": "64x64", "palette": PALETTE, "localOnly": True},
        )
        assert proj.status_code == 201, proj.text
        pid = proj.json()["id"]
        assert proj.json()["engineId"] == "local-mlx" and proj.json()["localOnly"] is True
        g = client.post("/v1/generations", json={"projectId": pid, "prompt": "chest", "requestId": str(__import__("uuid").uuid4())})
        assert g.status_code == 202, g.text
        gid = g.json()["generationId"]
        deadline = time.time() + 20
        gen = {}
        while time.time() < deadline:
            gen = client.get(f"/v1/generations/{gid}").json()
            if gen.get("status") in ("succeeded", "failed"):
                break
            time.sleep(0.02)
        assert gen["status"] == "succeeded", gen
        assert gen["variants"][0]["engine"] == "local-mlx"

        audit = client.get(f"/v1/audit?projectId={pid}")
        assert audit.status_code == 200
        ab = audit.json()
        assert ab["summary"]["remoteEngineCalls"] == 0 and ab["summary"]["localEngineCalls"] == 1
        assert ab["offline"] is True
        eng = client.get("/v1/engines").json()
        assert eng["offline"] is True and "local-mlx" in [e["name"] for e in eng["engines"]]
        st = client.get("/v1/status").json()
        assert st["offline"] is True and st["local"]["enabled"] is True
