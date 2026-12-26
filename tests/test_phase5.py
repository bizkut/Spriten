from __future__ import annotations

import base64
import io
import json
import math
import re
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from spriten.config import (
    REMOTE_ENGINES,
    AgyConfig,
    ClaudeConfig,
    ConfigError,
    KeysConfig,
    OpenCodeConfig,
    load_config,
)
from spriten.engines.agy_cli import AgyCliEngine
from spriten.engines.base import Capabilities, EngineError, ImageRequest
from spriten.engines.claude_cli import ClaudeCliEngine, ClaudeCliError
from spriten.engines.images_api import ImagesApiEngine
from spriten.engines.opencode import opencode_headers
from spriten.pipeline import chroma, parallax, vfx_elements, vfx_sheet
from spriten.server.app import create_app

from .helpers import PALETTE, StubEngine, make_config


def _alpha(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGBA"))[:, :, 3]


def _colors(img: Image.Image) -> set[str]:
    arr = np.asarray(img.convert("RGBA"))
    return {f"#{r:02X}{g:02X}{b:02X}" for r, g, b in np.unique(arr[arr[:, :, 3] > 0][:, :3], axis=0)}


# --- config ---------------------------------------------------------------
def test_local_config_overrides_single_keys_and_paths_follow_the_file(tmp_path, monkeypatch):
    monkeypatch.delenv("SPRITEN_PORT", raising=False)
    cfg_file = tmp_path / "spriten.toml"
    cfg_file.write_text('port = 1111\ndata_dir = "store"\n[engines]\nallow_metered = false\nimage = ["local-mlx"]\n')
    monkeypatch.chdir("/")
    assert load_config(cfg_file).data_dir == (tmp_path / "store").resolve()
    assert load_config(cfg_file).models_dir == (tmp_path / "models").resolve()

    personal = tmp_path / "spriten.local.toml"
    personal.write_text("port = 2222\n[engines]\nallow_metered = true\n")
    cfg = load_config(cfg_file)
    assert (cfg.port, cfg.engines.allow_metered, cfg.engines.image) == (2222, True, ("local-mlx",))

    personal.write_text("port = ")
    with pytest.raises(ConfigError, match="spriten.local.toml"):
        load_config(cfg_file)


def test_claude_cli_uses_the_sign_in_and_reports_errors(tmp_path, monkeypatch):
    fake = tmp_path / "claude"
    fake.write_text(
        f"""#!{sys.executable}
import json, os, sys
assert not any(k.startswith("ANTHROPIC_") for k in os.environ)
if sys.argv[1:] == ["auth", "status"]:
    print(open({str(tmp_path / "status.json")!r}).read()); sys.exit()
open({str(tmp_path / "sent")!r}, "a").write("x")
image, text = json.loads(sys.stdin.readline())["message"]["content"]
assert image["type"] == "image" and sys.argv[sys.argv.index("--tools") + 1] == ""
print(json.dumps({{"type": "system"}}))
if "Analyze" in text["text"]:
    print(json.dumps({{"type": "result", "is_error": True, "api_error_status": 429, "result": "private text"}})); sys.exit(1)
usage = {{"input_tokens": 2, "cache_creation_input_tokens": 1000, "output_tokens": 50}}
print(json.dumps({{"type": "result", "is_error": False, "result": '{{"summary": "misty"}}', "usage": usage}}))
"""
    )
    fake.chmod(0o755)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-be-used")
    monkeypatch.delenv("SPRITEN_CLAUDE_MODEL", raising=False)
    board = tmp_path / "board.png"
    Image.new("RGB", (8, 8)).save(board)
    cfg = replace(make_config(tmp_path), claude=ClaudeConfig(model="m", provider="cli", binary=str(fake)))
    engine, calls = ClaudeCliEngine(cfg), []
    plan = {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty"}
    cfg = replace(cfg, engines=replace(cfg.engines, allow_metered=True))
    for change in ({"loggedIn": False}, {"authMethod": "console"}, {"apiProvider": "bedrock"}):
        (tmp_path / "status.json").write_text(json.dumps({**plan, **change}))
        assert engine.probe(calls.append)["ok"] is False, change
        # The service then uses the built-in style text and sends nothing.
        with TestClient(create_app(cfg, engines={"codex-cli": StubEngine()})) as client:
            pid = _project(client)
            style = client.post(f"/v1/projects/{pid}/style", json={"description": "misty harbour"})
            assert style.json()["status"] == "completed", style.text
    assert not (tmp_path / "sent").exists()
    (tmp_path / "status.json").write_text(json.dumps(plan))
    assert engine.available() and engine.probe(calls.append)["ok"] is True and calls == []
    assert engine.describe_board(board, "Describe", calls.append) == {"summary": "misty"}
    with pytest.raises(ClaudeCliError):
        engine.style_bible_hints(board, {}, calls.append)
    assert [(c["tokens"], c["error"]) for c in calls] == [(1052, None), (None, "claude: HTTP 429")]

    cfg_file = tmp_path / "spriten.toml"
    cfg_file.write_text('[claude]\nprovider = "login"\n')
    with pytest.raises(ConfigError, match="provider"):
        load_config(cfg_file)


def _png_reply(cost=None, size=(1024, 1024)):
    buf = io.BytesIO()
    img = Image.new("RGB", size, (254, 254, 254))
    ImageDraw.Draw(img).rectangle([300, 300, 700, 800], fill=(180, 60, 60))
    img.save(buf, format="JPEG")  # providers may ignore output_format
    usage = {"total_tokens": 40, **({"cost": cost} if cost is not None else {})}
    return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}], "usage": usage})


@pytest.fixture
def api_calls(monkeypatch):
    """Records requests; `reply` decides the answer."""
    calls = []
    state = {"reply": lambda req: _png_reply()}

    def handler(request):
        request.read()
        calls.append(request)
        return state["reply"](request)

    real = httpx.Client
    monkeypatch.setattr(
        "spriten.engines.images_api.httpx.Client",
        lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
    )
    for name in ("ANTHROPIC", "OPENAI", "OPENCODE"):
        monkeypatch.delenv(f"{name}_API_KEY", raising=False)
    calls_state = SimpleNamespace(calls=calls, state=state)
    return calls_state


def _paid_config(tmp_path, *, image=("codex-cli", "openai-api", "opencode-api"), allow=True):
    cfg = make_config(tmp_path)
    return replace(
        cfg,
        engines=replace(cfg.engines, image=image, remote_engines=REMOTE_ENGINES, allow_metered=allow),
        keys=KeysConfig(openai="sk-openai-secret", opencode="oc-opencode-secret"),
    )


def test_keys_are_read_only_from_the_personal_file(tmp_path, monkeypatch):
    for name in ("ANTHROPIC", "OPENAI", "OPENCODE"):
        monkeypatch.delenv(f"{name}_API_KEY", raising=False)
    shared, personal = tmp_path / "spriten.toml", tmp_path / "spriten.local.toml"
    shared.write_text('[engines]\nremote_engines = ["codex-cli"]\n')
    personal.write_text('[keys]\nopenai = " sk-one \\n"\n')
    cfg = load_config(shared)
    assert cfg.api_key("openai") == "sk-one" and cfg.api_key("opencode") == ""
    assert "sk-one" not in repr(cfg)
    assert "opencode-api" in cfg.engines.remote_engines  # cannot be declared local
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    monkeypatch.setenv("OPENCODE_API_KEY", "from-env")
    assert cfg.api_key("openai") == "sk-one" and cfg.api_key("opencode") == "from-env"

    for bad in ('openai = "sk two"', "openai = 12345", 'openia = "sk-typo"'):
        personal.write_text(f"[keys]\n{bad}\n")
        with pytest.raises(ConfigError) as exc:
            load_config(shared)
        assert not any(secret in str(exc.value) for secret in ("sk two", "12345", "sk-typo")), bad
    personal.unlink()
    shared.write_text('[keys]\nopenai = "sk-shared"\n')
    with pytest.raises(ConfigError, match="spriten.local.toml") as exc:
        load_config(shared)
    assert "sk-shared" not in str(exc.value)


def test_opencode_images_send_the_session_header_and_record_cost(tmp_path, api_calls):
    api_calls.state["reply"] = lambda req: _png_reply(cost=0.03)
    with TestClient(create_app(_paid_config(tmp_path), engines={"codex-cli": ArtStub()})) as client:
        pid = _project(client, engine="opencode-api")
        gid = client.post("/v1/generations", json={"projectId": pid, "prompt": "chest"}).json()["generationId"]
        gen = _poll(client, f"/v1/generations/{gid}")
        assert gen["status"] == "succeeded", gen
        assert gen["variants"][0]["engine"] == "opencode-api" and gen["variants"][0]["model"] == "seedream-5.5"
        vid = client.post("/v1/parallax", json={"projectId": pid, "prompt": "hills", "layers": 2}).json()["parallaxId"]
        _poll(client, f"/v1/parallax/{vid}")
        usage = client.get("/v1/usage").json()["byEngine"]["opencode-api"]
        exposed = "".join(client.get(u).text for u in ("/v1/status", "/v1/engines", "/v1/audit", "/v1/usage"))
    first = api_calls.calls[0]
    assert str(first.url) == "https://opencode.ai/inference/openrouter/api/v1/images"
    assert first.headers["authorization"] == "Bearer oc-opencode-secret"
    assert first.headers["user-agent"].startswith("spriten/")
    assert re.fullmatch(r"ses_[0-9a-f]{26}", first.headers["x-opencode-session"])
    assert json.loads(first.content)["aspect_ratio"] == "1:1"
    wide = json.loads(api_calls.calls[1].content)
    assert wide["aspect_ratio"] == "16:9" and "input_references" not in wide
    assert json.loads(api_calls.calls[2].content)["input_references"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    # The same request keeps its session; another one gets its own.
    assert api_calls.calls[1].headers["x-opencode-session"] != first.headers["x-opencode-session"]
    assert opencode_headers("a") == opencode_headers("a") != opencode_headers("b")
    assert usage["meteredRuns"] == usage["images"] == len(api_calls.calls)
    assert usage["reportedCostUsd"] == pytest.approx(0.03 * len(api_calls.calls))
    assert "secret" not in exposed


def test_openai_images_use_edits_for_references(tmp_path, api_calls):
    engine = ImagesApiEngine("openai-api", _paid_config(tmp_path))
    with pytest.raises(EngineError, match="only inside the Spriten server"):
        engine.generate(ImageRequest(prompt="uncounted", out_dir=tmp_path / "out"))
    assert api_calls.calls == []
    engine.spend = lambda: None
    raw = engine.generate(ImageRequest(prompt="a chest", out_dir=tmp_path / "out"))
    with Image.open(raw.path) as img:
        assert img.format == "PNG"
    engine.generate(
        ImageRequest(prompt="again", out_dir=tmp_path / "out", reference_images=[raw.path], reference_notes=["STYLE only"])
    )
    plain, edit = api_calls.calls
    assert str(plain.url) == "https://api.openai.com/v1/images/generations"
    assert "x-opencode-session" not in plain.headers
    assert json.loads(plain.content)["model"] == "gpt-image-2.6-flare"
    assert str(edit.url) == "https://api.openai.com/v1/images/edits"
    assert b'name="image[]"' in edit.content and b"Image 1: STYLE only" in edit.content

    api_calls.state["reply"] = lambda req: httpx.Response(401, json={"error": {"message": "wrong key sk-openai-secret"}})
    with pytest.raises(EngineError) as exc:
        engine.generate(ImageRequest(prompt="x", out_dir=tmp_path / "out"))
    assert exc.value.code == "PROVIDER_AUTH" and "secret" not in json.dumps(exc.value.to_dict())
    for reply in (httpx.Response(200, json={"data": []}), httpx.Response(200, json={"data": [{"b64_json": "bm8="}]})):
        api_calls.state["reply"] = lambda req, reply=reply: reply
        with pytest.raises(EngineError) as exc:
            engine.generate(ImageRequest(prompt="x", out_dir=tmp_path / "out"))
        assert exc.value.code == "INVALID_OUTPUT"


def test_a_model_override_never_sends_a_key_to_another_provider(tmp_path, api_calls):
    with TestClient(create_app(_paid_config(tmp_path), engines={"codex-cli": ArtStub()})) as client:
        def run(engine, model):
            api_calls.calls.clear()
            pid = _project(client, engine=engine)
            body = {"projectId": pid, "prompt": "chest", "model": model}
            gid = client.post("/v1/generations", json=body).json()["generationId"]
            return _poll(client, f"/v1/generations/{gid}")

        for engine, model in (
            ("openai-api", "seedream-5.5"),
            ("openai-api", "gpt-6.1-terra"),
            ("opencode-api", "grok-imagine-image-2.0"),
        ):
            gen = run(engine, model)
            assert gen["status"] == "failed" and model in gen["error"]["message"], gen
            assert api_calls.calls == [], (engine, model)
        for engine, model, host, key in (
            ("openai-api", "gpt-image-2.5-flare", "api.openai.com", "sk-openai-secret"),
            ("opencode-api", "gpt-image-2.5-sunburst", "opencode.ai", "oc-opencode-secret"),
        ):
            assert run(engine, model)["status"] == "succeeded"
            assert [(c.url.host, c.headers["authorization"]) for c in api_calls.calls] == [(host, f"Bearer {key}")]


def test_paid_image_engines_never_run_unasked(tmp_path, api_calls):
    class Down(ArtStub):
        def health(self):
            return {"engine": "codex-cli", "ok": False, "error": "signed out"}

    # Codex is down: Spriten reports that instead of spending money.
    with TestClient(create_app(_paid_config(tmp_path / "a"), engines={"codex-cli": Down()})) as client:
        res = client.post("/v1/projects", json={"name": "x"})
        assert res.status_code == 503 and res.json()["code"] == "ENGINE_UNAVAILABLE"
        res = client.post("/v1/projects", json={"name": "x", "engine": "openai-api", "localOnly": True})
        assert res.status_code == 503
    with TestClient(create_app(_paid_config(tmp_path / "b", allow=False), engines={"codex-cli": ArtStub()})) as client:
        res = client.post("/v1/projects", json={"name": "x", "engine": "openai-api"})
        assert res.status_code == 503 and "allow_metered" in res.json()["message"]
    # Listed first, it is the default.
    cfg = _paid_config(tmp_path / "c", image=("opencode-api", "codex-cli"))
    with TestClient(create_app(cfg, engines={"codex-cli": ArtStub()})) as client:
        assert client.post("/v1/projects", json={"name": "x"}).json()["engineId"] == "opencode-api"
        # A project on another engine still never falls back to it.
        pid = client.post("/v1/projects", json={"name": "y", "engine": "codex-cli"}).json()["id"]
    with TestClient(create_app(cfg, engines={"codex-cli": Down()})) as client:
        res = client.post("/v1/generations", json={"projectId": pid, "prompt": "chest"})
        assert res.status_code == 503 and res.json()["code"] == "ENGINE_UNAVAILABLE"
    assert api_calls.calls == []


def test_daily_limit_stops_paid_requests(tmp_path, api_calls):
    cfg = _paid_config(tmp_path)
    cfg = replace(cfg, engines=replace(cfg.engines, paid_images_per_day=3))
    elements = {"elements": ["flame", "smoke", "shard", "leaf", "rune"]}
    with TestClient(create_app(cfg, engines={"codex-cli": ArtStub()})) as client:
        pid = _project(client, engine="openai-api")
        # Five images, two at a time: exactly three may leave.
        pack = client.post("/v1/vfx/elements", json={"projectId": pid, **elements}).json()["elementPackId"]
        doc = _poll(client, f"/v1/vfx/elements/{pack}")
        assert doc["status"] == "failed" and doc["error"]["code"] == "QUOTA_EXCEEDED", doc
        assert "paid_images_per_day" in json.dumps(doc["error"]["hint"])
        assert len(api_calls.calls) == 3
        assert client.get("/v1/status").json()["paidToday"]["images"] == {"used": 3, "limit": 3}
        # Engines without an API key keep working.
        free = client.post("/v1/vfx/elements", json={"projectId": _project(client, engine="codex-cli"), **elements})
        assert _poll(client, f"/v1/vfx/elements/{free.json()['elementPackId']}")["status"] == "succeeded"
    # A restart does not reset the count; a new day does.
    with TestClient(create_app(cfg, engines={"codex-cli": ArtStub()})) as client:
        run = lambda: _poll(client, "/v1/generations/" + client.post("/v1/generations", json={"projectId": pid, "prompt": "x"}).json()["generationId"])
        assert run()["status"] == "failed" and len(api_calls.calls) == 3
        client.app.state.service.db.execute("UPDATE audit_events SET ts='2020-01-01T00:00:00Z' WHERE kind='paid_image'")
        assert run()["status"] == "succeeded" and len(api_calls.calls) == 4

    cfg_file = tmp_path / "spriten.toml"
    for bad in ("-1", "true", '"9"', "1.5"):
        cfg_file.write_text(f"[engines]\npaid_images_per_day = {bad}\n")
        with pytest.raises(ConfigError, match="paid_images_per_day"):
            load_config(cfg_file)


def test_doctor_smoke_never_uses_a_paid_engine(tmp_path, api_calls, monkeypatch, capsys):
    from spriten import cli

    stub = ArtStub()
    real = cli.get_image_engine
    monkeypatch.setattr(cli, "get_image_engine", lambda name, cfg: stub if name == "codex-cli" else real(name, cfg))
    cfg_file = tmp_path / "spriten.toml"
    (tmp_path / "spriten.local.toml").write_text('[keys]\nopenai = "sk-openai-secret"\n')
    for engines, code, drawn in (('["openai-api", "codex-cli"]', 0, 1), ('["openai-api"]', 1, 0)):
        cfg_file.write_text(f"[engines]\nimage = {engines}\nallow_metered = true\npaid_images_per_day = 0\n")
        stub.calls = 0
        assert cli.main(["doctor", "--smoke", "--json", "--config", str(cfg_file)]) == code
        report = json.loads(capsys.readouterr().out)
        assert report["checks"]["engines"]["engines"]["openai-api"]["ok"] is True
        assert stub.calls == drawn and api_calls.calls == []


def test_claude_limit_and_recovery_after_a_failed_check(tmp_path, monkeypatch):
    replies = [httpx.Response(503)]
    sent = []

    def post(url, **kw):
        sent.append(kw["json"])
        reply = replies.pop(0) if replies else httpx.Response(
            200, json={"content": [{"type": "text", "text": '{"promptBlock": "from claude"}'}], "usage": {"input_tokens": 1, "output_tokens": 1}}
        )
        reply.request = httpx.Request("POST", url)
        return reply

    monkeypatch.setattr("spriten.engines.claude_api.httpx.post", post)
    monkeypatch.delenv("SPRITEN_OFFLINE", raising=False)
    monkeypatch.delenv("SPRITEN_CLAUDE_MODEL", raising=False)
    cfg = _paid_config(tmp_path)
    cfg = replace(
        cfg,
        engines=replace(cfg.engines, paid_texts_per_day=4),
        claude=ClaudeConfig(model="m"),
        keys=KeysConfig(anthropic="sk-ant-secret"),
    )
    with TestClient(create_app(cfg, engines={"codex-cli": StubEngine()})) as client:
        def lock_style():
            style = client.post(f"/v1/projects/{_project(client)}/style", json={"description": "misty harbour"}).json()
            assert style["status"] == "completed", style
            return "from claude" in json.dumps(style)

        assert lock_style() is False  # the check failed
        assert lock_style() is True  # checked again, then asked: three requests so far
        assert lock_style() is True
        assert lock_style() is False and len(sent) == 4  # limit reached: built-in text, nothing sent


def test_claude_through_opencode(tmp_path, monkeypatch):
    calls = []

    def post(url, **kw):
        calls.append((url, kw["headers"]))
        body = {"content": [{"type": "text", "text": '{"summary": "misty"}'}], "usage": {"input_tokens": 9, "output_tokens": 1, "cost": 0.002}}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr("spriten.engines.claude_api.httpx.post", post)
    monkeypatch.delenv("SPRITEN_OFFLINE", raising=False)
    monkeypatch.delenv("SPRITEN_CLAUDE_MODEL", raising=False)
    base = replace(_paid_config(tmp_path), claude=ClaudeConfig(model="claude-haiku-5-5", provider="opencode"))
    for plan, path in (("balance", ""), ("go", "/go")):
        calls.clear()
        cfg = replace(base, data_dir=tmp_path / plan, opencode=OpenCodeConfig(plan=plan))
        with TestClient(create_app(cfg, engines={"codex-cli": StubEngine()})) as client:
            pid = _project(client)
            style = client.post(f"/v1/projects/{pid}/style", json={"description": "misty harbour"}).json()
            assert style["status"] == "completed", style
            usage = client.get("/v1/usage").json()["byEngine"]["opencode-api"]
        assert {url for url, _ in calls} == {f"https://opencode.ai/inference{path}/anthropic/v1/messages"}
        for _, headers in calls:
            assert headers["authorization"] == "Bearer oc-opencode-secret" and "x-api-key" not in headers
            assert headers["x-opencode-session"].startswith("ses_") and headers["user-agent"].startswith("spriten/")
        assert usage["runs"] == 2 and usage["images"] == 0 and usage["reportedCostUsd"] == pytest.approx(0.004)


def _fake_agy(tmp_path: Path) -> AgyCliEngine:
    """An `agy` that acts out the case named in the prompt."""
    fake, brain = tmp_path / "agy", tmp_path / "brain"
    fake.write_text(
        f"""#!{sys.executable}
import json, os, shutil, sys
from pathlib import Path
if sys.argv[1] == "usage":
    sys.exit(1 if os.path.exists({str(tmp_path / "signed-out")!r}) else 0)
prompt = sys.argv[sys.argv.index("-p") + 1]
Path({str(tmp_path / "last.json")!r}).write_text(json.dumps({{"argv": sys.argv, "files": sorted(os.listdir("."))}}))
cid = "0981fa68-98ac-4d74-bedb-0c4b56cdb6fa"
said = "Here is the image."
folder = Path({str(brain)!r}) / cid
shutil.rmtree(folder, ignore_errors=True); folder.mkdir(parents=True)
if "CASE quota" in prompt:
    said = "`ResourceExhausted, HTTP 429`: Your quota will reset after `1h2m3s`."
elif "CASE declined" in prompt:
    said = "I cannot create this."
elif "CASE escape" in prompt:
    cid = "../../outside"
elif "CASE crash" in prompt:
    sys.exit("boom")
else:
    shutil.copyfile({str(tmp_path / "art.jpg")!r}, folder / "art_1.jpg")
print(json.dumps({{"conversation_id": cid, "status": "SUCCESS", "response": said, "usage": {{"total_tokens": 7}}}}))
"""
    )
    fake.chmod(0o755)
    Image.new("RGB", (64, 36), (200, 90, 40)).save(tmp_path / "art.jpg")
    return AgyCliEngine(AgyConfig(binary=str(fake), timeout_s=10), brain=brain)


def test_agy_makes_images_and_waits_out_its_quota(tmp_path, monkeypatch):
    engine = _fake_agy(tmp_path)
    assert engine.health()["ok"] is True
    ref = tmp_path / "ref.png"
    Image.new("RGB", (8, 8)).save(ref)

    def run(prompt, **kw):
        return engine.generate(ImageRequest(prompt=prompt, out_dir=tmp_path / "out", **kw))

    raw = run("/logout a chest", width=1024, height=576, reference_images=[ref], reference_notes=["STYLE only"])
    with Image.open(raw.path) as img:
        assert img.format == "PNG" and img.size == (64, 36)
    assert (raw.engine, raw.tokens) == ("agy-cli", 7)
    last = json.loads((tmp_path / "last.json").read_text())
    assert last["files"] == ["reference-1.png"]
    sent = last["argv"][last["argv"].index("-p") + 1]
    assert "16:9" in sent and "reference-1.png: STYLE only" in sent and not sent.startswith("/")
    assert "--dangerously-skip-permissions" not in last["argv"] and "--disable-slash-commands" in last["argv"]

    for case, code in (("declined", "INVALID_OUTPUT"), ("escape", "INVALID_OUTPUT"), ("crash", "ENGINE_ERROR")):
        with pytest.raises(EngineError) as exc:
            run(f"CASE {case}")
        assert exc.value.code == code, case

    with pytest.raises(EngineError) as exc:
        run("CASE quota")
    assert exc.value.code == "RATE_LIMITED"
    assert "used up until" in engine.health()["error"]
    (tmp_path / "last.json").unlink()
    with pytest.raises(EngineError):
        run("a chest")
    assert not (tmp_path / "last.json").exists()  # not even tried
    now = time.time()
    monkeypatch.setattr("spriten.engines.agy_cli.time.time", lambda: now + 3600 + 2 * 60 + 4)
    assert engine.health()["ok"] is True and run("a chest").path.is_file()

    (tmp_path / "signed-out").touch()
    assert "agy login" in engine.health()["error"]


def test_agy_is_remote_and_optional(tmp_path):
    cfg = make_config(tmp_path)
    cfg = replace(cfg, engines=replace(cfg.engines, image=("codex-cli", "agy-cli"), remote_engines=REMOTE_ENGINES))
    engines = {"codex-cli": ArtStub(), "agy-cli": _fake_agy(tmp_path)}
    with TestClient(create_app(cfg, engines=engines)) as client:
        assert client.post("/v1/projects", json={"name": "x"}).json()["engineId"] == "codex-cli"
        assert client.post("/v1/projects", json={"name": "x", "engine": "agy-cli", "localOnly": True}).status_code == 503
        pid = _project(client, engine="agy-cli")
        gid = client.post("/v1/generations", json={"projectId": pid, "prompt": "chest"}).json()["generationId"]
        gen = _poll(client, f"/v1/generations/{gid}")
        audit = client.get("/v1/audit", params={"projectId": pid}).json()
        assert audit["summary"]["remoteEngineCalls"] == 1, gen
        metered = client.get("/v1/usage").json()["byEngine"]["agy-cli"]["meteredRuns"]
        assert metered == 0


# --- image steps ----------------------------------------------------------
def test_chroma_key_avoids_the_art_colors_and_clears_enclosed_gaps():
    assert chroma.choose_key(["#FF20F0", "#301030"]) == "green"
    assert chroma.choose_key(["#10F010", "#103010"]) == "magenta"
    assert chroma.choose_key(None, "purple arcane blast") == "green"

    img = Image.new("RGB", (300, 300), (246, 12, 238))  # engines rarely hit the exact key
    d = ImageDraw.Draw(img)
    d.ellipse([60, 60, 240, 240], fill=(240, 200, 60))
    d.ellipse([120, 120, 180, 180], fill=(246, 12, 238))
    out = chroma.key_out(img, "magenta")
    assert out.method == "chroma"
    alpha = _alpha(out.image)
    assert alpha[150, 150] == 0 and alpha[0, 0] == 0 and alpha[90, 150] == 255

    # A thin smoke edge tinted by JPEG compression goes; purple art away from the edge stays.
    tinted = Image.new("RGB", (300, 300), (255, 0, 255))
    td = ImageDraw.Draw(tinted)
    td.rectangle([60, 60, 240, 240], fill=(190, 90, 180))
    td.rectangle([63, 63, 237, 237], fill=(90, 80, 90))
    td.rectangle([120, 120, 180, 180], fill=(190, 90, 180))
    alpha = _alpha(chroma.key_out(tinted, "magenta").image)
    assert alpha[150, 61] == 0 and alpha[150, 100] == 255 and alpha[150, 150] == 255

    # Another plain background: only the part connected to the border goes.
    white = Image.new("RGB", (300, 300), (252, 252, 252))
    ImageDraw.Draw(white).ellipse([60, 60, 240, 240], fill=(40, 60, 160))
    ImageDraw.Draw(white).ellipse([120, 120, 180, 180], fill=(252, 252, 252))
    out = chroma.key_out(white, "magenta")
    assert out.method == "border" and _alpha(out.image)[150, 150] == 255 and _alpha(out.image)[0, 0] == 0


def test_effect_sheet_keeps_register_and_reports_bad_frames():
    sheet = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
    d = ImageDraw.Draw(sheet)
    for i in range(9):
        r, c = divmod(i, 3)
        cx, cy = c * 200 + 100 + i * 4, r * 200 + 100  # drifts right by 4 px per frame
        d.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill=(240, 120, 40, 255))
    # A spark of frame 1 that reaches into cell 2 must stay with frame 1.
    d.rectangle([170, 95, 210, 105], fill=(255, 255, 255, 255))
    got = vfx_sheet.slice_effect_sheet(sheet, 9)
    assert got.defects == []
    assert (np.asarray(got.cells[0])[:, :, :3] == 255).all(axis=2).sum() == 41 * 11
    assert not (np.asarray(got.cells[1])[:, :, :3] == 255).all(axis=2).any()
    frames, colors = vfx_sheet.finish_frames(got.cells, 64, PALETTE)
    centers = [np.nonzero(_alpha(f))[1].mean() for f in frames[1:]]
    steps = np.diff(centers)
    assert (steps > 0).all() and np.ptp(steps) < 1.0
    assert set().union(*map(_colors, frames)) <= set(PALETTE) and colors == PALETTE

    d.rectangle([20, 90, 580, 110], fill=(255, 255, 255, 255))  # joins the first row
    d.rectangle([400, 400, 600, 600], fill=(0, 0, 0, 0))  # empties the last cell
    flags = {x["frame"]: x["flags"] for x in vfx_sheet.slice_effect_sheet(sheet, 9).defects}
    assert flags[9] == ["empty"] and any("joined" in f for f in flags.values())


def _noisy_hills(width: int, height: int) -> Image.Image:
    rng = np.random.default_rng(3)
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    xs = np.arange(width)
    ridge = (height * 0.5 + 14 * np.sin(xs / 17.0) + 9 * np.sin(xs / 7.0 + 1)).astype(int)
    for x in range(width):
        arr[ridge[x] :, x, :3] = rng.integers(40, 160, (height - ridge[x], 3))
        arr[ridge[x] :, x, 3] = 255
    return Image.fromarray(arr, "RGBA")


def test_wrap_horizontal_makes_edges_continue_without_new_colors():
    src = _noisy_hills(240, 90)
    out = parallax.wrap_horizontal(src, 200)
    a, s = np.asarray(out), np.asarray(src)
    assert out.size == (200, 90)
    # Column 0 is the original neighbor of the last column, unless the cut is at x=0.
    assert (a[:, 199] == s[:, 199]).all()
    continued = (a[:, 0] == s[:, 200]).all(axis=1)
    assert continued.mean() > 0.8
    assert set(map(tuple, a.reshape(-1, 4))) <= set(map(tuple, s.reshape(-1, 4)))
    with pytest.raises(ValueError):
        parallax.wrap_horizontal(src, 240)


def test_element_frames_loop_and_only_use_available_elements():
    leaf = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(leaf).polygon([(32, 4), (56, 40), (32, 60), (8, 40)], fill=(56, 183, 100, 255))
    # Every preset must render, even when the pack lacks its preferred element.
    for preset in vfx_elements.PRESETS:
        r = vfx_elements.render_element_frames(
            preset, {"leaf": leaf}, size=48, frame_count=6, loop=True, seed=1, palette=PALETTE
        )
        assert r["elementsUsed"] == ["leaf"], preset
        assert any(_alpha(f).any() for f in r["frames"]), preset
        assert set().union(*map(_colors, r["frames"])) <= set(PALETTE), preset
        assert set(np.unique(np.stack([_alpha(f) for f in r["frames"]]))) <= {0, 255}, preset
    for preset in ("flame", "leaf", "rune", "aura", "rain"):
        frames = vfx_elements.render_element_frames(
            preset, {"leaf": leaf}, size=64, frame_count=12, loop=True, seed=1, palette=PALETTE
        )["frames"]
        diffs = [np.abs(np.asarray(a, float) - np.asarray(b, float)).mean() for a, b in zip(frames, frames[1:])]
        wrap = np.abs(np.asarray(frames[-1], float) - np.asarray(frames[0], float)).mean()
        assert wrap <= max(diffs) * 1.3, preset


# --- service and HTTP -----------------------------------------------------
class ArtStub(StubEngine):
    """Draws keyed elements, effect sheets and parallax layers."""

    def __init__(self, *, bad_sheets: int = 0, capabilities: Capabilities | None = None):
        super().__init__()
        self.bad_sheets = bad_sheets
        if capabilities is not None:
            self.capabilities = capabilities

    def generate(self, req):
        meta = req.metadata
        kind = next((k for k in ("vfxElement", "effectSheet", "parallaxLayer") if meta.get(k)), None)
        if kind is None:
            return super().generate(req)
        self.calls += 1
        self.requests.append(req)
        key = chroma.KEYS[meta["key"]] if meta.get("key") else (90, 160, 230)
        img = Image.new("RGB", (900, 600), key)
        d = ImageDraw.Draw(img)
        if kind == "vfxElement":
            d.ellipse([300, 150, 600, 450], fill=(230, 120, 60), outline=(40, 30, 50), width=12)
        elif kind == "effectSheet":
            rows, cols = meta["gridRows"], meta["gridCols"]
            cw, ch = 900 / cols, 600 / rows
            bad = self.bad_sheets > 0
            self.bad_sheets -= 1
            for i in range(rows * cols - (1 if bad else 0)):
                r, c = divmod(i, cols)
                rad = min(cw, ch) * (0.12 + 0.25 * math.sin(math.pi * (i + 1) / (rows * cols + 1)))
                cx, cy = (c + 0.5) * cw, (r + 0.5) * ch
                d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(240, 200, 90))
        elif meta["parallaxLayer"] == "sky":
            d.ellipse([600, 60, 720, 180], fill=(250, 240, 180))
        else:
            for x in range(0, 900, 4):
                d.rectangle([x, 380 + 50 * math.sin(x / 90), x + 3, 600], fill=(60, 110 + x % 3 * 12, 70))
        path = req.out_dir / req.filename
        req.out_dir.mkdir(parents=True, exist_ok=True)
        img.save(path)
        return self._return(path, img.size)


@pytest.fixture
def client(tmp_path):
    engine = ArtStub()
    with TestClient(create_app(make_config(tmp_path), engines={"codex-cli": engine})) as c:
        c.engine = engine
        yield c


def _project(client, **extra) -> str:
    res = client.post("/v1/projects", json={"name": "P5", "resolution": "64x64", "palette": PALETTE, **extra})
    assert res.status_code == 201, res.text
    return res.json()["id"]


def _poll(client, url: str) -> dict:
    deadline = time.time() + 30
    while time.time() < deadline:
        body = client.get(url).json()
        if body["status"] in ("succeeded", "failed"):
            return body
        time.sleep(0.03)
    raise AssertionError(f"{url} did not finish")


def _godot(project_dir: Path, script: str) -> str:
    godot = shutil.which("godot")
    if not godot:
        pytest.skip("godot not installed")
    (project_dir / "project.godot").write_text('config_version=5\n[application]\nconfig/name="t"\n')
    (project_dir / "check.gd").write_text(script)
    base = [godot, "--headless", "--path", str(project_dir)]
    subprocess.run([*base, "--import"], capture_output=True, timeout=120)
    run = subprocess.run([*base, "--script", "res://check.gd"], capture_output=True, text=True, timeout=60)
    return run.stdout + run.stderr


def test_element_pack_then_effect_from_it(client):
    pid = _project(client)
    request_id = str(uuid.uuid4())
    body = {"projectId": pid, "elements": ["flame", "shard", "flame"], "size": 64, "requestId": request_id}
    res = client.post("/v1/vfx/elements", json=body)
    assert res.status_code == 202, res.text
    pack_id = res.json()["elementPackId"]
    early = client.post("/v1/vfx", json={"preset": "explosion", "elementPackId": pack_id})
    pack = _poll(client, f"/v1/vfx/elements/{pack_id}")
    assert pack["status"] == "succeeded", pack
    assert early.status_code in (200, 400)  # 400 while still drawing
    assert [e["element"] for e in pack["elements"]] == ["flame", "shard"]
    for item in pack["elements"]:
        with Image.open(item["path"]) as img:
            assert img.size == (64, 64) and _colors(img) <= set(PALETTE)
            assert _alpha(img)[0, 0] == 0 and _alpha(img)[32, 32] == 255
    assert Path(pack["contactSheet"]["path"]).is_file()

    replay = client.post("/v1/vfx/elements", json=body).json()
    assert replay["idempotentReplay"] is True and replay["elementPackId"] == pack_id
    assert client.engine.calls == 2
    clash = client.post("/v1/parallax", json={"projectId": pid, "prompt": "x", "requestId": request_id})
    assert clash.status_code == 400

    vfx = client.post("/v1/vfx", json={"preset": "explosion", "elementPackId": pack_id, "size": 64, "frameCount": 6})
    assert vfx.status_code == 200, vfx.text
    vfx = vfx.json()
    assert vfx["projectId"] == pid and vfx["elementPackId"] == pack_id and vfx["status"] == "succeeded"
    assert vfx["meta"]["elementsUsed"] == ["flame", "shard"] and vfx["meta"]["styleLocked"] is True
    with Image.open(vfx["sheet"]["path"]) as sheet:
        assert sheet.size == (64 * 6, 64) and _colors(sheet) <= set(PALETTE)
    assert client.engine.calls == 2  # reusing a pack costs no image

    other = _project(client)
    res = client.post("/v1/vfx", json={"preset": "flame", "elementPackId": pack_id, "projectId": other})
    assert res.status_code == 400
    assert client.post("/v1/vfx", json={"preset": "flame", "elementPackId": "vep_x"}).status_code == 404
    for bad in ([], ["fire"], "flame"):
        assert client.post("/v1/vfx/elements", json={"projectId": pid, "elements": bad}).status_code == 400
    assert client.get(f"/v1/vfx/elements?projectId={other}").json()["count"] == 0
    usage = client.get("/v1/usage").json()["byEngine"]["codex-cli"]
    assert usage["images"] == 2


def test_ai_effect_retries_a_bad_sheet_and_fails_cleanly(client):
    pid = _project(client)
    client.engine.bad_sheets = 1
    vid = client.post(
        "/v1/vfx/ai", json={"projectId": pid, "prompt": "fire burst", "frameCount": 6, "size": 64, "loop": True}
    ).json()["vfxId"]
    vfx = _poll(client, f"/v1/vfx/{vid}")
    assert vfx["status"] == "succeeded", vfx
    assert vfx["preset"] == "ai" and len(vfx["frames"]) == 6 and vfx["meta"]["attempts"] == 2
    assert vfx["loop"] is True and vfx["webm"]["hasAlpha"] is True
    with zipfile.ZipFile(vfx["zip"]["path"]) as zf:
        assert {"frames/frame-006.png", "godot/effect_frames.tres"} <= set(zf.namelist())

    client.engine.bad_sheets = 2
    vid = client.post("/v1/vfx/ai", json={"projectId": pid, "prompt": "fire burst"}).json()["vfxId"]
    vfx = _poll(client, f"/v1/vfx/{vid}")
    assert vfx["status"] == "failed" and vfx["error"]["code"] == "INVALID_OUTPUT"
    assert vfx["error"]["hint"]["details"]["defects"] == [{"frame": 9, "flags": ["empty"]}]
    assert vfx["frames"] == [] and vfx["sheet"] is None
    assert {v["status"] for v in client.get(f"/v1/vfx?projectId={pid}").json()["vfx"]} == {"succeeded", "failed"}

    assert client.post("/v1/vfx/ai", json={"projectId": pid, "prompt": "x", "frameCount": 7}).status_code == 400
    assert client.post("/v1/vfx/ai", json={"projectId": pid}).status_code == 400
    assert client.post("/v1/vfx/ai", json={"projectId": "prj_x", "prompt": "x"}).status_code == 404


def test_parallax_layers_repeat_and_load_in_godot(client, tmp_path):
    pid = _project(client)
    res = client.post(
        "/v1/parallax", json={"projectId": pid, "prompt": "pine forest at dusk", "layers": 4, "size": "320x180"}
    )
    assert res.status_code == 202, res.text
    doc = _poll(client, f"/v1/parallax/{res.json()['parallaxId']}")
    assert doc["status"] == "succeeded", doc
    assert [layer["name"] for layer in doc["layers"]] == ["sky", "far", "mid", "near"]
    scrolls = [layer["scroll"] for layer in doc["layers"]]
    assert scrolls == sorted(scrolls)
    for i, layer in enumerate(doc["layers"]):
        with Image.open(layer["path"]) as img:
            assert img.size == (320, 180) and _colors(img) <= set(PALETTE)
            alpha = _alpha(img)
        assert layer["seam"]["ok"] is True, layer
        assert (alpha == 255).all() if i == 0 else (alpha[0] == 0).all() and (alpha[-1] == 255).all()
    # Layers after the sky get it as a color reference.
    assert [len(r.reference_images) for r in client.engine.requests] == [0, 1, 1, 1]

    game = tmp_path / "game"
    game.mkdir()
    with zipfile.ZipFile(doc["zip"]["path"]) as zf:
        zf.extractall(game)
    assert json.loads((game / "parallax.json").read_text())["width"] == 320
    out = _godot(
        game,
        "extends SceneTree\nfunc _init():\n"
        '    var n = load("res://godot/parallax.tscn").instantiate()\n'
        '    print("LAYERS:", n.get_child_count(), " ", n.get_child(3).get_class(), " ", n.get_child(3).repeat_size, " ", n.get_child(3).get_child(0).texture.get_size())\n'
        "    n.free()\n    quit(0)\n",
    )
    assert "LAYERS:4 Parallax2D (320.0, 0.0) (320.0, 180.0)" in out, out

    for bad in ({"layers": 1}, {"layers": 6}, {"size": "100x100"}):
        assert client.post("/v1/parallax", json={"projectId": pid, "prompt": "x", **bad}).status_code == 400
    assert client.get("/v1/parallax/plx_x").status_code == 404


def test_img2img_engines_get_no_guides_or_reference_layers(tmp_path):
    engine = ArtStub(capabilities=Capabilities(seed=True, reference_images=True, structure_guide=False))
    with TestClient(create_app(make_config(tmp_path), engines={"codex-cli": engine})) as client:
        pid = _project(client)
        vid = client.post("/v1/vfx/ai", json={"projectId": pid, "prompt": "spark", "frameCount": 4}).json()["vfxId"]
        plx = client.post("/v1/parallax", json={"projectId": pid, "prompt": "hills", "layers": 2}).json()["parallaxId"]
        assert _poll(client, f"/v1/vfx/{vid}")["status"] == "succeeded"
        assert _poll(client, f"/v1/parallax/{plx}")["status"] == "succeeded"
        assert all(not r.reference_images for r in engine.requests)
        assert len({r.seed for r in engine.requests}) > 1
