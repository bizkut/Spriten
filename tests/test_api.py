from __future__ import annotations

import time
from urllib.parse import urlparse

from fastapi.testclient import TestClient

from spriten.server.app import create_app

from .helpers import PALETTE, StubEngine, make_config


def _poll(client: TestClient, gid: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/v1/generations/{gid}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("succeeded", "failed", "cancelled"):
            return body
        time.sleep(0.02)
    raise AssertionError("generation did not finish")


def test_http_flow_and_validation(tmp_path):
    cfg = make_config(tmp_path)
    app = create_app(cfg, engines={"codex-cli": StubEngine()})
    with TestClient(app) as client:
        assert client.get("/health").json()["ok"] is True

        status = client.get("/v1/status").json()
        assert status["ok"] is True
        assert status["engines"]["codex-cli"]["ok"] is True
        assert client.get("/v1/credits").json()["ok"] is True

        engines = client.get("/v1/engines").json()["engines"]
        assert engines[0]["name"] == "codex-cli"
        assert engines[0]["remote"] is True
        assert engines[0]["capabilities"]["reference_images"] is True

        bad = client.post("/v1/projects", json={"name": "Bad", "artStyle": "nope"})
        assert bad.status_code == 400
        body = bad.json()
        assert body["code"] == "VALIDATION_FAILED"
        assert body["hint"]["details"]["field"] == "artStyle"

        missing = client.post("/v1/projects", json={"description": "no name"})
        assert missing.status_code == 400
        assert missing.json()["code"] == "VALIDATION_FAILED"

        created = client.post(
            "/v1/projects",
            json={
                "name": "HTTP Game",
                "resolution": "64x64",
                "palette": list(PALETTE),
            },
        )
        assert created.status_code == 201, created.text
        project = created.json()
        assert project["name"] == "HTTP Game"
        assert project["id"].startswith("prj_")

        listed = client.get("/v1/projects").json()["projects"]
        assert any(p["id"] == project["id"] for p in listed)

        gen_resp = client.post(
            "/v1/generations",
            json={"projectId": project["id"], "prompt": "wooden chest", "variantCount": 1},
        )
        assert gen_resp.status_code == 202, gen_resp.text
        gid = gen_resp.json()["generationId"]

        gen = _poll(client, gid)
        assert gen["status"] == "succeeded", gen
        assert gen["spriteId"].startswith("spr_")
        assert len(gen["variants"]) == 1

        url = gen["variants"][0]["url"]
        path = urlparse(url).path
        assert path.startswith("/files/projects/")
        served = client.get(path)
        assert served.status_code == 200
        assert served.headers["content-type"] == "image/png"

        # static file endpoint must not expose db or escape projects/
        assert client.get("/files/spriten.db").status_code == 404
        assert client.get("/files/projects/%2e%2e/%2e%2e/spriten.db").status_code == 404

        sel = client.post(
            "/v1/generations/select",
            json={"spriteId": gen["spriteId"], "index": 1},
        )
        assert sel.status_code == 200
        assert sel.json()["selectedVariantId"] == gen["variants"][0]["id"]

        sprites = client.get(f"/v1/sprites?projectId={project['id']}").json()["sprites"]
        assert len(sprites) == 1

        usage = client.get("/v1/usage?since=24h").json()
        assert usage["totals"]["images"] == 1

        nf = client.get("/v1/projects/prj_nope")
        assert nf.status_code == 404
        assert nf.json()["code"] == "RESOURCE_NOT_FOUND"


def test_http_idempotent_request_id(tmp_path):
    cfg = make_config(tmp_path)
    app = create_app(cfg, engines={"codex-cli": StubEngine()})
    with TestClient(app) as client:
        pid = client.post("/v1/projects", json={"name": "P"}).json()["id"]
        req_id = "123e4567-e89b-12d3-a456-426614174000"
        body = {"projectId": pid, "prompt": "chest", "requestId": req_id}
        a = client.post("/v1/generations", json=body)
        assert a.status_code == 202
        b = client.post("/v1/generations", json=body)
        assert b.status_code == 200
        assert b.json()["generationId"] == a.json()["generationId"]
        assert b.json()["idempotentReplay"] is True
