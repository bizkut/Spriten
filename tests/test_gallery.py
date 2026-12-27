from __future__ import annotations

import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from spriten.engines.base import EngineError
from spriten.server.app import create_app
from spriten.server.errors import APIError

from .helpers import StubEngine, make_config, make_service
from .test_audio import FakeAudio


def _done(svc, gid):
    deadline = time.time() + 30
    while (job := svc.db.query_one("SELECT * FROM jobs WHERE generation_id=?", (gid,)))["status"] in ("queued", "running"):
        assert time.time() < deadline, job
        time.sleep(0.03)
    return job


def _files(svc):
    root = svc.store.root
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and not p.name.startswith("spriten.db")}


def _sprite(svc, pid, prompt="fox"):
    made = svc.generate_sprite({"projectId": pid, "prompt": prompt, "variantCount": 2})
    assert _done(svc, made["generationId"])["status"] == "succeeded"
    return svc.get_generation(made["generationId"])["spriteId"]


@pytest.fixture
def svc(tmp_path):
    service = make_service(tmp_path)[3]
    service.config = replace(service.config, engines=replace(service.config.engines, sound=("codex-sound",)))
    service._audio_engines["codex-sound"] = FakeAudio("codex-sound")
    service.start()
    yield service
    service.stop()


def _full_project(svc, name="p"):
    pid = svc.create_project({"name": name, "resolution": "64x64"})["id"]
    sprite = _sprite(svc, pid)
    walk = svc.generate_animation(sprite, {"type": "walk", "direction": "right", "frameCount": 4})
    made = [walk, svc.generate_sound({"projectId": pid, "prompt": "coin", "variations": 2}),
            svc.generate_music({"projectId": pid, "prompt": "town", "durationSeconds": 2})]  # fmt: skip
    for job in made:
        assert _done(svc, job["generationId"])["status"] == "succeeded"
    svc.create_vfx({"projectId": pid, "preset": "flame", "size": 64})
    pack = svc.generate_tile({"projectId": pid, "prompt": "grass", "tileSize": "32x32"})["packId"]
    svc.create_map({"projectId": pid, "width": 6, "height": 6, "packId": pack})
    svc.export_character_package(sprite, {"engine": "godot", "animations": [walk["animationId"]]})
    return pid, sprite, pack


def test_gallery_lists_everything_and_every_delete_is_exact(svc):
    empty = _files(svc)
    pid, sprite, pack = _full_project(svc)
    alone = _files(svc)
    other, *_ = _full_project(svc, "other")
    others = _files(svc) - alone

    page = svc.get_gallery(pid)
    cards = {c["type"]: c for c in page["items"]}
    assert set(cards) == {"sprite", "animation", "sound", "music", "effect", "tiles", "map"} and page["jobs"] == []
    for item in page["items"]:
        assert Path(item["folder"]).is_dir()
        links = item["images"] + item["files"] + item["audio"] + [f for a in item["audio"] for f in a["files"]]
        assert links and all(x["url"].startswith("/files/") and Path(x["path"]).is_file() for x in links)
    assert [i["selected"] for i in cards["sprite"]["images"]].count(True) == 1

    with pytest.raises(APIError, match="used by 1 map"):
        svc.delete_asset("tiles", pack)
    for kind in ("map", "tiles", "sound", "music", "effect", "sprite"):
        folder = cards[kind]["folder"]
        before = _files(svc)
        svc.delete_asset(kind, cards[kind]["id"])
        assert not Path(folder).exists() and before > _files(svc) >= others
    # The sprite took its animation and exported package with it.
    assert svc.get_gallery(pid)["items"] == [] and _files(svc) == others | empty
    assert not svc.db.query("SELECT 1 FROM generations WHERE project_id=?", (pid,))
    assert not svc.db.query("SELECT 1 FROM files WHERE instr(rel_path, ?)", (pid,))
    assert svc.get_usage()["totals"]["runs"] > 0  # what was spent is not forgotten

    assert len(svc.get_gallery(other)["items"]) == 7
    svc.delete_project(other)
    assert _files(svc) == empty and [p["id"] for p in svc.list_projects()["projects"]] == [pid]
    for table in ("sprites", "animations", "tiles", "maps", "vfx", "sounds", "music", "variants", "jobs"):
        assert not svc.db.query(f"SELECT 1 FROM {table}"), table
    with pytest.raises(APIError, match="not found"):
        svc.delete_asset("sprite", sprite)


def test_running_work_is_protected_and_queued_work_can_be_cancelled(svc):
    pid = svc.create_project({"name": "p"})["id"]
    engine = svc._engines["codex-cli"]
    engine.gate = threading.Event()
    first = svc.generate_sprite({"projectId": pid, "prompt": "one"})["generationId"]
    second = svc.generate_sprite({"projectId": pid, "prompt": "two"})["generationId"]
    while svc.db.query_one("SELECT status FROM jobs WHERE generation_id=?", (first,))["status"] != "running":
        time.sleep(0.02)
    assert [j["status"] for j in svc.get_gallery(pid)["jobs"]] == ["running", "queued"]
    for refused in (lambda: svc.cancel_job(first), lambda: svc.delete_project(pid), lambda: svc.dismiss_job(second)):
        with pytest.raises(APIError) as exc:
            refused()
        assert exc.value.code == "JOB_IN_PROGRESS"
    assert svc.cancel_job(second)["status"] == "cancelled"
    engine.gate.set()
    assert _done(svc, first)["status"] == "succeeded"
    time.sleep(0.6)  # long enough for the worker to look for more work
    assert engine.calls == 1 and svc.cancel_job(first)["status"] == "succeeded"
    svc.dismiss_job(second)
    page = svc.get_gallery(pid)
    assert page["jobs"] == [] and [c["type"] for c in page["items"]] == ["sprite"]


def test_failed_jobs_keep_finished_takes(svc):
    pid = svc.create_project({"name": "p"})["id"]
    audio = svc._audio_engines["codex-sound"]
    make = audio.generate

    def second_fails(req):
        if audio.requests:
            raise EngineError("ENGINE_ERROR", "broke")
        return make(req)

    audio.generate = second_fails
    partly = svc.generate_sound({"projectId": pid, "prompt": "a", "variations": 2})
    nothing = svc.generate_sound({"projectId": pid, "prompt": "b"})
    for job in (partly, nothing):
        assert _done(svc, job["generationId"])["status"] == "failed"
    page = svc.get_gallery(pid)
    assert [(c["id"], c["error"], len(c["audio"])) for c in page["items"]] == [(partly["soundId"], "broke", 1)]
    assert [j["generationId"] for j in page["jobs"]] == [nothing["generationId"]]
    svc.dismiss_job(nothing["generationId"])
    assert svc.list_sounds(pid)["count"] == 1


def test_damaged_entry_is_shown_and_deletable(svc):
    pid = svc.create_project({"name": "p"})["id"]
    sprite = _sprite(svc, pid)
    good = _sprite(svc, pid, "owl")
    svc.db.execute("UPDATE sprites SET meta_json='{' WHERE id=?", (sprite,))
    assert {c["title"] for c in svc.get_gallery(pid)["items"]} == {"Unreadable entry", "owl"}
    svc.delete_asset("sprite", sprite)
    assert [c["id"] for c in svc.get_gallery(pid)["items"]] == [good]


def test_page_is_served_and_other_websites_are_refused(tmp_path):
    cfg = make_config(tmp_path)
    cfg = replace(cfg, server=replace(cfg.server, allowed_hosts=("art.example",)))
    with TestClient(create_app(cfg, engines={"codex-cli": StubEngine()}), base_url="http://127.0.0.1:8787") as client:
        page = client.get("/")
        assert page.status_code == 200 and "default-src 'self'" in page.headers["content-security-policy"]
        for name in ("gallery.js", "gallery.css", "gallery.svg"):
            assert f"/{name}" in page.text and client.get(f"/{name}").status_code == 200
        assert client.get("/gallery.py").status_code == 400

        pid = client.post("/v1/projects", json={"name": "p"}).json()["id"]
        url = f"/v1/projects/{pid}"
        for origin, host in (
            ("https://evil.example", None),
            ("null", None),
            ("http://127.0.0.1:9999", None),  # another program on this computer
            ("http://evil.example:8787", "evil.example:8787"),  # DNS rebinding
            ("http://[bad", None),
        ):
            headers = {"origin": origin, **({"host": host} if host else {})}
            refused = client.delete(url, headers=headers)
            assert refused.status_code == 403 and refused.json()["code"] == "ORIGIN_REFUSED", origin
        assert client.get(f"{url}/gallery").json()["project"]["name"] == "p"
        for origin, host in (
            ("http://127.0.0.1:8787", "127.0.0.1:8787"),
            ("http://localhost:8787", "localhost:8787"),
            ("https://art.example", "art.example"),
        ):
            made = client.post("/v1/projects", json={"name": "q"}, headers={"origin": origin, "host": host})
            assert made.status_code == 201, origin
        assert client.delete(url).json()["deleted"] is True  # scripts send no origin
        assert client.get(f"{url}/gallery").status_code == 404
