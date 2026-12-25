from __future__ import annotations

import threading
from pathlib import Path

from PIL import Image, ImageDraw

from spriten.config import Config, EnginesConfig, ServerConfig
from spriten.engines.base import Capabilities, RawImage
from spriten.server.db import Database
from spriten.server.service import Service
from spriten.server.store import Store

PALETTE = [
    "#1A1C2C", "#5D275D", "#B13E53", "#EF7D57", "#FFCD75", "#A7F070", "#38B764",
    "#257179", "#29366F", "#3B5DC9", "#41A6F6", "#73EFF7", "#F4F4F4", "#94B0C2",
    "#566C86", "#333C57",
]


class StubEngine:
    name = "codex-cli"
    capabilities = Capabilities(
        seed=False,
        negative_prompt=False,
        reference_images=True,
        structure_guide=True,
        rgba=False,
        deterministic=False,
    )

    def __init__(self, *, fail_with=None, gate: threading.Event | None = None):
        self.fail_with = fail_with
        self.gate = gate
        self.calls = 0
        self.outputs: list[Path] = []

    def health(self) -> dict:
        return {"engine": self.name, "ok": True, "version": "stub", "login": "stub", "image_generation": True}

    def generate(self, req) -> RawImage:
        self.calls += 1
        if self.gate is not None:
            self.gate.wait(timeout=10)
        if self.fail_with is not None:
            raise self.fail_with
        req.out_dir.mkdir(parents=True, exist_ok=True)
        path = req.out_dir / req.filename
        img = Image.new("RGB", (320, 320), (254, 254, 254))
        d = ImageDraw.Draw(img)
        color = (180, 100 + (self.calls * 7) % 40, 60)
        d.rectangle([90, 70, 230, 270], fill=color, outline=(35, 30, 40), width=5)
        d.rectangle([120, 110, 200, 150], fill=(240, 205, 110))
        d.rectangle([100, 260, 135, 290], fill=(60, 50, 60))
        d.rectangle([185, 260, 220, 290], fill=(60, 50, 60))
        img.save(path, format="PNG")
        self.outputs.append(path)
        return RawImage(
            path=path,
            engine=self.name,
            model=req.model or "stub-model",
            width=320,
            height=320,
            duration_s=0.12,
            session="stub-session",
            tokens=123,
            mode="RGB",
            engine_meta={"stub": True},
        )


def make_config(tmp_path: Path, *, max_active_jobs: int = 5) -> Config:
    return Config(
        port=8787,
        data_dir=tmp_path / "var",
        models_dir=tmp_path / "models",
        server=ServerConfig(host="127.0.0.1", max_active_jobs=max_active_jobs),
        engines=EnginesConfig(
            image=("codex-cli",),
            allow_metered=False,
            remote_engines=("codex-cli", "claude-api", "claude-cli", "fm"),
        ),
    )


def make_service(tmp_path: Path, engine=None, *, max_active_jobs: int = 5):
    cfg = make_config(tmp_path, max_active_jobs=max_active_jobs)
    cfg.ensure_dirs()
    db = Database(cfg.data_dir / "spriten.db")
    db.init()
    store = Store(cfg.data_dir)
    engine = engine or StubEngine()
    svc = Service(cfg, db, store, engines={"codex-cli": engine})
    return cfg, db, store, svc, engine
