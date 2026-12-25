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
        self.requests: list = []

    def health(self) -> dict:
        return {"engine": self.name, "ok": True, "version": "stub", "login": "stub", "image_generation": True}

    def generate(self, req) -> RawImage:
        self.calls += 1
        if self.gate is not None:
            self.gate.wait(timeout=10)
        if self.fail_with is not None:
            raise self.fail_with
        req.out_dir.mkdir(parents=True, exist_ok=True)
        self.requests.append(req)
        meta = dict(req.metadata or {})
        if meta.get("styleBoard"):
            return self._generate_board(req)
        if meta.get("packItems"):
            return self._generate_pack(req, meta)
        if meta.get("frameIndex") is not None:
            return self._generate_frame(req, meta)
        if meta.get("tile"):
            return self._generate_tile(req, meta)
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

    def _return(self, path, size, tokens=123, mode="RGB") -> RawImage:
        self.outputs.append(path)
        return RawImage(
            path=path,
            engine=self.name,
            model="stub-model",
            width=size[0],
            height=size[1],
            duration_s=0.12,
            session="stub-session",
            tokens=tokens,
            mode=mode,
            engine_meta={"stub": True},
        )

    def _generate_tile(self, req, meta) -> RawImage:
        path = req.out_dir / req.filename
        w = h = 512
        if meta.get("seamless", True):
            import numpy as np

            ys, xs = np.mgrid[0:h, 0:w]
            # Periodic 8x8 dot lattice: wraps cleanly on both axes.
            cell = 64
            cx = (xs % cell) - cell / 2
            cy = (ys % cell) - cell / 2
            r = np.sqrt(cx * cx + cy * cy)
            arr = np.zeros((h, w, 3), dtype=np.uint8)
            base = np.array([64, 112, 72], dtype=np.uint8)
            arr[:, :] = base
            arr[r < 22] = (92, 150, 84)
            arr[r < 12] = (140, 196, 108)
            arr[(ys % cell < 6) | (xs % cell < 6)] = arr[(ys % cell < 6) | (xs % cell < 6)] // 2 + 20
            Image.fromarray(arr, "RGB").save(path, format="PNG")
        else:
            img = Image.new("RGB", (w, h), (254, 254, 254))
            d = ImageDraw.Draw(img)
            d.rectangle([236, 280, 276, 420], fill=(110, 76, 48), outline=(40, 28, 20), width=4)
            d.ellipse([156, 120, 356, 320], fill=(64, 148, 84), outline=(28, 70, 40), width=5)
            img.save(path, format="PNG")
        return self._return(path, (w, h))

    def _generate_board(self, req) -> RawImage:
        path = req.out_dir / req.filename
        w, h = 640, 360
        img = Image.new("RGB", (w, h), (120, 180, 230))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 250, w, h], fill=(70, 140, 80))
        d.ellipse([480, 40, 560, 120], fill=(250, 220, 120))
        d.rectangle([120, 150, 260, 280], fill=(160, 110, 70))
        d.polygon([(110, 150), (190, 90), (270, 150)], fill=(180, 60, 60))
        d.rectangle([360, 190, 460, 280], fill=(120, 130, 160))
        d.ellipse([150, 220, 230, 300], fill=(200, 80, 80))
        img.save(path, format="PNG")
        return self._return(path, (w, h), tokens=77)

    def _generate_pack(self, req, meta) -> RawImage:
        path = req.out_dir / req.filename
        n = int(meta["packItems"])
        cols = int(meta.get("gridCols", 1))
        rows = int(meta.get("gridRows", 1))
        w = h = 600
        img = Image.new("RGB", (w, h), (254, 254, 254))
        d = ImageDraw.Draw(img)
        cw, ch = w / cols, h / rows
        for i in range(n):
            r, c = divmod(i, cols)
            cx = (c + 0.5) * cw
            cy = (r + 0.5) * ch
            rw = cw * 0.26
            rh = ch * 0.26
            pal = [(200, 80, 70), (80, 140, 200), (90, 170, 90), (220, 180, 90), (150, 90, 190), (90, 190, 190)]
            color = pal[i % len(pal)]
            d.rounded_rectangle([cx - rw, cy - rh, cx + rw, cy + rh], radius=8, fill=color, outline=(35, 30, 40), width=4)
            d.rectangle([cx - rw * 0.4, cy - rh * 0.3, cx + rw * 0.4, cy + rh * 0.1], fill=(240, 220, 140))
        img.save(path, format="PNG")
        return self._return(path, (w, h), tokens=66)

    def _generate_frame(self, req, meta) -> RawImage:
        path = req.out_dir / req.filename
        idx = int(meta.get("frameIndex", 1))
        count = max(1, int(meta.get("frameCount", 1)))
        import math as _math

        phase = 2.0 * _math.pi * (idx - 1) / count
        s = _math.sin(phase)
        w, h = 360, 360
        img = Image.new("RGB", (w, h), (254, 254, 254))
        d = ImageDraw.Draw(img)
        cx = int(w / 2 + 6 * s)
        bob = int(5 * _math.cos(phase))
        # body
        d.ellipse([cx - 26, 80 + bob, cx + 26, 150 + bob], fill=(245, 175, 65), outline=(35, 30, 40), width=4)
        d.rectangle([cx - 32, 150 + bob, cx + 32, 240 + bob], fill=(70, 120, 225), outline=(35, 30, 40), width=4)
        # legs swing
        leg_dx = int(38 * s)
        for sign, dx in ((-1, -leg_dx), (1, leg_dx)):
            x0 = cx + sign * 14
            x1 = x0 + dx
            d.line([(x0, 240 + bob), (x1, 310)], fill=(205, 85, 185), width=14)
        # arms swing opposite
        arm_dx = int(-30 * s)
        for sign, dx in ((-1, -arm_dx), (1, arm_dx)):
            x0 = cx + sign * 30
            d.line([(x0, 170 + bob), (x0 + dx, 230 + bob)], fill=(60, 185, 125), width=12)
        img.save(path, format="PNG")
        return self._return(path, (w, h), tokens=55)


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
