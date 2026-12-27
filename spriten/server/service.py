"""Business logic shared by REST and MCP: projects, generations, sprites, usage."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
import traceback
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from PIL import Image

from .. import __version__
from ..config import METERED_ENGINES, Config
from ..engines import get_image_engine
from ..engines.audio import AudioEngine
from ..engines.base import EngineError, ImageEngine, ImageRequest, RawImage
from ..pipeline import slicer
from ..pipeline.contact_sheet import make_contact_sheet
from ..pipeline.matte import configure_matte, remove_background as matte_remove_background
from ..pipeline.prompt_compiler import compile_pack_prompt, compile_sprite_prompt
from ..pipeline.sprite import SpritePostOptions, postprocess_rgba, postprocess_sprite
from . import validation as v
from .ai_vfx_api import AiVfxMixin
from .animation_api import AnimationMixin
from .asset_jobs import AssetJobMixin
from .audio_api import AudioMixin
from .db import Database, utcnow
from .errors import APIError, api_error_from_engine
from .export_api import ExportMixin
from .gallery_api import GalleryMixin
from .jobs import JobQueue
from .local_api import LocalMixin
from .map_api import MapMixin
from .music_api import MusicMixin
from .parallax_api import ParallaxMixin
from .store import Store
from .style_api import StyleMixin
from .tile_api import TileMixin
from .vfx_api import VfxMixin

_SINCE_RE = re.compile(r"^(\d+)([smhd])$")


class Service(
    LocalMixin,
    StyleMixin,
    AnimationMixin,
    ExportMixin,
    TileMixin,
    MapMixin,
    VfxMixin,
    AiVfxMixin,
    ParallaxMixin,
    MusicMixin,
    AudioMixin,
    GalleryMixin,
    AssetJobMixin,
):
    def __init__(
        self,
        config: Config,
        db: Database,
        store: Store,
        engines: dict[str, ImageEngine] | None = None,
        audio_engines: dict[str, AudioEngine] | None = None,
    ):
        self.config = config
        self.db = db
        self.store = store
        self._engines: dict[str, ImageEngine] = dict(engines or {})
        self._audio_engines: dict[str, AudioEngine] = dict(audio_engines or {})
        self._engines_lock = threading.Lock()
        self._claude_lock = threading.Lock()
        self._claude_adapter = None
        self._health_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._health_lock = threading.Lock()
        configure_matte(config.local.matte_backend, config.models_dir, config.local)
        self.queue = JobQueue(
            db, self._process_job, max_active_jobs=config.server.max_active_jobs
        )

    def start(self) -> None:
        self._recover_style_previews()
        self.queue.start()

    def stop(self) -> None:
        self.queue.stop()
        for engine in [*self._engines.values(), *self._audio_engines.values()]:
            close = getattr(engine, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    # -- router / offline / audit helpers -------------------------------
    def _offline_mode(self) -> bool:
        if self.config.local.offline:
            return True
        return os.environ.get("SPRITEN_OFFLINE", "").strip().lower() in ("1", "true", "yes")

    def _engine_health(self, name: str, engine: ImageEngine | None = None, *, max_age_s: float = 20.0) -> dict[str, Any]:
        now = time.monotonic()
        with self._health_lock:
            cached = self._health_cache.get(name)
            if cached is not None and now - cached[0] <= max_age_s:
                return cached[1]
        eng = engine if engine is not None else self._engine(name)
        try:
            health = eng.health()
        except Exception as exc:
            health = {"engine": name, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if not isinstance(health, dict):
            health = {"engine": name, "ok": bool(health)}
        with self._health_lock:
            self._health_cache[name] = (now, health)
        return health

    def _engine_candidates(self, project: dict[str, Any] | None = None, requested: str | None = None) -> list[str]:
        chain: list[str] = []
        if requested:
            chain.append(requested)
        if project is not None and project.get("engine_id"):
            chain.append(project["engine_id"])
        if not chain:  # a new project gets the first configured engine
            chain.extend(self.config.engines.image[:1])
        chosen = set(chain)
        chain.extend(self.config.engines.fallback)
        chain.extend(self.config.engines.image)
        seen: set[str] = set()
        ordered: list[str] = []
        for name in chain:
            if name and name not in seen:
                seen.add(name)
                ordered.append(name)
        offline = self._offline_mode()
        allowed: list[str] = []
        for name in ordered:
            if name not in self.config.engines.image:
                continue
            if name == "local-mlx" and not self.config.local.enabled:
                continue
            # Paid engines run only when chosen, never as an unannounced fallback.
            if name in METERED_ENGINES and not (self.config.engines.allow_metered and name in chosen):
                continue
            if name in self.config.engines.remote_engines and (
                (project is not None and project.get("local_only")) or offline
            ):
                continue
            allowed.append(name)
        return allowed

    def _resolve_engine(
        self,
        project: dict[str, Any] | None = None,
        requested: str | None = None,
        *,
        role: str = "image",
    ) -> tuple[str, ImageEngine, dict[str, Any] | None]:
        chain = self._engine_candidates(project, requested)
        pinned = project.get("engine_id") if project is not None else None
        if not chain:
            has_local = any(
                n not in self.config.engines.remote_engines
                and not (n == "local-mlx" and not self.config.local.enabled)
                for n in self.config.engines.image
            )
            if project is not None and project.get("local_only") and not has_local:
                raise APIError(
                    "ENGINE_UNAVAILABLE",
                    "no local image engine is configured for a localOnly project",
                    hint={"action": "configure", "details": {"configured": list(self.config.engines.image), "remote": list(self.config.engines.remote_engines)}},
                )
            if self._offline_mode():
                raise APIError(
                    "ENGINE_UNAVAILABLE",
                    "offline mode: no local image engine is configured/available",
                    hint={"action": "configure", "details": {"configured": list(self.config.engines.image), "offline": True}},
                )
            raise APIError(
                "ENGINE_UNAVAILABLE",
                "no image engine is configured",
                hint={"action": "configure", "details": {"configured": list(self.config.engines.image)}},
            )
        errors: list[dict[str, str]] = []
        for name in chain:
            try:
                engine = self._engine(name)
            except Exception as exc:
                errors.append({"engine": name, "error": str(exc)})
                continue
            health = self._engine_health(name, engine)
            if health.get("ok"):
                fallback: dict[str, Any] | None = None
                if pinned and name != pinned:
                    fallback = {"requested": pinned, "used": name, "role": role, "reason": "pinned engine unavailable/disabled; router fallback"}
                elif requested and name != requested:
                    fallback = {"requested": requested, "used": name, "role": role, "reason": "requested engine unavailable; router fallback"}
                if fallback is not None:
                    self._audit("router_fallback", project.get("id") if project else None, name, fallback)
                return name, engine, fallback
            errors.append({"engine": name, "error": str(health.get("error") or health.get("code") or "health check failed")})
        raise APIError(
            "ENGINE_UNAVAILABLE",
            "no healthy image engine available: " + "; ".join(f"{e['engine']}: {e['error']}" for e in errors),
            hint={"action": "configure", "details": {"chain": chain, "errors": errors, "offline": self._offline_mode()}},
        )

    @property
    def base_url(self) -> str:
        return self.config.base_url

    # -- helpers --------------------------------------------------------
    def _url(self, rel_path: str) -> str:
        return f"{self.base_url}/files/{quote(rel_path, safe='/')}"

    def _file_ref(self, rel_path: str | None) -> dict[str, Any] | None:
        if not rel_path:
            return None
        return {"path": str(self.store.abs(rel_path)), "url": self._url(rel_path)}

    def _engine(self, name: str) -> ImageEngine:
        with self._engines_lock:
            if name in self._engines:
                return self._engines[name]
            try:
                engine = get_image_engine(name, self.config)
            except EngineError as exc:
                raise api_error_from_engine(exc) from exc
            if name in METERED_ENGINES:
                engine.spend = lambda: self._count_paid_request(name, "image")
            self._engines[name] = engine
            return engine

    # -- daily limit on paid requests -----------------------------------
    def _paid_limit(self, kind: str) -> int:
        engines = self.config.engines
        return engines.paid_images_per_day if kind == "image" else engines.paid_texts_per_day

    def _paid_today(self, conn: sqlite3.Connection, kind: str) -> int:
        midnight = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
        since = midnight.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        sql = "SELECT COUNT(*) FROM audit_events WHERE kind=? AND ts>=?"
        return int(conn.execute(sql, (f"paid_{kind}", since)).fetchone()[0])

    def _count_paid_request(self, engine: str, kind: str) -> None:
        """Reserve one paid request for today, or refuse it."""
        limit = self._paid_limit(kind)
        with self.db.transaction() as conn:  # holds the write lock: parallel requests cannot overshoot
            if self._paid_today(conn, kind) < limit:
                conn.execute(
                    "INSERT INTO audit_events (ts, kind, engine, detail_json) VALUES (?,?,?,'{}')",
                    (utcnow(), f"paid_{kind}", engine),
                )
                return
        self._audit("paid_limit_reached", None, engine, {"kind": kind, "limit": limit})
        raise EngineError(
            "QUOTA_EXCEEDED",
            f"today's limit of {limit} paid {kind} requests is reached; {engine} was not called",
            hint=f"Raise paid_{kind}s_per_day under [engines] in spriten.local.toml, or use another engine.",
        )

    def _project_row(self, project_id: str) -> dict[str, Any] | None:
        return self.db.query_one("SELECT * FROM projects WHERE id=?", (project_id,))

    def _project_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        out = {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "artStyle": row["art_style"],
            "resolution": row["resolution"],
            "viewAngle": row["view_angle"],
            "pixelPerfect": row["pixel_perfect"],
            "palette": json.loads(row["palette_json"]) if row["palette_json"] else None,
            "seed": row["seed"],
            "engineId": row["engine_id"],
            "localOnly": bool(row["local_only"]),
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
        }
        if "sprite_count" in row:
            out["spriteCount"] = int(row["sprite_count"] or 0)
        if "generation_count" in row:
            out["generationCount"] = int(row["generation_count"] or 0)
        return out

    # -- projects -------------------------------------------------------
    def create_project(self, payload: Any) -> dict[str, Any]:
        p = v.require_payload(payload)
        name = v.get_str(p, "name", required=True, max_len=100)
        description = v.get_str(p, "description", default="", max_len=500, allow_empty=True) or ""
        art_style = v.get_choice(p, "artStyle", v.ART_STYLES, default="pixel_art")
        resolution = v.get_choice(p, "resolution", v.RESOLUTIONS, default="128x128")
        view_angle = v.get_choice(p, "viewAngle", v.VIEW_ANGLES, default="side_scroll")
        pixel_perfect = v.get_choice(p, "pixelPerfect", v.PIXEL_PERFECT_MODES, default="auto")
        palette = v.parse_palette(p.get("palette"))
        seed = v.get_int(p, "seed", default=secrets.randbelow(2**31), minimum=0, maximum=2**31 - 1)
        local_only = v.get_bool(p, "localOnly", default=False)

        wanted = p.get("engine")
        allowed = [
            n
            for n in self._engine_candidates(None, wanted if isinstance(wanted, str) else None)
            if not (local_only and n in self.config.engines.remote_engines)
        ]
        if local_only:
            allowed = [n for n in allowed if n not in self.config.engines.remote_engines]
        if not allowed:
            raise APIError(
                "ENGINE_UNAVAILABLE",
                "no local image engine is configured for a localOnly project" if local_only else "no image engine is configured",
                hint={
                    "action": "configure",
                    "details": {
                        "configured": list(self.config.engines.image),
                        "remote": list(self.config.engines.remote_engines),
                        "offline": self._offline_mode(),
                    },
                },
            )
        requested_engine = None
        if p.get("engine") is not None:
            requested_engine = v.get_str(p, "engine", max_len=64)
            if requested_engine not in self.config.engines.image:
                raise v.invalid(
                    "engine",
                    f"unknown engine {requested_engine!r} (configured: {', '.join(self.config.engines.image)})",
                )
            if requested_engine not in allowed and requested_engine in METERED_ENGINES and not self.config.engines.allow_metered:
                raise APIError(
                    "ENGINE_UNAVAILABLE",
                    f"engine `{requested_engine}` is paid; set allow_metered = true under [engines] to use it",
                    hint={"action": "configure"},
                )
            if requested_engine not in allowed:
                raise APIError(
                    "ENGINE_UNAVAILABLE",
                    f"engine `{requested_engine}` is remote and denied for localOnly/offline projects",
                    hint={"action": "pick_local", "details": {"allowed": allowed}},
                )
            engine_id = requested_engine
            self._engine(engine_id)
        else:
            chosen = None
            errors: list[dict[str, str]] = []
            for candidate in allowed:
                try:
                    eng = self._engine(candidate)
                except Exception as exc:
                    errors.append({"engine": candidate, "error": str(exc)})
                    continue
                health = self._engine_health(candidate, eng)
                if health.get("ok"):
                    chosen = candidate
                    break
                errors.append({"engine": candidate, "error": str(health.get("error") or health.get("code") or "health check failed")})
            if chosen is None:
                raise APIError(
                    "ENGINE_UNAVAILABLE",
                    "no healthy image engine available: " + "; ".join(f"{e['engine']}: {e['error']}" for e in errors),
                    hint={"action": "configure", "details": {"allowed": allowed, "errors": errors}},
                )
            engine_id = chosen

        pid = "prj_" + uuid.uuid4().hex[:12]
        now = utcnow()
        self.db.execute(
            "INSERT INTO projects (id, name, description, art_style, resolution, view_angle, "
            "pixel_perfect, palette_json, seed, engine_id, local_only, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                pid,
                name,
                description,
                art_style,
                resolution,
                view_angle,
                pixel_perfect,
                json.dumps(palette) if palette else None,
                seed,
                engine_id,
                1 if local_only else 0,
                now,
                now,
            ),
        )
        return self.get_project(pid)

    def list_projects(self) -> dict[str, Any]:
        rows = self.db.query(
            "SELECT p.*, "
            "(SELECT COUNT(*) FROM sprites s WHERE s.project_id = p.id) AS sprite_count, "
            "(SELECT COUNT(*) FROM generations g WHERE g.project_id = p.id) AS generation_count "
            "FROM projects p ORDER BY p.created_at DESC, p.id"
        )
        return {"projects": [self._project_dict(r) for r in rows]}

    def get_project(self, project_id: str) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT p.*, "
            "(SELECT COUNT(*) FROM sprites s WHERE s.project_id = p.id) AS sprite_count, "
            "(SELECT COUNT(*) FROM generations g WHERE g.project_id = p.id) AS generation_count "
            "FROM projects p WHERE p.id=?",
            (project_id,),
        )
        if row is None:
            raise APIError(
                "RESOURCE_NOT_FOUND",
                f"project not found: {project_id}",
                hint={"action": "list_projects"},
            )
        return self._project_dict(row)

    # -- generations ----------------------------------------------------
    def _find_generation_by_request_id(self, request_id: str) -> dict[str, Any] | None:
        row = self.db.query_one(
            "SELECT g.id, g.sprite_id, j.status FROM generations g "
            "JOIN jobs j ON j.generation_id = g.id WHERE g.request_id=?",
            (request_id,),
        )
        if row is None:
            return None
        return {
            "generationId": row["id"],
            "status": row["status"],
            "spriteId": row["sprite_id"],
            "idempotentReplay": True,
        }

    def _active_job_count(self, conn: sqlite3.Connection | None = None) -> int:
        sql = "SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','running')"
        if conn is not None:
            return int(conn.execute(sql).fetchone()["n"])
        row = self.db.query_one(sql)
        return int(row["n"]) if row else 0

    def generate_sprite(self, payload: Any) -> dict[str, Any]:
        p = v.require_payload(payload)
        project_id = v.get_str(p, "projectId", required=True, max_len=64)
        project = self._project_row(project_id)
        if project is None:
            raise APIError(
                "RESOURCE_NOT_FOUND",
                f"project not found: {project_id}",
                hint={"action": "list_projects"},
            )
        prompt = v.get_str(p, "prompt", required=True, max_len=4000)

        for chain_key in ("chainAnimation", "chainAnimations"):
            value = p.get(chain_key)
            if value not in (None, False, "", []):
                raise APIError(
                    "FEATURE_DISABLED",
                    f"`{chain_key}` is not supported; call generate_animation after get_generation",
                    hint={"action": "generate_animation", "details": {"spriteId": "from get_generation"}},
                )

        variant_count = v.get_int(p, "variantCount", default=1, minimum=1, maximum=3)
        pack_items = None
        if p.get("packItems") is not None:
            pack_items = v.get_int(p, "packItems", minimum=1, maximum=8)
        pack_type = None
        if p.get("packType") is not None:
            pack_type = v.get_str(p, "packType", max_len=40)
        if pack_items is None and pack_type is not None:
            raise v.invalid("packType", "requires packItems")
        if pack_items is not None and variant_count != 1:
            raise v.invalid("variantCount", "must be 1 when packItems is set")
        resolution = v.get_choice(p, "resolution", v.RESOLUTIONS, default=None) or project["resolution"]
        v.parse_resolution(resolution)
        pixel_perfect = v.get_choice(
            p, "pixelPerfect", v.PIXEL_PERFECT_MODES, default=project["pixel_perfect"]
        )
        no_base = v.get_bool(p, "noBase", default=False)
        skip_bg = v.get_bool(p, "skipBgRemoval", default=False)
        seed = v.get_int(p, "seed", default=project["seed"], minimum=0, maximum=2**31 - 1)
        model = v.get_str(p, "model", max_len=128, default=None) if p.get("model") is not None else None
        requested_engine = v.get_str(p, "engine", max_len=64, default=None) if p.get("engine") is not None else None
        if requested_engine is not None and requested_engine not in self.config.engines.image:
            raise v.invalid(
                "engine",
                f"unknown engine {requested_engine!r} (configured: {', '.join(self.config.engines.image)})",
            )
        if requested_engine is not None and project["local_only"] and requested_engine in self.config.engines.remote_engines:
            raise APIError(
                "ENGINE_UNAVAILABLE",
                f"engine `{requested_engine}` is remote and denied for localOnly projects",
                hint={"action": "pick_local"},
            )
        engine_name, _engine_obj, engine_fallback = self._resolve_engine(
            project, requested=requested_engine, role="sprite"
        )

        request_id = v.parse_request_id(p.get("requestId"))
        webhook_url = v.get_str(p, "webhookUrl", max_len=2000, default=None)
        if webhook_url and not webhook_url.startswith(("http://", "https://")):
            raise v.invalid("webhookUrl", "must start with http:// or https://")

        if request_id:
            existing = self._find_generation_by_request_id(request_id)
            if existing is not None:
                return existing

        params = {
            "prompt": prompt,
            "variantCount": variant_count,
            "resolution": resolution,
            "pixelPerfect": pixel_perfect,
            "noBase": no_base,
            "skipBgRemoval": skip_bg,
            "seed": seed,
            "model": model,
            "engine": engine_name,
            "engineRequested": requested_engine or project["engine_id"],
            "engineFallback": engine_fallback,
            "webhookUrl": webhook_url,
            "packItems": pack_items,
            "packType": pack_type,
        }
        gid = "gen_" + uuid.uuid4().hex[:12]
        now = utcnow()
        try:
            with self.db.transaction() as conn:
                if request_id:
                    row = conn.execute(
                        "SELECT g.id, g.sprite_id, j.status FROM generations g "
                        "JOIN jobs j ON j.generation_id = g.id WHERE g.request_id=?",
                        (request_id,),
                    ).fetchone()
                    if row is not None:
                        return {
                            "generationId": row["id"],
                            "status": row["status"],
                            "spriteId": row["sprite_id"],
                            "idempotentReplay": True,
                        }
                active = self._active_job_count(conn)
                limit = self.config.server.max_active_jobs
                if active >= limit:
                    raise APIError(
                        "ACTIVE_GENERATION_LIMIT",
                        f"too many active generations ({active}/{limit}); wait for existing jobs",
                        hint={"action": "wait", "details": {"active": active, "limit": limit}},
                        retryable=True,
                    )
                conn.execute(
                    "INSERT INTO generations (id, project_id, kind, request_id, prompt, params_json, created_at) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (gid, project_id, "sprite", request_id, prompt, json.dumps(params), now),
                )
                conn.execute(
                    "INSERT INTO jobs (generation_id, status, priority, progress, stage, created_at) "
                    "VALUES (?, 'queued', 0, 0, 'queued', ?)",
                    (gid, now),
                )
        except sqlite3.IntegrityError:
            if request_id:
                existing = self._find_generation_by_request_id(request_id)
                if existing is not None:
                    return existing
            raise
        self.queue.wake()
        return {"generationId": gid, "status": "queued", "spriteId": None}

    def _record_model_run(
        self, gid: str | None, index: int, raw: RawImage, params: dict[str, Any]
    ) -> None:
        self.db.execute(
            "INSERT INTO model_runs (generation_id, variant_index, engine, model, session, tokens, "
            "duration_ms, width, height, raw_path, params_json, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                gid,
                index,
                raw.engine,
                raw.model,
                raw.session,
                raw.tokens,
                int(round(raw.duration_s * 1000)),
                raw.width,
                raw.height,
                self.store.rel(raw.path),
                json.dumps(params),
                utcnow(),
            ),
        )

    def _record_usage(
        self, project_id: str, gid: str | None, raw: RawImage, index: int, *, role: str = "image"
    ) -> None:
        self._record_engine_call(
            project_id,
            gid,
            engine=raw.engine,
            model=raw.model,
            role=role,
            images=1,
            tokens=raw.tokens,
            duration_ms=int(round(raw.duration_s * 1000)),
            index=index,
            network_used=bool((raw.engine_meta or {}).get("networkUsed", False)),
            cost_usd=(raw.engine_meta or {}).get("costUsd"),
        )

    def _record_engine_call(
        self,
        project_id: str,
        gid: str | None,
        *,
        engine: str,
        model: str,
        role: str,
        images: int,
        tokens: int | None,
        duration_ms: int,
        index: int = 0,
        network_used: bool = False,
        error: str | None = None,
        cost_usd: float | None = None,
    ) -> None:
        """Write one engine call to the audit log, and to the usage ledger if it was billed."""
        if error is None or tokens:
            self.db.execute(
                "INSERT INTO usage_events (ts, engine, model, role, project_id, generation_id, images, "
                "tokens, duration_ms, metered, cost_estimate, meta_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    utcnow(),
                    engine,
                    model,
                    role,
                    project_id,
                    gid,
                    images,
                    tokens,
                    duration_ms,
                    1 if engine in METERED_ENGINES else 0,
                    cost_usd,
                    json.dumps({"variantIndex": index}),
                ),
            )
        remote = engine in self.config.engines.remote_engines
        detail: dict[str, Any] = {
            "role": role,
            "model": model,
            "remote": remote,
            "offline": self._offline_mode(),
            "networkUsed": remote or network_used,
            "durationMs": duration_ms,
            "engineIndex": index,
        }
        if error is not None:
            detail["error"] = error
        self._audit("engine_call", project_id, engine, detail)

    def _style_prompt_block(self, project_id: str) -> str | None:
        row = self.db.query_one(
            "SELECT status, style_bible_json FROM styles WHERE project_id=?", (project_id,)
        )
        if not row or row["status"] != "completed" or not row["style_bible_json"]:
            return None
        try:
            bible = json.loads(row["style_bible_json"])
        except ValueError:
            return None
        block = bible.get("promptBlock")
        return block if isinstance(block, str) and block else None

    def _process_job(self, gid: str) -> None:
        row = self.db.query_one("SELECT kind FROM generations WHERE id=?", (gid,))
        if row is None:
            return
        if row["kind"] == "animation":
            self._process_animation_job(gid)
        elif row["kind"] == "music":
            self._process_music_job(gid)
        elif row["kind"] == "sound":
            self._process_sound_job(gid)
        elif row["kind"] == "vfx_elements":
            self._process_vfx_elements_job(gid)
        elif row["kind"] == "ai_vfx":
            self._process_ai_vfx_job(gid)
        elif row["kind"] == "parallax":
            self._process_parallax_job(gid)
        else:
            self._process_sprite_job(gid)

    def _generate_pack_sprite(
        self,
        *,
        gen: dict[str, Any],
        project: dict[str, Any],
        params: dict[str, Any],
        engine: ImageEngine,
        sprite_dir: Path,
        raw_dir: Path,
        target_w: int,
        target_h: int,
        palette: list[str] | None,
        style_block: str | None,
        gid: str,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        pack_n = int(params["packItems"])
        pack_type = params.get("packType") or "items"
        rows, cols = slicer.grid_shape(pack_n)
        guide_path = slicer.draw_pack_guide(rows, cols, sprite_dir / "guides" / "pack-guide.png")
        compiled = compile_pack_prompt(
            gen["prompt"],
            pack_items=pack_n,
            rows=rows,
            cols=cols,
            art_style=project["art_style"],
            view_angle=project["view_angle"],
            resolution=params["resolution"],
            palette=palette,
            style_block=style_block,
        )
        note = (
            f"LAYOUT guide only: the image is divided into a {rows} by {cols} grid; place exactly one "
            f"{pack_type} item centered in each of {pack_n} cells with clear space around it. "
            "Do not draw the gray guide lines, labels or borders in the final image."
        )
        best: tuple[int, Any, Any, RawImage, int] | None = None
        attempts = 2
        for attempt in range(1, attempts + 1):
            self.queue.set_progress(
                gid, f"generating pack sheet (attempt {attempt}/{attempts})", 0.05
            )
            req = ImageRequest(
                prompt=compiled,
                out_dir=raw_dir,
                filename=f"pack-attempt{attempt}-raw.png",
                reference_images=[guide_path],
                reference_notes=[note],
                model=params.get("model"),
                metadata={"packItems": pack_n, "gridCols": cols, "gridRows": rows, "attempt": attempt},
            )
            try:
                raw = engine.generate(req)
            except EngineError as exc:
                raise api_error_from_engine(exc) from exc
            self._record_model_run(gid, attempt, raw, params)
            self._record_usage(project["id"], gid, raw, attempt)
            with Image.open(raw.path) as src:
                sheet_img = src.convert("RGBA")
            matte = matte_remove_background(sheet_img)
            sheet_rgba = matte.image
            result = slicer.slice_pack(sheet_rgba, pack_n, rows, cols)
            score = len(result.defects)
            if best is None or score < best[0]:
                best = (score, sheet_rgba, result, raw, attempt)
            if score == 0:
                break
        if best is None:
            raise APIError(
                "INVALID_OUTPUT",
                "pack sheet generation produced no result",
                hint={"action": "retry"},
                retryable=True,
            )
        best_score, sheet_rgba, slice_res, best_raw, best_attempt = best
        pack_sheet_path = sprite_dir / "pack-sheet.png"
        sheet_rgba.save(pack_sheet_path, format="PNG")
        self.store.register_file(self.db, pack_sheet_path)
        variants: list[dict[str, Any]] = []
        item_meta: list[dict[str, Any]] = []
        for item in slice_res.items:
            self.queue.set_progress(
                gid,
                f"post-processing item {item.index}/{pack_n}",
                0.45 + 0.45 * item.index / max(1, pack_n),
            )
            original_flags = list(item.flags)
            result_img = None
            raw_path: Path | None = None
            eng_meta: dict[str, Any] = {}
            if item.bbox is not None and item.mask is not None and not item.flags:
                try:
                    item_img = slicer.extract_item_image(sheet_rgba, item)
                    result_img = postprocess_rgba(
                        item_img,
                        SpritePostOptions(
                            target_width=target_w,
                            target_height=target_h,
                            palette=palette,
                            no_base=bool(params.get("noBase")),
                        ),
                        matte_method="sliced",
                    )
                    raw_path = best_raw.path
                    eng_meta = {
                        "engine": best_raw.engine,
                        "model": best_raw.model,
                        "session": best_raw.session,
                        "tokens": best_raw.tokens,
                        "duration_s": best_raw.duration_s,
                        "mode": best_raw.mode,
                    }
                except Exception:
                    result_img = None
            regen = result_img is None
            if regen:
                single_prompt = compile_sprite_prompt(
                    f"one {pack_type} item: {gen['prompt']}",
                    art_style=project["art_style"],
                    view_angle=project["view_angle"],
                    resolution=params["resolution"],
                    palette=palette,
                    style_block=style_block,
                )
                try:
                    s_raw = engine.generate(
                        ImageRequest(
                            prompt=single_prompt,
                            out_dir=raw_dir,
                            filename=f"v{item.index}-single-raw.png",
                            model=params.get("model"),
                            metadata={"packItem": item.index},
                        )
                    )
                except EngineError as exc:
                    raise api_error_from_engine(exc) from exc
                self._record_model_run(gid, item.index, s_raw, params)
                self._record_usage(project["id"], gid, s_raw, item.index)
                try:
                    result_img = postprocess_sprite(
                        s_raw.path,
                        SpritePostOptions(
                            target_width=target_w,
                            target_height=target_h,
                            palette=palette,
                            no_base=bool(params.get("noBase")),
                            skip_bg_removal=False,
                        ),
                    )
                except Exception as exc:
                    raise APIError(
                        "INVALID_OUTPUT",
                        f"post-processing regenerated pack item {item.index} failed: {exc}",
                        hint={"action": "retry"},
                        retryable=True,
                    ) from exc
                raw_path = s_raw.path
                eng_meta = {
                    "engine": s_raw.engine,
                    "model": s_raw.model,
                    "session": s_raw.session,
                    "tokens": s_raw.tokens,
                    "duration_s": s_raw.duration_s,
                    "mode": s_raw.mode,
                }
            assert result_img is not None and raw_path is not None
            out_path = sprite_dir / f"v{item.index}.png"
            result_img.image.save(out_path, format="PNG")
            self.store.register_file(self.db, out_path)
            if not regen:
                self.store.register_file(self.db, raw_path)
            label = f"{pack_type} item {item.index}"
            variants.append(
                {
                    "index": item.index,
                    "path": out_path,
                    "raw_path": raw_path,
                    "width": target_w,
                    "height": target_h,
                    "anchor_x": result_img.anchor_x,
                    "anchor_y": result_img.anchor_y,
                    "bbox": list(result_img.bbox),
                    "palette": result_img.palette,
                    "matte_method": result_img.matte_method,
                    "background_rgb": result_img.background_rgb,
                    **eng_meta,
                    "extra": {
                        "pack": {
                            "label": label,
                            "gridRow": item.row + 1,
                            "gridCol": item.col + 1,
                            "flagsBeforeRegen": original_flags,
                            "regenerated": regen,
                        }
                    },
                }
            )
            item_meta.append(
                {
                    "index": item.index,
                    "label": label,
                    "row": item.row + 1,
                    "col": item.col + 1,
                    "flagsBeforeRegen": original_flags,
                    "regenerated": regen,
                    "finalFlags": [],
                }
            )
        extra_meta = {
            "pack": {
                "items": pack_n,
                "packType": pack_type,
                "grid": {"rows": rows, "cols": cols},
                "attempts": best_attempt,
                "bestAttemptDefects": best_score,
                "defectsBeforeRegen": slice_res.defects,
                "slicerMethod": slice_res.method,
                "sheetPath": self.store.rel(pack_sheet_path),
                "itemMeta": item_meta,
                "finalDefects": [],
            }
        }
        return compiled, variants, extra_meta

    def _process_sprite_job(self, gid: str) -> None:
        gen = self.db.query_one("SELECT * FROM generations WHERE id=?", (gid,))
        if gen is None:
            return
        project = self._project_row(gen["project_id"])
        webhook_url: str | None = None
        try:
            if project is None:
                raise APIError("RESOURCE_NOT_FOUND", f"project not found: {gen['project_id']}")
            params = json.loads(gen["params_json"])
            webhook_url = params.get("webhookUrl")
            engine_name = params["engine"]
            if project["local_only"] and engine_name in self.config.engines.remote_engines:
                raise APIError(
                    "ENGINE_UNAVAILABLE",
                    f"engine `{engine_name}` is remote and denied for localOnly projects",
                    hint={"action": "pick_local"},
                )
            engine = self._engine(engine_name)
            target_w, target_h = v.parse_resolution(params["resolution"])
            palette = json.loads(project["palette_json"]) if project["palette_json"] else None
            style_block = self._style_prompt_block(project["id"])
            sprite_id = "spr_" + uuid.uuid4().hex[:12]
            sprite_dir = self.store.sprite_dir(project["id"], sprite_id)
            raw_dir = sprite_dir / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            extra_meta: dict[str, Any] = {}
            variants: list[dict[str, Any]] = []

            if params.get("packItems"):
                compiled, variants, extra_meta = self._generate_pack_sprite(
                    gen=gen,
                    project=project,
                    params=params,
                    engine=engine,
                    sprite_dir=sprite_dir,
                    raw_dir=raw_dir,
                    target_w=target_w,
                    target_h=target_h,
                    palette=palette,
                    style_block=style_block,
                    gid=gid,
                )
            else:
                compiled = compile_sprite_prompt(
                    gen["prompt"],
                    art_style=project["art_style"],
                    view_angle=project["view_angle"],
                    resolution=params["resolution"],
                    palette=palette,
                    no_base=bool(params.get("noBase")),
                    skip_bg_removal=bool(params.get("skipBgRemoval")),
                    style_block=style_block,
                )
                n = int(params["variantCount"])
                self.queue.set_progress(gid, f"generating 0/{n}", 0.02)
                for i in range(1, n + 1):
                    self.queue.set_progress(gid, f"generating {i}/{n}", 0.02 + 0.8 * (i - 1) / n)
                    req = ImageRequest(
                        prompt=compiled,
                        out_dir=raw_dir,
                        filename=f"v{i}-raw.png",
                        model=params.get("model"),
                    )
                    try:
                        raw = engine.generate(req)
                    except EngineError as exc:
                        raise api_error_from_engine(exc) from exc
                    self._record_model_run(gid, i, raw, params)
                    self._record_usage(project["id"], gid, raw, i)

                    self.queue.set_progress(gid, f"post-processing {i}/{n}", 0.02 + 0.8 * i / n)
                    try:
                        result = postprocess_sprite(
                            raw.path,
                            SpritePostOptions(
                                target_width=target_w,
                                target_height=target_h,
                                palette=palette,
                                no_base=bool(params.get("noBase")),
                                skip_bg_removal=bool(params.get("skipBgRemoval")),
                            ),
                        )
                    except Exception as exc:
                        raise APIError(
                            "INVALID_OUTPUT",
                            f"post-processing failed for variant {i}: {exc}",
                            hint={"action": "retry", "details": {"variant": i}},
                            retryable=True,
                        ) from exc
                    out_path = sprite_dir / f"v{i}.png"
                    result.image.save(out_path, format="PNG")
                    self.store.register_file(self.db, out_path)
                    self.store.register_file(self.db, raw.path)
                    variants.append(
                        {
                            "index": i,
                            "path": out_path,
                            "raw_path": raw.path,
                            "width": target_w,
                            "height": target_h,
                            "anchor_x": result.anchor_x,
                            "anchor_y": result.anchor_y,
                            "bbox": list(result.bbox),
                            "palette": result.palette,
                            "matte_method": result.matte_method,
                            "background_rgb": result.background_rgb,
                            "engine": raw.engine,
                            "model": raw.model,
                            "session": raw.session,
                            "tokens": raw.tokens,
                            "duration_s": raw.duration_s,
                            "mode": raw.mode,
                        }
                    )

            now = utcnow()
            var_ids = ["var_" + uuid.uuid4().hex[:12] for _ in variants]
            selected_variant_id = var_ids[0]
            meta_variants = []
            for vid, var in zip(var_ids, variants):
                meta_variants.append(
                    {
                        "id": vid,
                        "index": var["index"],
                        "path": self.store.rel(var["path"]),
                        "rawPath": self.store.rel(var["raw_path"]),
                        "width": var["width"],
                        "height": var["height"],
                        "anchor": {"x": var["anchor_x"], "y": var["anchor_y"]},
                        "bbox": var["bbox"],
                        "palette": var["palette"],
                        "matteMethod": var["matte_method"],
                        "backgroundRgb": var["background_rgb"],
                        "selected": vid == selected_variant_id,
                        **({"extra": var["extra"]} if var.get("extra") else {}),
                    }
                )
            first = variants[0]
            meta: dict[str, Any] = {
                "spriteId": sprite_id,
                "projectId": project["id"],
                "generationId": gid,
                "prompt": gen["prompt"],
                "compiledPrompt": compiled,
                "engine": engine_name,
                "model": params.get("model") or first["model"],
                "width": target_w,
                "height": target_h,
                "anchor": {"x": first["anchor_x"], "y": first["anchor_y"]},
                "palette": first["palette"],
                "pixelPerfect": params["pixelPerfect"],
                "seed": params["seed"],
                "noBase": bool(params.get("noBase")),
                "skipBgRemoval": bool(params.get("skipBgRemoval")),
                **extra_meta,
                "selectedVariantId": selected_variant_id,
                "variants": meta_variants,
                "createdAt": now,
            }

            with self.db.transaction() as conn:
                conn.execute(
                    "INSERT INTO sprites (id, project_id, generation_id, prompt, width, height, "
                    "anchor_x, anchor_y, selected_variant_id, palette_json, meta_json, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        sprite_id,
                        project["id"],
                        gid,
                        gen["prompt"],
                        target_w,
                        target_h,
                        first["anchor_x"],
                        first["anchor_y"],
                        selected_variant_id,
                        json.dumps(first["palette"]),
                        json.dumps(meta),
                        now,
                    ),
                )
                for vid, var in zip(var_ids, variants):
                    conn.execute(
                        "INSERT INTO variants (id, sprite_id, generation_id, project_id, idx, path, "
                        "raw_path, width, height, engine, model, palette_json, meta_json, created_at) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            vid,
                            sprite_id,
                            gid,
                            project["id"],
                            var["index"],
                            self.store.rel(var["path"]),
                            self.store.rel(var["raw_path"]),
                            var["width"],
                            var["height"],
                            var["engine"],
                            var["model"],
                            json.dumps(var["palette"]),
                            json.dumps(
                                {
                                    **var,
                                    "path": self.store.rel(var["path"]),
                                    "raw_path": self.store.rel(var["raw_path"]),
                                }
                            ),
                            now,
                        ),
                    )
                conn.execute("UPDATE generations SET sprite_id=? WHERE id=?", (sprite_id, gid))

            entries = [
                {
                    "index": var["index"],
                    "path": var["path"],
                    "width": var["width"],
                    "height": var["height"],
                    "selected": vid == selected_variant_id,
                }
                for vid, var in zip(var_ids, variants)
            ]
            contact_path = sprite_dir / "contact.png"
            make_contact_sheet(entries, contact_path)
            self.store.register_file(self.db, contact_path)
            meta["contactSheet"] = self.store.rel(contact_path)
            self.store.write_json(sprite_dir / "meta.json", meta)
            self.store.write_json(
                sprite_dir / "selected.json",
                {"spriteId": sprite_id, "selectedVariantId": selected_variant_id, "index": 1},
            )
            with self.db.connect() as conn:
                conn.execute(
                    "UPDATE sprites SET meta_json=? WHERE id=?", (json.dumps(meta), sprite_id)
                )
                conn.commit()

            self.queue.finish(gid, "succeeded", progress=1.0, stage="succeeded")
            self._fire_webhook(
                webhook_url,
                {"generationId": gid, "status": "succeeded", "spriteId": sprite_id},
            )
        except APIError as exc:
            body = exc.to_body()
            self.queue.finish(gid, "failed", error=body)
            self._fire_webhook(
                webhook_url,
                {"generationId": gid, "status": "failed", "error": body},
            )
        except Exception as exc:
            traceback.print_exc()
            err = APIError(
                "ENGINE_ERROR",
                f"generation failed: {type(exc).__name__}: {exc}",
                hint={"action": "retry"},
                retryable=True,
            )
            body = err.to_body()
            self.queue.finish(gid, "failed", error=body)
            self._fire_webhook(
                webhook_url,
                {"generationId": gid, "status": "failed", "error": body},
            )

    def _fire_webhook(self, url: str | None, payload: dict[str, Any]) -> None:
        if not url:
            return

        def _send() -> None:
            try:
                httpx.post(url, json=payload, timeout=5.0)
            except Exception:
                pass

        threading.Thread(target=_send, daemon=True).start()

    def _variant_dict(self, row: dict[str, Any], selected_id: str | None) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        if row.get("meta_json"):
            try:
                meta = json.loads(row["meta_json"])
            except ValueError:
                meta = {}
        return {
            "id": row["id"],
            "index": int(row["idx"]),
            "path": str(self.store.abs(row["path"])),
            "url": self._url(row["path"]),
            "rawPath": str(self.store.abs(row["raw_path"])),
            "width": int(row["width"]),
            "height": int(row["height"]),
            "engine": row["engine"],
            "model": row["model"],
            "palette": json.loads(row["palette_json"]) if row["palette_json"] else None,
            "matteMethod": meta.get("matte_method"),
            "backgroundRgb": meta.get("background_rgb"),
            "selected": row["id"] == selected_id,
        }

    def get_generation(self, generation_id: str) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT g.*, j.status AS job_status, j.stage, j.progress, j.error_code, "
            "j.error_message, j.error_hint, j.started_at, j.finished_at, j.attempts "
            "FROM generations g JOIN jobs j ON j.generation_id = g.id WHERE g.id=?",
            (generation_id,),
        )
        if row is None:
            raise APIError(
                "RESOURCE_NOT_FOUND",
                f"generation not found: {generation_id}",
                hint={"action": "list_generations"},
            )
        params = json.loads(row["params_json"])
        error = None
        if row["error_code"]:
            hint: Any = None
            if row["error_hint"]:
                try:
                    hint = json.loads(row["error_hint"])
                except ValueError:
                    hint = {"action": "fix", "details": {"message": row["error_hint"]}}
            error = {
                "code": row["error_code"],
                "message": row["error_message"],
                "hint": hint,
            }
        variants: list[dict[str, Any]] = []
        sprite_info: dict[str, Any] | None = None
        contact: dict[str, Any] | None = None
        if row["sprite_id"]:
            spr = self.db.query_one("SELECT * FROM sprites WHERE id=?", (row["sprite_id"],))
            if spr is not None:
                variant_rows = self.db.query(
                    "SELECT * FROM variants WHERE sprite_id=? ORDER BY idx", (spr["id"],)
                )
                variants = [self._variant_dict(vr, spr["selected_variant_id"]) for vr in variant_rows]
                meta = json.loads(spr["meta_json"] or "{}")
                contact = self._file_ref(meta.get("contactSheet"))
                sprite_info = {
                    "spriteId": spr["id"],
                    "width": spr["width"],
                    "height": spr["height"],
                    "selectedVariantId": spr["selected_variant_id"],
                    "anchor": {"x": spr["anchor_x"], "y": spr["anchor_y"]},
                    "palette": json.loads(spr["palette_json"]) if spr["palette_json"] else None,
                    "contactSheet": contact,
                }
        duration_s = None
        if row["started_at"] and row["finished_at"]:
            try:
                t0 = datetime.strptime(row["started_at"], "%Y-%m-%dT%H:%M:%SZ")
                t1 = datetime.strptime(row["finished_at"], "%Y-%m-%dT%H:%M:%SZ")
                duration_s = round((t1 - t0).total_seconds(), 2)
            except ValueError:
                duration_s = None
        return {
            "id": row["id"],
            "generationId": row["id"],
            "projectId": row["project_id"],
            "kind": row["kind"],
            "status": row["job_status"],
            "stage": row["stage"],
            "progress": round(float(row["progress"]), 3),
            "prompt": row["prompt"],
            "engine": params.get("engine"),
            "model": params.get("model"),
            "variantCount": params.get("variantCount"),
            "createdAt": row["created_at"],
            "startedAt": row["started_at"],
            "finishedAt": row["finished_at"],
            "durationS": duration_s,
            "spriteId": row["sprite_id"],
            "sprite": sprite_info,
            "variants": variants,
            "contactSheet": contact,
            "error": error,
        }

    def list_generations(self, project_id: str | None = None) -> dict[str, Any]:
        sql = (
            "SELECT g.id, g.project_id, g.prompt, g.sprite_id, g.created_at, j.status, j.stage, "
            "j.progress, j.finished_at FROM generations g JOIN jobs j ON j.generation_id = g.id"
        )
        params: tuple[Any, ...] = ()
        if project_id:
            sql += " WHERE g.project_id = ?"
            params = (project_id,)
        sql += " ORDER BY g.created_at DESC, g.id LIMIT 100"
        rows = self.db.query(sql, params)
        return {
            "generations": [
                {
                    "id": r["id"],
                    "generationId": r["id"],
                    "projectId": r["project_id"],
                    "prompt": r["prompt"],
                    "status": r["status"],
                    "stage": r["stage"],
                    "progress": round(float(r["progress"]), 3),
                    "spriteId": r["sprite_id"],
                    "createdAt": r["created_at"],
                    "finishedAt": r["finished_at"],
                }
                for r in rows
            ]
        }

    # -- sprites --------------------------------------------------------
    def get_sprite(self, sprite_id: str) -> dict[str, Any]:
        spr = self.db.query_one("SELECT * FROM sprites WHERE id=?", (sprite_id,))
        if spr is None:
            raise APIError(
                "RESOURCE_NOT_FOUND",
                f"sprite not found: {sprite_id}",
                hint={"action": "list_sprites"},
            )
        variant_rows = self.db.query(
            "SELECT * FROM variants WHERE sprite_id=? ORDER BY idx", (sprite_id,)
        )
        meta = json.loads(spr["meta_json"] or "{}")
        return {
            "id": spr["id"],
            "spriteId": spr["id"],
            "projectId": spr["project_id"],
            "generationId": spr["generation_id"],
            "prompt": spr["prompt"],
            "width": spr["width"],
            "height": spr["height"],
            "anchor": {"x": spr["anchor_x"], "y": spr["anchor_y"]},
            "selectedVariantId": spr["selected_variant_id"],
            "palette": json.loads(spr["palette_json"]) if spr["palette_json"] else None,
            "variants": [self._variant_dict(vr, spr["selected_variant_id"]) for vr in variant_rows],
            "contactSheet": self._file_ref(meta.get("contactSheet")),
            "createdAt": spr["created_at"],
        }

    def list_sprites(self, project_id: str | None = None) -> dict[str, Any]:
        if project_id:
            rows = self.db.query(
                "SELECT id FROM sprites WHERE project_id=? ORDER BY created_at DESC, id",
                (project_id,),
            )
        else:
            rows = self.db.query("SELECT id FROM sprites ORDER BY created_at DESC, id LIMIT 200")
        return {"sprites": [self.get_sprite(r["id"]) for r in rows]}

    def select_sprite_variant(self, payload: Any) -> dict[str, Any]:
        p = v.require_payload(payload)
        sprite_id = v.get_str(p, "spriteId", default=None, max_len=64)
        generation_id = v.get_str(p, "generationId", default=None, max_len=64)
        if sprite_id is None:
            if generation_id is None:
                raise v.invalid("spriteId", "provide spriteId or generationId")
            gen = self.db.query_one(
                "SELECT g.id, g.sprite_id, j.status FROM generations g "
                "JOIN jobs j ON j.generation_id=g.id WHERE g.id=?",
                (generation_id,),
            )
            if gen is None:
                raise APIError("RESOURCE_NOT_FOUND", f"generation not found: {generation_id}")
            if not gen["sprite_id"]:
                if gen["status"] in ("queued", "running"):
                    raise APIError(
                        "JOB_IN_PROGRESS",
                        f"generation {generation_id} has not produced a sprite yet",
                        hint={"action": "poll", "details": {"generationId": generation_id}},
                    )
                raise APIError(
                    "RESOURCE_NOT_FOUND",
                    f"generation {generation_id} has no sprite",
                    hint={"action": "list_generations"},
                )
            sprite_id = gen["sprite_id"]
        spr = self.db.query_one("SELECT * FROM sprites WHERE id=?", (sprite_id,))
        if spr is None:
            raise APIError("RESOURCE_NOT_FOUND", f"sprite not found: {sprite_id}")

        variant_id = v.get_str(p, "variantId", default=None, max_len=64)
        index = v.get_int(p, "index", default=None, minimum=1, maximum=3) if p.get("index") is not None else None
        if variant_id is None and index is None:
            raise v.invalid("variantId", "provide variantId or index (1-based)")
        if variant_id is not None:
            var = self.db.query_one(
                "SELECT * FROM variants WHERE id=? AND sprite_id=?", (variant_id, sprite_id)
            )
            if var is None:
                raise APIError(
                    "RESOURCE_NOT_FOUND",
                    f"variant not found for sprite {sprite_id}: {variant_id}",
                    hint={"action": "get_sprite"},
                )
        else:
            var = self.db.query_one(
                "SELECT * FROM variants WHERE sprite_id=? AND idx=?", (sprite_id, index)
            )
            if var is None:
                raise APIError(
                    "RESOURCE_NOT_FOUND",
                    f"variant index {index} not found for sprite {sprite_id}",
                    hint={"action": "get_sprite"},
                )

        with self.db.connect() as conn:
            conn.execute(
                "UPDATE sprites SET selected_variant_id=? WHERE id=?", (var["id"], sprite_id)
            )
            conn.commit()
        meta = json.loads(spr["meta_json"] or "{}")
        meta["selectedVariantId"] = var["id"]
        for mv in meta.get("variants", []):
            mv["selected"] = mv.get("id") == var["id"]
        sdir = self.store.sprite_dir(spr["project_id"], sprite_id)
        all_variants = self.db.query(
            "SELECT id, idx, path, width, height FROM variants WHERE sprite_id=? ORDER BY idx",
            (sprite_id,),
        )
        entries = [
            {
                "index": int(vr["idx"]),
                "path": self.store.abs(vr["path"]),
                "width": int(vr["width"]),
                "height": int(vr["height"]),
                "selected": vr["id"] == var["id"],
            }
            for vr in all_variants
        ]
        contact_path = sdir / "contact.png"
        make_contact_sheet(entries, contact_path)
        self.store.register_file(self.db, contact_path)
        meta["contactSheet"] = self.store.rel(contact_path)
        self.store.write_json(sdir / "meta.json", meta)
        self.store.write_json(
            sdir / "selected.json",
            {"spriteId": sprite_id, "selectedVariantId": var["id"], "index": int(var["idx"])},
        )
        with self.db.connect() as conn:
            conn.execute("UPDATE sprites SET meta_json=? WHERE id=?", (json.dumps(meta), sprite_id))
            conn.commit()
        return self.get_sprite(sprite_id)

    # -- engines / status / usage ----------------------------------------
    def list_engines(self) -> dict[str, Any]:
        out = []
        for name in self.config.engines.image:
            if name == "codex-cli":
                model_name = self.config.codex.model
            elif name == "local-mlx":
                model_name = f"z-image-turbo-{self.config.local.model}"
            elif name == "openai-api":
                model_name = self.config.openai.image_model
            elif name == "opencode-api":
                model_name = self.config.opencode.image_model
            else:
                model_name = None
            info: dict[str, Any] = {
                "name": name,
                "role": "image",
                "remote": name in self.config.engines.remote_engines,
                "metered": name in METERED_ENGINES,
                "model": model_name,
                "capabilities": None,
                "health": None,
            }
            try:
                engine = self._engine(name)
                info["capabilities"] = asdict(engine.capabilities)
                info["health"] = engine.health()
            except (APIError, EngineError) as exc:
                info["health"] = {
                    "ok": False,
                    "code": getattr(exc, "code", "ENGINE_UNAVAILABLE"),
                    "error": getattr(exc, "message", str(exc)),
                }
            out.append(info)
        return {
            "engines": out,
            "audioEngines": self.list_audio_engines(),
            "fallback": list(self.config.engines.fallback),
            "offline": self._offline_mode(),
            "localOnlyAllowed": [
                n
                for n in self.config.engines.image
                if n not in self.config.engines.remote_engines and not (n == "local-mlx" and not self.config.local.enabled)
            ],
        }

    def get_usage(self, since: str | None = None) -> dict[str, Any]:
        since_raw = None if since in (None, "", "all") else str(since)
        cutoff_iso: str | None = None
        if since_raw:
            m = _SINCE_RE.match(since_raw)
            if m:
                amount = int(m.group(1))
                unit = m.group(2)
                delta = {
                    "s": timedelta(seconds=amount),
                    "m": timedelta(minutes=amount),
                    "h": timedelta(hours=amount),
                    "d": timedelta(days=amount),
                }[unit]
                cutoff = datetime.now(timezone.utc) - delta
                cutoff_iso = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
            else:
                try:
                    dt = datetime.fromisoformat(since_raw.replace("Z", "+00:00"))
                except ValueError as exc:
                    raise v.invalid("since", "expected 30m/24h/7d or an ISO-8601 timestamp") from exc
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                cutoff_iso = dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        where = "WHERE ts >= ?" if cutoff_iso else ""
        params: tuple[Any, ...] = (cutoff_iso,) if cutoff_iso else ()
        rows = self.db.query(
            f"SELECT engine, COUNT(*) AS runs, COALESCE(SUM(images),0) AS images, "
            f"COALESCE(SUM(tokens),0) AS tokens, COALESCE(SUM(duration_ms),0) AS duration_ms, "
            f"COALESCE(SUM(metered),0) AS metered_runs, SUM(cost_estimate) AS cost FROM usage_events {where} "
            f"GROUP BY engine ORDER BY engine",
            params,
        )
        by_engine: dict[str, Any] = {}
        totals = {"runs": 0, "images": 0, "tokens": 0, "durationMs": 0}
        for r in rows:
            entry = {
                "runs": int(r["runs"]),
                "images": int(r["images"]),
                "tokens": int(r["tokens"]),
                "durationMs": int(r["duration_ms"]),
                "meteredRuns": int(r["metered_runs"]),
                # Only OpenCode reports what a request cost.
                "reportedCostUsd": round(r["cost"], 6) if r["cost"] is not None else None,
            }
            by_engine[r["engine"]] = entry
            totals["runs"] += entry["runs"]
            totals["images"] += entry["images"]
            totals["tokens"] += entry["tokens"]
            totals["durationMs"] += entry["durationMs"]
        ev_rows = self.db.query(
            f"SELECT ts, engine, model, role, project_id, generation_id, images, tokens, "
            f"duration_ms, metered FROM usage_events {where} ORDER BY id DESC LIMIT 50",
            params,
        )
        events = [
            {
                "ts": r["ts"],
                "engine": r["engine"],
                "model": r["model"],
                "role": r["role"],
                "projectId": r["project_id"],
                "generationId": r["generation_id"],
                "images": r["images"],
                "tokens": r["tokens"],
                "durationMs": r["duration_ms"],
                "metered": bool(r["metered"]),
            }
            for r in ev_rows
        ]
        return {
            "since": since_raw or "all",
            "cutoff": cutoff_iso,
            "totals": totals,
            "byEngine": by_engine,
            "events": events,
        }

    def get_status(self) -> dict[str, Any]:
        listing = self.list_engines()
        q = self.db.query_one(
            "SELECT COALESCE(SUM(CASE WHEN status='queued' THEN 1 ELSE 0 END),0) AS queued, "
            "COALESCE(SUM(CASE WHEN status='running' THEN 1 ELSE 0 END),0) AS running FROM jobs"
        ) or {"queued": 0, "running": 0}
        usage = self.db.query_one(
            "SELECT COUNT(*) AS runs, COALESCE(SUM(images),0) AS images, "
            "COALESCE(SUM(tokens),0) AS tokens FROM usage_events"
        ) or {"runs": 0, "images": 0, "tokens": 0}
        counts = self.db.query_one(
            "SELECT (SELECT COUNT(*) FROM projects) AS projects, "
            "(SELECT COUNT(*) FROM sprites) AS sprites"
        ) or {"projects": 0, "sprites": 0}
        try:
            free_gb = round(shutil.disk_usage(self.store.root).free / 1e9, 1)
        except OSError:
            free_gb = None
        with self.db.connect() as conn:
            paid = {
                f"{kind}s": {"used": self._paid_today(conn, kind), "limit": self._paid_limit(kind)}
                for kind in ("image", "text")
            }
        return {
            "ok": True,
            "paidToday": paid,
            "version": __version__,
            "baseUrl": self.base_url,
            "dataDir": str(self.store.root),
            "config": str(self.config.source) if self.config.source else None,
            "engines": {e["name"]: e["health"] for e in listing["engines"]},
            "audioEngines": {e["name"]: e["health"] for e in listing["audioEngines"]},
            "queue": {
                "queued": int(q["queued"]),
                "running": int(q["running"]),
                "activeLimit": self.config.server.max_active_jobs,
            },
            "usage": {
                "runs": int(usage["runs"]),
                "images": int(usage["images"]),
                "tokens": int(usage["tokens"]),
            },
            "counts": {
                "projects": int(counts["projects"]),
                "sprites": int(counts["sprites"]),
            },
            "diskFreeGb": free_gb,
            "offline": self._offline_mode(),
            "fallback": list(self.config.engines.fallback),
            "local": {
                "enabled": self.config.local.enabled,
                "model": self.config.local.model,
                "matteBackend": self.config.local.matte_backend,
                "offline": self._offline_mode(),
            },
        }
