"""Business logic shared by REST and MCP: projects, generations, sprites, usage."""

from __future__ import annotations

import json
import re
import secrets
import shutil
import sqlite3
import threading
import traceback
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from .. import __version__
from ..config import Config
from ..engines import get_image_engine
from ..engines.base import EngineError, ImageEngine, ImageRequest, RawImage
from ..pipeline.contact_sheet import make_contact_sheet
from ..pipeline.prompt_compiler import compile_sprite_prompt
from ..pipeline.sprite import SpritePostOptions, postprocess_sprite
from . import validation as v
from .db import Database, utcnow
from .errors import APIError, api_error_from_engine
from .jobs import JobQueue
from .store import Store

_SINCE_RE = re.compile(r"^(\d+)([smhd])$")


class Service:
    def __init__(
        self,
        config: Config,
        db: Database,
        store: Store,
        engines: dict[str, ImageEngine] | None = None,
    ):
        self.config = config
        self.db = db
        self.store = store
        self._engines: dict[str, ImageEngine] = dict(engines or {})
        self._engines_lock = threading.Lock()
        self.queue = JobQueue(
            db, self._process_generation, max_active_jobs=config.server.max_active_jobs
        )

    def start(self) -> None:
        self.queue.start()

    def stop(self) -> None:
        self.queue.stop()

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
            self._engines[name] = engine
            return engine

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

        allowed = [
            n
            for n in self.config.engines.image
            if not (local_only and n in self.config.engines.remote_engines)
        ]
        if not allowed:
            raise APIError(
                "ENGINE_UNAVAILABLE",
                "no local image engine is configured for a localOnly project",
                hint={
                    "action": "configure",
                    "details": {
                        "configured": list(self.config.engines.image),
                        "remote": list(self.config.engines.remote_engines),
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
            if requested_engine not in allowed:
                raise APIError(
                    "ENGINE_UNAVAILABLE",
                    f"engine `{requested_engine}` is remote and denied for localOnly projects",
                    hint={"action": "pick_local", "details": {"allowed": allowed}},
                )
        engine_id = requested_engine or allowed[0]
        self._engine(engine_id)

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

        for phase2_key in ("packItems", "packType", "chainAnimation", "chainAnimations"):
            value = p.get(phase2_key)
            if value not in (None, False, "", []):
                raise APIError(
                    "FEATURE_DISABLED",
                    f"`{phase2_key}` is not available in Phase 1",
                    hint={"action": "omit", "details": {"arrives": "Phase 2"}},
                )

        variant_count = v.get_int(p, "variantCount", default=1, minimum=1, maximum=3)
        resolution = v.get_choice(p, "resolution", v.RESOLUTIONS, default=None) or project["resolution"]
        v.parse_resolution(resolution)
        pixel_perfect = v.get_choice(
            p, "pixelPerfect", v.PIXEL_PERFECT_MODES, default=project["pixel_perfect"]
        )
        no_base = v.get_bool(p, "noBase", default=False)
        skip_bg = v.get_bool(p, "skipBgRemoval", default=False)
        seed = v.get_int(p, "seed", default=project["seed"], minimum=0, maximum=2**31 - 1)
        model = v.get_str(p, "model", max_len=128, default=None) if p.get("model") is not None else None
        engine_name = v.get_str(p, "engine", max_len=64, default=None) or project["engine_id"]
        if engine_name not in self.config.engines.image:
            raise v.invalid(
                "engine",
                f"unknown engine {engine_name!r} (configured: {', '.join(self.config.engines.image)})",
            )
        if project["local_only"] and engine_name in self.config.engines.remote_engines:
            raise APIError(
                "ENGINE_UNAVAILABLE",
                f"engine `{engine_name}` is remote and denied for localOnly projects",
                hint={"action": "pick_local"},
            )
        self._engine(engine_name)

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
            "webhookUrl": webhook_url,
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

    def _record_model_run(self, gid: str, index: int, raw: RawImage, params: dict[str, Any]) -> None:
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

    def _record_usage(self, project_id: str, gid: str, raw: RawImage, index: int) -> None:
        metered = 1 if raw.engine in ("claude-api",) else 0
        self.db.execute(
            "INSERT INTO usage_events (ts, engine, model, role, project_id, generation_id, images, "
            "tokens, duration_ms, metered, cost_estimate, meta_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                utcnow(),
                raw.engine,
                raw.model,
                "image",
                project_id,
                gid,
                1,
                raw.tokens,
                int(round(raw.duration_s * 1000)),
                metered,
                None,
                json.dumps({"variantIndex": index}),
            ),
        )

    def _process_generation(self, gid: str) -> None:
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
            compiled = compile_sprite_prompt(
                gen["prompt"],
                art_style=project["art_style"],
                view_angle=project["view_angle"],
                resolution=params["resolution"],
                palette=palette,
                no_base=bool(params.get("noBase")),
                skip_bg_removal=bool(params.get("skipBgRemoval")),
            )
            n = int(params["variantCount"])
            sprite_id = "spr_" + uuid.uuid4().hex[:12]
            sprite_dir = self.store.sprite_dir(project["id"], sprite_id)
            raw_dir = sprite_dir / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)

            variants: list[dict[str, Any]] = []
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
            info: dict[str, Any] = {
                "name": name,
                "role": "image",
                "remote": name in self.config.engines.remote_engines,
                "model": self.config.codex.model if name == "codex-cli" else None,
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
        return {"engines": out}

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
            f"COALESCE(SUM(metered),0) AS metered_runs FROM usage_events {where} "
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
        engines = self.list_engines()["engines"]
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
        return {
            "ok": True,
            "version": __version__,
            "baseUrl": self.base_url,
            "dataDir": str(self.store.root),
            "config": str(self.config.source) if self.config.source else None,
            "engines": {e["name"]: e["health"] for e in engines},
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
        }
