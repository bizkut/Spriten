"""Animation generation, polling, processing and listing."""

from __future__ import annotations

import json
import sqlite3
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..engines.base import EngineError, ImageRequest
from ..pipeline import animation as anim_pipe
from ..pipeline.pose_guide import write_pose_guide_frames
from . import validation as v
from .db import utcnow
from .errors import APIError, api_error_from_engine


class AnimationMixin:
    def generate_animation(self, sprite_id: str, payload: Any) -> dict[str, Any]:
        spr = self.db.query_one("SELECT * FROM sprites WHERE id=?", (sprite_id,))
        if spr is None:
            raise APIError("RESOURCE_NOT_FOUND", f"sprite not found: {sprite_id}", hint={"action": "list_sprites"})
        project = self._project_row(spr["project_id"])
        if project is None:
            raise APIError("RESOURCE_NOT_FOUND", f"project not found: {spr['project_id']}")
        p = v.require_payload(payload)

        type_ = v.get_choice(p, "type", anim_pipe.ANIMATION_TYPES, required=True)
        archetype = v.get_choice(p, "archetype", anim_pipe.ARCHETYPES, default="humanoid_biped")
        direction = v.get_choice(p, "direction", anim_pipe.DIRECTIONS, default="right")
        weapon_hand = None
        if p.get("weaponHand") is not None:
            weapon_hand = v.get_choice(p, "weaponHand", ("left", "right", "both"))
        weapon_type = None
        if p.get("weaponType") is not None:
            weapon_type = v.get_str(p, "weaponType", max_len=40)
        has_shield = v.get_bool(p, "hasShield", default=False)
        quality = v.get_choice(p, "quality", ("standard", "premium"), default="standard")
        if quality == "premium":
            raise APIError(
                "FEATURE_DISABLED",
                "premium (video-path) animation is not available locally yet; use quality=standard",
                hint={"action": "use_standard"},
            )
        idle_preset = None
        if p.get("idlePreset") is not None:
            idle_preset = v.get_choice(p, "idlePreset", anim_pipe.IDLE_PRESETS)
        if idle_preset and type_ != "idle":
            raise v.invalid("idlePreset", "only valid when type is idle")
        custom = None
        if p.get("customDescription") is not None:
            custom = v.get_str(p, "customDescription", max_len=500)
        frame_count = v.get_int(p, "frameCount", default=8, minimum=2, maximum=12)
        fps = v.get_int(p, "fps", default=12, minimum=4, maximum=60)
        smooth_frames = None
        if p.get("smoothFrames") is not None:
            sf = p["smoothFrames"]
            if isinstance(sf, bool) or sf not in (16, 24):
                raise v.invalid("smoothFrames", "must be 16 or 24")
            smooth_frames = int(sf)
        default_res = f"{spr['width']}x{spr['height']}"
        resolution = v.get_choice(p, "resolution", v.RESOLUTIONS, default=None) or (
            default_res if default_res in v.RESOLUTIONS else "64x64"
        )
        normalize_size = v.get_bool(p, "normalizeSize", default=True)
        request_id = v.parse_request_id(p.get("requestId"))

        if request_id:
            existing = self.db.query_one(
                "SELECT a.id AS animation_id, a.generation_id, j.status FROM animations a "
                "JOIN generations g ON g.id = a.generation_id "
                "JOIN jobs j ON j.generation_id = a.generation_id WHERE g.request_id=?",
                (request_id,),
            )
            if existing is not None:
                return {
                    "animationId": existing["animation_id"],
                    "generationId": existing["generation_id"],
                    "status": existing["status"],
                    "idempotentReplay": True,
                }

        engine_name = project["engine_id"]
        if engine_name not in self.config.engines.image:
            raise APIError("ENGINE_UNAVAILABLE", f"engine not configured: {engine_name}")
        if project["local_only"] and engine_name in self.config.engines.remote_engines:
            raise APIError(
                "ENGINE_UNAVAILABLE",
                f"engine `{engine_name}` is remote and denied for localOnly projects",
                hint={"action": "pick_local"},
            )
        self._engine(engine_name)
        if not self._selected_variant_row(spr):
            raise APIError("RESOURCE_NOT_FOUND", f"sprite has no image variants: {sprite_id}")

        anim_id = "anm_" + uuid.uuid4().hex[:12]
        gen_id = "gen_" + uuid.uuid4().hex[:12]
        now = utcnow()
        params = {
            "animationId": anim_id,
            "spriteId": sprite_id,
            "type": type_,
            "archetype": archetype,
            "direction": direction,
            "weaponHand": weapon_hand,
            "weaponType": weapon_type,
            "hasShield": has_shield,
            "quality": quality,
            "idlePreset": idle_preset,
            "customDescription": custom,
            "frameCount": frame_count,
            "fps": fps,
            "smoothFrames": smooth_frames,
            "resolution": resolution,
            "normalizeSize": normalize_size,
            "engine": engine_name,
            "model": None,
        }
        try:
            with self.db.transaction() as conn:
                if request_id:
                    row = conn.execute(
                        "SELECT a.id AS animation_id, a.generation_id, j.status FROM animations a "
                        "JOIN generations g ON g.id = a.generation_id "
                        "JOIN jobs j ON j.generation_id = a.generation_id WHERE g.request_id=?",
                        (request_id,),
                    ).fetchone()
                    if row is not None:
                        return {
                            "animationId": row["animation_id"],
                            "generationId": row["generation_id"],
                            "status": row["status"],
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
                    (
                        gen_id,
                        project["id"],
                        "animation",
                        request_id,
                        f"{type_} animation for sprite {sprite_id}",
                        json.dumps(params),
                        now,
                    ),
                )
                conn.execute(
                    "INSERT INTO animations (id, generation_id, sprite_id, project_id, type, archetype, "
                    "direction, weapon_hand, weapon_type, has_shield, quality, idle_preset, "
                    "custom_description, frame_count, fps, smooth_frames, resolution, normalize_size, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        anim_id,
                        gen_id,
                        sprite_id,
                        project["id"],
                        type_,
                        archetype,
                        direction,
                        weapon_hand,
                        weapon_type,
                        1 if has_shield else 0,
                        quality,
                        idle_preset,
                        custom,
                        frame_count,
                        fps,
                        smooth_frames,
                        resolution,
                        1 if normalize_size else 0,
                        now,
                    ),
                )
                conn.execute(
                    "INSERT INTO jobs (generation_id, status, priority, progress, stage, created_at) "
                    "VALUES (?, 'queued', 0, 0, 'queued', ?)",
                    (gen_id, now),
                )
        except sqlite3.IntegrityError:
            if request_id:
                existing = self.db.query_one(
                    "SELECT a.id AS animation_id, a.generation_id, j.status FROM animations a "
                    "JOIN generations g ON g.id = a.generation_id "
                    "JOIN jobs j ON j.generation_id = a.generation_id WHERE g.request_id=?",
                    (request_id,),
                )
                if existing is not None:
                    return {
                        "animationId": existing["animation_id"],
                        "generationId": existing["generation_id"],
                        "status": existing["status"],
                        "idempotentReplay": True,
                    }
            raise
        self.queue.wake()
        return {"animationId": anim_id, "generationId": gen_id, "status": "queued"}

    def _process_animation_job(self, gid: str) -> None:
        gen = self.db.query_one("SELECT * FROM generations WHERE id=?", (gid,))
        if gen is None:
            return
        try:
            project = self._project_row(gen["project_id"])
            if project is None:
                raise APIError("RESOURCE_NOT_FOUND", f"project not found: {gen['project_id']}")
            params = json.loads(gen["params_json"])
            anim_row = self.db.query_one("SELECT * FROM animations WHERE generation_id=?", (gid,))
            if anim_row is None:
                raise APIError("RESOURCE_NOT_FOUND", f"animation record missing for {gid}")
            anim_id = anim_row["id"]
            sprite_id = anim_row["sprite_id"]
            engine_name = params["engine"]
            if project["local_only"] and engine_name in self.config.engines.remote_engines:
                raise APIError(
                    "ENGINE_UNAVAILABLE",
                    f"engine `{engine_name}` is remote and denied for localOnly projects",
                    hint={"action": "pick_local"},
                )
            engine = self._engine(engine_name)
            spr = self.db.query_one("SELECT * FROM sprites WHERE id=?", (sprite_id,))
            if spr is None:
                raise APIError("RESOURCE_NOT_FOUND", f"sprite not found: {sprite_id}")
            var = self._selected_variant_row(spr)
            base_path = self.store.abs(var["path"])
            if not base_path.is_file():
                raise APIError("RESOURCE_NOT_FOUND", f"base sprite image missing: {base_path}")

            tw, th = v.parse_resolution(params["resolution"])
            palette = json.loads(project["palette_json"]) if project["palette_json"] else None
            n = int(params["smoothFrames"]) if params.get("smoothFrames") else int(params["frameCount"])
            fps = int(params["fps"])
            anim_dir = self.store.animation_dir(project["id"], anim_id)
            guides_dir = anim_dir / "guides"
            raw_dir = anim_dir / "raw"
            guide_paths = write_pose_guide_frames(
                guides_dir,
                archetype=params["archetype"],
                action=params["type"],
                direction=params["direction"],
                frame_count=n,
                fps=fps,
                idle_preset=params.get("idlePreset") or "breath",
                custom_description=params.get("customDescription") or "",
                weapon_hand=params.get("weaponHand"),
                weapon_type=params.get("weaponType"),
                has_shield=bool(params.get("hasShield")),
            )
            prompts = [
                anim_pipe.build_animation_prompt(
                    type=params["type"],
                    direction=params["direction"],
                    frame_index=i,
                    frame_count=n,
                    archetype=params["archetype"],
                    weapon_hand=params.get("weaponHand"),
                    weapon_type=params.get("weaponType"),
                    has_shield=bool(params.get("hasShield")),
                    idle_preset=params.get("idlePreset") or "breath",
                    custom_description=params.get("customDescription"),
                )
                for i in range(n)
            ]
            base_notes = [
                "IMAGE 1: character reference — keep this exact character, palette, outline and shading.",
                "IMAGE 2: POSE guide — match this pose, proportions and facing; ignore its colors and stick-figure rendering.",
            ]

            def _gen(idx: int):
                return engine.generate(
                    ImageRequest(
                        prompt=prompts[idx],
                        out_dir=raw_dir,
                        filename=f"frame-{idx + 1:02d}-raw.png",
                        reference_images=[base_path, guide_paths[idx]],
                        reference_notes=base_notes,
                        metadata={"frameIndex": idx + 1, "frameCount": n, "animationId": anim_id},
                    )
                )

            self.queue.set_progress(gid, f"generating 0/{n} frames", 0.02)
            raw_paths: list[Path | None] = [None] * n
            errors: list[BaseException] = []
            done = 0
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="anim-frame") as ex:
                futures = {ex.submit(_gen, i): i for i in range(n)}
                for fut in as_completed(futures):
                    i = futures[fut]
                    try:
                        raw = fut.result()
                    except Exception as exc:
                        errors.append(exc)
                        for other in futures:
                            other.cancel()
                        continue
                    raw_paths[i] = raw.path
                    self._record_model_run(gid, i + 1, raw, params)
                    self._record_usage(project["id"], gid, raw, i + 1, role="animation")
                    done += 1
                    self.queue.set_progress(
                        gid, f"generated frame {done}/{n}", 0.02 + 0.68 * done / n
                    )
            if errors:
                exc = errors[0]
                if isinstance(exc, EngineError):
                    raise api_error_from_engine(exc) from exc
                raise exc
            if any(p is None for p in raw_paths):
                raise APIError(
                    "ENGINE_ERROR",
                    "some animation frames were not generated",
                    hint={"action": "retry"},
                    retryable=True,
                )

            self.queue.set_progress(gid, "post-processing frames", 0.74)
            frames, pal_hex = anim_pipe.postprocess_animation_frames(
                [p for p in raw_paths if p is not None],
                target_w=tw,
                target_h=th,
                palette=palette,
            )
            cyclic = params["type"] in anim_pipe.CYCLIC_TYPES
            retries = 0
            while retries < 2:
                dup_idx = None
                for i in range(1, n):
                    if anim_pipe.frame_diff(frames[i].image, frames[i - 1].image) == 0:
                        dup_idx = i
                        break
                if (
                    dup_idx is None
                    and cyclic
                    and n > 1
                    and anim_pipe.frame_diff(frames[-1].image, frames[0].image) == 0
                ):
                    dup_idx = n - 1
                if dup_idx is None:
                    break
                retries += 1
                try:
                    raw2 = engine.generate(
                        ImageRequest(
                            prompt=prompts[dup_idx],
                            out_dir=raw_dir,
                            filename=f"frame-{dup_idx + 1:02d}-retry{retries}-raw.png",
                            reference_images=[base_path, guide_paths[dup_idx]],
                            reference_notes=base_notes,
                            metadata={"frameIndex": dup_idx + 1, "retry": retries},
                        )
                    )
                    self._record_model_run(gid, dup_idx + 1, raw2, params)
                    self._record_usage(project["id"], gid, raw2, dup_idx + 1, role="animation")
                    raw_paths[dup_idx] = raw2.path
                    frames, pal_hex = anim_pipe.postprocess_animation_frames(
                        [p for p in raw_paths if p is not None],
                        target_w=tw,
                        target_h=th,
                        palette=palette,
                    )
                except Exception:
                    break

            images = [f.image for f in frames]
            frame_diffs = [
                round(anim_pipe.frame_diff(images[i], images[i + 1]), 6) for i in range(n - 1)
            ]
            a_var = anim_pipe.anchor_variance(frames)
            loop = anim_pipe.loop_metrics(images, cyclic)
            self.queue.set_progress(gid, "assembling sheet", 0.9)
            assembled = anim_pipe.assemble_animation(
                frames,
                fps=fps,
                out_dir=anim_dir,
                type=params["type"],
                direction=params["direction"],
                frame_infos=[{"anchor": {"x": f.anchor_x, "y": f.anchor_y}} for f in frames],
                extra_meta={"spriteId": sprite_id, "archetype": params["archetype"]},
            )
            rel = self.store.rel
            frames_meta = [
                {
                    "index": f.index,
                    "path": rel(assembled["framePaths"][i]),
                    "anchor": {"x": f.anchor_x, "y": f.anchor_y},
                    "bbox": list(f.bbox),
                }
                for i, f in enumerate(frames)
            ]
            organically = utcnow()
            meta = {
                "animationId": anim_id,
                "spriteId": sprite_id,
                "projectId": project["id"],
                "generationId": gid,
                "type": params["type"],
                "archetype": params["archetype"],
                "direction": params["direction"],
                "weaponHand": params.get("weaponHand"),
                "weaponType": params.get("weaponType"),
                "hasShield": bool(params.get("hasShield")),
                "quality": params.get("quality"),
                "idlePreset": params.get("idlePreset"),
                "customDescription": params.get("customDescription"),
                "frameCount": n,
                "requestedFrameCount": int(params["frameCount"]),
                "smoothFrames": params.get("smoothFrames"),
                "fps": fps,
                "resolution": {"width": tw, "height": th},
                "normalizeSize": bool(params.get("normalizeSize")),
                "palette": pal_hex,
                "frames": frames_meta,
                "anchorVariance": a_var,
                "frameDiffs": frame_diffs,
                "loopContinuity": loop,
                "duplicateRetries": retries,
                "sheetPath": rel(assembled["sheetPath"]),
                "atlasPath": rel(assembled["atlasPath"]),
                "gifPath": rel(assembled["gifPath"]),
                "createdAt": organically,
            }
            meta_path = anim_dir / "meta.json"
            self.store.write_json(meta_path, meta)
            self.store.register_file(self.db, meta_path)
            for p in assembled["framePaths"] + [
                assembled["sheetPath"],
                assembled["atlasPath"],
                assembled["gifPath"],
            ]:
                self.store.register_file(self.db, p)
            self.db.execute(
                "UPDATE animations SET sheet_path=?, atlas_path=?, gif_path=?, frames_json=?, "
                "meta_json=?, finished_at=? WHERE id=?",
                (
                    meta["sheetPath"],
                    meta["atlasPath"],
                    meta["gifPath"],
                    json.dumps([f["path"] for f in frames_meta]),
                    json.dumps(meta),
                    organically,
                    anim_id,
                ),
            )
            self.queue.finish(gid, "succeeded", progress=1.0, stage="succeeded")
        except APIError as exc:
            self.queue.finish(gid, "failed", error=exc.to_body())
            self.db.execute("UPDATE animations SET finished_at=? WHERE generation_id=?", (utcnow(), gid))
        except EngineError as exc:
            err = api_error_from_engine(exc)
            self.queue.finish(gid, "failed", error=err.to_body())
            self.db.execute("UPDATE animations SET finished_at=? WHERE generation_id=?", (utcnow(), gid))
        except Exception as exc:
            traceback.print_exc()
            err = APIError(
                "ENGINE_ERROR",
                f"animation failed: {type(exc).__name__}: {exc}",
                hint={"action": "retry"},
                retryable=True,
            )
            self.queue.finish(gid, "failed", error=err.to_body())
            self.db.execute("UPDATE animations SET finished_at=? WHERE generation_id=?", (utcnow(), gid))

    def _animation_error(self, row: dict[str, Any]) -> dict[str, Any] | None:
        if not row.get("error_code"):
            return None
        hint: Any = None
        if row.get("error_hint"):
            try:
                hint = json.loads(row["error_hint"])
            except ValueError:
                hint = {"action": "fix", "details": {"message": row["error_hint"]}}
        return {"code": row["error_code"], "message": row["error_message"], "hint": hint}

    def get_animation(self, animation_id: str) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT a.*, j.status AS job_status, j.stage, j.progress, j.error_code, "
            "j.error_message, j.error_hint, j.started_at, j.finished_at AS job_finished_at "
            "FROM animations a JOIN jobs j ON j.generation_id = a.generation_id WHERE a.id=?",
            (animation_id,),
        )
        if row is None:
            raise APIError("RESOURCE_NOT_FOUND", f"animation not found: {animation_id}")
        meta: dict[str, Any] = {}
        if row["meta_json"]:
            try:
                meta = json.loads(row["meta_json"])
            except ValueError:
                meta = {}
        frames: list[dict[str, Any]] = []
        for fr in meta.get("frames", []):
            rel = fr.get("path")
            frames.append(
                {
                    "index": fr.get("index"),
                    "path": str(self.store.abs(rel)) if rel else None,
                    "url": self._url(rel) if rel else None,
                    "anchor": fr.get("anchor"),
                    "bbox": fr.get("bbox"),
                }
            )
        sheet_ref = self._file_ref(row["sheet_path"]) if row["sheet_path"] else None
        atlas_ref = self._file_ref(row["atlas_path"]) if row["atlas_path"] else None
        gif_ref = self._file_ref(row["gif_path"]) if row["gif_path"] else None
        out = {
            "id": row["id"],
            "animationId": row["id"],
            "spriteId": row["sprite_id"],
            "projectId": row["project_id"],
            "generationId": row["generation_id"],
            "status": row["job_status"],
            "stage": row["stage"],
            "progress": round(float(row["progress"]), 3),
            "error": self._animation_error(row),
            "type": row["type"],
            "archetype": row["archetype"],
            "direction": row["direction"],
            "weaponHand": row["weapon_hand"],
            "weaponType": row["weapon_type"],
            "hasShield": bool(row["has_shield"]),
            "quality": row["quality"],
            "idlePreset": row["idle_preset"],
            "customDescription": row["custom_description"],
            "frameCount": meta.get("frameCount", row["frame_count"]),
            "requestedFrameCount": meta.get("requestedFrameCount", row["frame_count"]),
            "smoothFrames": row["smooth_frames"],
            "fps": row["fps"],
            "resolution": row["resolution"],
            "normalizeSize": bool(row["normalize_size"]),
            "createdAt": row["created_at"],
            "startedAt": row["started_at"],
            "finishedAt": row["job_finished_at"],
            "sheet": sheet_ref,
            "atlas": atlas_ref,
            "gif": gif_ref,
            "frames": frames,
            "palette": meta.get("palette"),
            "anchorVariance": meta.get("anchorVariance"),
            "frameDiffs": meta.get("frameDiffs"),
            "loopContinuity": meta.get("loopContinuity"),
            "duplicateRetries": meta.get("duplicateRetries"),
        }
        return out

    def list_sprite_animations(self, sprite_id: str) -> dict[str, Any]:
        spr = self.db.query_one("SELECT * FROM sprites WHERE id=?", (sprite_id,))
        if spr is None:
            raise APIError("RESOURCE_NOT_FOUND", f"sprite not found: {sprite_id}", hint={"action": "list_sprites"})
        rows = self.db.query(
            "SELECT a.*, j.status AS job_status, j.stage, j.progress, j.error_code, j.error_message "
            "FROM animations a JOIN jobs j ON j.generation_id = a.generation_id "
            "WHERE a.sprite_id=? ORDER BY a.created_at ASC, a.rowid ASC",
            (sprite_id,),
        )
        latest: dict[tuple[str, str], str] = {}
        for r in rows:
            latest[(r["type"], r["direction"])] = r["id"]
        out = []
        for r in rows:
            meta: dict[str, Any] = {}
            if r["meta_json"]:
                try:
                    meta = json.loads(r["meta_json"])
                except ValueError:
                    meta = {}
            out.append(
                {
                    "id": r["id"],
                    "animationId": r["id"],
                    "spriteId": r["sprite_id"],
                    "type": r["type"],
                    "archetype": r["archetype"],
                    "direction": r["direction"],
                    "quality": r["quality"],
                    "frameCount": meta.get("frameCount", r["frame_count"]),
                    "fps": r["fps"],
                    "status": r["job_status"],
                    "isLatest": latest.get((r["type"], r["direction"])) == r["id"],
                    "sheet": self._file_ref(r["sheet_path"]) if r["sheet_path"] else None,
                    "atlas": self._file_ref(r["atlas_path"]) if r["atlas_path"] else None,
                    "gif": self._file_ref(r["gif_path"]) if r["gif_path"] else None,
                    "createdAt": r["created_at"],
                    "finishedAt": r["finished_at"],
                }
            )
        return {"spriteId": sprite_id, "animations": out}

    def process_animation(self, animation_id: str, payload: Any) -> dict[str, Any]:
        p = v.require_payload(payload)
        mode = v.get_choice(p, "mode", anim_pipe.PROCESS_MODES, required=True)
        row = self.db.query_one(
            "SELECT a.*, j.status AS job_status FROM animations a "
            "JOIN jobs j ON j.generation_id = a.generation_id WHERE a.id=?",
            (animation_id,),
        )
        if row is None:
            raise APIError("RESOURCE_NOT_FOUND", f"animation not found: {animation_id}")
        if row["job_status"] in ("queued", "running"):
            raise APIError(
                "JOB_IN_PROGRESS",
                f"animation {animation_id} has not finished yet",
                hint={"action": "poll", "details": {"animationId": animation_id}},
            )
        if row["job_status"] != "succeeded" or not row["frames_json"]:
            raise APIError(
                "VALIDATION_FAILED",
                f"animation {animation_id} has no completed frames to process",
                hint={"action": "get_animation"},
            )
        frame_rels = json.loads(row["frames_json"])
        images: list[Image.Image] = []
        for rel in frame_rels:
            with Image.open(self.store.abs(rel)) as im:
                images.append(im.convert("RGBA"))
        processed = anim_pipe.process_animation_frames(images, mode)
        anim_dir = self.store.animation_dir(row["project_id"], animation_id)
        out_dir = anim_dir / f"processed-{mode}"
        fps = int(row["fps"])
        frame_infos = []
        from ..pipeline.anchor import alpha_bbox

        for img in processed:
            box = alpha_bbox(img) or (0, 0, 1, 1)
            frame_infos.append({"anchor": {"x": (box[0] + box[2]) // 2, "y": box[3]}})
        assembled = anim_pipe.assemble_animation(
            processed,
            fps=fps,
            out_dir=out_dir,
            type=row["type"],
            direction=row["direction"],
            frame_infos=frame_infos,
            extra_meta={"mode": mode, "sourceAnimationId": animation_id},
        )
        meta = {
            "animationId": animation_id,
            "mode": mode,
            "frames": [
                {
                    "index": i + 1,
                    "path": self.store.rel(assembled["framePaths"][i]),
                    "width": img.width,
                    "height": img.height,
                    "anchor": frame_infos[i]["anchor"],
                }
                for i, img in enumerate(processed)
            ],
            "sheet": self.store.rel(assembled["sheetPath"]),
            "atlas": self.store.rel(assembled["atlasPath"]),
            "gif": self.store.rel(assembled["gifPath"]),
        }
        meta_path = out_dir / "meta.json"
        self.store.write_json(meta_path, meta)
        for path in assembled["framePaths"] + [
            assembled["sheetPath"],
            assembled["atlasPath"],
            assembled["gifPath"],
            meta_path,
        ]:
            self.store.register_file(self.db, path)
        changed = any(
            Image.open(assembled["framePaths"][i]).size != images[i].size
            or not np.array_equal(np.asarray(processed[i]), np.asarray(images[i]))
            for i in range(len(images))
        )
        return {
            "animationId": animation_id,
            "mode": mode,
            "processedDir": str(out_dir),
            "sheet": self._file_ref(self.store.rel(assembled["sheetPath"])),
            "atlas": self._file_ref(self.store.rel(assembled["atlasPath"])),
            "gif": self._file_ref(self.store.rel(assembled["gifPath"])),
            "frames": [
                {
                    "index": f["index"],
                    "path": str(self.store.abs(f["path"])),
                    "url": self._url(f["path"]),
                    "width": f["width"],
                    "height": f["height"],
                    "anchor": f["anchor"],
                }
                for f in meta["frames"]
            ],
            "changed": bool(changed),
        }
