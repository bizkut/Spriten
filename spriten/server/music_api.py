"""Async music generation, loop seam and downloads."""

from __future__ import annotations

import json
import math
import sqlite3
import traceback
import uuid
from typing import Any

import numpy as np

from ..engines.audio import AudioRequest
from ..engines.music import SAMPLE_RATE, ProceduralMusicEngine
from ..pipeline import music as music_pipe
from ..pipeline.sound import SILENT_PEAK
from . import validation as v
from .db import utcnow
from .errors import APIError


def _seconds_to_generate(params: dict[str, Any]) -> float:
    """A loop needs a tail to blend, a bar to search for the best start, and an end to cut off."""
    if not params["loop"]:
        return float(params["durationSeconds"])
    bpm = float(params["bpm"])
    needed = music_pipe.loop_requirements(bpm, int(params["bars"]), SAMPLE_RATE)["requiredSamples"]
    return needed / SAMPLE_RATE + music_pipe.bar_duration_s(bpm) + 1.5


class MusicMixin:
    # -- helpers ---------------------------------------------------------
    def _music_error(self, row: dict[str, Any]) -> dict[str, Any] | None:
        if not row.get("error_code"):
            return None
        hint: Any = None
        if row.get("error_hint"):
            try:
                hint = json.loads(row["error_hint"])
            except ValueError:
                hint = {"action": "fix", "details": {"message": row["error_hint"]}}
        return {"code": row["error_code"], "message": row["error_message"], "hint": hint}

    def _music_row(self, music_id: str) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT m.*, g.id AS gen_id, g.params_json, j.status AS job_status, j.stage, j.progress, "
            "j.error_code, j.error_message, j.error_hint, j.started_at, j.finished_at AS job_finished_at "
            "FROM music m JOIN generations g ON g.id = m.generation_id "
            "JOIN jobs j ON j.generation_id = m.generation_id WHERE m.id=?",
            (music_id,),
        )
        if row is None:
            raise APIError("RESOURCE_NOT_FOUND", f"music not found: {music_id}", hint={"action": "list_music"})
        return row

    def _music_doc(self, row: dict[str, Any]) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        if row.get("meta_json"):
            try:
                meta = json.loads(row["meta_json"])
            except ValueError:
                meta = {}
        requested = meta.get("requested", {})
        formats: dict[str, Any] = {}
        for fmt, col in (("wav", "wav_path"), ("flac", "flac_path"), ("ogg", "ogg_path")):
            rel = row.get(col)
            if rel:
                ref = self._file_ref(rel)
                formats[fmt] = {
                    "path": ref["path"],
                    "url": ref["url"],
                    "fileName": f"{row['id']}.{fmt}",
                    "sizeBytes": self.store.abs(rel).stat().st_size if self.store.abs(rel).is_file() else 0,
                }
        wav = formats.get("wav")
        out: dict[str, Any] = {
            "musicId": row["id"],
            "id": row["id"],
            "generationId": row["gen_id"],
            "projectId": row["project_id"],
            "prompt": row["prompt"],
            "status": row["job_status"],
            "stage": row["stage"],
            "progress": row["progress"],
            "loop": bool(row["loop"]),
            "bars": row["bars"],
            "bpm": row["bpm"],
            "key": row["key"],
            "durationSeconds": row["duration_s"] if row["duration_s"] is not None else requested.get("durationSeconds"),
            "requested": requested,
            "engine": meta.get("engine") or json.loads(row["params_json"]).get("engine"),
            "skippedEngines": meta.get("skippedEngines", []),
            "model": meta.get("model"),
            "formats": formats,
            "downloadUrl": wav["url"] if wav else None,
            "loopSeam": meta.get("loopSeam"),
            "encodedLoopSeam": meta.get("encodedLoopSeam"),
            "stats": meta.get("stats"),
            "meta": meta,
            "createdAt": row["created_at"],
            "finishedAt": row["finished_at"],
        }
        err = self._music_error(row)
        if err:
            out["error"] = err
        return out

    # -- public operations ----------------------------------------------
    def generate_music(self, payload: Any) -> dict[str, Any]:
        p = v.require_payload(payload)
        prompt = v.get_str(p, "prompt", max_len=500, required=True)
        project_id = v.get_str(p, "projectId", max_len=64, required=True)
        project = self._project_row(project_id)
        if project is None:
            raise APIError("RESOURCE_NOT_FOUND", f"project not found: {project_id}", hint={"action": "list_projects"})
        loop = v.get_bool(p, "loop", default=False)
        bpm_raw = p.get("bpm", 100)
        if isinstance(bpm_raw, bool) or not isinstance(bpm_raw, (int, float)) or not math.isfinite(float(bpm_raw)):
            raise v.invalid("bpm", "must be a number")
        bpm = round(float(bpm_raw), 2)
        if not (40 <= bpm <= 220):
            raise v.invalid("bpm", "must be between 40 and 220")
        bars: int | None = None
        duration_seconds: float
        if loop:
            bars = int(v.get_int(p, "bars", default=16, minimum=1, maximum=32))
            duration_seconds = round(bars * music_pipe.bar_duration_s(bpm), 6)
        else:
            d_raw = p.get("durationSeconds", 30)
            if isinstance(d_raw, bool) or not isinstance(d_raw, (int, float)) or not math.isfinite(float(d_raw)):
                raise v.invalid("durationSeconds", "must be a number")
            duration_seconds = round(float(d_raw), 3)
            if not (2 <= duration_seconds <= 120):
                raise v.invalid("durationSeconds", "must be between 2 and 120")
        key = v.get_str(p, "key", max_len=20, required=False)
        seed = p.get("seed")
        if seed is None:
            seed = int(project["seed"])
        else:
            seed = int(v.get_int(p, "seed", default=0, minimum=0, maximum=2147483647))
        request_id = v.parse_request_id(p.get("requestId"))
        webhook_url = v.get_str(p, "webhookUrl", max_len=500, required=False)
        if webhook_url and not (webhook_url.startswith("http://") or webhook_url.startswith("https://")):
            raise v.invalid("webhookUrl", "must be an http(s) URL")
        requested_engine = v.get_str(p, "engine", max_len=64)

        if request_id:
            existing = self.db.query_one(
                "SELECT m.id AS music_id, m.generation_id, j.status FROM music m "
                "JOIN generations g ON g.id = m.generation_id "
                "JOIN jobs j ON j.generation_id = m.generation_id WHERE g.request_id=?",
                (request_id,),
            )
            if existing is not None:
                return {
                    "musicId": existing["music_id"],
                    "generationId": existing["generation_id"],
                    "status": existing["status"],
                    "idempotentReplay": True,
                }

        music_id = "mus_" + uuid.uuid4().hex[:12]
        gen_id = "gen_" + uuid.uuid4().hex[:12]
        now = utcnow()
        params = {
            "musicId": music_id,
            "projectId": project_id,
            "prompt": prompt,
            "loop": loop,
            "bars": bars,
            "bpm": bpm,
            "key": key,
            "seed": seed,
            "durationSeconds": duration_seconds,
            "webhookUrl": webhook_url,
        }
        engines, skipped = self._audio_candidates("music", project, requested_engine, _seconds_to_generate(params))
        params.update(engine=engines[0], engines=engines, skipped=skipped)
        try:
            with self.db.transaction() as conn:
                if request_id:
                    row = conn.execute(
                        "SELECT m.id AS music_id, m.generation_id, j.status FROM music m "
                        "JOIN generations g ON g.id = m.generation_id "
                        "JOIN jobs j ON j.generation_id = m.generation_id WHERE g.request_id=?",
                        (request_id,),
                    ).fetchone()
                    if row is not None:
                        return {
                            "musicId": row["music_id"],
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
                    (gen_id, project_id, "music", request_id, prompt, json.dumps(params), now),
                )
                conn.execute(
                    "INSERT INTO music (id, generation_id, project_id, prompt, duration_s, bpm, key, loop, bars, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        music_id,
                        gen_id,
                        project_id,
                        prompt,
                        duration_seconds,
                        bpm,
                        key,
                        1 if loop else 0,
                        bars,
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
                    "SELECT m.id AS music_id, m.generation_id, j.status FROM music m "
                    "JOIN generations g ON g.id = m.generation_id "
                    "JOIN jobs j ON j.generation_id = m.generation_id WHERE g.request_id=?",
                    (request_id,),
                )
                if existing is not None:
                    return {
                        "musicId": existing["music_id"],
                        "generationId": existing["generation_id"],
                        "status": existing["status"],
                        "idempotentReplay": True,
                    }
            raise
        self.queue.wake()
        return {"musicId": music_id, "generationId": gen_id, "status": "queued"}

    def _process_music_job(self, gid: str) -> None:
        gen = self.db.query_one("SELECT * FROM generations WHERE id=?", (gid,))
        if gen is None:
            return
        params = json.loads(gen["params_json"])
        music_id = params["musicId"]
        webhook_url = params.get("webhookUrl")
        try:
            row = self.db.query_one("SELECT * FROM music WHERE generation_id=?", (gid,))
            if row is None:
                raise APIError("RESOURCE_NOT_FOUND", f"music record missing for {gid}")
            workdir = self.store.music_dir(music_id)
            workdir.mkdir(parents=True, exist_ok=True)
            engines = list(params.get("engines") or [params["engine"]])
            skipped = list(params.get("skipped") or [])
            loop = bool(params.get("loop"))
            bpm = float(params["bpm"])
            bars = params.get("bars")
            target_duration = float(params["durationSeconds"])
            self.queue.set_progress(gid, "making music", 0.1)
            raw = self._render_audio(
                gid,
                self._require_project(gen["project_id"]),
                engines,
                skipped,
                AudioRequest(
                    prompt=params["prompt"],
                    out_path=workdir / "raw.wav",
                    duration_s=_seconds_to_generate(params),
                    role="music",
                    seed=int(params.get("seed") or 0),
                    loop=loop,
                    bpm=bpm,
                    key=params.get("key"),
                ),
            )
            audio, sr = music_pipe.load_48k(raw.path), SAMPLE_RATE
            peak = float(np.abs(audio).max(initial=0.0))
            if peak < SILENT_PEAK:
                raise APIError("INVALID_OUTPUT", "the engine returned silence", hint={"action": "retry"}, retryable=True)
            composed = raw.engine != ProceduralMusicEngine.name  # the synthesizer is exact by itself
            if composed:  # room for the loop's blend, which adds two parts of the music
                audio = audio * np.float32(min(1.0, 0.7 / peak))
            seam: dict[str, Any] | None = None
            if loop:
                if composed:
                    reqs = music_pipe.loop_requirements(bpm, int(bars), sr)
                    # Leaves out the last second, where AI music likes to end.
                    body = audio[: len(audio) - sr]
                    audio = audio[music_pipe.best_loop_start(body, reqs["targetSamples"], reqs["fadeSamples"]) :]
                final, seam = music_pipe.make_loop(audio, sr, bpm, int(bars))
            else:
                final = music_pipe.trim_or_pad(audio, sr, target_duration)
                if composed:
                    fade = min(len(final), sr // 2)
                    final[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
            stats = music_pipe.audio_stats(final, sr)
            paths = music_pipe.write_formats(final, sr, workdir, "music")
            actual_duration = len(final) / sr
            # Verify loop seam on the final encoded/decoded artifacts too (lossy OGG can
            # in principle reintroduce a boundary discontinuity).
            encoded_seam: dict[str, Any] | None = None
            if loop:
                encoded_seam = {}
                for fmt_key, fmt_path in paths.items():
                    dec_audio, dec_sr = music_pipe.load_audio(fmt_path)
                    encoded_seam[fmt_key] = music_pipe.loop_seam_metrics(dec_audio, dec_sr)
                encoded_seam["ok"] = all(
                    bool(encoded_seam[f].get("ok")) for f in ("wav", "flac", "ogg")
                )
            meta = {
                "musicId": music_id,
                "projectId": gen["project_id"],
                "prompt": params["prompt"],
                "engine": raw.engine,
                "model": raw.model,
                "engineMeta": raw.meta,
                "skippedEngines": skipped,
                "requested": {
                    "loop": loop,
                    "bars": bars,
                    "bpm": bpm,
                    "key": params.get("key"),
                    "durationSeconds": target_duration,
                    "seed": params.get("seed"),
                },
                "durationSeconds": round(actual_duration, 6),
                "sampleRate": sr,
                "channels": 2,
                "bpm": bpm,
                "key": params.get("key"),
                "loop": loop,
                "bars": bars,
                "loopSeam": seam,
                "encodedLoopSeam": encoded_seam,
                "stats": stats,
                "formats": {k: self.store.rel(pth) for k, pth in paths.items()},
                "createdAt": utcnow(),
            }
            meta_path = workdir / "meta.json"
            self.store.write_json(meta_path, meta)
            # Remove intermediate raw file (float WAV) to keep the store compact.
            if raw.path.is_file() and raw.path != paths["wav"]:
                try:
                    raw.path.unlink()
                except OSError:
                    pass
            for pth in paths.values():
                self.store.register_file(self.db, pth)
            self.store.register_file(self.db, meta_path)
            self.db.execute(
                "UPDATE music SET wav_path=?, flac_path=?, ogg_path=?, duration_s=?, bpm=?, key=?, "
                "meta_json=?, finished_at=? WHERE id=?",
                (
                    self.store.rel(paths["wav"]),
                    self.store.rel(paths["flac"]),
                    self.store.rel(paths["ogg"]),
                    round(actual_duration, 6),
                    bpm,
                    params.get("key"),
                    json.dumps(meta),
                    utcnow(),
                    music_id,
                ),
            )
            self.queue.finish(gid, "succeeded", progress=1.0, stage="succeeded")
            self._fire_webhook(
                webhook_url,
                {
                    "event": "music.completed",
                    "musicId": music_id,
                    "generationId": gid,
                    "status": "succeeded",
                    "loop": loop,
                    "bars": bars,
                    "bpm": bpm,
                    "durationSeconds": round(actual_duration, 6),
                    "loopSeam": seam,
                    "formats": {
                        k: {"url": self._url(self.store.rel(pth)), "path": str(pth)}
                        for k, pth in paths.items()
                    },
                },
            )
        except APIError as exc:
            body = exc.to_body()
            self.queue.finish(gid, "failed", error=body)
            self.db.execute("UPDATE music SET finished_at=? WHERE generation_id=?", (utcnow(), gid))
            self._fire_webhook(
                webhook_url,
                {"event": "music.failed", "musicId": music_id, "generationId": gid, "status": "failed", "error": body},
            )
        except Exception as exc:
            traceback.print_exc()
            err = APIError(
                "ENGINE_ERROR",
                f"music generation failed: {type(exc).__name__}: {exc}",
                hint={"action": "retry"},
                retryable=True,
            )
            body = err.to_body()
            self.queue.finish(gid, "failed", error=body)
            self.db.execute("UPDATE music SET finished_at=? WHERE generation_id=?", (utcnow(), gid))
            self._fire_webhook(
                webhook_url,
                {"event": "music.failed", "musicId": music_id, "generationId": gid, "status": "failed", "error": body},
            )
        finally:
            self._release_audio_model()

    def get_music(self, music_id: str) -> dict[str, Any]:
        return self._music_doc(self._music_row(music_id))

    def list_music(self, project_id: str | None = None) -> dict[str, Any]:
        if project_id:
            if self._project_row(project_id) is None:
                raise APIError("RESOURCE_NOT_FOUND", f"project not found: {project_id}")
            rows = self.db.query(
                "SELECT m.*, g.id AS gen_id, g.params_json, j.status AS job_status, j.stage, j.progress, "
                "j.error_code, j.error_message, j.error_hint, j.started_at, j.finished_at AS job_finished_at "
                "FROM music m JOIN generations g ON g.id = m.generation_id "
                "JOIN jobs j ON j.generation_id = m.generation_id WHERE m.project_id=? "
                "ORDER BY m.created_at DESC, m.rowid DESC",
                (project_id,),
            )
        else:
            rows = self.db.query(
                "SELECT m.*, g.id AS gen_id, g.params_json, j.status AS job_status, j.stage, j.progress, "
                "j.error_code, j.error_message, j.error_hint, j.started_at, j.finished_at AS job_finished_at "
                "FROM music m JOIN generations g ON g.id = m.generation_id "
                "JOIN jobs j ON j.generation_id = m.generation_id "
                "ORDER BY m.created_at DESC, m.rowid DESC"
            )
        items = []
        for row in rows:
            doc = self._music_doc(row)
            items.append(
                {
                    "musicId": doc["musicId"],
                    "id": doc["id"],
                    "projectId": doc["projectId"],
                    "prompt": doc["prompt"],
                    "status": doc["status"],
                    "loop": doc["loop"],
                    "bars": doc["bars"],
                    "bpm": doc["bpm"],
                    "key": doc["key"],
                    "durationSeconds": doc["durationSeconds"],
                    "engine": doc["engine"],
                    "downloadUrl": doc["downloadUrl"],
                    "formats": doc["formats"],
                    "loopSeam": doc["loopSeam"],
                    "createdAt": doc["createdAt"],
                    "finishedAt": doc["finishedAt"],
                }
            )
        return {"music": items, "count": len(items)}

    def download_music(self, music_id: str, format: str = "wav") -> dict[str, Any]:
        fmt = (format or "wav").lower()
        if fmt not in ("wav", "flac", "ogg"):
            raise v.invalid("format", "must be one of: wav, flac, ogg")
        row = self._music_row(music_id)
        if row["job_status"] != "succeeded":
            raise APIError(
                "RESOURCE_NOT_FOUND",
                f"music file not ready (status: {row['job_status']})",
                hint={"action": "poll", "details": {"musicId": music_id}},
                status_code=409,
            )
        rel = row.get(f"{fmt}_path")
        if not rel:
            raise APIError("RESOURCE_NOT_FOUND", f"music format not available: {fmt}")
        path = self.store.abs(rel)
        if not path.is_file():
            raise APIError("RESOURCE_NOT_FOUND", f"music file missing on disk: {fmt}")
        content_type = {"wav": "audio/wav", "flac": "audio/flac", "ogg": "audio/ogg"}[fmt]
        return {
            "musicId": music_id,
            "format": fmt,
            "fileName": f"{music_id}.{fmt}",
            "path": str(path),
            "url": self._url(rel),
            "sizeBytes": path.stat().st_size,
            "contentType": content_type,
            "loop": bool(row["loop"]),
            "loopSeam": (json.loads(row["meta_json"]).get("loopSeam") if row.get("meta_json") else None),
        }
