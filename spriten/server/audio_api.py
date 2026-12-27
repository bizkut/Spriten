"""Choosing an engine for sounds and music, and the sound effects API."""

from __future__ import annotations

import json
import math
import re
import secrets
import uuid
from pathlib import Path
from typing import Any

from ..engines import get_audio_engine
from ..engines.audio import AudioEngine, AudioRequest, RawAudio
from ..engines.base import EngineError
from ..pipeline import music as music_pipe
from ..pipeline import sound as sound_pipe
from . import validation as v
from .errors import APIError, api_error_from_engine

# Failures after which certainly no sound was made. After any other one, asking the
# next engine could make it twice, or get around a content rule.
FALLBACK_CODES = ("ENGINE_UNAVAILABLE", "PROVIDER_AUTH", "RATE_LIMITED")


class AudioMixin:
    # -- engines ---------------------------------------------------------
    def _audio_engine(self, name: str) -> AudioEngine:
        with self._engines_lock:
            engine = self._audio_engines.get(name)
            if engine is None:
                engine = self._audio_engines[name] = get_audio_engine(name, self.config)
                if hasattr(engine, "free_memory"):
                    engine.free_memory = self._unload_image_model
            return engine

    def _audio_order(self) -> dict[str, tuple[str, ...]]:
        engines = self.config.engines
        return {"sound": engines.sound, "ambience": engines.ambience or engines.sound, "music": engines.music}

    def _unload_image_model(self) -> None:
        unload = getattr(self._engines.get("local-mlx"), "unload", None)
        if unload is not None:
            unload("audio")

    def _release_audio_model(self) -> None:
        unload = getattr(self._audio_engines.get("local-audio"), "unload", None)
        if unload is not None:
            unload()

    def _audio_candidates(
        self, role: str, project: dict[str, Any], requested: str | None, seconds: float
    ) -> tuple[list[str], list[str]]:
        """Engines that can do this now, best first, and why the others cannot."""
        configured = self._audio_order()[role]
        if requested and requested not in configured:
            raise v.invalid("engine", f"must be one of: {', '.join(configured) or 'none configured'}")
        usable: list[str] = []
        skipped: list[str] = []
        private = "the project is localOnly" if project["local_only"] else "offline mode" if self._offline_mode() else None
        for name in [requested] if requested else configured:
            engine = self._audio_engine(name)
            if private and name in self.config.engines.remote_engines:
                skipped.append(f"{name}: {private}")
            elif seconds > engine.max_seconds:
                skipped.append(f"{name}: at most {engine.max_seconds:g} s, {seconds:.1f} s needed")
            elif not (health := self._engine_health(name, engine)).get("ok"):
                skipped.append(f"{name}: {health.get('error') or 'not available'}")
            else:
                usable.append(name)
        if not usable:
            raise APIError(
                "ENGINE_UNAVAILABLE",
                f"no {role} engine is available: " + ("; ".join(skipped) or "none configured"),
                hint={"action": "configure", "details": {"configured": list(configured)}},
            )
        return usable, skipped

    def _render_audio(
        self, gid: str, project: dict[str, Any], engines: list[str], skipped: list[str], req: AudioRequest, index: int = 1
    ) -> RawAudio:
        """Make one sound with the first engine that works; drops engines that cannot from the list."""
        while True:
            name = engines[0]
            engine = self._audio_engine(name)
            try:
                raw = engine.generate(req)
            except EngineError as exc:
                self._record_engine_call(
                    project["id"], gid, engine=name, model="", role=req.role, images=0, tokens=None,
                    duration_ms=0, index=index, error=f"{exc.code}: {exc.message}",
                )  # fmt: skip
                if exc.code not in FALLBACK_CODES or len(engines) == 1:
                    raise api_error_from_engine(exc) from exc
                engines.pop(0)
                skipped.append(f"{name}: {exc.message}")
                self._audit("router_fallback", project["id"], engines[0], {"requested": name, "used": engines[0], "role": req.role, "reason": exc.message})
                continue
            self._record_engine_call(
                project["id"], gid, engine=raw.engine, model=raw.model or "", role=req.role, images=0,
                tokens=raw.tokens, duration_ms=round(raw.generation_s * 1000), index=index,
            )  # fmt: skip
            return raw

    def list_audio_engines(self) -> list[dict[str, Any]]:
        order = self._audio_order()
        out = []
        for name in dict.fromkeys(name for names in order.values() for name in names):
            engine = self._audio_engine(name)
            out.append(
                {
                    "name": name,
                    "roles": [role for role, names in order.items() if name in names],
                    "remote": name in self.config.engines.remote_engines,
                    "maxSeconds": engine.max_seconds,
                    "health": self._engine_health(name, engine),
                }
            )
        return out

    # -- sound effects ---------------------------------------------------
    def generate_sound(self, payload: Any) -> dict[str, Any]:
        p = v.require_payload(payload)
        project = self._require_project(v.get_str(p, "projectId", max_len=64, required=True))
        prompt = v.get_str(p, "prompt", max_len=500, required=True)
        loop = v.get_bool(p, "loop", default=False)
        seconds = p.get("durationSeconds", 8 if loop else 2)
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
            raise v.invalid("durationSeconds", "must be a number")
        low, high = (2, 60) if loop else (0.3, 30)
        if not low <= seconds <= high:
            raise v.invalid("durationSeconds", f"must be between {low} and {high}" + (" for a loop" if loop else ""))
        variations = v.get_int(p, "variations", default=1, minimum=1, maximum=4)
        seed = v.get_int(p, "seed", default=secrets.randbelow(2**31 - 100), minimum=0, maximum=2**31 - 100)
        requested = v.get_str(p, "engine", max_len=64)
        request_id = v.parse_request_id(p.get("requestId"))
        needed = sound_pipe.request_seconds(float(seconds), loop)
        engines, skipped = self._audio_candidates("ambience" if loop else "sound", project, requested, needed)
        sound_id = "snd_" + uuid.uuid4().hex[:12]
        return self._enqueue_asset_job(
            kind="sound",
            id_field="soundId",
            asset_id=sound_id,
            project_id=project["id"],
            prompt=prompt,
            params={
                "prompt": prompt,
                "durationSeconds": float(seconds),
                "loop": loop,
                "variations": variations,
                "seed": seed,
                "engine": engines[0],
                "engines": engines,
                "skipped": skipped,
            },
            request_id=request_id,
            insert=lambda conn, gid, now: conn.execute(
                "INSERT INTO sounds (id, generation_id, project_id, prompt, duration_s, loop, variations, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (sound_id, gid, project["id"], prompt, float(seconds), int(loop), variations, now),
            ),
        )

    def _process_sound_job(self, gid: str) -> None:
        try:
            self._run_asset_job(gid, self._make_sounds, engine_of=self._audio_engine)
        finally:
            self._release_audio_model()

    def _make_sounds(self, gid: str, project: dict[str, Any], params: dict[str, Any], _engine: AudioEngine) -> None:
        sound_id, count = params["assetId"], int(params["variations"])
        workdir = self.store.sound_dir(project["id"], sound_id)
        name = re.sub(r"[^a-z0-9]+", "-", params["prompt"].lower())[:40].strip("-") or "sound"
        engines, skipped = list(params["engines"]), list(params["skipped"])
        made: list[dict[str, Any]] = []
        for index in range(1, count + 1):
            self.queue.set_progress(gid, f"making sound {index}/{count}", 0.02 + 0.95 * (index - 1) / count)
            made.append(self._make_sound(gid, project, params, engines, skipped, workdir, f"{name}-{index}", index))
            # Saved after each one, so a later failure does not lose finished sounds.
            self.db.execute(
                "UPDATE sounds SET meta_json=? WHERE id=?",
                (json.dumps({"variations": made, "skippedEngines": skipped}), sound_id),
            )

    def _make_sound(
        self,
        gid: str,
        project: dict[str, Any],
        params: dict[str, Any],
        engines: list[str],
        skipped: list[str],
        workdir: Path,
        name: str,
        index: int,
    ) -> dict[str, Any]:
        seconds, loop = float(params["durationSeconds"]), bool(params["loop"])
        for attempt in (0, 1):
            seed = int(params["seed"]) + (index - 1) * 2 + attempt
            req = AudioRequest(
                prompt=params["prompt"],
                out_path=workdir / "raw" / f"{name}-{attempt + 1}.wav",
                duration_s=sound_pipe.request_seconds(seconds, loop),
                role="sound",
                seed=seed,
                loop=loop,
            )
            raw = self._render_audio(gid, project, engines, skipped, req, index)
            try:
                audio, info = sound_pipe.finish_sound(raw.path, seconds=seconds, loop=loop)
                break
            except sound_pipe.SilentSound:
                continue
        else:
            raise APIError("INVALID_OUTPUT", "the engine returned silence twice", hint={"action": "retry"}, retryable=True)
        paths = music_pipe.write_formats(audio, music_pipe.SAMPLE_RATE, workdir, name)
        for path in (raw.path, *paths.values()):
            self.store.register_file(self.db, path, mime=f"audio/{path.suffix[1:]}")
        return {
            "index": index,
            "engine": raw.engine,
            "model": raw.model,
            "seed": seed,
            **info,
            "formats": {fmt: self.store.rel(path) for fmt, path in paths.items()},
            "rawPath": self.store.rel(raw.path),
        }

    def _sound_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        meta = json.loads(row["meta_json"] or "{}")
        return {
            "soundId": row["id"],
            "id": row["id"],
            "projectId": row["project_id"],
            "prompt": row["prompt"],
            "durationSeconds": row["duration_s"],
            "loop": bool(row["loop"]),
            "variationCount": int(row["variations"]),
            **self._job_state(row["generation_id"]),
            "variations": [
                {
                    **item,
                    "formats": {
                        fmt: {**self._file_ref(rel), "fileName": Path(rel).name} for fmt, rel in item["formats"].items()
                    },
                    "rawPath": str(self.store.abs(item["rawPath"])),
                }
                for item in meta.get("variations", [])
            ],
            "skippedEngines": meta.get("skippedEngines", []),
            "createdAt": row["created_at"],
        }

    def get_sound(self, sound_id: str) -> dict[str, Any]:
        row = self.db.query_one("SELECT * FROM sounds WHERE id=?", (sound_id,))
        if row is None:
            raise APIError("RESOURCE_NOT_FOUND", f"sound not found: {sound_id}", hint={"action": "list_sounds"})
        return self._sound_dict(row)

    def list_sounds(self, project_id: str | None = None) -> dict[str, Any]:
        if project_id:
            self._require_project(project_id)
        where, args = ("WHERE project_id=? ", (project_id,)) if project_id else ("", ())
        rows = self.db.query(f"SELECT * FROM sounds {where}ORDER BY created_at DESC, rowid DESC", args)
        return {"sounds": [self._sound_dict(r) for r in rows], "count": len(rows)}
