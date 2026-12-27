"""Queueing, running and reporting of jobs that make one asset (effects, parallax)."""

from __future__ import annotations

import json
import sqlite3
import traceback
import uuid
from typing import Any, Callable

from ..engines.base import EngineError, ImageEngine, ImageRequest, RawImage
from . import validation as v
from .db import utcnow
from .errors import APIError, api_error_from_engine


class AssetJobMixin:
    def _require_project(self, project_id: str) -> dict[str, Any]:
        project = self._project_row(project_id)
        if project is None:
            raise APIError(
                "RESOURCE_NOT_FOUND",
                f"project not found: {project_id}",
                hint={"action": "list_projects"},
            )
        return project

    def _replay_asset_job(
        self, conn: sqlite3.Connection, kind: str, id_field: str, request_id: str
    ) -> dict[str, Any] | None:
        row = conn.execute(
            "SELECT g.id, g.kind, g.params_json, j.status FROM generations g "
            "JOIN jobs j ON j.generation_id = g.id WHERE g.request_id=?",
            (request_id,),
        ).fetchone()
        if row is None:
            return None
        if row["kind"] != kind:
            raise v.invalid("requestId", "was already used for another kind of request")
        return {
            id_field: json.loads(row["params_json"])["assetId"],
            "generationId": row["id"],
            "status": row["status"],
            "idempotentReplay": True,
        }

    def _enqueue_asset_job(
        self,
        *,
        kind: str,
        id_field: str,
        asset_id: str,
        project_id: str,
        prompt: str,
        params: dict[str, Any],
        request_id: str | None,
        insert: Callable[[sqlite3.Connection, str, str], None],
    ) -> dict[str, Any]:
        """Queue a job and its asset row together. `insert(conn, generation_id, now)`."""
        gid, now = "gen_" + uuid.uuid4().hex[:12], utcnow()
        with self.db.transaction() as conn:  # holds the write lock, so replay is race-free
            if request_id:
                replay = self._replay_asset_job(conn, kind, id_field, request_id)
                if replay is not None:
                    return replay
            active, limit = self._active_job_count(conn), self.config.server.max_active_jobs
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
                (gid, project_id, kind, request_id, prompt, json.dumps({**params, "assetId": asset_id}), now),
            )
            insert(conn, gid, now)
            conn.execute(
                "INSERT INTO jobs (generation_id, status, priority, progress, stage, created_at) "
                "VALUES (?, 'queued', 0, 0, 'queued', ?)",
                (gid, now),
            )
        self.queue.wake()
        return {id_field: asset_id, "generationId": gid, "status": "queued"}

    def _run_asset_job(
        self,
        gid: str,
        work: Callable[[str, dict[str, Any], dict[str, Any], Any], None],
        engine_of: Callable[[str], Any] | None = None,
    ) -> None:
        """Run `work(gid, project, params, engine)` and record how the job ended."""
        try:
            gen = self.db.query_one("SELECT * FROM generations WHERE id=?", (gid,))
            params = json.loads(gen["params_json"])
            engine = (engine_of or self._engine)(params["engine"])
            work(gid, self._require_project(gen["project_id"]), params, engine)
            self.queue.finish(gid, "succeeded", progress=1.0, stage="succeeded")
        except APIError as exc:
            self.queue.finish(gid, "failed", error=exc.to_body())
        except Exception as exc:
            traceback.print_exc()
            err = APIError(
                "ENGINE_ERROR",
                f"generation failed: {type(exc).__name__}: {exc}",
                hint={"action": "retry"},
                retryable=True,
            )
            self.queue.finish(gid, "failed", error=err.to_body())

    def _draw(
        self,
        gid: str,
        project: dict[str, Any],
        engine: ImageEngine,
        req: ImageRequest,
        index: int,
        role: str,
    ) -> RawImage:
        """Generate one image and record its cost."""
        try:
            raw = engine.generate(req)
        except EngineError as exc:
            raise api_error_from_engine(exc) from exc
        self._record_model_run(gid, index, raw, {"kind": role})
        self._record_usage(project["id"], gid, raw, index, role=role)
        self.store.register_file(self.db, raw.path)
        return raw

    def _job_state(self, gid: str) -> dict[str, Any]:
        row = self.db.query_one("SELECT * FROM jobs WHERE generation_id=?", (gid,))
        out: dict[str, Any] = {
            "generationId": gid,
            "status": row["status"],
            "stage": row["stage"],
            "progress": round(float(row["progress"]), 3),
        }
        if row["error_code"]:
            out["error"] = {
                "code": row["error_code"],
                "message": row["error_message"],
                "hint": json.loads(row["error_hint"]) if row["error_hint"] else None,
            }
        return out
