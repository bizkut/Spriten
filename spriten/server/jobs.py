"""SQLite-backed job queue with a single background worker thread."""

from __future__ import annotations

import json
import threading
import time
import traceback
from typing import Callable

from .db import Database, utcnow


class JobQueue:
    def __init__(
        self,
        db: Database,
        processor: Callable[[str], None],
        *,
        max_active_jobs: int = 5,
    ):
        self.db = db
        self.processor = processor
        self.max_active_jobs = max(1, int(max_active_jobs))
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- lifecycle ------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self.recover_stale()
        self._thread = threading.Thread(target=self._run, name="spriten-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=timeout)
            self._thread = None

    def wake(self) -> None:
        self._wake.set()

    # -- state ----------------------------------------------------------
    def recover_stale(self) -> int:
        """Jobs left running by a dead daemon become cleanly failed and pollable."""
        now = utcnow()
        hint = json.dumps(
            {
                "action": "resubmit",
                "details": {"message": "daemon restarted while the job was running"},
            }
        )
        with self.db.transaction() as conn:
            rows = conn.execute("SELECT generation_id FROM jobs WHERE status = 'running'").fetchall()
            for row in rows:
                conn.execute(
                    "UPDATE jobs SET status='failed', finished_at=?, error_code=?, "
                    "error_message=?, error_hint=? WHERE generation_id=?",
                    (
                        now,
                        "ENGINE_ERROR",
                        "generation interrupted by daemon restart",
                        hint,
                        row["generation_id"],
                    ),
                )
        return len(rows)

    def claim_next(self) -> str | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT id, generation_id FROM jobs WHERE status = 'queued' "
                "ORDER BY priority DESC, id ASC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE jobs SET status='running', started_at=?, attempts = attempts + 1, "
                "stage='starting', progress=0.01 WHERE id=?",
                (utcnow(), row["id"]),
            )
            return row["generation_id"]

    def set_progress(self, generation_id: str, stage: str, progress: float) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE jobs SET stage=?, progress=? WHERE generation_id=? AND status='running'",
                (stage, max(0.0, min(1.0, float(progress))), generation_id),
            )
            conn.commit()

    def finish(
        self,
        generation_id: str,
        status: str,
        *,
        error: dict | None = None,
        progress: float | None = None,
        stage: str | None = None,
    ) -> None:
        now = utcnow()
        code = message = hint = None
        if error:
            code = str(error.get("code", "ENGINE_ERROR"))
            message = str(error.get("message", ""))
            hint_obj = error.get("hint")
            hint = json.dumps(hint_obj) if isinstance(hint_obj, (dict, list)) else (hint_obj or None)
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE jobs SET status=?, finished_at=?, "
                "progress=COALESCE(?, progress), "
                "stage=COALESCE(?, ?), "
                "error_code=?, error_message=?, error_hint=? "
                "WHERE generation_id=?",
                (
                    status,
                    now,
                    progress,
                    stage,
                    status,
                    code,
                    message,
                    hint,
                    generation_id,
                ),
            )
            conn.commit()

    def _fail_if_running(self, generation_id: str, exc: BaseException) -> None:
        try:
            cur = self.db.query_one(
                "SELECT status FROM jobs WHERE generation_id=?", (generation_id,)
            )
            if cur and cur["status"] == "running":
                self.finish(
                    generation_id,
                    "failed",
                    error={
                        "code": "INTERNAL_ERROR",
                        "message": f"worker crashed: {type(exc).__name__}: {exc}",
                        "hint": {"action": "retry"},
                    },
                )
        except Exception:
            traceback.print_exc()

    # -- worker loop ----------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                generation_id = self.claim_next()
            except Exception:
                traceback.print_exc()
                time.sleep(0.5)
                continue
            if generation_id is None:
                self._wake.wait(timeout=0.5)
                self._wake.clear()
                continue
            try:
                self.processor(generation_id)
            except BaseException as exc:  # processor should catch; fallback keeps state clean
                self._fail_if_running(generation_id, exc)
