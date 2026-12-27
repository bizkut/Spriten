"""Local MLX model management (list_models / pull_model / bench) and audit log."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from ..engines import mflux_engine, stable_audio
from ..engines.base import EngineError
from ..pipeline import matte as matte_pipe
from . import validation as v
from .db import utcnow
from .errors import APIError, api_error_from_engine

_SINCE_RE = re.compile(r"^(\d+)([smhd])$")


class LocalMixin:
    # -- audit ----------------------------------------------------------
    def _audit(self, kind: str, project_id: str | None, engine: str | None, detail: dict[str, Any] | None = None) -> None:
        try:
            self.db.execute(
                "INSERT INTO audit_events (ts, kind, project_id, engine, detail_json) VALUES (?,?,?,?,?)",
                (utcnow(), kind, project_id, engine, json.dumps(detail or {})),
            )
        except Exception:
            pass

    def _since_cutoff(self, since: str | None) -> str | None:
        if since in (None, "", "all"):
            return None
        raw = str(since)
        m = _SINCE_RE.match(raw)
        if m:
            amount = int(m.group(1))
            unit = m.group(2)
            delta = {
                "s": timedelta(seconds=amount),
                "m": timedelta(minutes=amount),
                "h": timedelta(hours=amount),
                "d": timedelta(days=amount),
            }[unit]
            return (datetime.now(timezone.utc) - delta).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as exc:
            raise v.invalid("since", "expected 30m/24h/7d or an ISO-8601 timestamp") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def get_audit_log(
        self,
        project_id: str | None = None,
        since: str | None = None,
        kind: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        cutoff = self._since_cutoff(since)
        limit = max(1, min(1000, int(limit or 200)))
        clauses: list[str] = []
        params: list[Any] = []
        if project_id:
            clauses.append("project_id=?")
            params.append(project_id)
        if cutoff:
            clauses.append("ts>=?")
            params.append(cutoff)
        if kind:
            clauses.append("kind=?")
            params.append(kind)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self.db.query(
            f"SELECT id, ts, kind, project_id, engine, detail_json FROM audit_events {where} "
            f"ORDER BY id DESC LIMIT ?",
            (*params, limit),
        )
        all_rows = self.db.query(
            f"SELECT id, ts, kind, project_id, engine, detail_json FROM audit_events {where} ORDER BY id DESC",
            tuple(params),
        )
        events = []
        for r in rows:
            try:
                detail = json.loads(r["detail_json"]) if r["detail_json"] else {}
            except ValueError:
                detail = {}
            events.append(
                {
                    "id": r["id"],
                    "ts": r["ts"],
                    "kind": r["kind"],
                    "projectId": r["project_id"],
                    "engine": r["engine"],
                    "detail": detail,
                }
            )
        remote_set = set(self.config.engines.remote_engines)
        engine_calls = 0
        remote_calls = 0
        local_calls = 0
        fallbacks = 0
        by_engine: dict[str, int] = {}
        for r in all_rows:
            try:
                detail = json.loads(r["detail_json"]) if r["detail_json"] else {}
            except ValueError:
                detail = {}
            if r["kind"] == "engine_call":
                engine_calls += 1
                eng = r["engine"] or ""
                by_engine[eng] = by_engine.get(eng, 0) + 1
                if bool(detail.get("remote")) or eng in remote_set:
                    remote_calls += 1
                else:
                    local_calls += 1
            elif r["kind"] == "router_fallback":
                fallbacks += 1
        return {
            "events": events,
            "count": len(events),
            "total": len(all_rows),
            "summary": {
                "engineCalls": engine_calls,
                "remoteEngineCalls": remote_calls,
                "localEngineCalls": local_calls,
                "routerFallbacks": fallbacks,
                "byEngine": by_engine,
            },
            "filters": {"projectId": project_id, "since": since or "all", "kind": kind, "limit": limit, "cutoff": cutoff},
            "offline": self._offline_mode(),
            "remoteEngines": sorted(remote_set),
        }

    # -- local model management -----------------------------------------
    def list_models(self) -> dict[str, Any]:
        status = mflux_engine.model_status(self.config.models_dir, self.config.local)
        matte = matte_pipe.matte_status(self.config.models_dir)
        engine = None
        if self.config.local.enabled and "local-mlx" in self.config.engines.image:
            try:
                engine = self._engine("local-mlx")
            except Exception:
                engine = None
        loaded = engine.loaded_info() if engine is not None and hasattr(engine, "loaded_info") else None
        health = engine.health() if engine is not None else None
        return {
            **status,
            "configured": "local-mlx" in self.config.engines.image,
            "enabled": self.config.local.enabled,
            "offline": self._offline_mode(),
            "matte": matte,
            "audio": stable_audio.model_info(self.config.models_dir, self.config.audio.local_model),
            "health": health,
            "loaded": loaded,
            "memory": {
                "availableGb": round(mflux_engine.available_memory_gb(), 2),
                "maxWorkingSetGb": self.config.local.max_working_set_gb,
            },
            "config": {
                "model": self.config.local.model,
                "steps": self.config.local.steps,
                "width": self.config.local.width,
                "height": self.config.local.height,
                "loraScale": self.config.local.lora_scale,
                "bakeLora": self.config.local.bake_lora,
                "idleUnloadMinutes": self.config.local.idle_unload_minutes,
                "matteBackend": self.config.local.matte_backend,
            },
        }

    def pull_model(self, payload: Any = None) -> dict[str, Any]:
        p = v.require_payload(payload) if payload is not None else {}
        model = v.get_choice(p, "model", ("default", "all", "q8", "q4", "matte", "audio"), default="default")
        offline = self._offline_mode()
        out: dict[str, Any] = {"model": model, "offline": offline, "pulled": [], "lora": None, "matte": None}
        try:
            if model == "audio":
                out["audio"] = stable_audio.pull_model(
                    self.config.models_dir, self.config.audio.local_model, offline=offline
                )
                self._health_cache.pop("local-audio", None)
            elif model == "matte":
                path = matte_pipe.ensure_matte_model(self.config.models_dir, self.config.local, offline=offline)
                out["matte"] = {"repo": self.config.local.matte_repo, "file": self.config.local.matte_file, "path": str(path), "sizeMb": round(path.stat().st_size / 1e6, 1)}
            elif model in ("all", "q8", "q4"):
                res = mflux_engine.pull_models(
                    self.config.models_dir,
                    self.config.local,
                    model=model,
                    lora=True,
                    offline=offline,
                )
                out["pulled"] = res["pulled"]
                out["lora"] = res["lora"]
                if model == "all":
                    mpath = matte_pipe.ensure_matte_model(self.config.models_dir, self.config.local, offline=offline)
                    out["matte"] = {"repo": self.config.local.matte_repo, "file": self.config.local.matte_file, "path": str(mpath), "sizeMb": round(mpath.stat().st_size / 1e6, 1)}
            else:  # default: configured quant + lora + matte
                res = mflux_engine.pull_models(
                    self.config.models_dir,
                    self.config.local,
                    model=self.config.local.model,
                    lora=True,
                    offline=offline,
                )
                out["pulled"] = res["pulled"]
                out["lora"] = res["lora"]
                mpath = matte_pipe.ensure_matte_model(self.config.models_dir, self.config.local, offline=offline)
                out["matte"] = {"repo": self.config.local.matte_repo, "file": self.config.local.matte_file, "path": str(mpath), "sizeMb": round(mpath.stat().st_size / 1e6, 1)}
        except EngineError as exc:
            raise api_error_from_engine(exc) from exc
        self._audit("pull_model", None, "local-audio" if model == "audio" else "local-mlx", {"model": model, "offline": offline})
        out["status"] = mflux_engine.model_status(self.config.models_dir, self.config.local)
        return out

    def bench(self, payload: Any = None) -> dict[str, Any]:
        p = v.require_payload(payload) if payload is not None else {}
        if "local-mlx" not in self.config.engines.image:
            raise APIError("ENGINE_UNAVAILABLE", "local-mlx is not configured in [engines] image")
        if not self.config.local.enabled:
            raise APIError("ENGINE_UNAVAILABLE", "local-mlx is disabled in [local] enabled=false")
        size = int(v.get_int(p, "size", default=self.config.local.width, minimum=256, maximum=1024))
        steps = p.get("steps")
        if steps is not None:
            steps = int(v.get_int(p, "steps", default=self.config.local.steps, minimum=1, maximum=30))
        quant = v.get_choice(p, "quant", ("q8", "q4"), default=self.config.local.model)
        prompt = v.get_str(p, "prompt", max_len=1000, required=False)
        seed = int(v.get_int(p, "seed", default=42, minimum=0, maximum=2147483647))
        engine = self._engine("local-mlx")
        if not hasattr(engine, "bench"):
            raise APIError("ENGINE_UNAVAILABLE", "engine does not support bench")
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        out_dir = self.store.root / "bench" / f"local-{quant}-{size}-{stamp}"
        try:
            report = engine.bench(
                size=size,
                steps=steps,
                quant=quant,
                prompt=prompt,
                seed=seed,
                out_dir=out_dir,
            )
        except EngineError as exc:
            raise api_error_from_engine(exc) from exc
        self._audit(
            "bench",
            None,
            "local-mlx",
            {
                "quant": report.get("quant"),
                "size": report.get("size"),
                "steps": report.get("steps"),
                "warmSeconds": report.get("warmSeconds"),
                "peakWorkingSetGb": report.get("peakWorkingSetGb"),
                "pass": report.get("pass"),
            },
        )
        report["outputDir"] = str(out_dir)
        report["timestamp"] = stamp
        return report
