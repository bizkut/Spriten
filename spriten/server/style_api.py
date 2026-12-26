"""Style previews, project style lock, style bible and material swatches."""

from __future__ import annotations

import json
import sqlite3
import threading
import traceback
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import httpx
import numpy as np
from PIL import Image, ImageOps

from ..config import METERED_ENGINES
from ..engines.base import EngineError, ImageRequest
from ..pipeline.palette import derive_palette, rgb_to_hex
from ..pipeline.style_bible import (
    MATERIAL_NAMES,
    build_style_bible,
    make_material_swatch,
    material_colors,
)
from . import validation as v
from .db import utcnow
from .errors import APIError, api_error_from_engine

BOARD_SIZE = (1024, 576)
MAX_REFERENCE_IMAGES = 3
MAX_IN_PROGRESS_BATCHES = 2


class StyleMixin:
    # -- helpers --------------------------------------------------------
    def _style_project(self, project_id: str) -> dict[str, Any]:
        project = self._project_row(project_id)
        if project is None:
            raise APIError("RESOURCE_NOT_FOUND", f"project not found: {project_id}", hint={"action": "list_projects"})
        return project

    def _selected_variant_row(self, sprite_row: dict[str, Any]) -> dict[str, Any]:
        var = None
        if sprite_row.get("selected_variant_id"):
            var = self.db.query_one(
                "SELECT * FROM variants WHERE id=? AND sprite_id=?",
                (sprite_row["selected_variant_id"], sprite_row["id"]),
            )
        if var is None:
            var = self.db.query_one(
                "SELECT * FROM variants WHERE sprite_id=? ORDER BY idx LIMIT 1", (sprite_row["id"],)
            )
        if var is None:
            raise APIError("RESOURCE_NOT_FOUND", f"sprite has no variants: {sprite_row['id']}")
        return var

    def _palette_from_image(self, img: Image.Image, max_colors: int = 16) -> list[str]:
        small = img.convert("RGB").resize((192, 108), Image.Resampling.BOX)
        pixels = np.asarray(small).reshape(-1, 3)
        pal = derive_palette(pixels, max_colors)
        hexes = [rgb_to_hex(c) for c in pal]
        return hexes or ["#000000"]

    def _claude(self, project: dict[str, Any]):
        if not self.config.engines.allow_metered:
            return None
        # Claude is remote: checked before the probe, which already leaves the machine.
        if project["local_only"] or self._offline_mode():
            return None
        with self._claude_lock:
            # A failed check is repeated next time: the cause may have passed.
            if self._claude_adapter is not None:
                return self._claude_adapter
            if self.config.claude.provider == "cli":
                from ..engines.claude_cli import ClaudeCliEngine as Engine
            elif self.config.claude.provider == "opencode":
                from ..engines.claude_api import ClaudeOpenCodeEngine as Engine
            else:
                from ..engines.claude_api import ClaudeApiEngine as Engine

            adapter = Engine(self.config)
            if not adapter.available():
                return None
            if self._claude_engine_name() in METERED_ENGINES:
                adapter.spend = lambda: self._count_paid_request(self._claude_engine_name(), "text")
            probe = adapter.probe(self._claude_recorder(project, "claude_check"))
            self._claude_adapter = adapter if probe.get("ok") else None
            return self._claude_adapter

    def _claude_engine_name(self) -> str:
        provider = self.config.claude.provider
        return "opencode-api" if provider == "opencode" else f"claude-{provider}"

    def _claude_recorder(self, project: dict[str, Any], role: str):
        engine = self._claude_engine_name()

        def record(call: dict[str, Any]) -> None:
            self._record_engine_call(
                project["id"],
                None,
                engine=engine,
                model=call["model"],
                role=role,
                images=0,
                tokens=call["tokens"],
                duration_ms=call["durationMs"],
                error=call["error"],
                cost_usd=call.get("costUsd"),
            )

        return record

    def _save_reference_image(self, source: str | Path, dest: Path) -> Path:
        s = str(source)
        img: Image.Image
        if s.startswith("http://") or s.startswith("https://"):
            if s.startswith(self.config.base_url + "/files/"):
                rel = unquote(urlparse(s).path[len("/files/") :])
                p = (self.store.root / rel).resolve()
                try:
                    p.relative_to((self.store.root / "projects").resolve())
                except ValueError as exc:
                    raise v.invalid("referenceImageUrl", "file URL is outside project storage") from exc
                if not p.is_file():
                    raise APIError("RESOURCE_NOT_FOUND", f"reference file not found: {s}")
                with Image.open(p) as im:
                    img = im.convert("RGBA")
            else:
                try:
                    resp = httpx.get(s, follow_redirects=True, timeout=20.0)
                    resp.raise_for_status()
                    if len(resp.content) > 25_000_000:
                        raise v.invalid("referenceImageUrl", "reference image is larger than 25 MB")
                    with Image.open(BytesIO(resp.content)) as im:
                        img = im.convert("RGBA")
                except APIError:
                    raise
                except Exception as exc:
                    raise v.invalid("referenceImageUrl", f"could not fetch reference image: {exc}") from exc
        else:
            p = Path(s).expanduser()
            if not p.is_file():
                raise v.invalid("referenceImageUrl", f"reference image not found: {s}")
            try:
                with Image.open(p) as im:
                    img = im.convert("RGBA")
            except Exception as exc:
                raise v.invalid("referenceImageUrl", f"not a readable image: {exc}") from exc
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, format="PNG")
        self.store.register_file(self.db, dest)
        return dest

    def _collect_reference_images(
        self, project: dict[str, Any], payload: dict[str, Any], refs_dir: Path, prefix: str
    ) -> list[Path]:
        sprite_ids = payload.get("spriteIds")
        ref_urls = payload.get("referenceImageUrls")
        if sprite_ids is not None:
            if not isinstance(sprite_ids, list) or not all(isinstance(s, str) for s in sprite_ids):
                raise v.invalid("spriteIds", "must be an array of sprite ids")
        if ref_urls is not None:
            if not isinstance(ref_urls, list) or not all(isinstance(s, str) for s in ref_urls):
                raise v.invalid("referenceImageUrls", "must be an array of image URLs or local paths")
        sprite_ids = sprite_ids or []
        ref_urls = ref_urls or []
        total = len(sprite_ids) + len(ref_urls)
        if total > MAX_REFERENCE_IMAGES:
            raise v.invalid(
                "referenceImageUrls",
                f"at most {MAX_REFERENCE_IMAGES} reference images total (spriteIds + referenceImageUrls)",
            )
        paths: list[Path] = []
        for sid in sprite_ids:
            spr = self.db.query_one(
                "SELECT * FROM sprites WHERE id=? AND project_id=?", (sid, project["id"])
            )
            if spr is None:
                raise APIError("RESOURCE_NOT_FOUND", f"sprite not found in project: {sid}")
            var = self._selected_variant_row(spr)
            dest = refs_dir / f"{prefix}-ref-{len(paths) + 1:02d}.png"
            paths.append(self._save_reference_image(self.store.abs(var["path"]), dest))
        for ref in ref_urls:
            dest = refs_dir / f"{prefix}-ref-{len(paths) + 1:02d}.png"
            paths.append(self._save_reference_image(ref, dest))
        return paths

    def _board_prompt(
        self, project: dict[str, Any], description: str, *, instruction: str | None = None, refine: bool = False
    ) -> str:
        art = project["art_style"].replace("_", " ")
        view = project["view_angle"].replace("_", " ")
        if refine:
            return (
                f"Refine the reference in-game concept board: {instruction or 'improve the look'}. "
                f"Keep the same {art} art style, palette and {view} view. Wide 16:9 composition, "
                "one cohesive scene with characters, props and environment, no text, no logos, no UI, no borders."
            )
        return (
            f"A wide 16:9 in-game concept board for a {art} game, {view} view: {description}. "
            "One cohesive scene with characters, props and environment in a single consistent art "
            "style, no text, no logos, no UI, no borders."
        )

    def _summarize_board(self, board_path: Path, description: str, project: dict[str, Any]) -> str:
        template = (
            f"{project['art_style'].replace('_', ' ')} {project['view_angle'].replace('_', ' ')} "
            f"board: {description[:140]}"
        )
        adapter = self._claude(project)
        if adapter is not None:
            try:
                out = adapter.describe_board(
                    board_path,
                    "Describe this game art style board in one sentence (palette, lighting, materials). "
                    'Return ONLY JSON: {"summary": "..."}',
                    self._claude_recorder(project, "board_summary"),
                )
                if isinstance(out.get("summary"), str) and out["summary"].strip():
                    return out["summary"].strip()[:300]
            except Exception:
                pass
        return template

    def _batch_dict(self, row: dict[str, Any], *, idempotent: bool = False) -> dict[str, Any]:
        out = {
            "batchId": row["id"],
            "projectId": row["project_id"],
            "status": row["status"],
            "description": row["description"],
            "instruction": row["instruction"],
            "count": row["count"],
            "parentPreviewId": row["parent_preview_id"],
            "createdAt": row["created_at"],
            "finishedAt": row["finished_at"],
        }
        if idempotent:
            out["idempotentReplay"] = True
        return out

    # -- style previews --------------------------------------------------
    def preview_project_style(self, project_id: str, payload: Any) -> dict[str, Any]:
        project = self._style_project(project_id)
        p = v.require_payload(payload)
        request_id = v.parse_request_id(p.get("requestId"))
        if request_id:
            existing = self.db.query_one(
                "SELECT * FROM style_preview_batches WHERE request_id=?", (request_id,)
            )
            if existing is not None:
                if existing["project_id"] != project_id:
                    raise v.invalid("requestId", "already used by another project")
                return self._batch_dict(existing, idempotent=True)

        refine_from = v.get_str(p, "refineFromPreviewId", default=None, max_len=64)
        parent = None
        if refine_from:
            parent = self.db.query_one(
                "SELECT sp.*, b.description AS batch_description, b.description AS parent_description "
                "FROM style_previews sp JOIN style_preview_batches b ON b.id = sp.batch_id "
                "WHERE sp.id=? AND sp.project_id=?",
                (refine_from, project_id),
            )
            if parent is None:
                raise APIError(
                    "RESOURCE_NOT_FOUND",
                    f"preview not found: {refine_from}",
                    hint={"action": "get_project_style_previews"},
                )
            if parent["status"] != "completed" or not parent["image_path"]:
                raise APIError("VALIDATION_FAILED", "refineFromPreviewId must be a completed preview")
            instruction = v.get_str(p, "instruction", required=True, max_len=400)
            if len(instruction) < 3:
                raise v.invalid("instruction", "must be 3..400 characters")
            description = (
                v.get_str(p, "description", default=None, max_len=1000)
                or parent.get("batch_description")
                or ""
            )
            if p.get("count") not in (None, 1):
                raise v.invalid("count", "must be 1 when refining")
            count = 1
        else:
            description = v.get_str(p, "description", required=True, max_len=1000)
            if len(description) < 3:
                raise v.invalid("description", "must be 3..1000 characters")
            instruction = None
            count = v.get_int(p, "count", default=3, minimum=1, maximum=4)

        self._assert_project_engine(project)

        in_progress = self.db.query_one(
            "SELECT COUNT(*) AS n FROM style_preview_batches "
            "WHERE project_id=? AND status IN ('queued','running')",
            (project_id,),
        )["n"]
        if in_progress >= MAX_IN_PROGRESS_BATCHES:
            raise APIError(
                "ACTIVE_GENERATION_LIMIT",
                f"at most {MAX_IN_PROGRESS_BATCHES} style preview batches may be in progress per project",
                hint={"action": "wait", "details": {"inProgress": in_progress, "limit": MAX_IN_PROGRESS_BATCHES}},
                retryable=True,
            )

        batch_id = "spb_" + uuid.uuid4().hex[:12]
        batch_dir = self.store.style_dir(project_id) / "previews" / batch_id
        reference_paths = self._collect_reference_images(project, p, batch_dir / "refs", batch_id)

        now = utcnow()
        preview_ids = ["spv_" + uuid.uuid4().hex[:12] for _ in range(count)]
        try:
            with self.db.transaction() as conn:
                if request_id:
                    row = conn.execute(
                        "SELECT * FROM style_preview_batches WHERE request_id=?", (request_id,)
                    ).fetchone()
                    if row is not None:
                        return self._batch_dict(dict(row), idempotent=True)
                n = conn.execute(
                    "SELECT COUNT(*) AS n FROM style_preview_batches "
                    "WHERE project_id=? AND status IN ('queued','running')",
                    (project_id,),
                ).fetchone()["n"]
                if n >= MAX_IN_PROGRESS_BATCHES:
                    raise APIError(
                        "ACTIVE_GENERATION_LIMIT",
                        f"at most {MAX_IN_PROGRESS_BATCHES} style preview batches may be in progress per project",
                        hint={"action": "wait"},
                        retryable=True,
                    )
                conn.execute(
                    "INSERT INTO style_preview_batches (id, project_id, request_id, status, description, "
                    "instruction, count, parent_preview_id, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        batch_id,
                        project_id,
                        request_id,
                        "queued",
                        description,
                        instruction,
                        count,
                        refine_from,
                        now,
                    ),
                )
                for idx, pvid in enumerate(preview_ids, start=1):
                    conn.execute(
                        "INSERT INTO style_previews (id, batch_id, project_id, idx, status, created_at) "
                        "VALUES (?,?,?,?,?,?)",
                        (pvid, batch_id, project_id, idx, "pending", now),
                    )
        except sqlite3.IntegrityError:
            if request_id:
                existing = self.db.query_one(
                    "SELECT * FROM style_preview_batches WHERE request_id=?", (request_id,)
                )
                if existing is not None:
                    return self._batch_dict(existing, idempotent=True)
            raise

        thread = threading.Thread(
            target=self._run_style_preview_batch,
            args=(batch_id, reference_paths, parent, instruction),
            name=f"style-{batch_id}",
            daemon=True,
        )
        thread.start()
        row = self.db.query_one("SELECT * FROM style_preview_batches WHERE id=?", (batch_id,))
        return self._batch_dict(row)

    def _run_style_preview_batch(
        self,
        batch_id: str,
        reference_paths: list[Path],
        parent: dict[str, Any] | None,
        instruction: str | None,
    ) -> None:
        try:
            batch = self.db.query_one("SELECT * FROM style_preview_batches WHERE id=?", (batch_id,))
            if batch is None:
                return
            self.db.execute("UPDATE style_preview_batches SET status='running' WHERE id=?", (batch_id,))
            project = self._project_row(batch["project_id"])
            previews = self.db.query(
                "SELECT * FROM style_previews WHERE batch_id=? ORDER BY idx", (batch_id,)
            )
            try:
                _ename, engine, _efallback = self._resolve_engine(project, role="style_preview")
            except Exception as exc:
                err = exc if isinstance(exc, APIError) else APIError("ENGINE_UNAVAILABLE", str(exc))
                for pv in previews:
                    self.db.execute(
                        "UPDATE style_previews SET status='failed', error_code=?, error_message=?, finished_at=? WHERE id=?",
                        (err.code, err.message, utcnow(), pv["id"]),
                    )
                self.db.execute(
                    "UPDATE style_preview_batches SET status='failed', finished_at=? WHERE id=?",
                    (utcnow(), batch_id),
                )
                return

            out_dir = self.store.style_dir(project["id"]) / "previews" / batch_id
            any_ok = False
            for pv in previews:
                self.db.execute(
                    "UPDATE style_previews SET status='processing' WHERE id=?", (pv["id"],)
                )
                refs: list[Path] = []
                notes: list[str] = []
                if parent is not None and parent.get("image_path"):
                    refs.append(self.store.abs(parent["image_path"]))
                    notes.append(
                        "REFERENCE board to refine: keep this style and composition direction and apply the requested change."
                    )
                    for _ in reference_paths:
                        refs.append(_)
                        notes.append("Additional STYLE reference.")
                    desc = batch["description"] or parent.get("batch_description") or ""
                    prompt = self._board_prompt(project, desc, instruction=instruction, refine=True)
                else:
                    refs = list(reference_paths)
                    notes = [
                        "STYLE reference: match this palette, materials, lighting, line weight and level of detail; do not copy its exact composition."
                        for _ in refs
                    ]
                    prompt = self._board_prompt(project, batch["description"] or "", refine=False)
                try:
                    raw = engine.generate(
                        ImageRequest(
                            prompt=prompt,
                            out_dir=out_dir,
                            filename=f"board-{pv['idx']}-raw.png",
                            reference_images=refs,
                            reference_notes=notes,
                            width=BOARD_SIZE[0],
                            height=BOARD_SIZE[1],
                            metadata={"styleBoard": True, "batchId": batch_id},
                        )
                    )
                    self._record_model_run(None, int(pv["idx"]), raw, {"batchId": batch_id, "kind": "style_preview"})
                    self._record_usage(project["id"], None, raw, int(pv["idx"]), role="style_preview")
                    board_path = out_dir / f"board-{pv['idx']}.png"
                    with Image.open(raw.path) as src:
                        board = ImageOps.fit(src.convert("RGB"), BOARD_SIZE, Image.Resampling.LANCZOS)
                    board.save(board_path, format="PNG")
                    self.store.register_file(self.db, board_path)
                    palette = self._palette_from_image(board, 16)
                    summary = self._summarize_board(board_path, batch["description"] or "", project)
                    self.db.execute(
                        "UPDATE style_previews SET status='completed', image_path=?, summary=?, "
                        "palette_json=?, finished_at=? WHERE id=?",
                        (
                            self.store.rel(board_path),
                            summary,
                            json.dumps(palette),
                            utcnow(),
                            pv["id"],
                        ),
                    )
                    any_ok = True
                except EngineError as exc:
                    err = api_error_from_engine(exc)
                    self.db.execute(
                        "UPDATE style_previews SET status='failed', error_code=?, error_message=?, finished_at=? WHERE id=?",
                        (err.code, err.message, utcnow(), pv["id"]),
                    )
                except Exception as exc:
                    self.db.execute(
                        "UPDATE style_previews SET status='failed', error_code=?, error_message=?, finished_at=? WHERE id=?",
                        ("ENGINE_ERROR", f"{type(exc).__name__}: {exc}", utcnow(), pv["id"]),
                    )
            self.db.execute(
                "UPDATE style_preview_batches SET status=?, finished_at=? WHERE id=?",
                ("completed" if any_ok else "failed", utcnow(), batch_id),
            )
        except Exception:
            traceback.print_exc()
            try:
                self.db.execute(
                    "UPDATE style_previews SET status='failed', error_code='ENGINE_ERROR', "
                    "error_message='preview worker crashed', finished_at=? "
                    "WHERE batch_id=? AND status NOT IN ('completed','failed')",
                    (utcnow(), batch_id),
                )
                self.db.execute(
                    "UPDATE style_preview_batches SET status='failed', finished_at=? WHERE id=?",
                    (utcnow(), batch_id),
                )
            except Exception:
                pass

    def _recover_style_previews(self) -> int:
        now = utcnow()
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT id FROM style_preview_batches WHERE status IN ('queued','running')"
            ).fetchall()
            for row in rows:
                conn.execute(
                    "UPDATE style_previews SET status='failed', error_code='ENGINE_ERROR', "
                    "error_message='interrupted by daemon restart', finished_at=? "
                    "WHERE batch_id=? AND status IN ('pending','processing')",
                    (now, row["id"]),
                )
                conn.execute(
                    "UPDATE style_preview_batches SET status='failed', finished_at=? WHERE id=?",
                    (now, row["id"]),
                )
        return len(rows)

    def _preview_board_dict(
        self, pv: dict[str, Any], batch: dict[str, Any] | None
    ) -> dict[str, Any]:
        rel = pv["image_path"]
        error = None
        if pv["error_code"]:
            error = {"code": pv["error_code"], "message": pv["error_message"]}
        return {
            "id": pv["id"],
            "batchId": pv["batch_id"],
            "index": pv["idx"],
            "status": pv["status"],
            "imagePath": str(self.store.abs(rel)) if rel else None,
            "imageUrl": self._url(rel) if rel else None,
            "summary": pv["summary"],
            "palette": json.loads(pv["palette_json"]) if pv["palette_json"] else None,
            "description": batch["description"] if batch else None,
            "instruction": batch["instruction"] if batch else None,
            "parentPreviewId": batch["parent_preview_id"] if batch else None,
            "createdAt": pv["created_at"],
            "finishedAt": pv["finished_at"],
            "error": error,
        }

    def get_project_style_previews(self, project_id: str, batch_id: str | None = None) -> dict[str, Any]:
        project = self._style_project(project_id)
        if batch_id:
            batch = self.db.query_one(
                "SELECT * FROM style_preview_batches WHERE id=? AND project_id=?",
                (batch_id, project["id"]),
            )
            if batch is None:
                raise APIError("RESOURCE_NOT_FOUND", f"style preview batch not found: {batch_id}")
            batches = [batch]
            previews = self.db.query(
                "SELECT * FROM style_previews WHERE batch_id=? ORDER BY idx", (batch_id,)
            )
        else:
            batches = self.db.query(
                "SELECT * FROM style_preview_batches WHERE project_id=? "
                "ORDER BY created_at DESC, id DESC LIMIT 10",
                (project["id"],),
            )
            if batches:
                ids = [b["id"] for b in batches]
                placeholders = ",".join("?" for _ in ids)
                previews = self.db.query(
                    f"SELECT * FROM style_previews WHERE batch_id IN ({placeholders}) "
                    "ORDER BY created_at, idx LIMIT 24",
                    tuple(ids),
                )
            else:
                previews = []
        batch_map = {b["id"]: b for b in batches}
        in_progress = self.db.query_one(
            "SELECT COUNT(*) AS n FROM style_preview_batches "
            "WHERE project_id=? AND status IN ('queued','running')",
            (project["id"],),
        )["n"]
        return {
            "projectId": project["id"],
            "batchId": batch_id,
            "inProgressBatches": in_progress,
            "batches": [self._batch_dict(b) for b in batches],
            "boards": [self._preview_board_dict(pv, batch_map.get(pv["batch_id"])) for pv in previews],
        }

    # -- project style lock ---------------------------------------------
    def set_project_style(self, project_id: str, payload: Any) -> dict[str, Any]:
        project = self._style_project(project_id)
        p = v.require_payload(payload)
        request_id = v.parse_request_id(p.get("requestId"))
        if request_id:
            existing = self.db.query_one(
                "SELECT * FROM styles WHERE request_id=?", (request_id,)
            )
            if existing is not None:
                if existing["project_id"] != project_id:
                    raise v.invalid("requestId", "already used by another project")
                out = self.get_project_style(project_id)
                out["idempotentReplay"] = True
                return out

        sources = {
            k: p.get(k)
            for k in ("previewId", "spriteId", "referenceImageUrl", "description")
            if p.get(k) not in (None, "", [])
        }
        if len(sources) != 1:
            raise v.invalid(
                "source",
                "provide exactly one of previewId, spriteId, referenceImageUrl, description",
            )
        key, value = next(iter(sources.items()))
        if not isinstance(value, str) or not value.strip():
            raise v.invalid(key, "must be a non-empty string")
        value = value.strip()

        style_dir = self.store.style_dir(project["id"])
        style_dir.mkdir(parents=True, exist_ok=True)

        if key == "previewId":
            pv = self.db.query_one(
                "SELECT sp.*, b.description AS batch_description FROM style_previews sp "
                "JOIN style_preview_batches b ON b.id = sp.batch_id "
                "WHERE sp.id=? AND sp.project_id=?",
                (value, project["id"]),
            )
            if pv is None or pv["status"] != "completed" or not pv["image_path"]:
                raise APIError(
                    "RESOURCE_NOT_FOUND",
                    f"preview not found or not completed: {value}",
                    hint={"action": "get_project_style_previews"},
                )
            ref_src = self.store.abs(pv["image_path"])
            source = "preview"
            description_text = pv.get("batch_description") or ""
        elif key == "spriteId":
            spr = self.db.query_one(
                "SELECT * FROM sprites WHERE id=? AND project_id=?", (value, project["id"])
            )
            if spr is None:
                raise APIError("RESOURCE_NOT_FOUND", f"sprite not found in project: {value}")
            var = self._selected_variant_row(spr)
            ref_src = self.store.abs(var["path"])
            source = "sprite"
            description_text = spr["prompt"]
        elif key == "referenceImageUrl":
            ref_src = self._save_reference_image(value, style_dir / "reference-source.png")
            source = "reference"
            description_text = ""
        else:  # description
            if len(value) < 3:
                raise v.invalid("description", "must be 3..1000 characters")
            if len(value) > 1000:
                raise v.invalid("description", "must be 3..1000 characters")
            engine = self._assert_project_engine(project)
            out_dir = style_dir / "source-board"
            out_dir.mkdir(parents=True, exist_ok=True)
            prompt = self._board_prompt(project, value)
            try:
                raw = engine.generate(
                    ImageRequest(
                        prompt=prompt,
                        out_dir=out_dir,
                        filename="source-board-raw.png",
                        metadata={"styleBoard": True, "source": "description"},
                    )
                )
            except EngineError as exc:
                raise api_error_from_engine(exc) from exc
            self._record_model_run(None, 0, raw, {"kind": "style_set", "projectId": project["id"]})
            self._record_usage(project["id"], None, raw, 0, role="style_set")
            with Image.open(raw.path) as src:
                board = ImageOps.fit(src.convert("RGB"), BOARD_SIZE, Image.Resampling.LANCZOS)
            ref_src = out_dir / "source-board.png"
            board.save(ref_src, format="PNG")
            self.store.register_file(self.db, ref_src)
            source = "description"
            description_text = value

        with Image.open(ref_src) as im:
            ref_img = im.convert("RGBA")
            ref_img.load()
        ref_path = style_dir / "reference.png"
        ref_img.save(ref_path, format="PNG")
        self.store.register_file(self.db, ref_path)

        project_palette = json.loads(project["palette_json"]) if project["palette_json"] else None
        palette = project_palette or self._palette_from_image(ref_img.convert("RGB"), 16)
        seed = int(project["seed"])
        materials: list[dict[str, Any]] = []
        for idx, name in enumerate(MATERIAL_NAMES):
            sw = make_material_swatch(name, palette, seed ^ ((idx + 1) * 0x9E3779B1), 256)
            sw_path = style_dir / "materials" / f"{name}.png"
            sw_path.parent.mkdir(parents=True, exist_ok=True)
            sw.save(sw_path, format="PNG")
            self.store.register_file(self.db, sw_path)
            dark, mid, light = material_colors(name, palette)
            rel = self.store.rel(sw_path)
            materials.append(
                {
                    "name": name,
                    "color": mid,
                    "colors": [dark, mid, light],
                    "path": rel,
                    "url": self._url(rel),
                }
            )

        bible = build_style_bible(
            art_style=project["art_style"],
            view_angle=project["view_angle"],
            resolution=project["resolution"],
            palette=palette,
            source=source,
            description=description_text,
        )
        bible["materials"] = [{"name": m["name"], "colors": m["colors"]} for m in materials]

        adapter = self._claude(project)
        if adapter is not None:
            try:
                extra = adapter.style_bible_hints(
                    ref_path, bible, self._claude_recorder(project, "style_hints")
                )
                for k in (
                    "shading",
                    "dither",
                    "filter",
                    "texelDensity",
                    "proportions",
                    "promptBlock",
                    "negativeBlock",
                ):
                    if k in extra and isinstance(extra[k], type(bible.get(k))):
                        bible[k] = extra[k]
                for k in ("outline", "light"):
                    if isinstance(extra.get(k), dict) and isinstance(bible.get(k), dict):
                        merged = dict(bible[k])
                        merged.update(extra[k])
                        bible[k] = merged
            except Exception:
                pass

        now = utcnow()
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO styles (project_id, status, source, style_bible_json, palette_json, "
                "reference_path, materials_json, created_at, updated_at, request_id) "
                "VALUES (?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(project_id) DO UPDATE SET status=excluded.status, source=excluded.source, "
                "style_bible_json=excluded.style_bible_json, palette_json=excluded.palette_json, "
                "reference_path=excluded.reference_path, materials_json=excluded.materials_json, "
                "updated_at=excluded.updated_at, request_id=excluded.request_id",
                (
                    project["id"],
                    "completed",
                    source,
                    json.dumps(bible),
                    json.dumps(palette),
                    self.store.rel(ref_path),
                    json.dumps(materials),
                    now,
                    now,
                    request_id,
                ),
            )
            conn.execute(
                "UPDATE projects SET palette_json=?, updated_at=? WHERE id=?",
                (json.dumps(palette), now, project["id"]),
            )
        return self.get_project_style(project["id"])

    def get_project_style(self, project_id: str) -> dict[str, Any]:
        project = self._style_project(project_id)
        row = self.db.query_one("SELECT * FROM styles WHERE project_id=?", (project["id"],))
        if row is None:
            return {
                "projectId": project["id"],
                "status": "none",
                "palette": json.loads(project["palette_json"]) if project["palette_json"] else None,
                "styleBible": None,
                "reference": None,
                "materials": [],
                "source": None,
            }
        palette = json.loads(row["palette_json"] or "[]")
        bible = json.loads(row["style_bible_json"]) if row["style_bible_json"] else None
        mats = json.loads(row["materials_json"] or "[]")
        materials = []
        for m in mats:
            rel = m.get("path")
            materials.append(
                {
                    "name": m.get("name"),
                    "color": m.get("color"),
                    "colors": m.get("colors"),
                    "path": str(self.store.abs(rel)) if rel else None,
                    "url": self._url(rel) if rel else None,
                }
            )
        return {
            "projectId": project["id"],
            "status": row["status"],
            "source": row["source"],
            "palette": palette,
            "maxColors": len(palette),
            "styleBible": bible,
            "reference": self._file_ref(row["reference_path"]),
            "materials": materials,
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
        }

    def _assert_project_engine(self, project: dict[str, Any]):
        _name, engine, _fallback = self._resolve_engine(project, role="style")
        return engine
