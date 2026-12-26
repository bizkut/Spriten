"""AI-drawn effects: reusable element packs and complete effect sheets."""

from __future__ import annotations

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from PIL import Image

from ..engines.base import ImageEngine, ImageRequest
from ..pipeline import vfx as vfx_pipe
from ..pipeline import vfx_elements as elements_pipe
from ..pipeline import vfx_sheet as sheet_pipe
from ..pipeline.chroma import choose_key, key_out, key_prompt
from ..pipeline.contact_sheet import make_contact_sheet
from ..pipeline.prompt_compiler import compile_effect_sheet_prompt, compile_element_prompt
from ..pipeline.slicer import draw_pack_guide
from . import validation as v
from .db import utcnow
from .errors import APIError


def _project_palette(project: dict[str, Any]) -> list[str] | None:
    return json.loads(project["palette_json"]) if project["palette_json"] else None


class AiVfxMixin:
    # -- element packs ---------------------------------------------------
    def create_vfx_elements(self, payload: Any) -> dict[str, Any]:
        p = v.require_payload(payload)
        project = self._require_project(v.get_str(p, "projectId", max_len=64, required=True))
        wanted = p.get("elements")
        if wanted is None:
            wanted = list(elements_pipe.DEFAULT_ELEMENTS)
        if (
            not isinstance(wanted, list)
            or not wanted
            or any(e not in elements_pipe.ELEMENTS for e in wanted)
        ):
            raise v.invalid("elements", f"must be a list of: {', '.join(elements_pipe.ELEMENTS)}")
        wanted = list(dict.fromkeys(wanted))
        prompt = v.get_str(p, "prompt", max_len=500)
        name = v.get_str(p, "name", max_len=80) or (prompt or "Effect elements")[:40]
        size = v.get_int(p, "size", default=128, minimum=32, maximum=256)
        request_id = v.parse_request_id(p.get("requestId"))
        engine_name, _engine, fallback = self._resolve_engine(project, role="vfx_element")
        pack_id = "vep_" + uuid.uuid4().hex[:12]
        return self._enqueue_asset_job(
            kind="vfx_elements",
            id_field="elementPackId",
            asset_id=pack_id,
            project_id=project["id"],
            prompt=prompt or name,
            params={"elements": wanted, "prompt": prompt, "size": size, "engine": engine_name, "engineFallback": fallback},
            request_id=request_id,
            insert=lambda conn, gid, now: conn.execute(
                "INSERT INTO vfx_element_packs (id, generation_id, project_id, name, prompt, size, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (pack_id, gid, project["id"], name, prompt, size, now),
            ),
        )

    def _make_vfx_elements(
        self, gid: str, project: dict[str, Any], params: dict[str, Any], engine: ImageEngine
    ) -> None:
        pack_id, size, kinds = params["assetId"], int(params["size"]), params["elements"]
        palette, style = _project_palette(project), self._style_prompt_block(project["id"])
        workdir = self.store.vfx_dir(project["id"], pack_id)
        key = choose_key(palette, params["prompt"] or "")
        done = 0

        def draw(item: tuple[int, str]) -> dict[str, Any]:
            nonlocal done
            index, kind = item
            prompt = compile_element_prompt(
                elements_pipe.ELEMENTS[kind],
                theme=params["prompt"],
                background=key_prompt(key),
                art_style=project["art_style"],
                palette=palette,
                style_block=style,
            )
            for attempt in (1, 2):
                raw = self._draw(
                    gid,
                    project,
                    engine,
                    ImageRequest(
                        prompt=prompt,
                        out_dir=workdir / "raw",
                        filename=f"{kind}-{attempt}.png",
                        seed=int(project["seed"]) + index * 10 + attempt,
                        metadata={"vfxElement": kind, "key": key},
                    ),
                    index,
                    "vfx_element",
                )
                try:
                    img, colors, method = elements_pipe.finish_element(raw.path, key, size, palette)
                    break
                except ValueError as exc:
                    if attempt == 2:
                        raise APIError(
                            "INVALID_OUTPUT",
                            f"element `{kind}` is unusable: {exc}",
                            hint={"action": "retry"},
                            retryable=True,
                        ) from exc
            path = workdir / f"{kind}.png"
            img.save(path, format="PNG")
            self.store.register_file(self.db, path)
            done += 1
            self.queue.set_progress(gid, f"drew {done}/{len(kinds)} elements", 0.95 * done / len(kinds))
            return {
                "element": kind,
                "path": self.store.rel(path),
                "rawPath": self.store.rel(raw.path),
                "palette": colors,
                "matteMethod": method,
                "engine": raw.engine,
                "model": raw.model,
            }

        self.queue.set_progress(gid, f"drawing {len(kinds)} elements", 0.02)
        with ThreadPoolExecutor(max_workers=self.config.codex.max_concurrency) as pool:
            items = list(pool.map(draw, enumerate(kinds, start=1)))
        contact = workdir / "contact.png"
        make_contact_sheet(
            [
                {"index": i, "path": self.store.abs(it["path"]), "width": size, "height": size, "selected": False}
                for i, it in enumerate(items, start=1)
            ],
            contact,
        )
        self.store.register_file(self.db, contact)
        meta = {"elements": items, "contactSheet": self.store.rel(contact), "styleLocked": bool(style or palette)}
        self.db.execute("UPDATE vfx_element_packs SET meta_json=? WHERE id=?", (json.dumps(meta), pack_id))

    def _element_pack_row(self, pack_id: str) -> dict[str, Any]:
        row = self.db.query_one("SELECT * FROM vfx_element_packs WHERE id=?", (pack_id,))
        if row is None:
            raise APIError(
                "RESOURCE_NOT_FOUND",
                f"element pack not found: {pack_id}",
                hint={"action": "list_vfx_elements"},
            )
        return row

    def _element_pack_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        meta = json.loads(row["meta_json"] or "{}")
        return {
            "elementPackId": row["id"],
            "id": row["id"],
            "projectId": row["project_id"],
            "name": row["name"],
            "prompt": row["prompt"],
            "size": int(row["size"]),
            **self._job_state(row["generation_id"]),
            "elements": [
                {
                    **{k: it[k] for k in ("element", "palette", "matteMethod", "engine", "model")},
                    **self._file_ref(it["path"]),
                    "rawPath": str(self.store.abs(it["rawPath"])),
                }
                for it in meta.get("elements", [])
            ],
            "contactSheet": self._file_ref(meta.get("contactSheet")),
            "createdAt": row["created_at"],
        }

    def get_vfx_elements(self, pack_id: str) -> dict[str, Any]:
        return self._element_pack_dict(self._element_pack_row(pack_id))

    def list_vfx_elements(self, project_id: str | None = None) -> dict[str, Any]:
        if project_id:
            self._require_project(project_id)
        where, args = ("WHERE project_id=? ", (project_id,)) if project_id else ("", ())
        rows = self.db.query(
            f"SELECT * FROM vfx_element_packs {where}ORDER BY created_at DESC, rowid DESC", args
        )
        return {"elementPacks": [self._element_pack_dict(r) for r in rows], "count": len(rows)}

    def _load_elements(self, pack_id: str) -> tuple[dict[str, Any], dict[str, Image.Image]]:
        """The pack row and its bitmaps, for `create_vfx`."""
        row = self._element_pack_row(pack_id)
        status = self._job_state(row["generation_id"])["status"]
        if status != "succeeded":
            raise APIError(
                "VALIDATION_FAILED",
                f"element pack {pack_id} is not ready (status: {status})",
                hint={"action": "get_vfx_elements", "details": {"elementPackId": pack_id}},
            )
        images: dict[str, Image.Image] = {}
        for item in json.loads(row["meta_json"])["elements"]:
            with Image.open(self.store.abs(item["path"])) as src:
                images[item["element"]] = src.convert("RGBA")
        return row, images

    # -- complete effects ------------------------------------------------
    def create_ai_vfx(self, payload: Any) -> dict[str, Any]:
        p = v.require_payload(payload)
        project = self._require_project(v.get_str(p, "projectId", max_len=64, required=True))
        prompt = v.get_str(p, "prompt", max_len=500, required=True)
        size = v.get_int(p, "size", default=128, minimum=32, maximum=256)
        frame_count = v.get_int(p, "frameCount", default=9)
        if frame_count not in sheet_pipe.GRIDS:
            raise v.invalid("frameCount", f"must be one of: {', '.join(map(str, sheet_pipe.GRIDS))}")
        fps = v.get_int(p, "fps", default=12, minimum=4, maximum=60)
        loop = v.get_bool(p, "loop", default=False)
        request_id = v.parse_request_id(p.get("requestId"))
        engine_name, _engine, fallback = self._resolve_engine(project, role="vfx")
        vfx_id = "vfx_" + uuid.uuid4().hex[:12]
        return self._enqueue_asset_job(
            kind="ai_vfx",
            id_field="vfxId",
            asset_id=vfx_id,
            project_id=project["id"],
            prompt=prompt,
            params={
                "prompt": prompt,
                "size": size,
                "frameCount": frame_count,
                "fps": fps,
                "loop": loop,
                "engine": engine_name,
                "engineFallback": fallback,
            },
            request_id=request_id,
            insert=lambda conn, gid, now: conn.execute(
                "INSERT INTO vfx (id, project_id, preset, size, frame_count, fps, loop, seed, generation_id, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (vfx_id, project["id"], "ai", size, frame_count, fps, int(loop), int(project["seed"]), gid, now),
            ),
        )

    def _make_ai_vfx(
        self, gid: str, project: dict[str, Any], params: dict[str, Any], engine: ImageEngine
    ) -> None:
        vfx_id, count, size = params["assetId"], int(params["frameCount"]), int(params["size"])
        rows, cols = sheet_pipe.GRIDS[count]
        palette, style = _project_palette(project), self._style_prompt_block(project["id"])
        key = choose_key(palette, params["prompt"])
        workdir = self.store.vfx_dir(project["id"], vfx_id)
        references, notes = [], []
        if engine.capabilities.structure_guide:
            references = [draw_pack_guide(rows, cols, workdir / "raw" / "guide.png")]
            notes = [
                f"LAYOUT guide only: {rows} rows by {cols} columns. Center one frame in each cell. "
                "Do not draw the guide lines or its background color."
            ]
        prompt = compile_effect_sheet_prompt(
            params["prompt"],
            rows=rows,
            cols=cols,
            loop=params["loop"],
            background=key_prompt(key),
            art_style=project["art_style"],
            palette=palette,
            style_block=style,
        )
        for attempt in (1, 2):
            self.queue.set_progress(gid, f"drawing effect sheet (attempt {attempt}/2)", 0.05 + 0.4 * (attempt - 1))
            raw = self._draw(
                gid,
                project,
                engine,
                ImageRequest(
                    prompt=prompt,
                    out_dir=workdir / "raw",
                    filename=f"sheet-{attempt}.png",
                    reference_images=references,
                    reference_notes=notes,
                    seed=int(project["seed"]) + attempt,
                    metadata={"effectSheet": True, "gridRows": rows, "gridCols": cols, "key": key},
                ),
                attempt,
                "vfx",
            )
            with Image.open(raw.path) as src:
                keyed = key_out(src, key)
            sheet = sheet_pipe.slice_effect_sheet(keyed.image, count)
            if not sheet.defects:
                break
        if sheet.defects:
            raise APIError(
                "INVALID_OUTPUT",
                f"the engine did not draw {count} separate frames",
                hint={"action": "retry", "details": {"defects": sheet.defects, "tip": "try a lower frameCount"}},
                retryable=True,
            )
        self.queue.set_progress(gid, "packaging", 0.9)
        frames, colors = sheet_pipe.finish_frames(sheet.cells, size, palette)
        meta = self._package_vfx(
            vfx_id,
            project["id"],
            title=params["prompt"],
            frames=frames,
            fps=params["fps"],
            loop=params["loop"],
            meta={
                "preset": "ai",
                "family": "ai",
                "description": params["prompt"],
                "colors": colors,
                "styleLocked": bool(style or palette),
                "engine": raw.engine,
                "model": raw.model,
                "matteMethod": keyed.method,
                "rawPath": self.store.rel(raw.path),
                "attempts": attempt,
            },
        )
        self._save_vfx(vfx_id, meta)

    def _process_ai_vfx_job(self, gid: str) -> None:
        self._run_asset_job(gid, self._make_ai_vfx)

    def _process_vfx_elements_job(self, gid: str) -> None:
        self._run_asset_job(gid, self._make_vfx_elements)
