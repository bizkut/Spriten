"""Character package export endpoint."""

from __future__ import annotations

import json
import shutil
import uuid
from typing import Any

from ..pipeline import animation as anim_pipe
from ..pipeline.exports.package import ENGINES, build_character_package
from . import validation as v
from .db import utcnow
from .errors import APIError


class ExportMixin:
    def export_character_package(self, sprite_id: str, payload: Any) -> dict[str, Any]:
        spr = self.db.query_one("SELECT * FROM sprites WHERE id=?", (sprite_id,))
        if spr is None:
            raise APIError("RESOURCE_NOT_FOUND", f"sprite not found: {sprite_id}", hint={"action": "list_sprites"})
        p = v.require_payload(payload)
        engine = v.get_choice(p, "engine", ENGINES, default="godot")
        anim_ids = p.get("animations")
        if anim_ids is not None:
            if not isinstance(anim_ids, list) or not all(isinstance(x, str) for x in anim_ids):
                raise v.invalid("animations", "must be an array of animation ids")
        project = self._project_row(spr["project_id"])
        if project is None:
            raise APIError("RESOURCE_NOT_FOUND", f"project not found: {spr['project_id']}")
        var = self._selected_variant_row(spr)
        sprite_path = self.store.abs(var["path"])

        rows = self.db.query(
            "SELECT a.*, j.status AS job_status FROM animations a "
            "JOIN jobs j ON j.generation_id = a.generation_id WHERE a.sprite_id=? "
            "ORDER BY a.created_at ASC, a.rowid ASC",
            (sprite_id,),
        )
        if anim_ids is not None:
            by_id = {r["id"]: r for r in rows}
            selected = []
            for aid in anim_ids:
                r = by_id.get(aid)
                if r is None:
                    raise APIError("RESOURCE_NOT_FOUND", f"animation not found for sprite: {aid}")
                if r["job_status"] != "succeeded":
                    raise APIError(
                        "VALIDATION_FAILED", f"animation is not completed: {aid}", hint={"action": "get_animation"}
                    )
                selected.append(r)
        else:
            latest: dict[tuple[str, str], dict[str, Any]] = {}
            for r in rows:
                if r["job_status"] == "succeeded":
                    latest[(r["type"], r["direction"])] = r
            selected = list(latest.values())

        animations: list[dict[str, Any]] = []
        for r in selected:
            atlas_path = self.store.abs(r["atlas_path"]) if r["atlas_path"] else None
            if atlas_path is None or not atlas_path.is_file():
                raise APIError("RESOURCE_NOT_FOUND", f"animation atlas missing: {r['id']}")
            atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
            frames = []
            for fr in atlas.get("frames", []):
                f = fr["frame"]
                frames.append({"x": int(f["x"]), "y": int(f["y"]), "w": int(f["w"]), "h": int(f["h"])})
            sheet_path = self.store.abs(r["sheet_path"]) if r["sheet_path"] else None
            if sheet_path is None or not sheet_path.is_file():
                raise APIError("RESOURCE_NOT_FOUND", f"animation sheet missing: {r['id']}")
            animations.append(
                {
                    "id": r["id"],
                    "name": f"{r['type']}_{r['direction']}",
                    "type": r["type"],
                    "direction": r["direction"],
                    "fps": int(r["fps"]),
                    "loop": r["type"] in anim_pipe.CYCLIC_TYPES,
                    "sheetPath": sheet_path,
                    "atlasPath": atlas_path,
                    "gifPath": self.store.abs(r["gif_path"]) if r["gif_path"] else None,
                    "frames": frames,
                }
            )

        created_at = utcnow()
        stamp = created_at.replace("-", "").replace(":", "")
        exports_dir = self.store.exports_dir(project["id"])
        exports_dir.mkdir(parents=True, exist_ok=True)
        zip_name = f"character-{sprite_id}-{engine}-{stamp}.zip"
        zip_path = exports_dir / zip_name
        stage_dir = exports_dir / f".stage-{sprite_id}-{engine}-{uuid.uuid4().hex[:6]}"
        try:
            result = build_character_package(
                stage_dir,
                zip_path,
                sprite_id=sprite_id,
                engine=engine,
                created_at=created_at,
                sprite_path=sprite_path,
                sprite_width=int(spr["width"]),
                sprite_height=int(spr["height"]),
                palette=json.loads(spr["palette_json"]) if spr["palette_json"] else None,
                animations=animations,
            )
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
        self.store.register_file(self.db, zip_path, "application/zip")
        rel = self.store.rel(zip_path)
        return {
            "exportId": zip_path.stem,
            "spriteId": sprite_id,
            "engine": engine,
            "path": str(zip_path.resolve()),
            "url": self._url(rel),
            "sizeBytes": result["sizeBytes"],
            "files": result["files"],
            "animations": [a["name"] for a in animations],
            "createdAt": created_at,
        }
