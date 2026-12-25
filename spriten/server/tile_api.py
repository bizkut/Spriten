"""Tile generation (style-locked, seamless, isometric) and tile pack listing."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..engines.base import EngineError, ImageRequest
from ..pipeline import tile as tile_pipe
from ..pipeline.palette import quantize_rgba
from ..pipeline.prompt_compiler import compile_tile_prompt
from ..pipeline.sprite import SpritePostOptions, postprocess_sprite
from . import validation as v
from .db import utcnow
from .errors import APIError, api_error_from_engine


class TileMixin:
    # -- internal helpers ----------------------------------------------
    def _tile_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        if row.get("meta_json"):
            try:
                meta = json.loads(row["meta_json"])
            except ValueError:
                meta = {}
        palette = json.loads(row["palette_json"]) if row.get("palette_json") else None
        image_ref = self._file_ref(row["image_path"])
        variants = []
        for var in meta.get("variants", []):
            variants.append(
                {
                    "index": var.get("index"),
                    "transform": var.get("transform"),
                    **({"path": str(self.store.abs(var["path"])), "url": self._url(var["path"])} if var.get("path") else {}),
                }
            )
        meta_seam = meta.get("seam") if isinstance(meta.get("seam"), dict) else {}
        edge = row.get("seam_edge")
        interior = row.get("seam_interior")
        if "ok" in meta_seam:
            seam_ok = bool(meta_seam["ok"])
        elif row["seamless"] and edge is not None and interior is not None:
            seam_ok = float(edge) <= max(float(interior) * tile_pipe.SEAM_FACTOR, float(interior) + tile_pipe.SEAM_MARGIN)
        else:
            seam_ok = True
        seam_view: dict[str, Any] = {
            "edgeDiff": edge,
            "interiorDiff": interior,
            "ratio": row.get("seam_ratio"),
            "ok": seam_ok,
        }
        for k in ("edgeH", "edgeV", "interiorH", "interiorV", "method"):
            if k in meta_seam:
                seam_view[k] = meta_seam[k]
        out = {
            "tileId": row["id"],
            "id": row["id"],
            "packId": row["pack_id"],
            "projectId": row["project_id"],
            "name": row["name"],
            "kind": row["kind"],
            "projection": row["projection"],
            "width": int(row["width"]),
            "height": int(row["height"]),
            "size": f"{int(row['width'])}x{int(row['height'])}",
            "seamless": bool(row["seamless"]),
            "prompt": row["prompt"],
            "imagePath": image_ref["path"] if image_ref else None,
            "imageUrl": image_ref["url"] if image_ref else None,
            "rawPath": str(self.store.abs(row["raw_path"])) if row.get("raw_path") else None,
            "palette": palette,
            "seam": seam_view,
            "variants": variants,
            "meta": meta,
            "createdAt": row["created_at"],
        }
        return out

    def _builtin_style_pack(self, project_id: str) -> dict[str, Any] | None:
        style = self.db.query_one(
            "SELECT status, palette_json, materials_json, created_at FROM styles WHERE project_id=?",
            (project_id,),
        )
        if style is None or style["status"] != "completed" or not style["materials_json"]:
            return None
        try:
            mats = json.loads(style["materials_json"])
        except ValueError:
            return None
        if not mats:
            return None
        project = self._project_row(project_id) or {}
        palette = None
        if style["palette_json"]:
            try:
                palette = json.loads(style["palette_json"])
            except ValueError:
                palette = None
        if not palette and project.get("palette_json"):
            palette = json.loads(project["palette_json"])
        pack_id = f"builtin:{project_id}:materials"
        outdir = self.store.tiles_dir(project_id, "builtin-materials")
        outdir.mkdir(parents=True, exist_ok=True)
        tiles = []
        for m in mats:
            name = str(m.get("name") or "material")
            swatch_rel = m.get("path")
            if not swatch_rel:
                continue
            swatch = self.store.abs(swatch_rel)
            if not swatch.is_file():
                continue
            out = outdir / f"{name}.png"
            if not out.exists():
                with Image.open(swatch) as src:
                    img = src.convert("RGBA").resize((64, 64), Image.Resampling.BOX)
                q, qpal = quantize_rgba(img, palette) if palette else quantize_rgba(img)
                rgb = np.asarray(q.convert("RGB"))
                seam_now = tile_pipe.seam_metrics_rgb(rgb)
                if not seam_now["ok"]:
                    fixed = tile_pipe.offset_seam_fix(q.convert("RGB"), qpal)
                    q = fixed.convert("RGBA")
                if not tile_pipe.seam_metrics_rgb(np.asarray(q.convert("RGB")))["ok"]:
                    q = tile_pipe.mirror_tile(q.convert("RGB")).convert("RGBA")
                q.save(out, format="PNG")
            self.store.register_file(self.db, out)
            rel = self.store.rel(out)
            arr = np.asarray(Image.open(out).convert("RGB"))
            seam = tile_pipe.seam_metrics_rgb(arr)
            seam["method"] = "style-swatch"
            tiles.append(
                {
                    "tileId": f"{pack_id}:{name}",
                    "packId": pack_id,
                    "projectId": project_id,
                    "name": name,
                    "kind": "ground",
                    "projection": "top_down",
                    "width": 64,
                    "height": 64,
                    "size": "64x64",
                    "seamless": True,
                    "builtin": True,
                    "imagePath": str(out),
                    "imageUrl": self._url(rel),
                    "palette": palette,
                    "seam": seam,
                    "variants": [],
                    "meta": {"source": "styleMaterial"},
                    "createdAt": style["created_at"],
                }
            )
        if not tiles:
            return None
        return {
            "packId": pack_id,
            "name": "Style materials (built-in)",
            "builtin": True,
            "projectId": project_id,
            "tiles": tiles,
            "createdAt": style["created_at"],
        }

    def _custom_tile_pack(self, pack_row: dict[str, Any]) -> dict[str, Any]:
        rows = self.db.query(
            "SELECT * FROM tiles WHERE pack_id=? ORDER BY created_at ASC, rowid ASC",
            (pack_row["id"],),
        )
        return {
            "packId": pack_row["id"],
            "name": pack_row["name"],
            "builtin": bool(pack_row["builtin"]),
            "projectId": pack_row["project_id"],
            "tiles": [self._tile_dict(r) for r in rows],
            "createdAt": pack_row["created_at"],
        }

    def _resolve_tile_pack(self, project_id: str, pack_id: str) -> dict[str, Any]:
        if pack_id.startswith("builtin:"):
            builtin = self._builtin_style_pack(project_id)
            if builtin and builtin["packId"] == pack_id:
                return builtin
            raise APIError("RESOURCE_NOT_FOUND", f"tile pack not found: {pack_id}", hint={"action": "list_tile_packs"})
        row = self.db.query_one("SELECT * FROM tile_packs WHERE id=?", (pack_id,))
        if row is None:
            raise APIError("RESOURCE_NOT_FOUND", f"tile pack not found: {pack_id}", hint={"action": "list_tile_packs"})
        if row["project_id"] != project_id:
            raise APIError("VALIDATION_FAILED", f"tile pack {pack_id} belongs to another project")
        return self._custom_tile_pack(row)

    def _default_map_pack(self, project_id: str, layout: str) -> dict[str, Any]:
        """Pick a pack for map creation: builtin style materials, else newest compatible custom pack."""
        want_projection = "isometric" if layout == "isometric" else "top_down"
        packs: list[dict[str, Any]] = []
        builtin = self._builtin_style_pack(project_id)
        if builtin:
            packs.append(builtin)
        rows = self.db.query(
            "SELECT * FROM tile_packs WHERE project_id=? ORDER BY created_at DESC, rowid DESC",
            (project_id,),
        )
        for row in rows:
            packs.append(self._custom_tile_pack(row))
        for pack in packs:
            if any(t["projection"] == want_projection for t in pack["tiles"]):
                return pack
        raise APIError(
            "VALIDATION_FAILED",
            f"no tile pack with {want_projection} tiles for this project",
            hint={"action": "generate_tile", "details": {"layout": layout}},
        )

    # -- public operations ---------------------------------------------
    def generate_tile(self, payload: Any) -> dict[str, Any]:
        p = v.require_payload(payload)
        prompt = v.get_str(p, "prompt", max_len=500)
        project_id = v.get_str(p, "projectId", max_len=64, required=True)
        project = self._project_row(project_id)
        if project is None:
            raise APIError("RESOURCE_NOT_FOUND", f"project not found: {project_id}", hint={"action": "list_projects"})
        engine_name, engine, engine_fallback = self._resolve_engine(project, role="tile")
        art_style = project["art_style"]
        style_block = self._style_prompt_block(project_id)
        project_palette = json.loads(project["palette_json"]) if project["palette_json"] else None

        projection = v.get_choice(p, "projection", tile_pipe.PROJECTIONS, default="top_down")
        kind = v.get_choice(p, "kind", tile_pipe.TILE_KINDS, default="ground")
        allowed_sizes = tile_pipe.ISOMETRIC_SIZES if projection == "isometric" else tile_pipe.TOP_DOWN_SIZES
        size = v.get_choice(p, "size", allowed_sizes, default=tile_pipe.default_size(projection))
        width, height = tile_pipe.parse_size(size, projection)
        seamless = v.get_bool(p, "seamless", default=(kind != "object"))
        if seamless and projection == "top_down" and width != height:
            raise v.invalid("size", "top-down seamless tiles must be square")
        variant_count = v.get_int(p, "variantCount", default=2, minimum=0, maximum=4)
        pack_id = v.get_str(p, "packId", max_len=64, required=False)
        pack_name = v.get_str(p, "packName", max_len=80, required=False)
        name = v.get_str(p, "name", max_len=80, required=False) or prompt.strip()[:40]
        seed = p.get("seed")
        if seed is None:
            seed = int(project["seed"])
        else:
            seed = v.get_int(p, "seed", default=0, minimum=0, maximum=2147483647)

        # Resolve or create the custom pack.
        now = utcnow()
        if pack_id:
            pack_row = self.db.query_one("SELECT * FROM tile_packs WHERE id=?", (pack_id,))
            if pack_row is None:
                raise APIError("RESOURCE_NOT_FOUND", f"tile pack not found: {pack_id}", hint={"action": "list_tile_packs"})
            if pack_row["project_id"] != project_id:
                raise v.invalid("packId", "pack belongs to another project")
        else:
            default_name = pack_name or "Custom tiles"
            pack_row = self.db.query_one(
                "SELECT * FROM tile_packs WHERE project_id=? AND name=? AND builtin=0 ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (project_id, default_name),
            )
            if pack_row is None:
                pack_id = "tpack_" + uuid.uuid4().hex[:12]
                self.db.execute(
                    "INSERT INTO tile_packs (id, project_id, name, builtin, created_at) VALUES (?,?,?,?,?)",
                    (pack_id, project_id, default_name, 0, now),
                )
                pack_row = self.db.query_one("SELECT * FROM tile_packs WHERE id=?", (pack_id,))
        pack_id = pack_row["id"]

        tile_id = "til_" + uuid.uuid4().hex[:12]
        compiled = compile_tile_prompt(
            prompt,
            kind=kind,
            projection=projection,
            seamless=seamless,
            art_style=art_style,
            palette=project_palette,
            style_block=style_block,
        )
        tile_dir = self.store.tiles_dir(project_id, pack_id)
        tile_dir.mkdir(parents=True, exist_ok=True)
        req = ImageRequest(
            prompt=compiled,
            out_dir=tile_dir,
            filename=f"raw-{tile_id}.png",
            reference_images=[],
            reference_notes="",
            model=None,
            metadata={
                "tile": True,
                "kind": kind,
                "projection": projection,
                "seamless": seamless,
                "size": size,
            },
        )
        try:
            raw = engine.generate(req)
        except EngineError as exc:
            raise api_error_from_engine(exc) from exc
        self._record_model_run(None, 0, raw, {"kind": "tile", "projection": projection, "size": size, "kindType": kind})
        self._record_usage(project["id"], None, raw, 0, role="tile")

        seam: dict[str, Any]
        iso_info: dict[str, Any] | None = None
        if seamless:
            if projection == "isometric":
                square, pal, seam = tile_pipe.make_seamless_tile(
                    raw.path, size=width, palette=project_palette
                )
                img = tile_pipe.iso_from_topdown(square, width, pal)
                mask = tile_pipe.diamond_mask(width)
                arr = np.asarray(img)
                opaque = int((arr[:, :, 3] > 0).sum())
                exact = bool(np.array_equal((arr[:, :, 3] > 0), mask))
                iso_info = {
                    "width": width,
                    "height": height,
                    "opaquePixels": opaque,
                    "expectedPixels": int(mask.sum()),
                    "maskExact": exact,
                }
            else:
                fixed, pal, seam = tile_pipe.make_seamless_tile(
                    raw.path, size=width, palette=project_palette
                )
                img = fixed.convert("RGBA")
        else:
            try:
                res = postprocess_sprite(
                    raw.path,
                    SpritePostOptions(
                        target_width=width,
                        target_height=height,
                        palette=project_palette,
                        skip_bg_removal=False,
                    ),
                )
            except Exception as exc:
                raise APIError(
                    "INVALID_OUTPUT",
                    f"tile post-processing failed: {exc}",
                    hint={"action": "retry"},
                    retryable=True,
                ) from exc
            img = res.image
            pal = res.palette
            seam = {
                "ok": True,
                "method": "object-cutout",
                "edgeDiff": None,
                "interiorDiff": None,
                "ratio": None,
                "edgeH": None,
                "edgeV": None,
                "interiorH": None,
                "interiorV": None,
            }

        out_path = tile_dir / f"{tile_id}.png"
        img.save(out_path, format="PNG")
        self.store.register_file(self.db, out_path)
        self.store.register_file(self.db, raw.path)

        variants: list[dict[str, Any]] = []
        for idx, (vimg, vlabel) in enumerate(
            tile_pipe.derive_variants(img, pal, seed, variant_count), start=1
        ):
            vpath = tile_dir / f"{tile_id}-v{idx}.png"
            vimg.save(vpath, format="PNG")
            self.store.register_file(self.db, vpath)
            variants.append({"index": idx, "transform": vlabel, "path": self.store.rel(vpath)})

        out_rel = self.store.rel(out_path)
        raw_rel = self.store.rel(raw.path)
        meta = {
            "tileId": tile_id,
            "packId": pack_id,
            "projectId": project_id,
            "engine": raw.engine,
            "engineRequested": engine_name,
            "engineFallback": engine_fallback,
            "model": raw.model,
            "session": raw.session,
            "tokens": raw.tokens,
            "durationMs": int(round(raw.duration_s * 1000)),
            "styleLocked": bool(style_block),
            "compiledPrompt": compiled,
            "seed": seed,
            "seam": seam,
            "iso": iso_info,
            "variants": variants,
            "rawPath": raw_rel,
            "palette": pal,
            "engineMeta": raw.engine_meta,
        }
        self.db.execute(
            "INSERT INTO tiles (id, pack_id, project_id, name, kind, projection, width, height, "
            "seamless, prompt, image_path, raw_path, palette_json, meta_json, seam_edge, seam_interior, "
            "seam_ratio, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                tile_id,
                pack_id,
                project_id,
                name,
                kind,
                projection,
                width,
                height,
                1 if seamless else 0,
                prompt,
                out_rel,
                raw_rel,
                json.dumps(pal),
                json.dumps(meta),
                seam.get("edgeDiff"),
                seam.get("interiorDiff"),
                seam.get("ratio"),
                now,
            ),
        )
        row = self.db.query_one("SELECT * FROM tiles WHERE id=?", (tile_id,))
        out = self._tile_dict(row)
        out["packName"] = pack_row["name"]
        out["meta"]["seam"] = {**meta["seam"], "ok": bool(seam.get("ok", True))}
        if iso_info:
            out["meta"]["iso"] = iso_info
        return out

    def list_tile_packs(self, project_id: str | None = None) -> dict[str, Any]:
        if project_id:
            if self._project_row(project_id) is None:
                raise APIError("RESOURCE_NOT_FOUND", f"project not found: {project_id}", hint={"action": "list_projects"})
        packs: list[dict[str, Any]] = []
        if project_id:
            builtin = self._builtin_style_pack(project_id)
            if builtin:
                packs.append(builtin)
            rows = self.db.query(
                "SELECT * FROM tile_packs WHERE project_id=? ORDER BY created_at ASC, rowid ASC",
                (project_id,),
            )
        else:
            rows = self.db.query(
                "SELECT * FROM tile_packs WHERE builtin=0 ORDER BY created_at ASC, rowid ASC"
            )
        for row in rows:
            packs.append(self._custom_tile_pack(row))
        return {"packs": packs, "count": len(packs)}
