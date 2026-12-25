"""Map creation, editing, preview and exports (json/tmx/godot)."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

from ..pipeline import mapgen
from . import validation as v
from .db import utcnow
from .errors import APIError


def _stable_text_hash(text: str) -> int:
    h = 2166136261
    for ch in text.encode("utf-8"):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
    return h


class MapMixin:
    # -- model helpers ---------------------------------------------------
    def _build_map_tileset(
        self, project_id: str, pack: dict[str, Any], layout: str
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        want_proj = "isometric" if layout == "isometric" else "top_down"
        tiles = [t for t in pack["tiles"] if t["projection"] == want_proj and t.get("imagePath")]
        if not tiles:
            raise APIError(
                "VALIDATION_FAILED",
                f"tile pack {pack['packId']} has no {want_proj} tiles",
                hint={"action": "generate_tile", "details": {"projection": want_proj}},
            )
        # Use tiles matching the first tile's dimensions (keep atlas cells uniform).
        tw, th = int(tiles[0]["width"]), int(tiles[0]["height"])
        tiles = [t for t in tiles if int(t["width"]) == tw and int(t["height"]) == th]
        entries: list[dict[str, Any]] = []
        for t in tiles:
            entries.append(
                {
                    "index": len(entries),
                    "tileId": t["tileId"],
                    "name": t["name"],
                    "kind": t["kind"],
                    "variant": 0,
                    "transform": "base",
                    "path": str(Path(t["imagePath"])),
                }
            )
            for var in t.get("variants", []):
                vpath = var.get("path")
                if not vpath:
                    continue
                entries.append(
                    {
                        "index": len(entries),
                        "tileId": t["tileId"],
                        "name": t["name"],
                        "kind": t["kind"],
                        "variant": int(var.get("index") or 0),
                         "transform": var.get("transform") or "variant",
                         "path": str(Path(vpath)),
                    }
                )
        ground = [e["index"] for e in entries if e["kind"] == "ground"]
        features = [e["index"] for e in entries if e["kind"] != "ground"]
        if not ground:
            raise APIError(
                "VALIDATION_FAILED",
                f"tile pack {pack['packId']} has no ground tiles",
                hint={"action": "generate_tile", "details": {"kind": "ground"}},
            )
        info = {"tileWidth": tw, "tileHeight": th, "groundIndices": ground, "featureIndices": features}
        return entries, info

    def _load_map_row(self, map_id: str) -> dict[str, Any]:
        row = self.db.query_one("SELECT * FROM maps WHERE id=?", (map_id,))
        if row is None:
            raise APIError("RESOURCE_NOT_FOUND", f"map not found: {map_id}", hint={"action": "list_maps"})
        return row

    def _map_tileset_internal(self, row: dict[str, Any]) -> dict[str, Any]:
        ts = json.loads(row["tileset_json"])
        entries = []
        for e in ts.get("entries", []):
            entries.append({**e, "path": str(self.store.abs(e["path"]))})
        return {
            "width": int(row["tile_width"]),
            "height": int(row["tile_height"]),
            "cols": int(ts["cols"]),
            "rows": int(ts["rows"]),
            "count": int(ts["count"]),
            "sheetPath": ts.get("sheetPath"),
            "entries": entries,
        }

    def _map_doc(self, row: dict[str, Any]) -> dict[str, Any]:
        layers = json.loads(row["layers_json"])
        ts = self._map_tileset_internal(row)
        entries_view = []
        for e in ts["entries"]:
            rel = self.store.rel(Path(e["path"]))
            entries_view.append(
                {
                    "index": e["index"],
                    "tileId": e["tileId"],
                    "name": e["name"],
                    "kind": e["kind"],
                    "variant": e.get("variant", 0),
                    "transform": e.get("transform"),
                    "col": e.get("col"),
                    "row": e.get("row"),
                    "imagePath": e["path"],
                    "imageUrl": self._url(rel),
                }
            )
        meta: dict[str, Any] = {}
        if row.get("meta_json"):
            try:
                meta = json.loads(row["meta_json"])
            except ValueError:
                meta = {}
        preview = self._file_ref(row["preview_path"]) if row.get("preview_path") else None
        return {
            "mapId": row["id"],
            "id": row["id"],
            "projectId": row["project_id"],
            "name": row["name"],
            "width": int(row["width"]),
            "height": int(row["height"]),
            "layout": row["layout"],
            "packId": row["pack_id"],
            "seed": int(row["seed"]),
            "prompt": row["prompt"],
            "tileWidth": int(row["tile_width"]),
            "tileHeight": int(row["tile_height"]),
            "tileSize": f"{int(row['tile_width'])}x{int(row['tile_height'])}",
            "layers": layers,
            "tileset": {
                "sheetPath": str(self.store.abs(ts["sheetPath"])) if ts.get("sheetPath") else None,
                "sheetUrl": self._url(ts["sheetPath"]) if ts.get("sheetPath") else None,
                "cols": ts["cols"],
                "rows": ts["rows"],
                "count": ts["count"],
                "entries": entries_view,
            },
            "meta": meta,
            "preview": preview,
            "previewPath": preview["path"] if preview else None,
            "previewUrl": preview["url"] if preview else None,
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
        }

    def _map_doc_for_export(self, doc: dict[str, Any]) -> dict[str, Any]:
        """Portable JSON export (tileset entry paths relative to map dir unavailable) - keep metadata."""
        out = {
            "version": 1,
            "mapId": doc["mapId"],
            "projectId": doc["projectId"],
            "name": doc["name"],
            "width": doc["width"],
            "height": doc["height"],
            "layout": doc["layout"],
            "packId": doc["packId"],
            "seed": doc["seed"],
            "prompt": doc["prompt"],
            "tileWidth": doc["tileWidth"],
            "tileHeight": doc["tileHeight"],
            "tileSize": doc["tileSize"],
            "layers": doc["layers"],
            "meta": doc["meta"],
            "tileset": {
                "cols": doc["tileset"]["cols"],
                "rows": doc["tileset"]["rows"],
                "count": doc["tileset"]["count"],
                "entries": [
                    {
                        "index": e["index"],
                        "tileId": e["tileId"],
                        "name": e["name"],
                        "kind": e["kind"],
                        "variant": e["variant"],
                        "col": e["col"],
                        "row": e["row"],
                    }
                    for e in doc["tileset"]["entries"]
                ],
            },
        }
        return out

    def _write_map_preview(self, map_id: str, project_id: str, layers: dict[str, Any], layout: str, tileset: dict[str, Any]) -> str:
        map_dir = self.store.maps_dir(project_id, map_id)
        map_dir.mkdir(parents=True, exist_ok=True)
        preview_path = map_dir / "preview.png"
        mapgen.render_preview(
            layers=layers,
            entries=tileset["entries"],
            layout=layout,
            tile_w=int(tileset.get("width") or tileset["tileWidth"]),
            tile_h=int(tileset.get("height") or tileset["tileHeight"]),
            out_path=preview_path,
        )
        self.store.register_file(self.db, preview_path)
        return self.store.rel(preview_path)

    # -- public operations ----------------------------------------------
    def create_map(self, payload: Any) -> dict[str, Any]:
        p = v.require_payload(payload)
        project_id = v.get_str(p, "projectId", max_len=64, required=True)
        project = self._project_row(project_id)
        if project is None:
            raise APIError("RESOURCE_NOT_FOUND", f"project not found: {project_id}", hint={"action": "list_projects"})
        width = int(v.get_int(p, "width", required=True, minimum=mapgen.MIN_SIZE, maximum=mapgen.MAX_SIZE))
        height = int(v.get_int(p, "height", required=True, minimum=mapgen.MIN_SIZE, maximum=mapgen.MAX_SIZE))
        default_layout = "isometric" if project["view_angle"] == "isometric" else "top_down"
        layout = v.get_choice(p, "layout", mapgen.LAYOUTS, default=default_layout)
        method = v.get_choice(p, "method", mapgen.METHODS, default=None)
        if method is None:
            method = mapgen.method_for_layout(layout)
        if layout == "top_down" and method == "iso_scatter":
            method = "bsp"
        if layout == "isometric" and method == "bsp":
            method = "iso_scatter"
        prompt = v.get_str(p, "prompt", max_len=500, required=False)
        name = v.get_str(p, "name", max_len=80, required=False) or (
            (prompt.strip()[:40] if prompt else "Map") + f" {width}x{height}"
        )
        pack_id = v.get_str(p, "packId", max_len=80, required=False)
        seed = p.get("seed")
        if seed is None:
            seed = int(project["seed"])
        else:
            seed = int(v.get_int(p, "seed", default=0, minimum=0, maximum=2147483647))

        pack = (
            self._resolve_tile_pack(project_id, pack_id)
            if pack_id
            else self._default_map_pack(project_id, layout)
        )
        entries, info = self._build_map_tileset(project_id, pack, layout)
        tw, th = info["tileWidth"], info["tileHeight"]
        composed = mapgen.compose_map(
            width=width,
            height=height,
            layout=layout,
            seed=seed,
            ground_indices=info["groundIndices"],
            feature_indices=info["featureIndices"],
            method=method,
        )
        layers = composed["layers"]
        meta = {**composed["meta"], "prompt": prompt, "packName": pack["name"], "editCount": 0}

        map_id = "map_" + uuid.uuid4().hex[:12]
        map_dir = self.store.maps_dir(project_id, map_id)
        map_dir.mkdir(parents=True, exist_ok=True)
        sheet_path = map_dir / "tileset.png"
        packed = mapgen.build_tileset_sheet(entries, tw, th, sheet_path)
        self.store.register_file(self.db, sheet_path)
        # Re-render preview with sheet-assigned entries (same abs paths).
        preview_rel = self._write_map_preview(map_id, project_id, layers, layout, {**info, "entries": packed["entries"]})

        ts_entries = [
            {
                "index": e["index"],
                "tileId": e["tileId"],
                "name": e["name"],
                "kind": e["kind"],
                "variant": e.get("variant", 0),
                "transform": e.get("transform"),
                "col": e["col"],
                "row": e["row"],
                "path": self.store.rel(Path(e["path"])),
            }
            for e in packed["entries"]
        ]
        tileset_json = {
            "sheetPath": self.store.rel(sheet_path),
            "cols": packed["cols"],
            "rows": packed["rows"],
            "count": packed["count"],
            "entries": ts_entries,
        }
        now = utcnow()
        self.db.execute(
            "INSERT INTO maps (id, project_id, name, width, height, layout, pack_id, seed, prompt, "
            "tile_width, tile_height, layers_json, tileset_json, meta_json, preview_path, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                map_id,
                project_id,
                name,
                width,
                height,
                layout,
                pack["packId"],
                seed,
                prompt,
                tw,
                th,
                json.dumps(layers),
                json.dumps(tileset_json),
                json.dumps(meta),
                preview_rel,
                now,
                now,
            ),
        )
        return self._map_doc(self._load_map_row(map_id))

    def list_maps(self, project_id: str | None = None) -> dict[str, Any]:
        if project_id:
            if self._project_row(project_id) is None:
                raise APIError("RESOURCE_NOT_FOUND", f"project not found: {project_id}")
            rows = self.db.query(
                "SELECT * FROM maps WHERE project_id=? ORDER BY created_at DESC, rowid DESC",
                (project_id,),
            )
        else:
            rows = self.db.query("SELECT * FROM maps ORDER BY created_at DESC, rowid DESC")
        out = []
        for row in rows:
            preview = self._file_ref(row["preview_path"]) if row.get("preview_path") else None
            out.append(
                {
                    "mapId": row["id"],
                    "id": row["id"],
                    "projectId": row["project_id"],
                    "name": row["name"],
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "layout": row["layout"],
                    "packId": row["pack_id"],
                    "seed": int(row["seed"]),
                    "previewPath": preview["path"] if preview else None,
                    "previewUrl": preview["url"] if preview else None,
                    "createdAt": row["created_at"],
                    "updatedAt": row["updated_at"],
                }
            )
        return {"maps": out, "count": len(out)}

    def get_map(self, map_id: str) -> dict[str, Any]:
        return self._map_doc(self._load_map_row(map_id))

    def update_map(self, map_id: str, payload: Any) -> dict[str, Any]:
        row = self._load_map_row(map_id)
        p = v.require_payload(payload)
        doc = self._map_doc(row)
        new_name = v.get_str(p, "name", max_len=80, required=False)
        new_prompt = p["prompt"] if "prompt" in p else doc["prompt"]
        if new_prompt is not None:
            if not isinstance(new_prompt, str):
                raise v.invalid("prompt", "must be a string")
            if len(new_prompt) > 500:
                raise v.invalid("prompt", "must be at most 500 characters")
        layers = doc["layers"]
        changed_layers = False
        if "layers" in p and p["layers"] is not None:
            cand = p["layers"]
            if not isinstance(cand, dict):
                raise v.invalid("layers", "must be an object with ground/decor/overlay/collision")
            ts_count = doc["tileset"]["count"]
            for key in ("ground", "decor", "overlay", "collision"):
                if key not in cand:
                    raise v.invalid("layers", f"missing layer: {key}")
                arr = cand[key]
                if not isinstance(arr, list) or len(arr) != doc["height"]:
                    raise v.invalid("layers", f"layer {key} must have {doc['height']} rows")
                for r in arr:
                    if not isinstance(r, list) or len(r) != doc["width"]:
                        raise v.invalid("layers", f"layer {key} rows must have {doc['width']} cells")
                    for val in r:
                        if isinstance(val, bool) or not isinstance(val, int):
                            raise v.invalid("layers", "cell values must be integers")
                        if key == "collision":
                            if val not in (0, 1):
                                raise v.invalid("layers", "collision cells must be 0 or 1")
                        elif val < -1 or val >= ts_count:
                            raise v.invalid("layers", f"{key} cells must be -1 or a tileset index")
            layers = {k: cand[k] for k in ("ground", "decor", "overlay", "collision")}
            changed_layers = True
        if new_name is None and not changed_layers and new_prompt == doc["prompt"]:
            return doc
        meta = json.loads(row["meta_json"]) if row.get("meta_json") else {}
        if new_prompt is not None:
            meta["prompt"] = new_prompt
        preview_rel = row["preview_path"]
        tileset = self._map_tileset_internal(row)
        if changed_layers:
            walk = [[1 - int(c) for c in r] for r in layers["collision"]]
            import numpy as np

            wm = np.array(walk, dtype=bool)
            total, conn = mapgen._connected(wm) if wm.size else (0, True)
            meta["walkableCount"] = total
            meta["walkableConnected"] = bool(conn)
            preview_rel = self._write_map_preview(map_id, row["project_id"], layers, row["layout"], tileset)
        now = utcnow()
        self.db.execute(
            "UPDATE maps SET name=?, prompt=?, layers_json=?, meta_json=?, preview_path=?, updated_at=? WHERE id=?",
            (
                new_name or row["name"],
                new_prompt,
                json.dumps(layers),
                json.dumps(meta),
                preview_rel,
                now,
                map_id,
            ),
        )
        return self._map_doc(self._load_map_row(map_id))

    @staticmethod
    def _edit_intent(instruction: str) -> str:
        """Bounded keyword mapping from a natural-language edit request to a map operation."""
        text = (instruction or "").lower()
        if "clear a path" in text or "clear path" in text:
            return "path"
        groups: list[tuple[str, tuple[str, ...]]] = [
            ("path", ("path", "road", "trail", "bridge", "corridor", "walkway")),
            ("clear", ("clear", "empty", "plaza", "open", "remove", "flatten")),
            ("add_decor", ("tree", "trees", "forest", "plant", "bush", "flower", "decor", "props", "rock", "rocks", "grass")),
            ("block", ("water", "river", "pond", "lake", "lava", "wall", "block", "obstacle", "cliff", "pit", "chasm", "fence")),
        ]
        best: tuple[int, int, str] | None = None
        for intent, words in groups:
            for word in words:
                idx = text.find(word)
                if idx == -1:
                    continue
                key = (idx, -len(word))
                if best is None or key < (best[0], best[1]):
                    best = (key[0], key[1], intent)
        return best[2] if best is not None else "replan"

    def edit_map(self, map_id: str, payload: Any) -> dict[str, Any]:
        row = self._load_map_row(map_id)
        p = v.require_payload(payload or {})
        instruction = v.get_str(p, "instruction", max_len=500, required=False) or ""
        doc = self._map_doc(row)
        width, height = doc["width"], doc["height"]
        rx = v.get_int(p, "x", minimum=0, maximum=width - 1, required=False)
        ry = v.get_int(p, "y", minimum=0, maximum=height - 1, required=False)
        rw = v.get_int(p, "width", minimum=1, maximum=width, required=False)
        rh = v.get_int(p, "height", minimum=1, maximum=height, required=False)
        if rx is not None or ry is not None or rw is not None or rh is not None:
            rx = int(rx or 0)
            ry = int(ry or 0)
            rw = int(rw or (width - rx))
            rh = int(rh or (height - ry))
            if rx + rw > width or ry + rh > height:
                raise v.invalid("region", "region exceeds map bounds")
        else:
            # Deterministic default region from instruction: a central half-map block.
            rng = mapgen.random.Random(int(_stable_text_hash(instruction) & 0x7FFFFFFF))
            rw = max(1, min(width, max(2, width // 2)))
            rh = max(1, min(height, max(2, height // 2)))
            rx = rng.randint(0, max(0, width - rw)) if width > rw else 0
            ry = rng.randint(0, max(0, height - rh)) if height > rh else 0

        meta = json.loads(row["meta_json"]) if row.get("meta_json") else {}
        tileset = self._map_tileset_internal(row)
        ground_indices = [e["index"] for e in tileset["entries"] if e["kind"] == "ground"]
        feature_indices = [e["index"] for e in tileset["entries"] if e["kind"] != "ground"]
        if not ground_indices:
            raise APIError("VALIDATION_FAILED", "map tileset has no ground tiles")

        edit_count = int(meta.get("editCount") or 0) + 1
        edit_seed = (int(row["seed"]) + edit_count * 7919 + (_stable_text_hash(instruction) & 0xFFFF)) & 0x7FFFFFFF
        layers = json.loads(row["layers_json"])
        intent = self._edit_intent(instruction)
        if intent == "add_decor" and not feature_indices:
            intent = "replan"
        applied: dict[str, Any] = {}
        sub_method: str | None = None

        if intent == "clear":
            cleared_collision = cleared_decor = cleared_overlay = 0
            for yy in range(rh):
                for xx in range(rw):
                    ly, lx = ry + yy, rx + xx
                    if layers["collision"][ly][lx] != 0:
                        cleared_collision += 1
                    layers["collision"][ly][lx] = 0
                    if layers["decor"][ly][lx] != -1:
                        cleared_decor += 1
                        layers["decor"][ly][lx] = -1
                    if layers["overlay"][ly][lx] != -1:
                        cleared_overlay += 1
                        layers["overlay"][ly][lx] = -1
            applied = {
                "collisionCleared": cleared_collision,
                "decorCleared": cleared_decor,
                "overlayCleared": cleared_overlay,
            }
        elif intent == "path":
            horizontal = rw >= rh
            cleared_decor = cleared_overlay = 0
            path_cells = 0
            if horizontal:
                y = ry + rh // 2
                for x in range(rx, rx + rw):
                    layers["collision"][y][x] = 0
                    if layers["decor"][y][x] != -1:
                        cleared_decor += 1
                        layers["decor"][y][x] = -1
                    if layers["overlay"][y][x] != -1:
                        cleared_overlay += 1
                        layers["overlay"][y][x] = -1
                    path_cells += 1
            else:
                x = rx + rw // 2
                for y in range(ry, ry + rh):
                    layers["collision"][y][x] = 0
                    if layers["decor"][y][x] != -1:
                        cleared_decor += 1
                        layers["decor"][y][x] = -1
                    if layers["overlay"][y][x] != -1:
                        cleared_overlay += 1
                        layers["overlay"][y][x] = -1
                    path_cells += 1
            applied = {
                "pathCells": path_cells,
                "orientation": "horizontal" if horizontal else "vertical",
                "decorCleared": cleared_decor,
                "overlayCleared": cleared_overlay,
            }
        elif intent == "add_decor":
            candidates = [
                (yy, xx)
                for yy in range(rh)
                for xx in range(rw)
                if layers["collision"][ry + yy][rx + xx] == 0
            ]
            candidates.sort(key=lambda yx: mapgen._stable_cell_hash(edit_seed, rx + yx[1], ry + yx[0], 313))
            max_add = max(1, (rw * rh) // 6)
            added = 0
            for yy, xx in candidates:
                if added >= max_add:
                    break
                ly, lx = ry + yy, rx + xx
                if layers["decor"][ly][lx] != -1:
                    continue
                adjacent = False
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = ly + dy, lx + dx
                    if 0 <= ny < height and 0 <= nx < width and layers["decor"][ny][nx] != -1:
                        adjacent = True
                        break
                if adjacent:
                    continue
                idx = feature_indices[mapgen._stable_cell_hash(edit_seed, lx, ly, 331) % len(feature_indices)]
                layers["decor"][ly][lx] = int(idx)
                added += 1
            applied = {
                "featuresAdded": added,
                "featureTiles": len(feature_indices),
                "candidateCells": len(candidates),
            }
        elif intent == "block":
            blocked = cleared_decor = cleared_overlay = 0
            for yy in range(rh):
                for xx in range(rw):
                    ly, lx = ry + yy, rx + xx
                    if layers["collision"][ly][lx] == 0:
                        blocked += 1
                    layers["collision"][ly][lx] = 1
                    if layers["decor"][ly][lx] != -1:
                        cleared_decor += 1
                        layers["decor"][ly][lx] = -1
                    if layers["overlay"][ly][lx] != -1:
                        cleared_overlay += 1
                        layers["overlay"][ly][lx] = -1
            applied = {
                "blockedCells": blocked,
                "decorCleared": cleared_decor,
                "overlayCleared": cleared_overlay,
            }
        else:  # replan: deterministic region re-composition
            intent = "replan"
            sub = mapgen.compose_map(
                width=rw,
                height=rh,
                layout=row["layout"],
                seed=edit_seed,
                ground_indices=ground_indices,
                feature_indices=feature_indices,
                method=mapgen.method_for_layout(row["layout"]),
            )
            sub_method = sub["meta"]["method"]
            for layer_name in ("ground", "decor", "overlay", "collision"):
                src = sub["layers"][layer_name]
                for yy in range(rh):
                    dst_row = layers[layer_name][ry + yy]
                    src_row = src[yy]
                    for xx in range(rw):
                        dst_row[rx + xx] = src_row[xx]
            # Keep the re-planned region border walkable so it connects to the surrounding map.
            for yy in range(rh):
                for xx in range(rw):
                    if yy in (0, rh - 1) or xx in (0, rw - 1):
                        lx, ly = rx + xx, ry + yy
                        if (rw == width and rh == height) or (
                            (lx > 0 and layers["collision"][ly][lx - 1] == 0)
                            or (lx < width - 1 and layers["collision"][ly][lx + 1] == 0)
                            or (ly > 0 and layers["collision"][ly - 1][lx] == 0)
                            or (ly < height - 1 and layers["collision"][ly + 1][lx] == 0)
                        ):
                            layers["collision"][ly][lx] = 0
            applied = {
                "rooms": sub["meta"].get("roomCount"),
                "features": sub["meta"].get("featureCount"),
            }
        # Guarantee connected walkability: keep only the largest walkable component.
        import numpy as np

        walk = np.array([[c == 0 for c in r] for r in layers["collision"]], dtype=bool)
        if walk.any():
            comp = mapgen._largest_component(walk)
            removed = walk & ~comp
            if removed.any():
                for yy, xx in zip(*np.nonzero(removed)):
                    layers["collision"][int(yy)][int(xx)] = 1
            meta["walkableCount"] = int(comp.sum())
            meta["walkableConnected"] = True
        else:
            meta["walkableCount"] = 0
            meta["walkableConnected"] = True
        meta["editCount"] = edit_count
        meta["lastEdit"] = {
            "instruction": instruction,
            "intent": intent,
            "region": {"x": rx, "y": ry, "width": rw, "height": rh},
            "seed": edit_seed,
            "method": sub_method or f"semantic:{intent}",
            "applied": applied,
        }
        preview_rel = self._write_map_preview(map_id, row["project_id"], layers, row["layout"], tileset)
        now = utcnow()
        self.db.execute(
            "UPDATE maps SET layers_json=?, meta_json=?, preview_path=?, updated_at=? WHERE id=?",
            (json.dumps(layers), json.dumps(meta), preview_rel, now, map_id),
        )
        return self._map_doc(self._load_map_row(map_id))

    def delete_map(self, map_id: str) -> dict[str, Any]:
        row = self._load_map_row(map_id)
        self.db.execute("DELETE FROM maps WHERE id=?", (map_id,))
        map_dir = self.store.maps_dir(row["project_id"], map_id)
        if map_dir.exists():
            shutil.rmtree(map_dir, ignore_errors=True)
        return {"deleted": True, "mapId": map_id}

    def export_map(self, map_id: str, format: str) -> dict[str, Any]:
        fmt = (format or "json").lower()
        if fmt not in ("json", "tmx", "godot"):
            raise v.invalid("format", "must be one of: json, tmx, godot")
        row = self._load_map_row(map_id)
        doc = self._map_doc(row)
        tileset = self._map_tileset_internal(row)
        out_dir = self.store.maps_dir(row["project_id"], map_id) / "exports" / fmt
        out_dir.mkdir(parents=True, exist_ok=True)
        files: list[Path] = []
        info: dict[str, Any] = {}
        if fmt == "json":
            export_doc = self._map_doc_for_export(doc)
            jpath = out_dir / "map.json"
            jpath.write_text(json.dumps(export_doc, indent=2), encoding="utf-8")
            files.append(jpath)
            if tileset.get("sheetPath"):
                sheet_src = self.store.abs(tileset["sheetPath"])
                if sheet_src.is_file():
                    dst = out_dir / "tileset.png"
                    shutil.copyfile(sheet_src, dst)
                    files.append(dst)
                ts_entries = [
                    {
                        "index": e["index"],
                        "tileId": e["tileId"],
                        "name": e["name"],
                        "kind": e["kind"],
                        "variant": e.get("variant", 0),
                        "transform": e.get("transform"),
                        "col": e["col"],
                        "row": e["row"],
                    }
                    for e in tileset["entries"]
                ]
                export_doc["tileset"]["entries"] = ts_entries
                jpath.write_text(json.dumps(export_doc, indent=2), encoding="utf-8")
        elif fmt == "tmx":
            ts = {**tileset, "sheet_image": Image.open(self.store.abs(tileset["sheetPath"])) if tileset.get("sheetPath") else None}
            res = mapgen.export_tmx(map_doc=doc, tileset=ts, out_dir=out_dir)
            files += [res["tmxPath"], res["sheetPath"]]
            info = {"layers": res["layers"], "collisionObjects": res["collisionObjects"]}
        else:
            ts = {**tileset, "sheet_image": Image.open(self.store.abs(tileset["sheetPath"])) if tileset.get("sheetPath") else None}
            res = mapgen.export_godot_tileset(map_doc=doc, tileset=ts, out_dir=out_dir)
            files += [res["tresPath"], res["sheetPath"], res["mapJsonPath"], res["readmePath"]]
            info = {"cols": res["cols"], "count": res["count"]}
        if row.get("preview_path"):
            prev_src = self.store.abs(row["preview_path"])
            if prev_src.is_file():
                dst = out_dir / "preview.png"
                shutil.copyfile(prev_src, dst)
                files.append(dst)
        for fpath in files:
            self.store.register_file(self.db, fpath)
        return {
            "mapId": map_id,
            "format": fmt,
            "directory": str(out_dir),
            "files": [
                {"name": p.name, "path": str(p), "url": self._url(self.store.rel(p))}
                for p in files
            ],
            "export": info,
            "createdAt": utcnow(),
        }
