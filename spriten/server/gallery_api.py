"""The gallery page's data, deleting assets and projects, and cancelling queued jobs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .errors import APIError

# Gallery type -> table. All tables have `id` and `project_id`.
TABLES = {
    "sprite": "sprites",
    "animation": "animations",
    "tiles": "tile_packs",
    "map": "maps",
    "effect": "vfx",
    "elements": "vfx_element_packs",
    "background": "parallax",
    "sound": "sounds",
    "music": "music",
}
# Assets made by exactly one job.
WITH_JOB = ("animation", "effect", "elements", "background", "sound", "music")


class GalleryMixin:
    # -- listing ---------------------------------------------------------
    def _link(self, ref: dict[str, Any] | None, label: str, **extra: Any) -> dict[str, Any] | None:
        """A file as the page uses it: with a relative URL, so any host name works."""
        if not ref or not ref.get("url"):
            return None
        return {"label": label, "url": ref["url"].removeprefix(self.base_url), "path": ref["path"], **extra}

    def _card(
        self,
        kind: str,
        row: dict[str, Any],
        title: str,
        details: list[str],
        *,
        images: list[dict[str, Any] | None] = (),
        audio: list[dict[str, Any] | None] = (),
        files: list[dict[str, Any] | None] = (),
        fps: int | None = None,
        cover: dict[str, Any] | None = None,
        prompt: str | None = None,
    ) -> dict[str, Any]:
        images = [i for i in images if i]
        if fps and images:  # frames: the middle one shows most
            cover = images[len(images) // 2]
        cover = cover or next((i for i in images if i.get("selected")), images[0] if images else None)
        return {
            "type": kind,
            "id": row["id"],
            "title": title,
            "prompt": prompt or title,
            "details": [d for d in details if d],
            "createdAt": row["created_at"],
            "cover": cover["url"] if cover else None,
            "fps": fps,
            "error": None,
            "images": images,
            "audio": [a for a in audio if a],
            "files": [f for f in files if f],
            "folder": str(self._asset_dir(kind, row)),
        }

    def _sprite_card(self, row: dict[str, Any]) -> dict[str, Any]:
        doc = self.get_sprite(row["id"])
        engines = dict.fromkeys(item["engine"] for item in doc["variants"])
        gen = self.db.query_one("SELECT params_json FROM generations WHERE id=?", (row["generation_id"],))
        # A pack holds different items; variants are alternatives, of which one is chosen.
        pack = bool(gen and json.loads(gen["params_json"]).get("packItems"))
        count = len(doc["variants"])
        return self._card(
            "sprite", row, doc["prompt"],
            [f"{doc['width']}×{doc['height']}", f"{count} items" if pack else f"{count} variants" if count > 1 else "", *engines],
            images=[
                self._link(item, f"Item {item['index']}")
                if pack
                else self._link(item, f"Variant {item['index']}", variantId=item["id"], selected=item["selected"])
                for item in doc["variants"]
            ],
            cover=self._link(doc["contactSheet"], "") if pack else None,
            files=[self._link(doc["contactSheet"], "Contact sheet")],
        )  # fmt: skip

    def _animation_card(self, row: dict[str, Any]) -> dict[str, Any]:
        doc = self.get_animation(row["id"])
        sprite = self.db.query_one("SELECT prompt FROM sprites WHERE id=?", (row["sprite_id"],)) or {"prompt": ""}
        name = (doc["type"] or "animation").replace("_", " ").capitalize()
        return self._card(
            "animation", row, f"{name}: {sprite['prompt']}",
            [f"{doc['frameCount']} frames", f"{doc['fps']} fps", (doc["direction"] or "").replace("_", " ")],
            images=[self._link(f, f"Frame {f['index']}") for f in doc["frames"]],
            files=[self._link(doc["sheet"], "Sheet"), self._link(doc["atlas"], "Atlas"), self._link(doc["gif"], "GIF")],
            fps=doc["fps"],
        )  # fmt: skip

    def _tiles_card(self, row: dict[str, Any]) -> dict[str, Any]:
        tiles = self.db.query("SELECT * FROM tiles WHERE pack_id=? ORDER BY created_at, rowid", (row["id"],))
        return self._card(
            "tiles", row, row["name"], [f"{len(tiles)} tile{'s' * (len(tiles) != 1)}"],
            images=[self._link(self._file_ref(t["image_path"]), t["name"]) for t in tiles],
        )  # fmt: skip

    def _map_card(self, row: dict[str, Any]) -> dict[str, Any]:
        return self._card(
            "map", row, row["name"], [f"{row['width']}×{row['height']}", row["layout"].replace("_", " ")],
            images=[self._link(self._file_ref(row["preview_path"]), "Map")],
            prompt=row["prompt"],
        )  # fmt: skip

    def _effect_card(self, row: dict[str, Any]) -> dict[str, Any]:
        doc = self._vfx_dict(row)
        return self._card(
            "effect", row, doc["description"] or row["preset"].replace("_", " ").capitalize(),
            [f"{doc['frameCount']} frames", f"{doc['fps']} fps", f"{doc['size']} px"],
            images=[self._link(f, f"Frame {i}") for i, f in enumerate(doc["frames"], 1)],
            files=[self._link(doc["sheet"], "Sheet"), self._link(doc["webm"], "WebM"), self._link(doc["zip"], "ZIP (Godot)")],
            fps=doc["fps"],
        )  # fmt: skip

    def _elements_card(self, row: dict[str, Any]) -> dict[str, Any]:
        doc = self._element_pack_dict(row)
        return self._card(
            "elements", row, doc["name"], [f"{len(doc['elements'])} elements", f"{doc['size']} px"],
            images=[self._link(e, e["element"].capitalize()) for e in doc["elements"]],
            cover=self._link(doc["contactSheet"], ""),
        )  # fmt: skip

    def _background_card(self, row: dict[str, Any]) -> dict[str, Any]:
        doc = self._parallax_dict(row)
        preview = self._link(doc["preview"], "Preview")
        return self._card(
            "background", row, doc["prompt"], [f"{doc['width']}×{doc['height']}", f"{len(doc['layers'])} layers"],
            images=[preview, *(self._link(x, x["name"].capitalize()) for x in doc["layers"])],
            files=[self._link(doc["zip"], "ZIP (Godot)")],
            cover=preview,
        )  # fmt: skip

    def _sound_card(self, row: dict[str, Any]) -> dict[str, Any]:
        doc = self._sound_dict(row)
        many = len(doc["variations"]) > 1
        return self._card(
            "sound", row, doc["prompt"],
            ["looping" if doc["loop"] else "", *dict.fromkeys(take["engine"] for take in doc["variations"])],
            audio=[
                self._link(
                    take["formats"]["wav"], f"Take {take['index']}" if many else "Sound",
                    seconds=take["durationSeconds"], loop=doc["loop"],
                    files=[self._link(ref, fmt.upper()) for fmt, ref in take["formats"].items()],
                )
                for take in doc["variations"]
            ],
        )  # fmt: skip

    def _music_card(self, row: dict[str, Any]) -> dict[str, Any]:
        doc = self.get_music(row["id"])
        wav = doc["formats"].get("wav")
        return self._card(
            "music", row, doc["prompt"],
            ["looping" if doc["loop"] else "", f"{doc['bpm']:g} BPM", doc["key"] or "", doc["engine"]],
            audio=[
                self._link(
                    wav, "Track", seconds=doc["durationSeconds"], loop=doc["loop"],
                    files=[self._link(ref, fmt.upper()) for fmt, ref in doc["formats"].items()],
                )
            ],
        )  # fmt: skip

    def get_gallery(self, project_id: str) -> dict[str, Any]:
        project = self._project_dict(self._require_project(project_id))
        cards: list[dict[str, Any]] = []
        by_job: dict[str, dict[str, Any]] = {}
        for kind, table in TABLES.items():
            for row in self.db.query(f"SELECT * FROM {table} WHERE project_id=?", (project_id,)):
                try:
                    card = getattr(self, f"_{kind}_card")(row)
                    if kind in WITH_JOB and not (card["images"] or card["audio"]):
                        continue  # nothing made: only its job is shown
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    # One damaged entry must not hide the rest, and can still be deleted.
                    card = self._card(kind, row, "Unreadable entry", [type(exc).__name__])
                cards.append(card)
                if row.get("generation_id"):
                    by_job[row["generation_id"]] = card
        cards.sort(key=lambda c: c["createdAt"], reverse=True)

        jobs = []
        for row in self.db.query(
            "SELECT g.id, g.kind, g.prompt, g.sprite_id, g.created_at, j.status, j.stage, j.progress, j.error_message "
            "FROM generations g JOIN jobs j ON j.generation_id=g.id "
            "WHERE g.project_id=? AND j.status != 'succeeded' ORDER BY j.id",
            (project_id,),
        ):
            if row["status"] == "failed" and row["id"] in by_job:
                # Partly finished: dismissing the job would delete what was made.
                by_job[row["id"]]["error"] = row["error_message"]
                continue
            jobs.append(
                {
                    "generationId": row["id"],
                    "kind": row["kind"].replace("_", " "),
                    "prompt": row["prompt"],
                    "status": row["status"],
                    "stage": row["stage"],
                    "progress": round(float(row["progress"]), 3),
                    "error": row["error_message"],
                    "createdAt": row["created_at"],
                }
            )
        style = self.get_project_style(project_id)
        return {
            "project": project,
            "style": {
                "palette": style["palette"] or project["palette"] or [],
                "images": [
                    link
                    for link in (
                        self._link(style["reference"], "Style board"),
                        *(self._link(m, (m["name"] or "").capitalize()) for m in style["materials"]),
                    )
                    if link
                ],
            },
            "items": cards,
            "jobs": jobs,
        }

    # -- deleting --------------------------------------------------------
    def _asset_dir(self, kind: str, row: dict[str, Any]) -> Path:
        """The folder that holds this asset and nothing else."""
        project_id, store = row["project_id"], self.store
        if kind == "music":
            return store.music_dir(row["id"])
        make = {
            "sprite": store.sprite_dir,
            "animation": store.animation_dir,
            "tiles": store.tiles_dir,
            "map": store.maps_dir,
            "effect": store.vfx_dir,
            "elements": store.vfx_dir,
            "background": store.parallax_dir,
            "sound": store.sound_dir,
        }[kind]
        return make(project_id, row["id"])

    def _forget_files(self, conn: Any, prefixes: list[str]) -> None:
        for prefix in prefixes:
            conn.execute("DELETE FROM files WHERE substr(rel_path, 1, ?)=?", (len(prefix), prefix))

    def _refuse_if_running(self, conn: Any, generation_ids: list[str]) -> None:
        marks = ",".join("?" * len(generation_ids))
        if conn.execute(
            f"SELECT 1 FROM jobs WHERE status='running' AND generation_id IN ({marks})", generation_ids
        ).fetchone():
            raise APIError("JOB_IN_PROGRESS", "still being made; wait until it is finished", hint={"action": "wait"})

    def delete_asset(self, kind: str, asset_id: str) -> dict[str, Any]:
        """Delete one asset with its files. Animations go with their sprite."""
        if kind not in TABLES:
            raise APIError("RESOURCE_NOT_FOUND", f"unknown asset type: {kind}")
        with self.db.transaction() as conn:  # holds the write lock, so no job can start on it
            found = conn.execute(f"SELECT * FROM {TABLES[kind]} WHERE id=?", (asset_id,)).fetchone()
            if found is None:
                raise APIError("RESOURCE_NOT_FOUND", f"{kind} not found: {asset_id}")
            row = dict(found)
            folders = [self._asset_dir(kind, row)]
            generations = [row["generation_id"]] if row.get("generation_id") else []
            if kind == "sprite":
                for anim in conn.execute("SELECT * FROM animations WHERE sprite_id=?", (asset_id,)).fetchall():
                    folders.append(self._asset_dir("animation", dict(anim)))
                    generations.append(anim["generation_id"])
            if kind == "tiles":
                used = conn.execute(
                    "SELECT name FROM maps WHERE pack_id=? OR instr(tileset_json, ?) > 0",
                    (asset_id, f"/{asset_id}/"),
                ).fetchall()
                if used:
                    names = ", ".join(f"“{m['name']}”" for m in used[:3])
                    raise APIError(
                        "ASSET_IN_USE", f"these tiles are used by {len(used)} map(s): {names}; delete the maps first"
                    )
            self._refuse_if_running(conn, generations)
            conn.execute(f"DELETE FROM {TABLES[kind]} WHERE id=?", (asset_id,))
            conn.executemany("DELETE FROM generations WHERE id=?", [(g,) for g in generations])
            prefixes = [f"{self.store.rel(folder)}/" for folder in folders]
            exports = None
            if kind == "sprite":
                exports = self.store.exports_dir(row["project_id"])
                prefixes.append(f"{self.store.rel(exports)}/character-{asset_id}-")
            self._forget_files(conn, prefixes)
        for package in exports.glob(f"character-{asset_id}-*.zip") if exports else ():
            package.unlink(missing_ok=True)
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)
        self._audit("asset_deleted", row["project_id"], None, {"type": kind, "id": asset_id})
        return {"deleted": True, "type": kind, "id": asset_id}

    def delete_project(self, project_id: str) -> dict[str, Any]:
        """Delete a project and everything in it. Usage and the audit log are kept."""
        with self.db.transaction() as conn:
            if conn.execute("SELECT 1 FROM projects WHERE id=?", (project_id,)).fetchone() is None:
                raise APIError("RESOURCE_NOT_FOUND", f"project not found: {project_id}")
            self._refuse_if_running(
                conn, [r["id"] for r in conn.execute("SELECT id FROM generations WHERE project_id=?", (project_id,))]
            )
            if conn.execute(
                "SELECT 1 FROM style_preview_batches WHERE project_id=? AND status IN ('queued','running')", (project_id,)
            ).fetchone():
                raise APIError("JOB_IN_PROGRESS", "style boards are still being made", hint={"action": "wait"})
            folders = [self.store.project_dir(project_id)]
            folders += [self.store.music_dir(r["id"]) for r in conn.execute("SELECT id FROM music WHERE project_id=?", (project_id,))]
            # These two have no foreign key to the project.
            conn.execute("DELETE FROM vfx WHERE project_id=?", (project_id,))
            conn.execute("DELETE FROM music WHERE project_id=?", (project_id,))
            conn.execute("DELETE FROM projects WHERE id=?", (project_id,))
            self._forget_files(conn, [f"{self.store.rel(folder)}/" for folder in folders])
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)
        self._audit("project_deleted", project_id, None, {})
        return {"deleted": True, "projectId": project_id}

    # -- jobs ------------------------------------------------------------
    def cancel_job(self, generation_id: str) -> dict[str, Any]:
        """Cancel a job that has not started. A running one is already at the engine."""
        with self.db.transaction() as conn:
            row = conn.execute("SELECT status FROM jobs WHERE generation_id=?", (generation_id,)).fetchone()
            if row is None:
                raise APIError("RESOURCE_NOT_FOUND", f"generation not found: {generation_id}")
            if row["status"] == "running":
                raise APIError("JOB_IN_PROGRESS", "already started; it cannot be stopped", hint={"action": "wait"})
            if row["status"] == "queued":
                conn.execute(
                    "UPDATE jobs SET status='cancelled', stage='cancelled', finished_at=strftime('%Y-%m-%dT%H:%M:%SZ','now') "
                    "WHERE generation_id=?",
                    (generation_id,),
                )
        return {"generationId": generation_id, "status": "cancelled" if row["status"] == "queued" else row["status"]}

    def dismiss_job(self, generation_id: str) -> dict[str, Any]:
        """Remove a failed or cancelled job, with anything it left behind."""
        row = self.db.query_one(
            "SELECT g.sprite_id, j.status FROM generations g JOIN jobs j ON j.generation_id=g.id WHERE g.id=?",
            (generation_id,),
        )
        if row is None:
            raise APIError("RESOURCE_NOT_FOUND", f"generation not found: {generation_id}")
        if row["status"] not in ("failed", "cancelled"):
            raise APIError("JOB_IN_PROGRESS", f"the job is {row['status']}", hint={"action": "wait"})
        if row["sprite_id"] and self.db.query_one("SELECT 1 AS x FROM sprites WHERE id=?", (row["sprite_id"],)):
            self.delete_asset("sprite", row["sprite_id"])
        for kind in WITH_JOB:
            asset = self.db.query_one(f"SELECT id FROM {TABLES[kind]} WHERE generation_id=?", (generation_id,))
            if asset:
                self.delete_asset(kind, asset["id"])
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM generations WHERE id=?", (generation_id,))
        return {"deleted": True, "generationId": generation_id}
