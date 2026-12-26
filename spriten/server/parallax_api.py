"""Parallax backgrounds: AI-drawn layers, a preview, a Godot scene and a ZIP."""

from __future__ import annotations

import json
import uuid
import zipfile
from typing import Any

from PIL import Image

from ..engines.base import ImageEngine, ImageRequest
from ..pipeline import parallax as px
from ..pipeline.chroma import choose_key, key_prompt
from ..pipeline.prompt_compiler import compile_parallax_prompt
from . import validation as v
from .errors import APIError


class ParallaxMixin:
    def create_parallax(self, payload: Any) -> dict[str, Any]:
        p = v.require_payload(payload)
        project = self._require_project(v.get_str(p, "projectId", max_len=64, required=True))
        prompt = v.get_str(p, "prompt", max_len=500, required=True)
        layers = v.get_int(p, "layers", default=3, minimum=min(px.STACKS), maximum=max(px.STACKS))
        size = v.get_choice(p, "size", px.SIZES, default="480x270")
        width, height = (int(n) for n in size.split("x"))
        request_id = v.parse_request_id(p.get("requestId"))
        engine_name, _engine, fallback = self._resolve_engine(project, role="parallax")
        parallax_id = "plx_" + uuid.uuid4().hex[:12]
        return self._enqueue_asset_job(
            kind="parallax",
            id_field="parallaxId",
            asset_id=parallax_id,
            project_id=project["id"],
            prompt=prompt,
            params={
                "prompt": prompt,
                "layers": layers,
                "width": width,
                "height": height,
                "engine": engine_name,
                "engineFallback": fallback,
            },
            request_id=request_id,
            insert=lambda conn, gid, now: conn.execute(
                "INSERT INTO parallax (id, generation_id, project_id, prompt, width, height, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (parallax_id, gid, project["id"], prompt, width, height, now),
            ),
        )

    def _process_parallax_job(self, gid: str) -> None:
        self._run_asset_job(gid, self._make_parallax)

    def _make_parallax(
        self, gid: str, project: dict[str, Any], params: dict[str, Any], engine: ImageEngine
    ) -> None:
        parallax_id = params["assetId"]
        size = (int(params["width"]), int(params["height"]))
        palette = json.loads(project["palette_json"]) if project["palette_json"] else None
        style = self._style_prompt_block(project["id"])
        workdir = self.store.parallax_dir(project["id"], parallax_id)
        key = choose_key(palette, params["prompt"])
        roles = [px.ROLES[name] for name in px.STACKS[int(params["layers"])]]
        layers: list[dict[str, Any]] = []
        images: list[Image.Image] = []
        sky_raw = None
        for index, role in enumerate(roles):
            opaque = index == 0
            prompt = compile_parallax_prompt(
                params["prompt"],
                layer=role.prompt,
                background=None if opaque else key_prompt(key),
                art_style=project["art_style"],
                palette=palette,
                style_block=style,
            )
            # Engines that read references as guidance (not as a starting image) can
            # match the light and colors of the first layer.
            use_reference = sky_raw is not None and engine.capabilities.structure_guide
            for attempt in (1, 2):
                self.queue.set_progress(gid, f"drawing layer {index + 1}/{len(roles)} ({role.name})", 0.02 + 0.9 * index / len(roles))
                raw = self._draw(
                    gid,
                    project,
                    engine,
                    ImageRequest(
                        prompt=prompt,
                        out_dir=workdir / "raw",
                        filename=f"{role.name}-{attempt}.png",
                        reference_images=[sky_raw] if use_reference else [],
                        reference_notes=["COLOR and light reference only: the sky behind this layer. Do not draw it."]
                        if use_reference
                        else [],
                        seed=int(project["seed"]) + index * 10 + attempt,
                        width=1024,
                        height=576,
                        metadata={"parallaxLayer": role.name, "key": None if opaque else key},
                    ),
                    index + 1,
                    "parallax",
                )
                img, info = px.finish_layer(raw.path, size, key=None if opaque else key, palette=palette)
                if opaque or 0.03 <= info["coverage"] <= 0.97:
                    break
            else:
                raise APIError(
                    "INVALID_OUTPUT",
                    f"layer `{role.name}` has no usable transparent area",
                    hint={"action": "retry", "details": {"coverage": info["coverage"]}},
                    retryable=True,
                )
            if opaque:
                sky_raw = raw.path
            path = workdir / f"{index}-{role.name}.png"
            img.save(path, format="PNG")
            images.append(img)
            layers.append(
                {
                    "name": role.name,
                    "scroll": role.scroll,
                    "file": path.name,
                    "path": self.store.rel(path),
                    "rawPath": self.store.rel(raw.path),
                    "engine": raw.engine,
                    "model": raw.model,
                    **info,
                }
            )

        preview = Image.new("RGBA", size)
        for img in images:
            preview.alpha_composite(img)
        preview_path = workdir / "preview.png"
        preview.convert("RGB").save(preview_path, format="PNG")
        scene_path = workdir / "parallax.tscn"
        scene_path.write_text(
            px.godot_scene(layers, size[0], pixel_art=project["art_style"] == "pixel_art"), encoding="utf-8"
        )
        info_path = workdir / "parallax.json"
        self.store.write_json(
            info_path,
            {
                "prompt": params["prompt"],
                "width": size[0],
                "height": size[1],
                "repeatX": True,
                "layers": [{k: layer[k] for k in ("name", "file", "scroll")} for layer in layers],
            },
        )
        zip_path = workdir / "parallax.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for layer in layers:
                zf.write(self.store.abs(layer["path"]), f"godot/{layer['file']}")
            zf.write(scene_path, "godot/parallax.tscn")
            zf.write(info_path, "parallax.json")
            zf.write(preview_path, "preview.png")
        files = {"preview": preview_path, "zip": zip_path, "scene": scene_path, "info": info_path}
        for path in [*(self.store.abs(layer["path"]) for layer in layers), *files.values()]:
            self.store.register_file(self.db, path)
        meta = {"layers": layers, "files": {k: self.store.rel(p) for k, p in files.items()}}
        self.db.execute("UPDATE parallax SET meta_json=? WHERE id=?", (json.dumps(meta), parallax_id))

    def _parallax_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        meta = json.loads(row["meta_json"] or "{}")
        files = meta.get("files", {})
        return {
            "parallaxId": row["id"],
            "id": row["id"],
            "projectId": row["project_id"],
            "prompt": row["prompt"],
            "width": int(row["width"]),
            "height": int(row["height"]),
            **self._job_state(row["generation_id"]),
            "layers": [
                {
                    **{k: layer[k] for k in ("name", "scroll", "coverage", "seam", "palette", "matteMethod", "engine", "model")},
                    **self._file_ref(layer["path"]),
                    "rawPath": str(self.store.abs(layer["rawPath"])),
                }
                for layer in meta.get("layers", [])
            ],
            "preview": self._file_ref(files.get("preview")),
            "zip": self._file_ref(files.get("zip")),
            "godotScene": self._file_ref(files.get("scene")),
            "createdAt": row["created_at"],
        }

    def get_parallax(self, parallax_id: str) -> dict[str, Any]:
        row = self.db.query_one("SELECT * FROM parallax WHERE id=?", (parallax_id,))
        if row is None:
            raise APIError(
                "RESOURCE_NOT_FOUND", f"parallax not found: {parallax_id}", hint={"action": "list_parallax"}
            )
        return self._parallax_dict(row)

    def list_parallax(self, project_id: str | None = None) -> dict[str, Any]:
        if project_id:
            self._require_project(project_id)
        where, args = ("WHERE project_id=? ", (project_id,)) if project_id else ("", ())
        rows = self.db.query(f"SELECT * FROM parallax {where}ORDER BY created_at DESC, rowid DESC", args)
        return {"parallax": [self._parallax_dict(r) for r in rows], "count": len(rows)}
