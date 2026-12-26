"""VFX rendering and packaging: frames, sheet, WebM alpha, ZIP and Godot billboard scene."""

from __future__ import annotations

import json
import shutil
import subprocess
import uuid
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image

from ..pipeline import vfx as vfx_pipe
from ..pipeline import vfx_elements as elements_pipe
from ..pipeline import vfx_sheet as sheet_pipe
from ..pipeline.exports.godot import spriteframes_tres
from . import validation as v
from .db import utcnow
from .errors import APIError


def _nearest_palette_color(hex_color: str, palette: list[str]) -> str:
    r, g, b = vfx_pipe._hex_rgb(hex_color)
    best = palette[0]
    best_d = None
    for cand in palette:
        cr, cg, cb = vfx_pipe._hex_rgb(cand)
        d = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
        if best_d is None or d < best_d:
            best_d = d
            best = cand
    return "#" + best.lstrip("#").upper()


class VfxMixin:
    # -- helpers ---------------------------------------------------------
    def _vfx_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        if row.get("meta_json"):
            try:
                meta = json.loads(row["meta_json"])
            except ValueError:
                meta = {}
        frames = []
        for f in json.loads(row["frames_json"] or "[]"):
            frames.append({"path": str(self.store.abs(f)), "url": self._url(f), "file": Path(f).name})
        sheet = self._file_ref(row["sheet_path"]) if row.get("sheet_path") else None
        webm = self._file_ref(row["webm_path"]) if row.get("webm_path") else None
        zpath = self._file_ref(row["zip_path"]) if row.get("zip_path") else None
        palette = json.loads(row["palette_json"]) if row.get("palette_json") else None
        godot = {}
        for key in ("effect_frames.tres", "effect_billboard.tscn", "effect_sheet.png"):
            rel = meta.get("godot", {}).get(key)
            if rel:
                godot[key] = {**self._file_ref(rel), "name": key}
        out = {
            "vfxId": row["id"],
            "id": row["id"],
            "projectId": row["project_id"],
            "elementPackId": row["element_pack_id"],
            **(self._job_state(row["generation_id"]) if row["generation_id"] else {"status": "succeeded"}),
            "preset": row["preset"],
            "family": meta.get("family"),
            "description": meta.get("description"),
            "size": int(row["size"]),
            "frameCount": int(row["frame_count"]),
            "fps": int(row["fps"]),
            "loop": bool(row["loop"]),
            "seed": int(row["seed"]),
            "colors": palette,
            "frames": frames,
            "sheet": {"path": sheet["path"], "url": sheet["url"], "width": int(row["size"]) * int(row["frame_count"]), "height": int(row["size"])} if sheet else None,
            "webm": {"path": webm["path"], "url": webm["url"], **meta.get("webmInfo", {})} if webm else None,
            "zip": {"path": zpath["path"], "url": zpath["url"]} if zpath else None,
            "godot": godot,
            "metrics": meta.get("metrics"),
            "meta": meta,
            "createdAt": row["created_at"],
        }
        return out

    def _ffprobe_video(self, path: Path) -> dict[str, Any]:
        try:
            proc = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,pix_fmt,width,height,nb_frames:stream_tags=alpha_mode",
                    "-of",
                    "json",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0:
                data = json.loads(proc.stdout or "{}")
                streams = data.get("streams") or []
                if streams:
                    st = streams[0]
                    tags = st.get("tags") or {}
                    alpha_mode = tags.get("alpha_mode") or tags.get("ALPHA_MODE") or st.get("alpha_mode")
                    alpha_str = str(alpha_mode or "")
                    pix = str(st.get("pix_fmt") or "")
                    return {
                        "codec": st.get("codec_name"),
                        "pixFmt": pix,
                        "requestedPixFmt": "yuva420p",
                        "alphaMode": int(alpha_str) if alpha_str in ("0", "1") else None,
                        "width": int(st.get("width") or 0),
                        "height": int(st.get("height") or 0),
                        "nbFrames": int(st.get("nb_frames") or 0) if str(st.get("nb_frames") or "").isdigit() else None,
                        "hasAlpha": pix.startswith("yuva") or pix in ("rgba", "bgra", "argb", "abgr") or alpha_str == "1",
                        "alphaEncoding": "libvpx-vp9 BlockAdditional alpha plane (webm alpha_mode=1)" if alpha_str == "1" else None,
                    }
        except Exception:
            pass
        return {"hasAlpha": False}

    # -- public operations ----------------------------------------------
    def list_vfx_presets(self) -> dict[str, Any]:
        presets = []
        for name, p in vfx_pipe.PRESETS.items():
            presets.append(
                {
                    "name": name,
                    "family": p["family"],
                    "loop": bool(p.get("loop", True)),
                    "description": p["desc"],
                    "colors": list(p.get("colors", [])),
                }
            )
        return {"presets": presets, "count": len(presets)}

    def get_vfx_capabilities(self) -> dict[str, Any]:
        return {
            "presets": len(vfx_pipe.PRESETS),
            "families": sorted(set(p["family"] for p in vfx_pipe.PRESETS.values())),
            "sizes": {"min": 32, "max": 256, "default": 128},
            "frames": {"min": 2, "max": 64, "default": 16},
            "fps": {"min": 4, "max": 60, "default": 16},
            "outputs": ["png_sequence", "sheet_png", "webm_vp9_alpha", "zip", "godot_billboard_scene"],
            "webm": {"codec": "vp9", "pixFmt": "yuva420p"},
            "loopSupported": True,
            "alphaSupported": True,
            "aiVfx": True,
            "aiFrameCounts": list(sheet_pipe.GRIDS),
            "elements": list(elements_pipe.ELEMENTS),
            "styleLock": "project palette tints preset colors when projectId is given",
            "engine": "create_vfx renders without a model; create_ai_vfx and create_vfx_elements use the project's image engine",
        }

    def create_vfx(self, payload: Any) -> dict[str, Any]:
        p = v.require_payload(payload)
        preset = v.get_choice(p, "preset", vfx_pipe.PRESET_NAMES, required=True)
        project_id = v.get_str(p, "projectId", max_len=64, required=False)
        pack_id = v.get_str(p, "elementPackId", max_len=64)
        elements: dict[str, Image.Image] = {}
        if pack_id:
            pack, elements = self._load_elements(pack_id)
            if project_id and project_id != pack["project_id"]:
                raise v.invalid("elementPackId", "belongs to another project")
            project_id = pack["project_id"]
        project = None
        if project_id:
            project = self._project_row(project_id)
            if project is None:
                raise APIError("RESOURCE_NOT_FOUND", f"project not found: {project_id}", hint={"action": "list_projects"})
        size = int(v.get_int(p, "size", default=128, minimum=32, maximum=256))
        frame_count = int(v.get_int(p, "frameCount", default=16, minimum=2, maximum=64))
        fps = int(v.get_int(p, "fps", default=16, minimum=4, maximum=60))
        loop = v.get_bool(p, "loop", default=bool(vfx_pipe.PRESETS[preset].get("loop", True)))
        seed = p.get("seed")
        if seed is None:
            seed = int(project["seed"]) if project else 0
        else:
            seed = int(v.get_int(p, "seed", default=0, minimum=0, maximum=2147483647))
        explicit_colors = v.parse_palette(p.get("colors"))
        colors = explicit_colors
        style_locked = False
        if not colors:
            colors = list(vfx_pipe.PRESETS[preset].get("colors", []))
            if project and project.get("palette_json"):
                try:
                    proj_pal = json.loads(project["palette_json"])
                except ValueError:
                    proj_pal = None
                if proj_pal:
                    mapped: list[str] = []
                    for c in colors:
                        mc = _nearest_palette_color(c, proj_pal)
                        if mc not in mapped:
                            mapped.append(mc)
                    colors = mapped
                    style_locked = True
        if not colors:
            colors = ["#FFFFFF", "#FFD25A", "#EF7D57"]

        if elements:
            project_palette = json.loads(project["palette_json"]) if project["palette_json"] else None
            rendered = elements_pipe.render_element_frames(
                preset,
                elements,
                size=size,
                frame_count=frame_count,
                loop=loop,
                seed=seed,
                palette=explicit_colors or project_palette,
                hard=project["art_style"] == "pixel_art",
            )
            colors = rendered["palette"]
            style_locked = project_palette is not None and not explicit_colors
            meta = {
                "preset": preset,
                "family": vfx_pipe.PRESETS[preset]["family"],
                "description": vfx_pipe.PRESETS[preset]["desc"],
                "seed": seed,
                "colors": colors,
                "elementPackId": pack_id,
                "elementsUsed": rendered["elementsUsed"],
                "engine": "element pack",
            }
        else:
            rendered = vfx_pipe.render_frames(
                preset,
                size=size,
                frame_count=frame_count,
                fps=fps,
                loop=loop,
                seed=seed,
                colors=colors,
            )
            meta = {**rendered["meta"], "engine": "procedural"}

        vfx_id = "vfx_" + uuid.uuid4().hex[:12]
        meta = self._package_vfx(
            vfx_id,
            project_id,
            title=preset,
            frames=rendered["frames"],
            fps=fps,
            loop=loop,
            meta={**meta, "styleLocked": style_locked},
        )
        self.db.execute(
            "INSERT INTO vfx (id, project_id, preset, size, frame_count, fps, loop, seed, "
            "element_pack_id, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (vfx_id, project_id, preset, size, frame_count, fps, 1 if loop else 0, seed, pack_id, utcnow()),
        )
        self._save_vfx(vfx_id, meta)
        return self.get_vfx(vfx_id)

    def _package_vfx(
        self,
        vfx_id: str,
        project_id: str | None,
        *,
        title: str,
        frames: list[Image.Image],
        fps: int,
        loop: bool,
        meta: dict[str, Any],
    ) -> dict[str, Any]:
        """Write every output file of an effect; returns `meta` plus the file paths."""
        size, frame_count = frames[0].width, len(frames)
        metrics = vfx_pipe.smoke_metrics(frames)
        workdir = self.store.vfx_dir(project_id, vfx_id)
        frames_dir = workdir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_rels: list[str] = []
        frame_paths: list[Path] = []
        for i, img in enumerate(frames, start=1):
            fp = frames_dir / f"frame-{i:03d}.png"
            img.save(fp, format="PNG")
            frame_paths.append(fp)
            frame_rels.append(self.store.rel(fp))

        # Horizontal sheet.
        sheet_path = workdir / "sheet.png"
        sheet = Image.new("RGBA", (size * frame_count, size), (0, 0, 0, 0))
        for i, img in enumerate(frames):
            sheet.alpha_composite(img, (i * size, 0))
        sheet.save(sheet_path, format="PNG")

        # WebM with VP9 alpha.
        webm_path = workdir / "preview.webm"
        ffmpeg_err = None
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-framerate",
                    str(fps),
                    "-i",
                    str(frames_dir / "frame-%03d.png"),
                    "-c:v",
                    "libvpx-vp9",
                    "-pix_fmt",
                    "yuva420p",
                    "-b:v",
                    "0",
                    "-crf",
                    "30",
                    "-auto-alt-ref",
                    "0",
                    str(webm_path),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0:
                ffmpeg_err = (proc.stderr or "")[-400:]
        except FileNotFoundError:
            ffmpeg_err = "ffmpeg not found"
        except subprocess.TimeoutExpired:
            ffmpeg_err = "ffmpeg timed out"
        webm_meta: dict[str, Any] = {
            "codec": "vp9",
            "requestedPixFmt": "yuva420p",
            "fps": fps,
            "frameCount": frame_count,
        }
        if webm_path.is_file() and ffmpeg_err is None:
            probed = self._ffprobe_video(webm_path)
            webm_meta.update(probed)
        else:
            webm_meta.update({"error": ffmpeg_err or "webm not created", "hasAlpha": False})
            webm_path = None  # type: ignore[assignment]

        # Godot billboard scene + SpriteFrames.
        godot_dir = workdir / "godot"
        godot_dir.mkdir(parents=True, exist_ok=True)
        gsheet = godot_dir / "effect_sheet.png"
        shutil.copyfile(sheet_path, gsheet)
        frames_rects = [{"x": i * size, "y": 0, "w": size, "h": size} for i in range(frame_count)]
        tres = spriteframes_tres(
            [{"name": "default", "sheetFile": "effect_sheet.png", "fps": fps, "loop": bool(loop), "frames": frames_rects}],
            res_root="godot",
        )
        # The exported SpriteFrames references res://godot/animations/<sheetFile>; rewrite to sibling sheet.
        tres = tres.replace('res://godot/animations/effect_sheet.png', 'res://godot/effect_sheet.png')
        tres_path = godot_dir / "effect_frames.tres"
        tres_path.write_text(tres, encoding="utf-8")
        tscn_path = godot_dir / "effect_billboard.tscn"
        tscn_path.write_text(
            '[gd_scene load_steps=2 format=3]\n\n'
            '[ext_resource type="SpriteFrames" path="res://godot/effect_frames.tres" id="1_frames"]\n\n'
            '[node name="EffectBillboard" type="AnimatedSprite3D"]\n'
            "billboard = 1\n"
            'sprite_frames = ExtResource("1_frames")\n'
            'animation = &"default"\n'
            'autoplay = "default"\n',
            encoding="utf-8",
        )

        # effect.json + README + ZIP (deterministic timestamps).
        effect_json_path = workdir / "effect.json"
        full_meta = {
            **meta,
            "vfxId": vfx_id,
            "projectId": project_id,
            "size": size,
            "frameCount": frame_count,
            "fps": fps,
            "loop": bool(loop),
            "frames": frame_rels,
            "sheet": self.store.rel(sheet_path),
            "webm": self.store.rel(webm_path) if webm_path else None,
            "webmInfo": webm_meta,
            "godot": {
                "effect_frames.tres": self.store.rel(tres_path),
                "effect_billboard.tscn": self.store.rel(tscn_path),
                "effect_sheet.png": self.store.rel(gsheet),
            },
            "metrics": metrics,
            "createdAt": utcnow(),
        }
        effect_json_path.write_text(json.dumps(full_meta, indent=2), encoding="utf-8")
        readme_path = workdir / "README.md"
        readme_path.write_text(
            f"# VFX: {title}\n\n"
            f"- `frames/frame-*.png` — {frame_count} transparent RGBA frames ({size}x{size}).\n"
            f"- `sheet.png` — horizontal strip of all frames.\n"
            f"- `preview.webm` — VP9 with alpha (yuva420p), {fps} fps, loop={loop}.\n"
            "- `godot/` — copy into your Godot project; `effect_billboard.tscn` is an AnimatedSprite3D with billboard enabled.\n"
            "- `effect.json` — preset, palette, loop and frame metadata.\n",
            encoding="utf-8",
        )
        zip_path = workdir / "effect.zip"
        # Full member list: json, readme, sheet, all frames, webm, godot dir.
        members: list[tuple[str, Path]] = [
            ("effect.json", effect_json_path),
            ("README.md", readme_path),
            ("sheet.png", sheet_path),
        ]
        members += [(f"frames/{p.name}", p) for p in frame_paths]
        if webm_path is not None:
            members.append(("preview.webm", webm_path))
        members += [
            ("godot/effect_sheet.png", gsheet),
            ("godot/effect_frames.tres", tres_path),
            ("godot/effect_billboard.tscn", tscn_path),
        ]
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arcname, path in members:
                info = zipfile.ZipInfo(arcname, date_time=(2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                zf.writestr(info, path.read_bytes())

        for pth in [*frame_paths, sheet_path, zip_path, effect_json_path, readme_path, gsheet, tres_path, tscn_path] + (
            [webm_path] if webm_path is not None else []
        ):
            self.store.register_file(self.db, pth)

        full_meta["zip"] = self.store.rel(zip_path)
        return full_meta

    def _save_vfx(self, vfx_id: str, meta: dict[str, Any]) -> None:
        """Attach the files written by `_package_vfx` to the effect's row."""
        self.db.execute(
            "UPDATE vfx SET palette_json=?, sheet_path=?, webm_path=?, zip_path=?, frames_json=?, "
            "meta_json=? WHERE id=?",
            (
                json.dumps(meta["colors"]),
                meta["sheet"],
                meta["webm"],
                meta["zip"],
                json.dumps(meta["frames"]),
                json.dumps(meta),
                vfx_id,
            ),
        )

    def get_vfx(self, vfx_id: str) -> dict[str, Any]:
        row = self.db.query_one("SELECT * FROM vfx WHERE id=?", (vfx_id,))
        if row is None:
            raise APIError("RESOURCE_NOT_FOUND", f"vfx not found: {vfx_id}", hint={"action": "list_vfx"})
        return self._vfx_dict(row)

    def list_vfx(self, project_id: str | None = None) -> dict[str, Any]:
        if project_id:
            if self._project_row(project_id) is None:
                raise APIError("RESOURCE_NOT_FOUND", f"project not found: {project_id}")
            rows = self.db.query(
                "SELECT * FROM vfx WHERE project_id=? ORDER BY created_at DESC, rowid DESC", (project_id,)
            )
        else:
            rows = self.db.query("SELECT * FROM vfx ORDER BY created_at DESC, rowid DESC")
        out = []
        for row in rows:
            meta = json.loads(row["meta_json"]) if row.get("meta_json") else {}
            sheet = self._file_ref(row["sheet_path"]) if row.get("sheet_path") else None
            webm = self._file_ref(row["webm_path"]) if row.get("webm_path") else None
            zip_ref = self._file_ref(row["zip_path"]) if row.get("zip_path") else None
            out.append(
                {
                    "vfxId": row["id"],
                    "id": row["id"],
                    "projectId": row["project_id"],
                    "elementPackId": row["element_pack_id"],
                    "status": self._job_state(row["generation_id"])["status"] if row["generation_id"] else "succeeded",
                    "preset": row["preset"],
                    "family": meta.get("family"),
                    "description": meta.get("description"),
                    "size": int(row["size"]),
                    "frameCount": int(row["frame_count"]),
                    "fps": int(row["fps"]),
                    "loop": bool(row["loop"]),
                    "seed": int(row["seed"]),
                    "sheet": {"path": sheet["path"], "url": sheet["url"]} if sheet else None,
                    "webm": {"path": webm["path"], "url": webm["url"]} if webm else None,
                    "zip": {"path": zip_ref["path"], "url": zip_ref["url"]} if zip_ref else None,
                    "createdAt": row["created_at"],
                }
            )
        return {"vfx": out, "count": len(out)}
