"""Project asset store under <data_dir>/projects with content-addressed file index."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .db import Database, utcnow


class Store:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.projects_dir = self.root / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)

    def project_dir(self, project_id: str) -> Path:
        return self.projects_dir / project_id

    def sprite_dir(self, project_id: str, sprite_id: str) -> Path:
        return self.project_dir(project_id) / "sprites" / sprite_id

    def style_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "style"

    def animation_dir(self, project_id: str, animation_id: str) -> Path:
        return self.project_dir(project_id) / "animations" / animation_id

    def exports_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "exports"

    def tiles_dir(self, project_id: str | None, pack_id: str) -> Path:
        if project_id:
            return self.project_dir(project_id) / "tiles" / pack_id
        return self.root / "tiles" / pack_id

    def maps_dir(self, project_id: str, map_id: str) -> Path:
        return self.project_dir(project_id) / "maps" / map_id

    def vfx_dir(self, project_id: str | None, vfx_id: str) -> Path:
        if project_id:
            return self.project_dir(project_id) / "vfx" / vfx_id
        return self.root / "vfx" / vfx_id

    def parallax_dir(self, project_id: str, parallax_id: str) -> Path:
        return self.project_dir(project_id) / "parallax" / parallax_id

    def sound_dir(self, project_id: str, sound_id: str) -> Path:
        return self.project_dir(project_id) / "sounds" / sound_id

    def music_dir(self, music_id: str) -> Path:
        return self.root / "music" / music_id

    def rel(self, path: Path) -> str:
        return Path(path).resolve().relative_to(self.root).as_posix()

    def abs(self, rel_path: str) -> Path:
        return (self.root / rel_path).resolve()

    def write_json(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def read_json(self, path: Path, default: Any = None) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return default

    @staticmethod
    def sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with Path(path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def register_file(self, db: Database, path: Path, mime: str = "image/png") -> str:
        """Content-address a file (records rel path in `files`; no duplicate copy)."""
        p = Path(path).resolve()
        sha = self.sha256_file(p)
        rel = self.rel(p)
        size = p.stat().st_size
        with db.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO files (sha256, rel_path, size, mime, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (sha, rel, size, mime, utcnow()),
            )
            conn.commit()
        return sha
