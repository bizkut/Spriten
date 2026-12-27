"""FastAPI daemon exposing /v1/* and /files/*."""

from __future__ import annotations

import ipaddress
import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import __version__
from ..config import Config, load_config
from ..engines.base import ImageEngine
from .db import Database
from .errors import APIError
from .service import Service
from .store import Store

WEB = Path(__file__).with_name("web")


def _own_page(origin: str, host_header: str, allowed: tuple[str, ...]) -> bool:
    """Whether a browser request comes from a page this server served.

    The origin must be the address the request went to, and a name must be known: a
    foreign name can be made to point to this computer (DNS rebinding).
    """
    try:
        parts = urlsplit(origin)
        name = (parts.hostname or "").lower()
    except ValueError:
        return False
    if not name or parts.netloc.lower() != host_header.lower():
        return False
    if name == "localhost" or name in allowed:
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


def create_app(
    config: Config | None = None,
    engines: dict[str, ImageEngine] | None = None,
) -> FastAPI:
    cfg = config or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg.ensure_dirs()
        db = Database(cfg.data_dir / "spriten.db")
        db.init()
        store = Store(cfg.data_dir)
        svc = Service(cfg, db, store, engines=engines)
        svc.start()
        app.state.service = svc
        app.state.config = cfg
        try:
            yield
        finally:
            svc.stop()

    app = FastAPI(title="Spriten", version=__version__, lifespan=lifespan)

    @app.exception_handler(APIError)
    async def _api_error(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_body())

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        err = APIError(
            "VALIDATION_FAILED",
            "invalid request payload",
            hint={
                "action": "fix",
                "details": {
                    "errors": [
                        {"loc": list(e.get("loc", [])), "msg": e.get("msg", "")}
                        for e in exc.errors()[:5]
                    ]
                },
            },
        )
        return JSONResponse(status_code=400, content=err.to_body())

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "RESOURCE_NOT_FOUND" if exc.status_code == 404 else "INTERNAL_ERROR"
        err = APIError(code, str(exc.detail), status_code=exc.status_code)
        return JSONResponse(status_code=exc.status_code, content=err.to_body())

    @app.exception_handler(Exception)
    async def _unhandled(_request: Request, exc: Exception) -> JSONResponse:
        err = APIError(
            "INTERNAL_ERROR",
            f"unhandled error: {type(exc).__name__}: {exc}",
            status_code=500,
        )
        return JSONResponse(status_code=500, content=err.to_body())

    @app.middleware("http")
    async def _no_foreign_pages(request: Request, call_next: Any) -> Any:
        """The server has no login, so other websites must not be able to use it."""
        origin = request.headers.get("origin")
        if (
            origin is not None
            and request.method not in ("GET", "HEAD", "OPTIONS")
            and not _own_page(origin, request.headers.get("host", ""), cfg.server.allowed_hosts)
        ):
            err = APIError(
                "ORIGIN_REFUSED",
                "requests from other websites are refused",
                hint="Open Spriten at localhost, or add its host name to allowed_hosts under [server].",
            )
            return JSONResponse(status_code=err.status_code, content=err.to_body())
        return await call_next(request)

    def svc(request: Request) -> Service:
        return request.app.state.service

    # -- gallery ---------------------------------------------------------
    @app.get("/", include_in_schema=False)
    @app.get("/gallery.{ext}", include_in_schema=False)
    def gallery_page(ext: Literal["html", "js", "css", "svg"] = "html") -> FileResponse:
        return FileResponse(
            WEB / f"gallery.{ext}",
            headers={
                "cache-control": "no-cache",
                "content-security-policy": "default-src 'self'; frame-ancestors 'none'",
                "x-content-type-options": "nosniff",
            },
        )

    @app.get("/v1/projects/{project_id}/gallery")
    def get_gallery(request: Request, project_id: str) -> dict[str, Any]:
        return svc(request).get_gallery(project_id)

    @app.delete("/v1/assets/{kind}/{asset_id}")
    def delete_asset(request: Request, kind: str, asset_id: str) -> dict[str, Any]:
        return svc(request).delete_asset(kind, asset_id)

    @app.delete("/v1/projects/{project_id}")
    def delete_project(request: Request, project_id: str) -> dict[str, Any]:
        return svc(request).delete_project(project_id)

    @app.post("/v1/generations/{generation_id}/cancel")
    def cancel_job(request: Request, generation_id: str) -> dict[str, Any]:
        return svc(request).cancel_job(generation_id)

    @app.delete("/v1/generations/{generation_id}")
    def dismiss_job(request: Request, generation_id: str) -> dict[str, Any]:
        return svc(request).dismiss_job(generation_id)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "service": "spriten", "version": __version__}

    @app.get("/v1/status")
    def status(request: Request) -> dict[str, Any]:
        return svc(request).get_status()

    @app.get("/v1/credits")
    def credits(request: Request) -> dict[str, Any]:
        return svc(request).get_status()

    @app.get("/v1/engines")
    def engines_endpoint(request: Request) -> dict[str, Any]:
        return svc(request).list_engines()

    @app.get("/v1/usage")
    def usage(request: Request, since: str | None = None) -> dict[str, Any]:
        return svc(request).get_usage(since)

    @app.post("/v1/projects", status_code=201)
    def create_project(request: Request, payload: Any = Body(...)) -> dict[str, Any]:
        return svc(request).create_project(payload)

    @app.get("/v1/projects")
    def list_projects(request: Request) -> dict[str, Any]:
        return svc(request).list_projects()

    @app.get("/v1/projects/{project_id}")
    def get_project(request: Request, project_id: str) -> dict[str, Any]:
        return svc(request).get_project(project_id)

    @app.post("/v1/generations", status_code=202)
    def create_generation(request: Request, payload: Any = Body(...)) -> JSONResponse:
        result = svc(request).generate_sprite(payload)
        code = 200 if result.get("idempotentReplay") else 202
        return JSONResponse(status_code=code, content=result)

    @app.get("/v1/generations")
    def list_generations(request: Request, projectId: str | None = None) -> dict[str, Any]:
        return svc(request).list_generations(projectId)

    @app.get("/v1/generations/{generation_id}")
    def get_generation(request: Request, generation_id: str) -> dict[str, Any]:
        return svc(request).get_generation(generation_id)

    @app.post("/v1/generations/select")
    def select_variant(request: Request, payload: Any = Body(...)) -> dict[str, Any]:
        return svc(request).select_sprite_variant(payload)

    @app.get("/v1/sprites")
    def list_sprites(request: Request, projectId: str | None = None) -> dict[str, Any]:
        return svc(request).list_sprites(projectId)

    @app.get("/v1/sprites/{sprite_id}")
    def get_sprite(request: Request, sprite_id: str) -> dict[str, Any]:
        return svc(request).get_sprite(sprite_id)

    # -- style previews / project style (Phase 2) ----------------------
    @app.post("/v1/projects/{project_id}/style/previews", status_code=202)
    def preview_project_style(
        request: Request, project_id: str, payload: Any = Body(...)
    ) -> dict[str, Any]:
        return svc(request).preview_project_style(project_id, payload)

    @app.get("/v1/projects/{project_id}/style/previews")
    def get_project_style_previews(
        request: Request, project_id: str, batchId: str | None = None
    ) -> dict[str, Any]:
        return svc(request).get_project_style_previews(project_id, batchId)

    @app.post("/v1/projects/{project_id}/style")
    def set_project_style(
        request: Request, project_id: str, payload: Any = Body(...)
    ) -> dict[str, Any]:
        return svc(request).set_project_style(project_id, payload)

    @app.get("/v1/projects/{project_id}/style")
    def get_project_style(request: Request, project_id: str) -> dict[str, Any]:
        return svc(request).get_project_style(project_id)

    # -- animations (Phase 2) -------------------------------------------
    @app.post("/v1/sprites/{sprite_id}/animations", status_code=202)
    def create_animation(
        request: Request, sprite_id: str, payload: Any = Body(...)
    ) -> dict[str, Any]:
        return svc(request).generate_animation(sprite_id, payload)

    @app.get("/v1/sprites/{sprite_id}/animations")
    def list_sprite_animations(request: Request, sprite_id: str) -> dict[str, Any]:
        return svc(request).list_sprite_animations(sprite_id)

    @app.get("/v1/animations/{animation_id}")
    def get_animation(request: Request, animation_id: str) -> dict[str, Any]:
        return svc(request).get_animation(animation_id)

    @app.post("/v1/animations/{animation_id}/process")
    def process_animation(
        request: Request, animation_id: str, payload: Any = Body(...)
    ) -> dict[str, Any]:
        return svc(request).process_animation(animation_id, payload)

    # -- exports (Phase 2) ----------------------------------------------
    @app.post("/v1/sprites/{sprite_id}/package")
    def export_character_package(
        request: Request, sprite_id: str, payload: Any = Body(...)
    ) -> dict[str, Any]:
        return svc(request).export_character_package(sprite_id, payload)

    # -- local MLX models, bench, audit (Phase 4) ------------------------
    @app.get("/v1/models")
    def list_models(request: Request) -> dict[str, Any]:
        return svc(request).list_models()

    @app.post("/v1/models/pull")
    def pull_model(request: Request, payload: Any = Body(default={})) -> dict[str, Any]:
        return svc(request).pull_model(payload)

    @app.post("/v1/bench")
    def bench_local(request: Request, payload: Any = Body(default={})) -> dict[str, Any]:
        return svc(request).bench(payload)

    @app.get("/v1/audit")
    def get_audit_log(
        request: Request,
        projectId: str | None = None,
        since: str | None = None,
        kind: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        return svc(request).get_audit_log(projectId, since, kind, limit)

    # -- tiles (Phase 3) -------------------------------------------------
    @app.post("/v1/tile-packs/generate")
    def generate_tile(request: Request, payload: Any = Body(...)) -> dict[str, Any]:
        return svc(request).generate_tile(payload)

    @app.get("/v1/tile-packs")
    def list_tile_packs(request: Request, projectId: str | None = None) -> dict[str, Any]:
        return svc(request).list_tile_packs(projectId)

    # -- maps (Phase 3) --------------------------------------------------
    @app.post("/v1/maps", status_code=201)
    def create_map(request: Request, payload: Any = Body(...)) -> dict[str, Any]:
        return svc(request).create_map(payload)

    @app.get("/v1/maps")
    def list_maps(request: Request, projectId: str | None = None) -> dict[str, Any]:
        return svc(request).list_maps(projectId)

    @app.get("/v1/maps/{map_id}")
    def get_map(request: Request, map_id: str) -> dict[str, Any]:
        return svc(request).get_map(map_id)

    @app.patch("/v1/maps/{map_id}")
    def update_map(request: Request, map_id: str, payload: Any = Body(...)) -> dict[str, Any]:
        return svc(request).update_map(map_id, payload)

    @app.delete("/v1/maps/{map_id}")
    def delete_map(request: Request, map_id: str) -> dict[str, Any]:
        return svc(request).delete_map(map_id)

    @app.post("/v1/maps/{map_id}/ai-edit")
    def edit_map(request: Request, map_id: str, payload: Any = Body(default={})) -> dict[str, Any]:
        return svc(request).edit_map(map_id, payload)

    @app.get("/v1/maps/{map_id}/export/{format}")
    def export_map(request: Request, map_id: str, format: str) -> dict[str, Any]:
        return svc(request).export_map(map_id, format)

    # -- VFX (Phase 3) ---------------------------------------------------
    @app.get("/v1/vfx/presets")
    def list_vfx_presets(request: Request) -> dict[str, Any]:
        return svc(request).list_vfx_presets()

    @app.get("/v1/vfx/capabilities")
    def get_vfx_capabilities(request: Request) -> dict[str, Any]:
        return svc(request).get_vfx_capabilities()

    @app.post("/v1/vfx")
    def create_vfx(request: Request, payload: Any = Body(...)) -> dict[str, Any]:
        return svc(request).create_vfx(payload)

    @app.get("/v1/vfx")
    def list_vfx(request: Request, projectId: str | None = None) -> dict[str, Any]:
        return svc(request).list_vfx(projectId)

    @app.post("/v1/vfx/ai", status_code=202)
    def create_ai_vfx(request: Request, payload: Any = Body(...)) -> dict[str, Any]:
        return svc(request).create_ai_vfx(payload)

    @app.post("/v1/vfx/elements", status_code=202)
    def create_vfx_elements(request: Request, payload: Any = Body(...)) -> dict[str, Any]:
        return svc(request).create_vfx_elements(payload)

    @app.get("/v1/vfx/elements")
    def list_vfx_elements(request: Request, projectId: str | None = None) -> dict[str, Any]:
        return svc(request).list_vfx_elements(projectId)

    @app.get("/v1/vfx/elements/{pack_id}")
    def get_vfx_elements(request: Request, pack_id: str) -> dict[str, Any]:
        return svc(request).get_vfx_elements(pack_id)

    @app.get("/v1/vfx/{vfx_id}")
    def get_vfx(request: Request, vfx_id: str) -> dict[str, Any]:
        return svc(request).get_vfx(vfx_id)

    # -- parallax backgrounds --------------------------------------------
    @app.post("/v1/parallax", status_code=202)
    def create_parallax(request: Request, payload: Any = Body(...)) -> dict[str, Any]:
        return svc(request).create_parallax(payload)

    @app.get("/v1/parallax")
    def list_parallax(request: Request, projectId: str | None = None) -> dict[str, Any]:
        return svc(request).list_parallax(projectId)

    @app.get("/v1/parallax/{parallax_id}")
    def get_parallax(request: Request, parallax_id: str) -> dict[str, Any]:
        return svc(request).get_parallax(parallax_id)

    # -- sound effects ---------------------------------------------------
    @app.post("/v1/sounds", status_code=202)
    def generate_sound(request: Request, payload: Any = Body(...)) -> dict[str, Any]:
        return svc(request).generate_sound(payload)

    @app.get("/v1/sounds")
    def list_sounds(request: Request, projectId: str | None = None) -> dict[str, Any]:
        return svc(request).list_sounds(projectId)

    @app.get("/v1/sounds/{sound_id}")
    def get_sound(request: Request, sound_id: str) -> dict[str, Any]:
        return svc(request).get_sound(sound_id)

    # -- music (Phase 3) -------------------------------------------------
    @app.post("/v1/music", status_code=202)
    def generate_music(request: Request, payload: Any = Body(...)) -> dict[str, Any]:
        return svc(request).generate_music(payload)

    @app.get("/v1/music")
    def list_music(request: Request, projectId: str | None = None) -> dict[str, Any]:
        return svc(request).list_music(projectId)

    @app.get("/v1/music/{music_id}")
    def get_music(request: Request, music_id: str) -> dict[str, Any]:
        return svc(request).get_music(music_id)

    @app.get("/v1/music/{music_id}/download")
    def download_music(request: Request, music_id: str, format: str = "wav") -> FileResponse:
        info = svc(request).download_music(music_id, format)
        return FileResponse(info["path"], media_type=info["contentType"], filename=info["fileName"])

    @app.get("/files/{rel_path:path}")
    def files(request: Request, rel_path: str) -> FileResponse:
        store: Store = request.app.state.service.store
        allowed_roots = [
            (store.root / name).resolve() for name in ("projects", "music", "tiles", "vfx")
        ]
        target = (store.root / rel_path).resolve()
        allowed = False
        for allowed_root in allowed_roots:
            try:
                target.relative_to(allowed_root)
                allowed = True
                break
            except ValueError:
                continue
        if not allowed:
            raise APIError("RESOURCE_NOT_FOUND", "file not found")
        if not target.is_file():
            raise APIError("RESOURCE_NOT_FOUND", f"file not found: {rel_path}")
        media, _ = mimetypes.guess_type(str(target))
        return FileResponse(str(target), media_type=media or "application/octet-stream")

    return app


def main() -> None:
    import os

    import uvicorn

    cfg = load_config()
    host = os.environ.get("SPRITEN_HOST", cfg.server.host)
    port = int(os.environ.get("SPRITEN_PORT", cfg.port))
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="info")
