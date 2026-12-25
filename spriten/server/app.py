"""FastAPI daemon exposing /v1/* and /files/*."""

from __future__ import annotations

import mimetypes
from contextlib import asynccontextmanager
from typing import Any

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

    def svc(request: Request) -> Service:
        return request.app.state.service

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

    @app.get("/files/{rel_path:path}")
    def files(request: Request, rel_path: str) -> FileResponse:
        store: Store = request.app.state.service.store
        allowed_root = (store.root / "projects").resolve()
        target = (store.root / rel_path).resolve()
        try:
            target.relative_to(allowed_root)
        except ValueError as exc:
            raise APIError("RESOURCE_NOT_FOUND", "file not found") from exc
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
