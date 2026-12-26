"""Engine registry."""

from __future__ import annotations

from ..config import Config
from .base import EngineError, ImageEngine


def get_image_engine(name: str, config: Config) -> ImageEngine:
    if name == "codex-cli":
        from .codex_cli import CodexCliEngine

        return CodexCliEngine(config.codex)
    if name == "local-mlx":
        from .mflux_engine import LocalMlxEngine

        return LocalMlxEngine(config.local, config.models_dir)
    if name == "agy-cli":
        from .agy_cli import AgyCliEngine

        return AgyCliEngine(config.agy)
    if name in ("openai-api", "opencode-api"):
        from .images_api import ImagesApiEngine

        return ImagesApiEngine(name, config)
    raise EngineError(
        "ENGINE_UNAVAILABLE",
        f"image engine not implemented yet: {name}",
        hint="available engines: codex-cli, local-mlx, agy-cli, openai-api, opencode-api",
    )
