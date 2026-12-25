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
    raise EngineError(
        "ENGINE_UNAVAILABLE",
        f"image engine not implemented yet: {name}",
        hint="configured engines: codex-cli (remote), local-mlx (local MLX)",
    )
