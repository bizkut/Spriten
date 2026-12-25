"""Engine registry."""

from __future__ import annotations

from ..config import Config
from .base import EngineError, ImageEngine


def get_image_engine(name: str, config: Config) -> ImageEngine:
    if name == "codex-cli":
        from .codex_cli import CodexCliEngine

        return CodexCliEngine(config.codex)
    raise EngineError(
        "ENGINE_UNAVAILABLE",
        f"image engine not implemented yet: {name}",
        hint="Phase 0 supports `codex-cli`; other engines land in later phases.",
    )
