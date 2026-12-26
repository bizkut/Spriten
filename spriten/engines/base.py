from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class EngineError(RuntimeError):
    """Structured adapter error; mirrors the daemon error shape."""

    def __init__(self, code: str, message: str, *, hint: str = "", retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.retryable = retryable

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
            "retryable": self.retryable,
        }


def uncounted_spend() -> None:
    """Default `spend` of paid engines: without a daily counter nothing is sent."""
    raise EngineError(
        "ENGINE_UNAVAILABLE",
        "paid engines run only inside the Spriten server, which counts the daily limit",
        hint="Start it with `spriten serve`.",
    )


@dataclass(frozen=True)
class Capabilities:
    seed: bool = False
    negative_prompt: bool = False
    reference_images: bool = False
    structure_guide: bool = False
    rgba: bool = False
    deterministic: bool = False


@dataclass
class ImageRequest:
    prompt: str
    out_dir: Path
    filename: str = "raw.png"
    reference_images: list[Path] = field(default_factory=list)
    reference_notes: list[str] = field(default_factory=list)
    seed: int | None = None
    width: int | None = None
    height: int | None = None
    model: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RawImage:
    path: Path
    engine: str
    model: str
    width: int
    height: int
    duration_s: float
    session: str | None = None
    tokens: int | None = None
    mode: str | None = None
    engine_meta: dict[str, Any] = field(default_factory=dict)

    def record(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "engine": self.engine,
            "model": self.model,
            "width": self.width,
            "height": self.height,
            "mode": self.mode,
            "duration_s": round(self.duration_s, 2),
            "session": self.session,
            "tokens": self.tokens,
            "engine_meta": self.engine_meta,
        }


class ImageEngine(Protocol):
    name: str
    capabilities: Capabilities

    def generate(self, req: ImageRequest) -> RawImage: ...
    def health(self) -> dict[str, Any]: ...


class TextEngine(Protocol):
    name: str

    def complete_json(
        self, schema: dict[str, Any], messages: list[dict[str, str]]
    ) -> dict[str, Any]: ...


class VisionEngine(Protocol):
    name: str

    def analyze(
        self, image_paths: list[Path], schema: dict[str, Any], prompt: str
    ) -> dict[str, Any]: ...
