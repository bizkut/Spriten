"""Shared types for engines that make sound effects and music."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class AudioRequest:
    prompt: str
    out_path: Path
    duration_s: float
    role: str = "music"  # sound | music
    seed: int = 0
    loop: bool = False
    # Music only.
    bpm: float = 100.0
    key: str | None = None


@dataclass
class RawAudio:
    path: Path
    engine: str
    model: str | None
    sample_rate: int
    duration_s: float
    generation_s: float = 0.0
    tokens: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class AudioEngine(Protocol):
    name: str
    max_seconds: float

    def generate(self, req: AudioRequest) -> RawAudio: ...
    def health(self) -> dict[str, Any]: ...


def describe(req: AudioRequest) -> str:
    """The description an AI engine gets."""
    text = req.prompt.strip().rstrip(".")
    if req.role == "sound":
        return f"{text}. Even and continuous, without a beginning or an end." if req.loop else f"{text}."
    key = f", {req.key}" if req.key else ""
    shape = (
        "Constant tempo and energy from the first beat to the last, no intro, no ending, no fade."
        if req.loop
        else "Ends naturally."
    )
    return f"Instrumental video game music, exactly {req.bpm:g} BPM in 4/4{key}: {text}. {shape}"
