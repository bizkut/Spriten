"""Local sound effects and music: Stable Audio 3 on MLX (mlx-audio).

Loading takes a few seconds, so the model is released after each job instead of
holding about 7 GB next to the image model.
"""

from __future__ import annotations

import gc
import importlib.util
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from ..config import AudioConfig
from .audio import AudioRequest, RawAudio, describe
from .base import EngineError
from .mflux_engine import _hub_dir, _setup_env, _snapshot_dir, _snapshot_size_gb, available_memory_gb

REQUIRED_FILES = ("config.json", "model.safetensors", "t5gemma-b-b-ul2/model.safetensors")
NEEDED_GB = 8.0
LICENSE_NOTE = (
    "Powered by Stability AI. Stable Audio 3 is under the Stability AI Community License: free below "
    "US$1M yearly revenue, commercial use needs a free registration at https://stability.ai/community-license"
)


def model_info(models_dir: Path, repo: str) -> dict[str, Any]:
    snap = _snapshot_dir(models_dir, repo, REQUIRED_FILES)
    return {
        "engine": "local-audio",
        "repo": repo,
        "cached": snap is not None,
        "path": str(snap) if snap else None,
        "sizeGb": _snapshot_size_gb(snap) if snap else None,
        "license": LICENSE_NOTE,
    }


def pull_model(models_dir: Path, repo: str, *, offline: bool) -> dict[str, Any]:
    if _snapshot_dir(models_dir, repo, REQUIRED_FILES) is None:
        if offline:
            raise EngineError("ENGINE_UNAVAILABLE", "offline mode: the audio model cannot be downloaded")
        _setup_env(models_dir, offline)
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(repo, cache_dir=str(_hub_dir(models_dir)))
        except Exception as exc:
            raise EngineError(
                "ENGINE_UNAVAILABLE", f"could not download {repo}: {type(exc).__name__}: {exc}", retryable=True
            ) from exc
    return model_info(models_dir, repo)


def _prompt(req: AudioRequest) -> str:
    if req.role == "sound" and req.loop:
        # Asking for "even and continuous" made this model's ambience dull and muffled.
        return f"{req.prompt.strip().rstrip('.')}, seamless loop. Crisp, detailed, high-quality recording."
    return describe(req)


class StableAudioEngine:
    name = "local-audio"
    max_seconds = 380.0

    def __init__(self, cfg: AudioConfig, models_dir: Path):
        self.cfg = cfg
        self.models_dir = Path(models_dir)
        # Set by the service: releases the image model when memory is short.
        self.free_memory: Callable[[], None] = lambda: None
        self._model: Any = None
        self._lock = threading.Lock()

    def health(self) -> dict[str, Any]:
        info = model_info(self.models_dir, self.cfg.local_model)
        report = {**info, "ok": False, "loaded": self._model is not None}
        if importlib.util.find_spec("mlx_audio") is None:
            report["error"] = "mlx-audio is not installed (run `uv sync`)"
        elif not info["cached"]:
            report["error"] = 'model not downloaded (about 6 GB): pull_model with model "audio"'
        else:
            report["ok"] = True
        return report

    def generate(self, req: AudioRequest) -> RawAudio:
        started = time.monotonic()
        with self._lock:
            model = self._load()
            text = _prompt(req)
            try:
                result = next(iter(model.generate(text, duration=float(req.duration_s), seed=req.seed)))
                audio = np.array(result.audio)
            except Exception as exc:
                raise EngineError(
                    "ENGINE_ERROR", f"local audio generation failed: {type(exc).__name__}: {exc}", retryable=True
                ) from exc
        req.out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(req.out_path), audio, result.sample_rate, subtype="FLOAT")
        return RawAudio(
            path=req.out_path,
            engine=self.name,
            model=self.cfg.local_model,
            sample_rate=result.sample_rate,
            duration_s=len(audio) / result.sample_rate,
            generation_s=time.monotonic() - started,
            meta={"description": text, "seed": req.seed},
        )

    def _load(self) -> Any:
        if self._model is None:
            snap = _snapshot_dir(self.models_dir, self.cfg.local_model, REQUIRED_FILES)
            if snap is None:
                raise EngineError("ENGINE_UNAVAILABLE", 'audio model not downloaded: pull_model with model "audio"')
            if 0 < available_memory_gb() < NEEDED_GB:
                self.free_memory()
            free = available_memory_gb()
            if 0 < free < NEEDED_GB:
                raise EngineError(
                    "ENGINE_UNAVAILABLE",
                    f"not enough free memory for the local audio model: {free:.1f} GB free, {NEEDED_GB:.0f} GB needed",
                    hint="Close other apps and try again.",
                    retryable=True,
                )
            try:
                from mlx_audio.music import load

                self._model = load(str(snap))
            except Exception as exc:
                raise EngineError(
                    "ENGINE_UNAVAILABLE", f"could not load the local audio model: {type(exc).__name__}: {exc}"
                ) from exc
        return self._model

    def unload(self) -> None:
        with self._lock:
            if self._model is None:
                return
            self._model = None
            gc.collect()
            import mlx.core as mx

            mx.clear_cache()

    close = unload
