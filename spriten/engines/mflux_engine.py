"""Local MLX image engine: Z-Image Turbo (mflux) + pixel-art LoRA.

Design constraints (Phase 4):
- one resident model per process, serialized generation (RLock)
- idle unload after `idle_unload_minutes` (default 10 min)
- working-set memory guard (`max_working_set_gb`, default 18 GB)
- offline mode: no network access; requires cached HF snapshots under models_dir
- seeds / steps / size / single-reference img2img supported; Z-Image Turbo is
  guidance-distilled so negative prompt / CFG are not supported (reported honestly)
"""

from __future__ import annotations

import gc
import importlib.util
import os
import resource
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

from ..config import LocalConfig
from .base import Capabilities, EngineError, ImageRequest, RawImage

QUANT_REPOS = {"q8": "model_repo_q8", "q4": "model_repo_q4"}
ESTIMATED_WORKING_SET_GB = {"q8": 13.5, "q4": 10.5}


def _env_offline(config: LocalConfig | None = None) -> bool:
    if config is not None and config.offline:
        return True
    for key in ("SPRITEN_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(key, "").strip().lower() in ("1", "true", "yes"):
            return True
    return False


def available_memory_gb() -> float:
    """Best-effort available unified memory on macOS via vm_stat (fallback: total RAM)."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page_size = 16384
        pages: dict[str, int] = {}
        for line in out.splitlines():
            if "page size of" in line:
                try:
                    page_size = int(line.split("page size of")[1].split("bytes")[0].strip())
                except ValueError:
                    pass
                continue
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            val = val.strip().rstrip(".")
            if val.isdigit():
                pages[key.strip()] = int(val)
        free = sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
        if free > 0:
            return free * page_size / 1e9
    except Exception:
        pass
    try:
        total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout.strip())
        return total / 1e9
    except Exception:
        return 0.0


def _hub_dir(models_dir: Path) -> Path:
    return Path(models_dir) / "hf" / "hub"


def _repo_cache_name(repo_id: str) -> str:
    return "models--" + repo_id.replace("/", "--")


def _snapshot_dir(models_dir: Path, repo_id: str, required: tuple[str, ...]) -> Path | None:
    base = _hub_dir(models_dir) / _repo_cache_name(repo_id) / "snapshots"
    if not base.is_dir():
        return None
    candidates = []
    for snap in base.iterdir():
        if not snap.is_dir():
            continue
        if all((snap / req).exists() for req in required):
            candidates.append(snap)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _snapshot_size_gb(path: Path) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return round(total / 1e9, 2)


def _setup_env(models_dir: Path, offline: bool) -> None:
    os.environ["HF_HOME"] = str(Path(models_dir) / "hf")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def ensure_model(models_dir: Path, config: LocalConfig, quant: str, *, offline: bool | None = None) -> Path:
    """Return a local snapshot directory for the quantized model, downloading if allowed."""
    if quant not in QUANT_REPOS:
        raise EngineError("VALIDATION_FAILED", f"unknown local model quant: {quant} (use q8 or q4)")
    offline = _env_offline(config) if offline is None else offline
    repo = getattr(config, QUANT_REPOS[quant])
    _setup_env(models_dir, offline)
    required = ("transformer", "vae", "text_encoder")
    snap = _snapshot_dir(models_dir, repo, required)
    if snap is not None:
        return snap
    if offline:
        raise EngineError(
            "ENGINE_UNAVAILABLE",
            f"local model not cached and offline mode is enabled: {repo}",
            hint="run pull_model while online or copy the snapshot into models/hf/hub",
        )
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo, cache_dir=str(_hub_dir(models_dir)))
        return Path(path)
    except Exception as exc:
        raise EngineError(
            "ENGINE_UNAVAILABLE",
            f"failed to download local model {repo}: {type(exc).__name__}: {exc}",
            retryable=True,
        ) from exc


def ensure_lora(models_dir: Path, config: LocalConfig, *, offline: bool | None = None) -> Path:
    offline = _env_offline(config) if offline is None else offline
    _setup_env(models_dir, offline)
    snap = _snapshot_dir(models_dir, config.lora_repo, (config.lora_file,))
    if snap is not None:
        return snap / config.lora_file
    if offline:
        raise EngineError(
            "ENGINE_UNAVAILABLE",
            f"local LoRA not cached and offline mode is enabled: {config.lora_repo}/{config.lora_file}",
            hint="run pull_model while online",
        )
    try:
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                config.lora_repo,
                allow_patterns=[config.lora_file, "README.md"],
                cache_dir=str(_hub_dir(models_dir)),
            )
        )
        return path / config.lora_file
    except Exception as exc:
        raise EngineError(
            "ENGINE_UNAVAILABLE",
            f"failed to download local LoRA {config.lora_repo}: {type(exc).__name__}: {exc}",
            retryable=True,
        ) from exc


def model_status(models_dir: Path, config: LocalConfig) -> dict[str, Any]:
    """Cheap cache inspection (never downloads or loads)."""
    lora_snap = _snapshot_dir(models_dir, config.lora_repo, (config.lora_file,))
    lora_path = (lora_snap / config.lora_file) if lora_snap else None
    models = []
    for quant in ("q8", "q4"):
        repo = getattr(config, QUANT_REPOS[quant])
        snap = _snapshot_dir(models_dir, repo, ("transformer", "vae", "text_encoder"))
        models.append(
            {
                "id": f"z-image-turbo-{quant}",
                "quant": quant,
                "kind": "image",
                "engine": "local-mlx",
                "repo": repo,
                "cached": snap is not None,
                "path": str(snap) if snap else None,
                "sizeGb": _snapshot_size_gb(snap) if snap else None,
                "default": quant == config.model,
                "steps": config.steps,
                "lora": config.lora_repo,
                "loraScale": config.lora_scale,
                "bakeLora": config.bake_lora,
            }
        )
    return {
        "engine": "local-mlx",
        "remote": False,
        "offline": _env_offline(config),
        "defaultQuant": config.model,
        "models": models,
        "lora": {
            "repo": config.lora_repo,
            "file": config.lora_file,
            "cached": lora_path is not None,
            "path": str(lora_path) if lora_path else None,
            "sizeMb": round(lora_path.stat().st_size / 1e6, 1) if lora_path and lora_path.is_file() else None,
            "scale": config.lora_scale,
        },
    }


def pull_models(
    models_dir: Path,
    config: LocalConfig,
    *,
    model: str = "all",
    lora: bool = True,
    offline: bool | None = None,
) -> dict[str, Any]:
    offline = _env_offline(config) if offline is None else offline
    quant = config.model if model in (None, "", "default") else model
    wanted = ["q8", "q4"] if quant == "all" else [quant]
    results: list[dict[str, Any]] = []
    for q in wanted:
        if q not in QUANT_REPOS:
            raise EngineError("VALIDATION_FAILED", f"unknown model: {q} (use q8, q4, all or default)")
        path = ensure_model(models_dir, config, q, offline=offline)
        results.append({"id": f"z-image-turbo-{q}", "quant": q, "repo": getattr(config, QUANT_REPOS[q]), "path": str(path), "sizeGb": _snapshot_size_gb(path)})
    lora_result = None
    if lora:
        lp = ensure_lora(models_dir, config, offline=offline)
        lora_result = {"repo": config.lora_repo, "file": config.lora_file, "path": str(lp), "sizeMb": round(lp.stat().st_size / 1e6, 1)}
    return {"pulled": results, "lora": lora_result, "offline": offline, "status": model_status(models_dir, config)}


class LocalMlxEngine:
    name = "local-mlx"
    capabilities = Capabilities(
        seed=True,
        negative_prompt=False,  # Z-Image Turbo is guidance-distilled (CFG disabled)
        reference_images=True,  # single-reference img2img (first reference)
        structure_guide=False,
        rgba=False,
        deterministic=True,
    )

    def __init__(self, config: LocalConfig, models_dir: Path):
        self.config = config
        self.models_dir = Path(models_dir)
        self._lock = threading.RLock()
        self._model: Any = None
        self._loaded_key: tuple[str, float, bool, bool] | None = None
        self._loaded_at: float | None = None
        self._load_seconds: float | None = None
        self._last_used: float = 0.0
        self._closed = False
        self._idle_stop = threading.Event()
        self._idle_thread: threading.Thread | None = None
        self._peak_mx_gb: float = 0.0
        self._rss_peak_gb: float = 0.0
        self._unload_count = 0
        _setup_env(self.models_dir, _env_offline(config))

    # -- lifecycle ------------------------------------------------------
    @property
    def offline(self) -> bool:
        return _env_offline(self.config)

    def loaded_info(self) -> dict[str, Any]:
        return {
            "loaded": self._model is not None,
            "loadedKey": list(self._loaded_key) if self._loaded_key else None,
            "loadedAt": self._loaded_at,
            "loadSeconds": self._load_seconds,
            "lastUsed": self._last_used or None,
            "idleUnloadMinutes": self.config.idle_unload_minutes,
            "unloadCount": self._unload_count,
            "peakMlxMemoryGb": round(self._peak_mx_gb, 3),
            "rssPeakGb": round(self._rss_peak_gb, 3),
        }

    def close(self) -> None:
        self._closed = True
        self._idle_stop.set()
        with self._lock:
            self.unload("close")

    def unload(self, reason: str = "idle") -> bool:
        with self._lock:
            if self._model is None:
                return False
            self._model = None
            self._loaded_key = None
            self._loaded_at = None
            self._unload_count += 1
            gc.collect()
            try:
                import mlx.core as mx

                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
            except Exception:
                pass
            return True

    def _idle_loop(self) -> None:
        while not self._idle_stop.wait(15.0):
            if self._closed:
                break
            minutes = float(self.config.idle_unload_minutes)
            if minutes <= 0:
                continue
            if self._model is not None and time.monotonic() - self._last_used > minutes * 60.0:
                self.unload("idle")

    def _start_idle_watcher(self) -> None:
        if self.config.idle_unload_minutes <= 0:
            return
        if self._idle_thread is not None and self._idle_thread.is_alive():
            return
        self._idle_stop.clear()
        self._idle_thread = threading.Thread(target=self._idle_loop, name="spriten-local-mlx-idle", daemon=True)
        self._idle_thread.start()

    # -- health / loading ----------------------------------------------
    def health(self) -> dict[str, Any]:
        status = model_status(self.models_dir, self.config)
        default = next(m for m in status["models"] if m["quant"] == self.config.model) if self.config.model in ("q8", "q4") else status["models"][0]
        mflux_ok = importlib.util.find_spec("mflux") is not None
        mflux_version = None
        if mflux_ok:
            try:
                from importlib.metadata import version

                mflux_version = version("mflux")
            except Exception:
                mflux_version = "unknown"
        mem_avail = available_memory_gb()
        rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
        report: dict[str, Any] = {
            "engine": self.name,
            "ok": False,
            "remote": False,
            "offline": self.offline,
            "networkUsed": False,
            "mflux": mflux_version,
            "enabled": self.config.enabled,
            "quant": self.config.model,
            "modelRepo": getattr(self.config, QUANT_REPOS.get(self.config.model, "model_repo_q8")),
            "modelCached": bool(default["cached"]),
            "modelPath": default["path"],
            "modelSizeGb": default["sizeGb"],
            "loraCached": status["lora"]["cached"],
            "loraRepo": self.config.lora_repo,
            "loraScale": self.config.lora_scale,
            "steps": self.config.steps,
            "defaultSize": [self.config.width, self.config.height],
            "idleUnloadMinutes": self.config.idle_unload_minutes,
            "maxWorkingSetGb": self.config.max_working_set_gb,
            "capabilities": {
                "seed": True,
                "negativePrompt": False,
                "referenceImages": True,
                "structureGuide": False,
                "rgba": False,
                "deterministic": True,
            },
            "memory": {
                "availableGb": round(mem_avail, 2),
                "rssPeakGb": round(rss_peak, 2),
                "mlxPeakGb": round(self._peak_mx_gb, 2),
            },
            **self.loaded_info(),
        }
        if not self.config.enabled:
            report["error"] = "local-mlx disabled in config ([local] enabled=false)"
            return report
        if not mflux_ok:
            report["error"] = "mflux is not installed in this environment (uv add mflux)"
            return report
        if self.offline and not (default["cached"] and status["lora"]["cached"]):
            report["error"] = "offline mode: model/LoRA snapshot not cached under models_dir/hf/hub"
            return report
        report["ok"] = True
        return report

    def _ensure_loaded(self, quant: str):
        repo = getattr(self.config, QUANT_REPOS[quant])
        use_lora = bool(self.config.lora_repo and self.config.lora_scale > 0)
        key = (quant, float(self.config.lora_scale), bool(self.config.bake_lora), use_lora)
        if self._model is not None and self._loaded_key == key:
            return self._model
        if self._model is not None:
            self.unload("model-switch")
        if not self.config.enabled:
            raise EngineError("ENGINE_UNAVAILABLE", "local-mlx is disabled in config")
        if importlib.util.find_spec("mflux") is None:
            raise EngineError("ENGINE_UNAVAILABLE", "mflux is not installed; run `uv add mflux`")
        # Memory guard: estimate + minimum free headroom.
        estimate = ESTIMATED_WORKING_SET_GB.get(quant, 12.0)
        if estimate > float(self.config.max_working_set_gb):
            raise EngineError(
                "ENGINE_UNAVAILABLE",
                f"local model {quant} estimated working set {estimate} GB exceeds max_working_set_gb={self.config.max_working_set_gb}",
            )
        avail = available_memory_gb()
        # macOS reports free+inactive+speculative+purgeable as "available"; it can compress
        # and evict inactive pages, so require a conservative share of the working set
        # (75%) plus a minimum headroom, while keeping the hard max_working_set_gb cap.
        need = max(estimate * 0.75, float(self.config.min_free_gb))
        if avail > 0 and avail < need:
            gc.collect()
            try:
                import mlx.core as mx

                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
            except Exception:
                pass
            avail = available_memory_gb()
        if avail > 0 and avail < need:
            raise EngineError(
                "ENGINE_ERROR",
                f"insufficient memory for local-mlx {quant}: need ~{need:.1f} GB available (working set ~{estimate:.1f} GB), available {avail:.1f} GB",
                hint="close other apps or use [local] model = \"q4\"",
                retryable=True,
            )
        snap = ensure_model(self.models_dir, self.config, quant, offline=self.offline)
        lora_path = ensure_lora(self.models_dir, self.config, offline=self.offline) if use_lora else None
        _setup_env(self.models_dir, self.offline)
        try:
            from mflux.models.common.config import ModelConfig
            from mflux.models.z_image import ZImage
        except Exception as exc:
            raise EngineError("ENGINE_UNAVAILABLE", f"failed to import mflux: {type(exc).__name__}: {exc}") from exc
        t0 = time.monotonic()
        try:
            model = ZImage(
                model_config=ModelConfig.z_image_turbo(),
                model_path=str(snap),
                lora_paths=[str(lora_path)] if lora_path else None,
                lora_scales=[float(self.config.lora_scale)] if lora_path else None,
                bake_lora=bool(self.config.bake_lora),
                small_text_encoder=bool(self.config.small_text_encoder),
            )
        except Exception as exc:
            raise EngineError("ENGINE_ERROR", f"local-mlx model load failed: {type(exc).__name__}: {exc}", retryable=True) from exc
        self._model = model
        self._loaded_key = key
        self._loaded_at = time.time()
        self._load_seconds = round(time.monotonic() - t0, 2)
        self._last_used = time.monotonic()
        self._start_idle_watcher()
        return model

    # -- generation -----------------------------------------------------
    def _run(
        self,
        *,
        prompt: str,
        seed: int,
        steps: int,
        width: int,
        height: int,
        image_path: Path | None,
        image_strength: float | None,
        out_path: Path,
    ) -> dict[str, Any]:
        model = self._model
        if model is None:
            raise EngineError("ENGINE_ERROR", "local-mlx model not loaded")
        t0 = time.monotonic()
        try:
            img = model.generate_image(
                seed=int(seed),
                prompt=prompt,
                num_inference_steps=int(steps),
                width=int(width),
                height=int(height),
                guidance=0.0,
                image_path=image_path,
                image_strength=image_strength if image_path is not None else None,
            )
        except Exception as exc:
            raise EngineError(
                "ENGINE_ERROR",
                f"local-mlx generation failed: {type(exc).__name__}: {exc}",
                hint="check available memory; try a smaller size or [local] model = \"q4\"",
                retryable=True,
            ) from exc
        duration = time.monotonic() - t0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            img.save(path=str(out_path), overwrite=True)
        except Exception as exc:
            raise EngineError("INVALID_OUTPUT", f"failed to save local-mlx output: {exc}", retryable=True) from exc
        with Image.open(out_path) as im:
            w, h = im.size
        peak = 0.0
        active = 0.0
        try:
            import mlx.core as mx

            if hasattr(mx, "get_peak_memory"):
                peak = float(mx.get_peak_memory()) / 1e9
            if hasattr(mx, "get_active_memory"):
                active = float(mx.get_active_memory()) / 1e9
        except Exception:
            pass
        self._peak_mx_gb = max(self._peak_mx_gb, peak)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
        self._rss_peak_gb = max(self._rss_peak_gb, rss)
        self._last_used = time.monotonic()
        return {
            "path": out_path,
            "width": w,
            "height": h,
            "duration_s": duration,
            "peakMlxMemoryGb": round(peak, 3),
            "activeMlxMemoryGb": round(active, 3),
            "rssPeakGb": round(rss, 3),
        }

    def generate(self, req: ImageRequest) -> RawImage:
        if self._closed:
            raise EngineError("ENGINE_UNAVAILABLE", "local-mlx engine is closed")
        quant = req.model if req.model in QUANT_REPOS else self.config.model
        if quant not in QUANT_REPOS:
            quant = "q8"
        repo = getattr(self.config, QUANT_REPOS[quant])
        width = int(req.width or self.config.width)
        height = int(req.height or self.config.height)
        width = max(256, min(1536, (width // 16) * 16))
        height = max(256, min(1536, (height // 16) * 16))
        seed = int(req.seed) if req.seed is not None else int((req.metadata or {}).get("seed") or 0)
        steps = int((req.metadata or {}).get("steps") or self.config.steps)
        steps = max(1, min(30, steps))
        image_path: Path | None = None
        image_strength: float | None = None
        for cand in req.reference_images or []:
            p = Path(cand)
            if p.is_file():
                image_path = p
                image_strength = float((req.metadata or {}).get("imageStrength", 0.45))
                break
        out_path = Path(req.out_dir) / req.filename
        with self._lock:
            self._ensure_loaded(quant)
            res = self._run(
                prompt=req.prompt,
                seed=seed,
                steps=steps,
                width=width,
                height=height,
                image_path=image_path,
                image_strength=image_strength,
                out_path=out_path,
            )
        use_lora = bool(self.config.lora_repo and self.config.lora_scale > 0)
        model_name = f"z-image-turbo-{quant}" + (f"+pixel-lora@{self.config.lora_scale:g}" if use_lora else "")
        return RawImage(
            path=Path(res["path"]),
            engine=self.name,
            model=model_name,
            width=int(res["width"]),
            height=int(res["height"]),
            duration_s=float(res["duration_s"]),
            session="local",
            tokens=None,
            mode="RGB",
            engine_meta={
                "quant": quant,
                "modelRepo": repo,
                "steps": steps,
                "seed": seed,
                "lora": self.config.lora_repo if use_lora else None,
                "loraFile": self.config.lora_file if use_lora else None,
                "loraScale": self.config.lora_scale if use_lora else None,
                "bakeLora": self.config.bake_lora if use_lora else None,
                "imageSize": [res["width"], res["height"]],
                "requestedSize": [width, height],
                "referenceImage": str(image_path) if image_path else None,
                "imageStrength": image_strength,
                "peakMlxMemoryGb": res["peakMlxMemoryGb"],
                "activeMlxMemoryGb": res["activeMlxMemoryGb"],
                "rssPeakGb": res["rssPeakGb"],
                "maxWorkingSetGb": self.config.max_working_set_gb,
                "offline": self.offline,
                "networkUsed": False,
            },
        )

    # -- bench ----------------------------------------------------------
    def bench(
        self,
        *,
        size: int = 768,
        steps: int | None = None,
        quant: str | None = None,
        prompt: str | None = None,
        seed: int = 42,
        warmup_size: int = 512,
        out_dir: Path,
    ) -> dict[str, Any]:
        """Load model, warm up at warmup_size, then measure a warm generation at size."""
        quant = quant or self.config.model
        if quant not in QUANT_REPOS:
            raise EngineError("VALIDATION_FAILED", f"unknown model quant: {quant}")
        size = max(256, min(1024, (int(size) // 16) * 16))
        steps = int(steps or self.config.steps)
        prompt = prompt or (
            "Pixel art style. a brave knight in blue armor holding a sword and shield, "
            "side view, game sprite, plain white background"
        )
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            t_load = time.monotonic()
            was_loaded = self._model is not None and self._loaded_key is not None and self._loaded_key[0] == quant
            self._ensure_loaded(quant)
            load_s = 0.0 if was_loaded else round(time.monotonic() - t_load, 2)
            warmup = self._run(
                prompt="Pixel art style. a small red health potion bottle, game icon, plain white background",
                seed=seed + 1,
                steps=steps,
                width=min(warmup_size, size),
                height=min(warmup_size, size),
                image_path=None,
                image_strength=None,
                out_path=out_dir / "warmup.png",
            )
            try:
                import mlx.core as mx

                if hasattr(mx, "reset_peak_memory"):
                    mx.reset_peak_memory()
            except Exception:
                pass
            res = self._run(
                prompt=prompt,
                seed=seed,
                steps=steps,
                width=size,
                height=size,
                image_path=None,
                image_strength=None,
                out_path=out_dir / "bench.png",
            )
            peak = res["peakMlxMemoryGb"]
            limit = float(self.config.max_working_set_gb)
            warm_s = float(res["duration_s"])
            report = {
                "engine": self.name,
                "quant": quant,
                "modelRepo": getattr(self.config, QUANT_REPOS[quant]),
                "size": size,
                "steps": steps,
                "seed": seed,
                "loraScale": self.config.lora_scale,
                "bakeLora": self.config.bake_lora,
                "loadSeconds": load_s,
                "alreadyLoaded": was_loaded,
                "warmupSize": min(warmup_size, size),
                "warmupSeconds": round(float(warmup["duration_s"]), 2),
                "warmSeconds": round(warm_s, 2),
                "warmLimitSeconds": 60.0,
                "warmUnder60": bool(warm_s <= 60.0),
                "peakWorkingSetGb": round(peak, 3),
                "maxWorkingSetGb": limit,
                "memoryOk": bool(peak <= limit),
                "rssPeakGb": res["rssPeakGb"],
                "offline": self.offline,
                "networkUsed": False,
                "images": {"warmup": str(warmup["path"]), "bench": str(res["path"])},
            }
            report["pass"] = bool(report["warmUnder60"] and report["memoryOk"])
            (out_dir / "bench.json").write_text(__import__("json").dumps(report, indent=2), encoding="utf-8")
            return report
