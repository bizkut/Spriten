"""Background removal: optional local BiRefNet ONNX matte + deterministic border flood fallback."""

from __future__ import annotations

import importlib.util
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

_FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

# Configured by Service.__init__ from Config.local (default: deterministic border matte).
_BACKEND = "border"
_MODELS_DIR: Path | None = None
_MATTE_CONFIG: Any = None
_SESSION = None
_SESSION_LOCK = threading.Lock()


@dataclass
class MatteResult:
    image: Image.Image
    method: str
    background_rgb: tuple[int, int, int] | None
    background_fraction: float


def configure_matte(backend: str = "border", models_dir: Path | None = None, local_config: Any = None) -> dict[str, Any]:
    """Select matte backend: border | birefnet | auto (birefnet when cached, else border)."""
    global _BACKEND, _MODELS_DIR, _MATTE_CONFIG, _SESSION
    _MODELS_DIR = Path(models_dir) if models_dir else None
    _MATTE_CONFIG = local_config
    want = (backend or "border").lower()
    if want == "auto":
        want = "birefnet" if (matte_model_path() is not None and importlib.util.find_spec("onnxruntime") is not None) else "border"
    with _SESSION_LOCK:
        _BACKEND = want
        if want != "birefnet":
            _SESSION = None
    return matte_status()


def _repo() -> str:
    return getattr(_MATTE_CONFIG, "matte_repo", "onnx-community/BiRefNet_lite-ONNX")


def _file() -> str:
    return getattr(_MATTE_CONFIG, "matte_file", "onnx/model.onnx")


def _input_size() -> int:
    return int(getattr(_MATTE_CONFIG, "matte_input_size", 1024))


def matte_model_path(models_dir: Path | None = None) -> Path | None:
    md = Path(models_dir) if models_dir else _MODELS_DIR
    if md is None:
        return None
    from ..engines.mflux_engine import _snapshot_dir

    snap = _snapshot_dir(md, _repo(), (_file(),))
    if snap is None:
        return None
    p = snap / _file()
    return p if p.is_file() else None


def matte_status(models_dir: Path | None = None) -> dict[str, Any]:
    md = Path(models_dir) if models_dir else _MODELS_DIR
    path = matte_model_path(md)
    return {
        "backend": _BACKEND,
        "available": {
            "birefnet": bool(path is not None and importlib.util.find_spec("onnxruntime") is not None),
            "border": True,
        },
        "onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
        "model": {
            "repo": _repo(),
            "file": _file(),
            "cached": path is not None,
            "path": str(path) if path else None,
            "sizeMb": round(path.stat().st_size / 1e6, 1) if path else None,
        },
    }


def ensure_matte_model(models_dir: Path, local_config: Any = None, *, offline: bool = False) -> Path:
    global _MATTE_CONFIG
    if local_config is not None:
        _MATTE_CONFIG = local_config
    from ..engines.mflux_engine import EngineError, _hub_dir, _setup_env, _snapshot_dir

    md = Path(models_dir)
    repo = _repo()
    file = _file()
    snap = _snapshot_dir(md, repo, (file,))
    if snap is not None:
        return snap / file
    if offline:
        raise EngineError("ENGINE_UNAVAILABLE", f"matte model not cached and offline mode is enabled: {repo}")
    _setup_env(md, False)
    try:
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(repo, allow_patterns=["config.json", "preprocessor_config.json", file, "README.md"], cache_dir=str(_hub_dir(md))))
        return path / file
    except Exception as exc:
        raise EngineError("ENGINE_UNAVAILABLE", f"failed to download matte model {repo}: {type(exc).__name__}: {exc}", retryable=True) from exc


def _get_session():
    global _SESSION
    if _SESSION is not None:
        return _SESSION
    with _SESSION_LOCK:
        if _SESSION is not None:
            return _SESSION
        path = matte_model_path()
        if path is None:
            raise RuntimeError("BiRefNet model not cached")
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        _SESSION = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        return _SESSION


def _birefnet_mask(img: Image.Image) -> np.ndarray:
    s = _input_size()
    rgb = img.convert("RGB").resize((s, s), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)
    sess = _get_session()
    out = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]
    m = np.asarray(out, dtype=np.float32).squeeze()
    if float(m.min()) < -0.01 or float(m.max()) > 1.01:
        m = 1.0 / (1.0 + np.exp(-np.clip(m, -20.0, 20.0)))
    mask_img = Image.fromarray((np.clip(m, 0.0, 1.0) * 255.0).astype(np.uint8), "L").resize(img.size, Image.Resampling.BILINEAR)
    return np.asarray(mask_img) > 127


def _flood_matte(img: Image.Image, tolerance: float = 36.0, method: str = "flood-color") -> MatteResult:
    rgba = img.convert("RGBA")
    arr = np.array(rgba)
    rgb = arr[:, :, :3].astype(np.float32)
    border = np.concatenate(
        [
            rgb[:2].reshape(-1, 3),
            rgb[-2:].reshape(-1, 3),
            rgb[:, :2].reshape(-1, 3),
            rgb[:, -2:].reshape(-1, 3),
        ]
    )
    bg = np.median(border, axis=0)
    dist = np.sqrt(((rgb - bg) ** 2).sum(axis=2))
    candidate = dist <= tolerance
    labels, _n = ndimage.label(candidate, structure=_FOUR)
    border_labels: set[int] = set()
    for edge in (labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]):
        border_labels.update(int(v) for v in np.unique(edge))
    border_labels.discard(0)
    if border_labels:
        bg_mask = np.isin(labels, list(border_labels))
    else:
        bg_mask = np.zeros(labels.shape, dtype=bool)
    arr[:, :, 3] = np.where(bg_mask, 0, 255).astype(np.uint8)
    return MatteResult(
        image=Image.fromarray(arr, "RGBA"),
        method=method,
        background_rgb=tuple(int(round(float(v))) for v in bg),
        background_fraction=float(bg_mask.mean()),
    )


def _border_matte_fallback(img: Image.Image, tolerance: float = 36.0) -> MatteResult:
    return _flood_matte(img, tolerance=tolerance)


def remove_background(img: Image.Image, tolerance: float = 36.0) -> MatteResult:
    """Remove the background.

    - If the input already has meaningful transparency, keep it.
    - When the BiRefNet backend is configured (backend=birefnet/auto with cached
      model), segment with the local ONNX model; any failure falls back to the
      deterministic border flood matte.
    - Border flood: estimate background color from the border, mark pixels within
      `tolerance` (RGB Euclidean), remove only border-connected components.
    """
    rgba = img.convert("RGBA")
    arr = np.array(rgba)
    alpha = arr[:, :, 3]
    if float((alpha < 250).mean()) > 0.01:
        return MatteResult(
            image=rgba,
            method="existing-alpha",
            background_rgb=None,
            background_fraction=float((alpha < 128).mean()),
        )

    if _BACKEND == "birefnet":
        try:
            fg = _birefnet_mask(rgba)
            out = np.array(rgba)
            out[:, :, 3] = np.where(fg, 255, 0).astype(np.uint8)
            if fg.any():
                return MatteResult(
                    image=Image.fromarray(out, "RGBA"),
                    method="birefnet",
                    background_rgb=None,
                    background_fraction=float(1.0 - fg.mean()),
                )
        except Exception:
            pass
    return _flood_matte(rgba, tolerance=tolerance)
