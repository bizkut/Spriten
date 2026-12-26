"""Paid image engines that use an API key: OpenAI and OpenCode."""

from __future__ import annotations

import base64
import binascii
import io
import time
from pathlib import Path
from typing import Any, Callable

import httpx
from PIL import Image

from .. import __version__
from ..config import Config
from .base import Capabilities, EngineError, ImageRequest, RawImage, uncounted_spend
from .opencode import OPENCODE_BASE, opencode_headers

_TIMEOUT_S = 300.0
_MAX_REFERENCES = 10


def _data_url(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _prompt(req: ImageRequest) -> str:
    notes = [
        f"- Image {i}: {note.strip() or 'reference image'}"
        for i, note in enumerate(req.reference_notes or [], start=1)
    ]
    return "\n".join([req.prompt.strip(), *(["", "Reference images, in order:", *notes] if notes else [])])


def _http_error(name: str, status: int) -> EngineError:
    # Never quote the response: some providers repeat part of the key in it.
    if status in (401, 403):
        return EngineError("PROVIDER_AUTH", f"{name} refused the API key or model (HTTP {status})", hint="Check [keys] in spriten.local.toml and the model name.")
    if status == 402:
        return EngineError("ENGINE_UNAVAILABLE", f"{name}: the account has no credit left (HTTP 402)", hint="Add credit or use another engine.")
    if status == 429:
        return EngineError("RATE_LIMITED", f"{name} reported a rate or usage limit (HTTP 429)", hint="Wait, or use another engine.", retryable=True)
    if status >= 500:
        return EngineError("ENGINE_ERROR", f"{name} failed (HTTP {status})", hint="Retry later.", retryable=True)
    return EngineError("ENGINE_ERROR", f"{name} rejected the request (HTTP {status})", hint="The prompt may have been blocked, or the model does not support an option.")


class ImagesApiEngine:
    capabilities = Capabilities(reference_images=True, structure_guide=True)
    # Called before each paid request; raises when the daily limit is reached.
    spend: Callable[[], None] = staticmethod(uncounted_spend)

    def __init__(self, name: str, config: Config):
        self.name = name
        self.config = config
        self.opencode = name == "opencode-api"
        self.provider = "opencode" if self.opencode else "openai"
        self.settings = config.opencode if self.opencode else config.openai

    @property
    def model(self) -> str:
        return self.settings.image_model

    def _problem(self, model: str) -> str | None:
        if not self.config.engines.allow_metered:
            return "paid engine: set allow_metered = true under [engines]"
        if not self.config.api_key(self.provider):
            return f"no API key: set {self.provider} under [keys] in spriten.local.toml"
        if not model.startswith(("gpt-image-", "seedream-") if self.opencode else "gpt-image-"):
            return f"unsupported image model: {model}"
        return None

    def health(self) -> dict[str, Any]:
        """Local checks only; the key is tried when an image is made."""
        problem = self._problem(self.model)
        out: dict[str, Any] = {"engine": self.name, "ok": problem is None, "model": self.model, "metered": True}
        if problem:
            out["error"] = problem
        return out

    def _send(self, client: httpx.Client, req: ImageRequest, model: str) -> httpx.Response:
        prompt = _prompt(req)
        references = [Path(p) for p in req.reference_images][:_MAX_REFERENCES]
        wide = bool(req.width and req.height and req.width > 1.3 * req.height)
        base = f"{OPENCODE_BASE}/openai/v1" if self.opencode else "https://api.openai.com/v1"
        key = self.config.api_key(self.provider)
        headers = opencode_headers(prompt) if self.opencode else {"user-agent": f"spriten/{__version__}"}
        headers["authorization"] = f"Bearer {key}"
        if self.opencode and model.startswith("seedream-"):
            body: dict[str, Any] = {
                "model": model,
                "prompt": prompt,
                "resolution": "1K",
                "aspect_ratio": "16:9" if wide else "1:1",
                "output_format": "png",
            }
            if references:
                body["input_references"] = [
                    {"type": "image_url", "image_url": {"url": _data_url(p)}} for p in references
                ]
            return client.post(f"{OPENCODE_BASE}/openrouter/api/v1/images", headers=headers, json=body)
        fields = {
            "model": model,
            "prompt": prompt,
            "size": "1536x864" if wide else "1024x1024",
            "quality": self.settings.quality,
            "output_format": "png",
        }
        if references:
            files = [("image[]", (p.name, p.read_bytes(), "image/png")) for p in references]
            return client.post(f"{base}/images/edits", headers=headers, data=fields, files=files)
        return client.post(f"{base}/images/generations", headers=headers, json=fields)

    def generate(self, req: ImageRequest) -> RawImage:
        model = req.model or self.model
        problem = self._problem(model)
        if problem:
            raise EngineError("ENGINE_UNAVAILABLE", f"{self.name}: {problem}")
        for ref in req.reference_images:
            if not Path(ref).is_file():
                raise EngineError("VALIDATION_FAILED", f"reference image missing: {ref}")
        self.spend()
        started = time.monotonic()
        try:
            with httpx.Client(timeout=_TIMEOUT_S) as client:
                resp = self._send(client, req, model)
        except httpx.HTTPError as exc:
            raise EngineError(
                "ENGINE_ERROR", f"{self.name} is not reachable ({type(exc).__name__})", retryable=True
            ) from None
        if resp.status_code >= 400:
            raise _http_error(self.name, resp.status_code)
        try:
            body = resp.json()
            data = base64.b64decode(body["data"][0]["b64_json"], validate=True)
            with Image.open(io.BytesIO(data)) as img:
                img.load()
                req.out_dir.mkdir(parents=True, exist_ok=True)
                path = Path(req.out_dir) / req.filename
                img.save(path, format="PNG")
                width, height, mode = img.width, img.height, img.mode
        except (ValueError, KeyError, IndexError, TypeError, OSError, binascii.Error) as exc:
            raise EngineError(
                "INVALID_OUTPUT", f"{self.name} returned no usable image ({type(exc).__name__})", retryable=True
            ) from None
        usage = body.get("usage") or {}
        cost = usage.get("cost")
        return RawImage(
            path=path,
            engine=self.name,
            model=model,
            width=width,
            height=height,
            duration_s=time.monotonic() - started,
            tokens=usage.get("total_tokens"),
            mode=mode,
            engine_meta={"networkUsed": True, "costUsd": cost if isinstance(cost, (int, float)) else None},
        )
