"""Optional Claude API text/vision helper (metered; gated by allow_metered)."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from ..config import Config

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)

# Called once per request sent: {model, tokens, durationMs, error}.
OnCall = Callable[[dict[str, Any]], None]


def _safe_error(exc: Exception) -> str:
    """Error type and HTTP status only: the message can quote the API key header."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


class ClaudeApiEngine:
    name = "claude-api"
    endpoint = "https://api.anthropic.com/v1/messages"

    def __init__(self, config: Config):
        self.config = config

    def _key(self) -> str | None:
        return os.environ.get("ANTHROPIC_API_KEY")

    def model(self) -> str:
        return os.environ.get("SPRITEN_CLAUDE_MODEL") or self.config.claude.model

    def available(self) -> bool:
        return bool(self._key() and self.model())

    def _messages(self, content: Any, on_call: OnCall, *, max_tokens: int = 256) -> str:
        key = self._key()
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        payload: dict[str, Any] = {
            "model": self.model(),
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        call: dict[str, Any] = {"model": payload["model"], "tokens": None, "error": None}
        started = time.monotonic()
        try:
            resp = httpx.post(self.endpoint, headers=headers, json=payload, timeout=60.0)
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            call["tokens"] = int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0)
        except Exception as exc:
            call["error"] = _safe_error(exc)
            raise
        finally:
            call["durationMs"] = round((time.monotonic() - started) * 1000)
            on_call(call)
        parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        return "".join(parts)

    def probe(self, on_call: OnCall) -> dict[str, Any]:
        if not self.available():
            return {"ok": False, "error": "key or model missing"}
        try:
            self._messages("ping", on_call, max_tokens=1)
            return {"ok": True, "model": self.model()}
        except Exception as exc:
            return {"ok": False, "error": _safe_error(exc)}

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        text = text.strip()
        if text.startswith("```"):
            text = text.strip("`")
        m = _JSON_BLOCK.search(text)
        if not m:
            return {}
        try:
            data = json.loads(m.group(0))
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def _image_content(self, image_path: Path, prompt: str) -> list[dict[str, Any]]:
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        return [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": b64},
            },
            {"type": "text", "text": prompt},
        ]

    def describe_board(self, image_path: Path, prompt: str, on_call: OnCall) -> dict[str, Any]:
        text = self._messages(self._image_content(image_path, prompt), on_call, max_tokens=300)
        return self._parse_json(text)

    def style_bible_hints(
        self, image_path: Path, base_bible: dict[str, Any], on_call: OnCall
    ) -> dict[str, Any]:
        prompt = (
            "Analyze this game art style board. Return ONLY a JSON object with optional keys: "
            "shading, dither, filter, proportions (short strings), texelDensity (integer), "
            "promptBlock (string, at most 40 words: how things are drawn, i.e. technique, line work, "
            "color mood and light; it is added to the prompt of every later asset, so never name "
            "objects, characters, plants or places from the board), "
            "negativeBlock (string: rendering traits to avoid), "
            "outline {style, color, width}, light {dir, contrast}. Keep it short and consistent "
            f"with this base style: {json.dumps({k: base_bible.get(k) for k in ('artStyle', 'outline', 'shading', 'light')})}"
        )
        text = self._messages(self._image_content(image_path, prompt), on_call, max_tokens=500)
        return self._parse_json(text)
