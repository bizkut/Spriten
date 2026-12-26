"""Google Antigravity CLI (`agy`) image engine, using its own sign-in.

Runs the unmodified CLI in headless mode, which Google's terms allow for other tools.
The CLI is an agent: its image tool saves a JPEG in the conversation's folder.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image

from ..config import AgyConfig
from .base import Capabilities, EngineError, ImageRequest, RawImage

DEFAULT_BRAIN = Path.home() / ".gemini" / "antigravity-cli" / "brain"
_CONVERSATION = re.compile(r"[0-9a-fA-F-]{8,64}")
_QUOTA = re.compile(r"RESOURCE_?EXHAUSTED|\b429\b|exhausted your capacity|quota", re.IGNORECASE)
# The agent rewords the message, e.g. "reset after `4h54m14s`".
_RESET = re.compile(r"\breset\w*\b\D{0,20}((?:\d+[hms])+)", re.IGNORECASE)


def _reset_seconds(text: str) -> int:
    """'reset after 4h56m37s' -> seconds; half an hour when not stated."""
    m = _RESET.search(text)
    if not m:
        return 1800
    units = {"h": 3600, "m": 60, "s": 1}
    return sum(int(n) * units[u] for n, u in re.findall(r"(\d+)([hms])", m.group(1).lower()))


class AgyCliEngine:
    name = "agy-cli"
    capabilities = Capabilities(reference_images=True, structure_guide=True)

    def __init__(self, cfg: AgyConfig, brain: Path = DEFAULT_BRAIN):
        self.cfg = cfg
        self.brain = Path(brain)
        self._sem = threading.Semaphore(max(1, cfg.max_concurrency))
        self._blocked_until = 0.0

    def _blocked(self) -> str | None:
        left = self._blocked_until - time.time()
        if left <= 0:
            return None
        return f"Google's image quota is used up until about {time.strftime('%H:%M', time.localtime(self._blocked_until))}"

    def health(self) -> dict[str, Any]:
        report: dict[str, Any] = {"engine": self.name, "ok": False, "binary": self.cfg.binary}
        if not shutil.which(self.cfg.binary):
            report["error"] = f"`{self.cfg.binary}` is not installed"
            return report
        blocked = self._blocked()
        if blocked:
            report["error"] = blocked
            return report
        try:
            # Shows the account's quota; fails when signed out, without opening a browser.
            run = subprocess.run(
                [self.cfg.binary, "usage"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            report["error"] = f"`agy usage` failed: {type(exc).__name__}"
            return report
        if run.returncode != 0:
            report["error"] = "not signed in (run `agy login`)"
            return report
        report["ok"] = True
        return report

    def _prompt(self, req: ImageRequest, references: list[str]) -> str:
        wide = bool(req.width and req.height and req.width > 1.3 * req.height)
        parts = [
            "Use only your image generation tool to create exactly ONE image, then stop. "
            "Do not run commands and do not create, edit or copy files.",
            f"Aspect ratio: {'16:9' if wide else '1:1'}.",
        ]
        if references:
            parts.append("Pass these files from the current folder to the tool as reference images:")
            notes = [*(req.reference_notes or []), *[""] * len(references)]
            parts += [f"- {name}: {note.strip() or 'reference'}" for name, note in zip(references, notes)]
        parts += ["The image:", req.prompt.strip()]
        return "\n".join(parts)

    def _run(self, req: ImageRequest) -> dict[str, Any]:
        # An empty working folder: the agent sees the references and nothing else.
        with tempfile.TemporaryDirectory(prefix="spriten-agy-") as cwd:
            names = []
            for i, ref in enumerate(req.reference_images, start=1):
                names.append(f"reference-{i}.png")
                shutil.copyfile(ref, Path(cwd) / names[-1])
            cmd = [
                self.cfg.binary,
                "-p",
                self._prompt(req, names),
                "--disable-slash-commands",
                "--settings",
                '{"agentMode": ""}',  # ask before commands and edits; headless runs then refuse them
                "--output-format",
                "json",
                "--print-timeout",
                f"{int(self.cfg.timeout_s)}s",
            ]
            if req.model or self.cfg.model:
                cmd += ["--model", req.model or self.cfg.model]
            try:
                run = subprocess.run(
                    cmd,
                    cwd=cwd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=self.cfg.timeout_s + 30,
                )
            except FileNotFoundError:
                raise EngineError("ENGINE_UNAVAILABLE", f"`{self.cfg.binary}` is not installed") from None
            except subprocess.TimeoutExpired:
                raise EngineError(
                    "TIMEOUT", f"agy did not finish within {self.cfg.timeout_s:.0f}s", retryable=True
                ) from None
        try:
            return json.loads(run.stdout)
        except ValueError:
            if "sign in" in run.stderr.lower() or "authentication" in (run.stdout + run.stderr).lower():
                raise EngineError("PROVIDER_AUTH", "agy is not signed in", hint="Run `agy login`.") from None
            raise EngineError(
                "ENGINE_ERROR", f"agy failed (exit {run.returncode})", retryable=True
            ) from None

    def _find_image(self, conversation: str) -> Path | None:
        if not _CONVERSATION.fullmatch(conversation):
            return None
        images = [
            p
            for p in (self.brain / conversation).glob("*")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and p.stat().st_size > 0
        ]
        return max(images, key=lambda p: p.stat().st_mtime, default=None)

    def generate(self, req: ImageRequest) -> RawImage:
        for ref in req.reference_images:
            if not Path(ref).is_file():
                raise EngineError("VALIDATION_FAILED", f"reference image missing: {ref}")
        started = time.monotonic()
        with self._sem:
            blocked = self._blocked()
            if blocked:
                raise EngineError("RATE_LIMITED", blocked, hint="Use another engine until then.")
            result = self._run(req)
            image = self._find_image(str(result.get("conversation_id") or ""))
            if image is None:
                # The CLI reports SUCCESS even when its image tool failed; the text says why.
                said = f"{result.get('error') or ''} {result.get('response') or ''}"
                if _QUOTA.search(said):
                    self._blocked_until = time.time() + _reset_seconds(said)
                    raise EngineError("RATE_LIMITED", self._blocked() or "Google's image quota is used up", hint="Use another engine until then.")
                raise EngineError(
                    "INVALID_OUTPUT",
                    "agy finished without an image",
                    hint="The prompt may have been declined. Rephrase it or use another engine.",
                    retryable=True,
                )
        out = Path(req.out_dir) / req.filename
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(image) as img:
                img.load()
                img.convert("RGB").save(out, format="PNG")
                width, height = img.size
        except OSError as exc:
            raise EngineError("INVALID_OUTPUT", "agy saved an unreadable image", retryable=True) from exc
        return RawImage(
            path=out,
            engine=self.name,
            model=req.model or self.cfg.model or "agy",
            width=width,
            height=height,
            duration_s=time.monotonic() - started,
            session=result.get("conversation_id"),
            tokens=(result.get("usage") or {}).get("total_tokens"),
            mode="RGB",
            engine_meta={"networkUsed": True},
        )
