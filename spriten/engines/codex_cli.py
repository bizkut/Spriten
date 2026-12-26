"""Codex CLI image engine adapter.

Runs `codex exec` with the built-in image_generation feature using the existing
ChatGPT login managed by `codex login` (~/.codex/auth.json is never read here).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

from ..config import CodexConfig
from .base import Capabilities, EngineError, ImageRequest, RawImage

DEFAULT_GENERATED_ROOT = Path.home() / ".codex" / "generated_images"

_SESSION_RE = re.compile(r"session id:\s*(\S+)")
_TOKENS_RE = re.compile(r"tokens used[:\s]*\n?\s*([\d,]+)", re.IGNORECASE)
_PNG_PATH_RE = re.compile(r"(/[^\s\[\]()\"']+?\.png)")


def build_prompt(prompt: str, filename: str, reference_notes: list[str] | None = None) -> str:
    """Build the instruction passed to codex exec. Prompt text stays before any -i.

    The harness collects the image from ~/.codex/generated_images itself, so the
    agent must NOT try to copy/re-encode/base64 image bytes through shell commands
    (that path failed in bench p04_chest). `filename` is kept for traceability only.
    """
    parts = ["Use your image generation tool to create ONE image.", "", prompt.strip()]
    notes = list(reference_notes or [])
    if notes:
        parts.append("")
        parts.append("Reference images, in order:")
        for i, note in enumerate(notes, start=1):
            parts.append(f"- IMAGE {i}: {note.strip() or 'reference image'}")
    parts.append("")
    parts.append(
        f"The image tool saves the image automatically (the harness collects it as {filename}). "
        "Do not copy, re-encode, base64-encode or inline the image data yourself."
    )
    parts.append("After generating, print the saved image path and its pixel size.")
    return "\n".join(parts)


def build_command(
    binary: str,
    model: str,
    sandbox: str,
    prompt: str,
    reference_images: list[Path] | None = None,
    *,
    daybreak: bool = False,
) -> list[str]:
    """Build the codex exec argv. The prompt precedes -i because -i consumes values.

    `-c daybreak=false` overrides a global Codex config that enables Daybreak (which
    is unavailable for gpt-6.1-terra and breaks image_generation).
    """
    cmd = [
        binary,
        "exec",
        "-c",
        f"daybreak={'true' if daybreak else 'false'}",
        "-m",
        model,
        "-s",
        sandbox,
        "--skip-git-repo-check",
        prompt,
    ]
    for ref in reference_images or []:
        cmd.extend(["-i", str(Path(ref).resolve())])
    return cmd


def parse_session_id(text: str) -> str | None:
    m = _SESSION_RE.search(text or "")
    return m.group(1) if m else None


def parse_tokens_used(text: str) -> int | None:
    matches = _TOKENS_RE.findall(text or "")
    if not matches:
        return None
    try:
        return int(matches[-1].replace(",", ""))
    except ValueError:
        return None


def parse_feature_enabled(listing: str, feature: str = "image_generation") -> bool | None:
    """Parse `codex features list`; returns True/False or None if the feature is absent."""
    for line in (listing or "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == feature:
            state = parts[-1].lower()
            if state in ("true", "false"):
                return state == "true"
    return None


def map_failure(returncode: int, output: str) -> EngineError:
    low = (output or "").lower()
    if any(
        k in low
        for k in ("not logged in", "please log in", "unauthorized", "authentication", "invalid api key", " 401")
    ):
        return EngineError(
            "PROVIDER_AUTH",
            "codex CLI is not authenticated",
            hint="Run `codex login status`; if needed `codex login`.",
        )
    if any(k in low for k in ("rate limit", "too many requests", " 429", "usage limit", "quota")):
        return EngineError(
            "RATE_LIMITED",
            "codex CLI reported a rate/usage limit",
            hint="Wait or retry later; fall back to another engine if configured.",
            retryable=True,
        )
    tail = " | ".join(line.strip() for line in (output or "").strip().splitlines()[-4:])
    return EngineError(
        "ENGINE_ERROR",
        f"codex exec failed (exit {returncode}): {tail or 'no output'}",
        hint="Check `codex login status` and rerun; see log next to the output.",
        retryable=True,
    )


def inspect_png(path: Path) -> tuple[int, int, str, str]:
    """Validate the output contract: readable PNG. Returns (width, height, mode, format)."""
    try:
        with Image.open(path) as img:
            img.load()
            fmt = img.format
            width, height = img.size
            mode = img.mode
    except Exception as exc:  # unreadable/corrupt output
        raise EngineError(
            "INVALID_OUTPUT",
            f"generated file is not a readable image: {exc}",
            hint="Retry.",
            retryable=True,
        ) from exc
    if fmt != "PNG":
        raise EngineError(
            "INVALID_OUTPUT",
            f"expected PNG output, got {fmt or 'unknown format'}",
            hint="Retry; the adapter must return a PNG (convert or regenerate).",
            retryable=True,
        )
    return width, height, mode, fmt


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def is_valid_png_candidate(path: Path) -> bool:
    """Cheap on-disk check used before trusting a candidate (skips empty files)."""
    try:
        if not path.is_file() or path.stat().st_size < 8:
            return False
        with path.open("rb") as fh:
            return fh.read(8) == _PNG_MAGIC
    except OSError:
        return False


def find_generated_image(
    workdir: Path,
    filename: str,
    session: str | None,
    generated_root: Path,
    started_ts: float,
    output_text: str = "",
) -> Path | None:
    """Locate the produced PNG.

    Order: requested workdir file -> workdir PNGs -> paths printed by codex ->
    session dir under ~/.codex/generated_images -> newest generated PNG since
    start. Every candidate must be a non-empty file with a PNG signature, so an
    empty placeholder (bench p04) is skipped instead of failing the run.
    """
    candidates: list[Path] = []

    def add(p: Path) -> None:
        candidates.append(p)

    add(workdir / filename)
    for p in sorted(workdir.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True):
        add(p)
    for m in _PNG_PATH_RE.findall(output_text or ""):
        cand = Path(m)
        if cand.is_file() and cand.stat().st_mtime >= started_ts - 2:
            add(cand)
    if session:
        sdir = generated_root / session
        if sdir.is_dir():
            for p in sorted(sdir.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True):
                add(p)
    if generated_root.is_dir():
        for p in sorted(
            generated_root.glob("*/*.png"), key=lambda p: p.stat().st_mtime, reverse=True
        ):
            if p.stat().st_mtime >= started_ts - 2:
                add(p)

    for cand in candidates:
        if is_valid_png_candidate(cand):
            return cand
    return None


class CodexCliEngine:
    name = "codex-cli"
    capabilities = Capabilities(
        seed=False,
        negative_prompt=False,
        reference_images=True,
        structure_guide=True,
        rgba=False,
        deterministic=False,
    )

    def __init__(self, cfg: CodexConfig, generated_root: Path | None = None):
        self.cfg = cfg
        self.generated_root = Path(generated_root) if generated_root else DEFAULT_GENERATED_ROOT
        self._sem = threading.Semaphore(max(1, cfg.max_concurrency))
        self._version: str | None = None

    # -- health ---------------------------------------------------------
    def version(self) -> str | None:
        if self._version is not None:
            return self._version
        try:
            proc = subprocess.run(
                [self.cfg.binary, "--version"],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode == 0:
            self._version = (proc.stdout or proc.stderr).strip().splitlines()[0]
        return self._version

    def health(self) -> dict[str, Any]:
        report: dict[str, Any] = {"engine": self.name, "ok": False, "binary": self.cfg.binary}
        try:
            ver = subprocess.run(
                [self.cfg.binary, "--version"], capture_output=True, text=True, timeout=15
            )
        except OSError as exc:
            report["error"] = f"binary not runnable: {exc}"
            return report
        except subprocess.TimeoutExpired:
            report["error"] = "`codex --version` timed out"
            return report
        report["version"] = (ver.stdout or ver.stderr).strip()
        if ver.returncode != 0:
            report["error"] = f"`codex --version` exited {ver.returncode}"
            return report

        login = subprocess.run(
            [self.cfg.binary, "login", "status"], capture_output=True, text=True, timeout=20
        )
        login_text = ((login.stdout or "") + (login.stderr or "")).strip()
        report["login"] = login_text
        logged_in = login.returncode == 0 and "logged in" in login_text.lower()

        feats = subprocess.run(
            [self.cfg.binary, "features", "list"], capture_output=True, text=True, timeout=20
        )
        feat = parse_feature_enabled(feats.stdout or "", "image_generation")
        report["image_generation"] = feat

        report["ok"] = bool(logged_in and feat is True)
        if not logged_in:
            report["error"] = "not logged in (run `codex login`)"
        elif feat is not True:
            report["error"] = (
                "image_generation feature missing or disabled"
                if feat is None
                else "image_generation feature is disabled"
            )
        return report

    # -- generation -----------------------------------------------------
    def generate(self, req: ImageRequest) -> RawImage:
        out_dir = Path(req.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for ref in req.reference_images:
            if not Path(ref).is_file():
                raise EngineError(
                    "VALIDATION_FAILED", f"reference image missing: {ref}", hint="Pass existing PNG paths"
                )

        model = req.model or self.cfg.model
        prompt = build_prompt(req.prompt, req.filename, req.reference_notes)
        cmd = build_command(
            self.cfg.binary,
            model,
            self.cfg.sandbox,
            prompt,
            req.reference_images,
            daybreak=self.cfg.daybreak,
        )

        workdir = out_dir / f".codex-work-{uuid.uuid4().hex[:8]}"
        workdir.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        started_ts = time.time()
        combined = ""
        try:
            with self._sem:
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(workdir),
                        # codex reads a piped stdin to its end; a service's stdin never ends.
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=self.cfg.timeout_s,
                        env=os.environ.copy(),
                    )
                except FileNotFoundError as exc:
                    raise EngineError(
                        "ENGINE_UNAVAILABLE",
                        f"codex binary not found: {self.cfg.binary}",
                        hint="Install the Codex CLI or fix [codex].binary in spriten.toml.",
                    ) from exc
                except subprocess.TimeoutExpired as exc:
                    duration = time.monotonic() - started
                    partial = ""
                    if exc.stdout:
                        partial += exc.stdout if isinstance(exc.stdout, str) else exc.stdout.decode(errors="replace")
                    if exc.stderr:
                        partial += exc.stderr if isinstance(exc.stderr, str) else exc.stderr.decode(errors="replace")
                    self._write_log(out_dir, req.filename, partial)
                    raise EngineError(
                        "TIMEOUT",
                        f"codex exec exceeded {self.cfg.timeout_s:.0f}s",
                        hint="Retry, or raise [codex].timeout_s.",
                        retryable=True,
                    ) from exc

            duration = time.monotonic() - started
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            self._write_log(out_dir, req.filename, combined)
            if proc.returncode != 0:
                raise map_failure(proc.returncode, combined)

            session = parse_session_id(combined)
            tokens = parse_tokens_used(combined)
            found = find_generated_image(
                workdir, req.filename, session, self.generated_root, started_ts, combined
            )
            if found is None:
                raise EngineError(
                    "INVALID_OUTPUT",
                    "codex exec finished without producing a PNG",
                    hint="Check the log; retry or use a more explicit prompt.",
                    retryable=True,
                )

            final_path = out_dir / req.filename
            if found.resolve() != final_path.resolve():
                shutil.copy2(found, final_path)
            width, height, mode, fmt = inspect_png(final_path)

            today = time.strftime("%Y-%m-%d")
            return RawImage(
                path=final_path,
                engine=self.name,
                model=model,
                width=width,
                height=height,
                duration_s=duration,
                session=session,
                tokens=tokens,
                mode=mode,
                engine_meta={
                    "format": fmt,
                    "returncode": proc.returncode,
                    "log": str(out_dir / f"{Path(req.filename).stem}.log.txt"),
                    "generated_at": today,
                    "reference_images": [str(Path(r)) for r in req.reference_images],
                },
            )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    @staticmethod
    def _write_log(out_dir: Path, filename: str, text: str) -> None:
        try:
            (out_dir / f"{Path(filename).stem}.log.txt").write_text(text, encoding="utf-8")
        except OSError:
            pass
