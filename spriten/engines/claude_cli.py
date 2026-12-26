"""Claude text/vision helper through the Claude Code CLI and its own sign-in."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any

from .claude_api import ClaudeApiEngine, OnCall

_SYSTEM = "You analyze game art. Answer only with what is asked for."


class ClaudeCliError(RuntimeError):
    pass


def _env() -> dict[str, str]:
    """Without API keys, which Claude Code would use (and bill) instead of the sign-in."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE"))}
    if "CLAUDE_CONFIG_DIR" in os.environ:
        env["CLAUDE_CONFIG_DIR"] = os.environ["CLAUDE_CONFIG_DIR"]
    env["MAX_THINKING_TOKENS"] = "0"
    return env


class ClaudeCliEngine(ClaudeApiEngine):
    """Same requests as the API helper; only the transport differs."""

    name = "claude-cli"

    def available(self) -> bool:
        return bool(self.model() and shutil.which(self.config.claude.binary))

    def probe(self, on_call: OnCall) -> dict[str, Any]:
        """Check for a Claude subscription sign-in; sends nothing to the model.

        Console accounts and cloud providers are billed per use, so they are refused.
        """
        try:
            run = subprocess.run(
                [self.config.claude.binary, "auth", "status"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=20,
                env=_env(),
            )
            status = json.loads(run.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "error": type(exc).__name__}
        if (
            status.get("loggedIn") is True
            and status.get("authMethod") == "claude.ai"
            and status.get("apiProvider") == "firstParty"
        ):
            return {"ok": True, "model": self.model()}
        return {"ok": False, "error": "not signed in with a Claude subscription"}

    def _messages(self, content: Any, on_call: OnCall, *, max_tokens: int = 256) -> str:
        # The CLI has no output limit option, so max_tokens does not apply.
        model = self.model()
        cmd = [
            self.config.claude.binary,
            "-p",
            "--safe-mode",  # none of the user's hooks, skills or instructions
            "--strict-mcp-config",
            "--tools",
            "",
            "--no-session-persistence",
            "--model",
            model,
            "--system-prompt",
            _SYSTEM,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
        ]
        message = {"type": "user", "message": {"role": "user", "content": content}}
        call: dict[str, Any] = {"model": model, "tokens": None, "error": None}
        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="spriten-claude-") as cwd:
                run = subprocess.run(
                    cmd,
                    input=json.dumps(message) + "\n",
                    capture_output=True,
                    text=True,
                    timeout=120,
                    env=_env(),
                    cwd=cwd,
                )
            events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
            result = next((e for e in reversed(events) if e.get("type") == "result"), None)
            if result is None:
                raise ClaudeCliError(f"exit code {run.returncode}")
            if result.get("is_error"):
                raise ClaudeCliError(f"HTTP {result.get('api_error_status') or 'unknown'}")
            usage = result.get("usage") or {}
            call["tokens"] = sum(
                int(usage.get(k) or 0)
                for k in (
                    "input_tokens",
                    "cache_creation_input_tokens",
                    "cache_read_input_tokens",
                    "output_tokens",
                )
            )
            return str(result.get("result") or "")
        except Exception as exc:
            # Other messages may quote the command or its output.
            call["error"] = f"claude: {exc}" if isinstance(exc, ClaudeCliError) else type(exc).__name__
            raise
        finally:
            call["durationMs"] = round((time.monotonic() - started) * 1000)
            on_call(call)
