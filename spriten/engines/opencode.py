"""What every OpenCode Console request needs.

https://opencode.ai/docs/console/harnesses#sessions
"""

from __future__ import annotations

import hashlib

from .. import __version__

OPENCODE_BASE = "https://opencode.ai/inference"


def opencode_headers(conversation: str) -> dict[str, str]:
    """`conversation` is anything that stays the same when a request is repeated."""
    digest = hashlib.sha256(conversation.encode("utf-8")).hexdigest()[:26]
    return {"user-agent": f"spriten/{__version__}", "x-opencode-session": f"ses_{digest}"}
