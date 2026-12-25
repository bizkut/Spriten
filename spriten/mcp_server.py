"""Spriten MCP server (stdio) — thin proxy to the local daemon HTTP API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import Image, MCPServer

from . import __version__
from .api_operations import call_operation, describe_operation, list_operations
from .config import load_config

mcp = MCPServer(
    name="spriten-local",
    instructions=(
        "Local Sprixen-compatible game asset generator. Check get_status first. "
        "Create one style-locked project per game, then generate sprites and poll "
        "get_generation until it finishes; variants include file paths, URLs and a "
        "contact sheet image. No credits: usage is tracked per engine."
    ),
    version=__version__,
)

_DEPRECATION_HINT = {
    "action": "start_daemon",
    "details": {"command": "uv run spriten serve"},
}


def _dep_error() -> dict[str, Any]:
    cfg = load_config()
    return {
        "statusCode": 503,
        "message": f"spriten daemon is not reachable at {cfg.base_url}; start it with `spriten serve`",
        "error": "Service Unavailable",
        "code": "DEPENDENCY_UNAVAILABLE",
        "hint": _DEPRECATION_HINT,
        "retryable": True,
    }


def _request(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = load_config()
    try:
        with httpx.Client(base_url=cfg.base_url, timeout=60.0) as client:
            resp = client.request(method, path, params=params, json=json_body)
    except httpx.HTTPError:
        return _dep_error()
    try:
        data = resp.json()
    except ValueError:
        return {
            "statusCode": resp.status_code,
            "code": "ENGINE_ERROR",
            "message": f"unexpected non-JSON response ({resp.status_code}): {resp.text[:300]}",
            "hint": {"action": "check_daemon"},
        }
    return data


def _with_image(res: dict[str, Any], file_ref_field: str = "contactSheet") -> Any:
    if not isinstance(res, dict):
        return res
    ref = res.get(file_ref_field)
    if isinstance(ref, dict):
        p = ref.get("path")
        if p and Path(p).is_file():
            try:
                return [Image(path=p), res]
            except Exception:
                pass
    return res


# --- status / engines / usage ------------------------------------------
@mcp.tool()
def get_status():
    """Local engine health, queue, measured usage and disk. Replaces Sprixen credits."""
    return _request("GET", "/v1/status")


@mcp.tool()
def get_credits():
    """Alias of get_status: local engine/queue/usage state (no credits are sold)."""
    return _request("GET", "/v1/credits")


@mcp.tool()
def list_engines():
    """List configured image engines, capabilities and health."""
    return _request("GET", "/v1/engines")


@mcp.tool()
def get_usage(since: str | None = None):
    """Usage ledger summary (since: '30m', '24h', '7d', ISO timestamp or omit for all)."""
    params = {"since": since} if since else None
    return _request("GET", "/v1/usage", params=params)


# --- projects ----------------------------------------------------------
@mcp.tool()
def list_projects():
    """List style-locked projects."""
    return _request("GET", "/v1/projects")


@mcp.tool()
def get_project(projectId: str):
    """Get one project by id."""
    return _request("GET", f"/v1/projects/{projectId}")


@mcp.tool()
def create_project(
    name: str,
    description: str | None = None,
    artStyle: str | None = None,
    resolution: str | None = None,
    viewAngle: str | None = None,
    pixelPerfect: str | None = None,
    palette: list[str] | None = None,
    seed: int | None = None,
    engine: str | None = None,
    localOnly: bool | None = None,
):
    """Create a style-locked project (artStyle, resolution, viewAngle, palette, engine)."""
    body: dict[str, Any] = {"name": name}
    if description is not None:
        body["description"] = description
    if artStyle is not None:
        body["artStyle"] = artStyle
    if resolution is not None:
        body["resolution"] = resolution
    if viewAngle is not None:
        body["viewAngle"] = viewAngle
    if pixelPerfect is not None:
        body["pixelPerfect"] = pixelPerfect
    if palette is not None:
        body["palette"] = palette
    if seed is not None:
        body["seed"] = seed
    if engine is not None:
        body["engine"] = engine
    if localOnly is not None:
        body["localOnly"] = localOnly
    return _request("POST", "/v1/projects", json_body=body)


# --- sprites -----------------------------------------------------------
@mcp.tool()
def generate_sprite(
    prompt: str,
    projectId: str,
    variantCount: int = 1,
    resolution: str | None = None,
    noBase: bool = False,
    skipBgRemoval: bool = False,
    pixelPerfect: str | None = None,
    seed: int | None = None,
    model: str | None = None,
    engine: str | None = None,
    requestId: str | None = None,
    webhookUrl: str | None = None,
):
    """Start a sprite generation job. Returns generationId; poll get_generation."""
    body: dict[str, Any] = {
        "prompt": prompt,
        "projectId": projectId,
        "variantCount": variantCount,
        "noBase": noBase,
        "skipBgRemoval": skipBgRemoval,
    }
    if resolution is not None:
        body["resolution"] = resolution
    if pixelPerfect is not None:
        body["pixelPerfect"] = pixelPerfect
    if seed is not None:
        body["seed"] = seed
    if model is not None:
        body["model"] = model
    if engine is not None:
        body["engine"] = engine
    if requestId is not None:
        body["requestId"] = requestId
    if webhookUrl is not None:
        body["webhookUrl"] = webhookUrl
    return _request("POST", "/v1/generations", json_body=body)


@mcp.tool()
def get_generation(generationId: str):
    """Poll a generation. Returns status, variants, URLs, and an inline contact sheet PNG."""
    res = _request("GET", f"/v1/generations/{generationId}")
    return _with_image(res)


@mcp.tool()
def list_sprites(projectId: str | None = None):
    """List generated sprites (optionally for one project)."""
    params = {"projectId": projectId} if projectId else None
    return _request("GET", "/v1/sprites", params=params)


@mcp.tool()
def select_sprite_variant(
    spriteId: str | None = None,
    variantId: str | None = None,
    generationId: str | None = None,
    index: int | None = None,
):
    """Select a variant as final (variantId or 1-based index; spriteId or generationId)."""
    body: dict[str, Any] = {}
    if spriteId is not None:
        body["spriteId"] = spriteId
    if variantId is not None:
        body["variantId"] = variantId
    if generationId is not None:
        body["generationId"] = generationId
    if index is not None:
        body["index"] = index
    return _request("POST", "/v1/generations/select", json_body=body)


# --- generic API bridge ------------------------------------------------
@mcp.tool()
def list_api_operations(search: str | None = None, page: int = 1):
    """Search the local REST operations exposed through call_api."""
    return list_operations(search, page)


@mcp.tool()
def describe_api_operation(operationId: str):
    """Describe one operation (method, path, params, body fields)."""
    return describe_operation(operationId)


@mcp.tool()
def call_api(
    operationId: str,
    pathParams: dict[str, Any] | None = None,
    query: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
):
    """Execute a REST operation by operationId (or 'METHOD /path')."""
    return call_operation(operationId, pathParams, query, body, _request)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
