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
    packItems: int | None = None,
    packType: str | None = None,
):
    """Start a sprite generation job or item pack (packItems 1-8, needs variantCount 1)."""
    body: dict[str, Any] = {
        "prompt": prompt,
        "projectId": projectId,
        "variantCount": variantCount,
        "noBase": noBase,
        "skipBgRemoval": skipBgRemoval,
    }
    if packItems is not None:
        body["packItems"] = packItems
    if packType is not None:
        body["packType"] = packType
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


# --- style previews + style lock (Phase 2) -----------------------------
def _with_board_images(res: dict[str, Any]) -> Any:
    if not isinstance(res, dict):
        return res
    imgs = []
    for board in res.get("boards", []):
        if board.get("status") == "completed" and board.get("imagePath"):
            p = board["imagePath"]
            if Path(p).is_file():
                try:
                    imgs.append(Image(path=p))
                except Exception:
                    pass
        if len(imgs) >= 4:
            break
    return imgs + [res] if imgs else res


@mcp.tool()
def preview_project_style(
    projectId: str,
    description: str | None = None,
    count: int | None = None,
    refineFromPreviewId: str | None = None,
    instruction: str | None = None,
    requestId: str | None = None,
    referenceImageUrls: list[str] | None = None,
    spriteIds: list[str] | None = None,
):
    """Start a style preview batch (1-4 16:9 boards). Refine with refineFromPreviewId+instruction."""
    body: dict[str, Any] = {}
    if description is not None:
        body["description"] = description
    if count is not None:
        body["count"] = count
    if refineFromPreviewId is not None:
        body["refineFromPreviewId"] = refineFromPreviewId
    if instruction is not None:
        body["instruction"] = instruction
    if requestId is not None:
        body["requestId"] = requestId
    if referenceImageUrls is not None:
        body["referenceImageUrls"] = referenceImageUrls
    if spriteIds is not None:
        body["spriteIds"] = spriteIds
    return _request("POST", f"/v1/projects/{projectId}/style/previews", json_body=body)


@mcp.tool()
def get_project_style_previews(projectId: str, batchId: str | None = None):
    """Poll style preview boards. Completed boards are returned inline as images plus JSON."""
    params = {"batchId": batchId} if batchId else None
    res = _request("GET", f"/v1/projects/{projectId}/style/previews", params=params)
    return _with_board_images(res)


@mcp.tool()
def set_project_style(
    projectId: str,
    previewId: str | None = None,
    spriteId: str | None = None,
    referenceImageUrl: str | None = None,
    description: str | None = None,
    requestId: str | None = None,
):
    """Lock the project style from exactly one of previewId, spriteId, referenceImageUrl, description."""
    body: dict[str, Any] = {}
    for key, value in (
        ("previewId", previewId),
        ("spriteId", spriteId),
        ("referenceImageUrl", referenceImageUrl),
        ("description", description),
        ("requestId", requestId),
    ):
        if value is not None:
            body[key] = value
    return _request("POST", f"/v1/projects/{projectId}/style", json_body=body)


@mcp.tool()
def get_project_style(projectId: str):
    """Get project style: status, palette, style bible, reference image and 6 material swatches."""
    return _request("GET", f"/v1/projects/{projectId}/style")


# --- animations + exports (Phase 2) ------------------------------------
@mcp.tool()
def generate_animation(
    spriteId: str,
    type: str,
    archetype: str | None = None,
    direction: str | None = None,
    weaponHand: str | None = None,
    weaponType: str | None = None,
    hasShield: bool | None = None,
    quality: str | None = None,
    idlePreset: str | None = None,
    customDescription: str | None = None,
    frameCount: int | None = None,
    fps: int | None = None,
    smoothFrames: int | None = None,
    resolution: str | None = None,
    normalizeSize: bool | None = None,
    requestId: str | None = None,
):
    """Start an animation job for a sprite. Poll get_animation."""
    body: dict[str, Any] = {"type": type}
    for key, value in (
        ("archetype", archetype),
        ("direction", direction),
        ("weaponHand", weaponHand),
        ("weaponType", weaponType),
        ("hasShield", hasShield),
        ("quality", quality),
        ("idlePreset", idlePreset),
        ("customDescription", customDescription),
        ("frameCount", frameCount),
        ("fps", fps),
        ("smoothFrames", smoothFrames),
        ("resolution", resolution),
        ("normalizeSize", normalizeSize),
        ("requestId", requestId),
    ):
        if value is not None:
            body[key] = value
    return _request("POST", f"/v1/sprites/{spriteId}/animations", json_body=body)


@mcp.tool()
def get_animation(animationId: str):
    """Poll an animation. Returns sheet/atlas/gif/frames JSON plus an inline sheet PNG."""
    res = _request("GET", f"/v1/animations/{animationId}")
    return _with_image(res, "sheet")


@mcp.tool()
def process_animation(animationId: str, mode: str):
    """Non-destructive post-process: mode stabilize|tight|aggressive."""
    return _request("POST", f"/v1/animations/{animationId}/process", json_body={"mode": mode})


@mcp.tool()
def list_sprite_animations(spriteId: str):
    """List all animations for a sprite (latest per type+direction flagged isLatest)."""
    return _request("GET", f"/v1/sprites/{spriteId}/animations")


@mcp.tool()
def export_character_package(
    spriteId: str,
    engine: str = "godot",
    animations: list[str] | None = None,
):
    """Build a ZIP character package (godot|phaser|unity|gamemaker|rpgmaker-mz)."""
    body: dict[str, Any] = {"engine": engine}
    if animations is not None:
        body["animations"] = animations
    return _request("POST", f"/v1/sprites/{spriteId}/package", json_body=body)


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
