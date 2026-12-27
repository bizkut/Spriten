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
        with httpx.Client(base_url=cfg.base_url, timeout=240.0) as client:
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
def get_sprite(spriteId: str):
    """Get sprite details: variants (selected, palette, matteMethod), anchors and contact sheet."""
    res = _request("GET", f"/v1/sprites/{spriteId}")
    return _with_image(res, "contactSheet")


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


# --- tiles -------------------------------------------------------------
@mcp.tool()
def generate_tile(
    projectId: str,
    prompt: str,
    projection: str | None = None,
    kind: str | None = None,
    size: str | None = None,
    seamless: bool | None = None,
    name: str | None = None,
    packId: str | None = None,
    packName: str | None = None,
    seed: int | None = None,
    variantCount: int | None = None,
):
    """Generate a style-locked tile (seamless top-down or 2:1 isometric diamond) into a tile pack."""
    body: dict[str, Any] = {"projectId": projectId, "prompt": prompt}
    for key, value in (
        ("projection", projection),
        ("kind", kind),
        ("size", size),
        ("seamless", seamless),
        ("name", name),
        ("packId", packId),
        ("packName", packName),
        ("seed", seed),
        ("variantCount", variantCount),
    ):
        if value is not None:
            body[key] = value
    return _request("POST", "/v1/tile-packs/generate", json_body=body)


@mcp.tool()
def list_tile_packs(projectId: str | None = None):
    """List built-in style material tile packs and custom generated packs."""
    params = {"projectId": projectId} if projectId else None
    return _request("GET", "/v1/tile-packs", params=params)


# --- maps --------------------------------------------------------------
@mcp.tool()
def create_map(
    projectId: str,
    width: int,
    height: int,
    name: str | None = None,
    layout: str | None = None,
    method: str | None = None,
    seed: int | None = None,
    prompt: str | None = None,
    packId: str | None = None,
):
    """Deterministically compose a map (layers ground/decor/overlay/collision + preview)."""
    body: dict[str, Any] = {"projectId": projectId, "width": width, "height": height}
    for key, value in (
        ("name", name),
        ("layout", layout),
        ("method", method),
        ("seed", seed),
        ("prompt", prompt),
        ("packId", packId),
    ):
        if value is not None:
            body[key] = value
    return _request("POST", "/v1/maps", json_body=body)


@mcp.tool()
def list_maps(projectId: str | None = None):
    """List maps (optionally for one project)."""
    params = {"projectId": projectId} if projectId else None
    return _request("GET", "/v1/maps", params=params)


@mcp.tool()
def get_map(mapId: str):
    """Get a map with layers, tileset entries and an inline preview PNG."""
    res = _request("GET", f"/v1/maps/{mapId}")
    return _with_image(res, "preview")


@mcp.tool()
def update_map(
    mapId: str,
    name: str | None = None,
    prompt: str | None = None,
    layers: dict[str, Any] | None = None,
):
    """Update map name, prompt or layers (ground/decor/overlay/collision)."""
    body: dict[str, Any] = {}
    if name is not None:
        body["name"] = name
    if prompt is not None:
        body["prompt"] = prompt
    if layers is not None:
        body["layers"] = layers
    return _request("PATCH", f"/v1/maps/{mapId}", json_body=body)


@mcp.tool()
def edit_map(
    mapId: str,
    instruction: str | None = None,
    x: int | None = None,
    y: int | None = None,
    width: int | None = None,
    height: int | None = None,
):
    """Re-plan a region of a map deterministically (optionally with an instruction)."""
    body: dict[str, Any] = {}
    for key, value in (
        ("instruction", instruction),
        ("x", x),
        ("y", y),
        ("width", width),
        ("height", height),
    ):
        if value is not None:
            body[key] = value
    return _request("POST", f"/v1/maps/{mapId}/ai-edit", json_body=body)


@mcp.tool()
def delete_map(mapId: str):
    """Delete a map and its generated files."""
    return _request("DELETE", f"/v1/maps/{mapId}")


@mcp.tool()
def export_map(mapId: str, format: str = "json"):
    """Export a map as json, tmx or godot (TileSet .tres + tileset.png + map.json)."""
    return _request("GET", f"/v1/maps/{mapId}/export/{format}")


# --- VFX ---------------------------------------------------------------
@mcp.tool()
def list_vfx_presets():
    """List the 43 procedural VFX presets (flame, ember, smoke, rune, splash, ...)."""
    return _request("GET", "/v1/vfx/presets")


@mcp.tool()
def get_vfx_capabilities():
    """VFX renderer capabilities: families, sizes, frames, WebM alpha, Godot billboard."""
    return _request("GET", "/v1/vfx/capabilities")


@mcp.tool()
def create_vfx(
    preset: str,
    projectId: str | None = None,
    size: int | None = None,
    frameCount: int | None = None,
    fps: int | None = None,
    loop: bool | None = None,
    seed: int | None = None,
    colors: list[str] | None = None,
    elementPackId: str | None = None,
):
    """Render a preset effect: PNG sequence, sheet, VP9-alpha WebM, ZIP, Godot billboard.

    With elementPackId (from create_vfx_elements) the preset moves AI-drawn elements
    instead of simple shapes.
    """
    body: dict[str, Any] = {"preset": preset}
    for key, value in (
        ("projectId", projectId),
        ("size", size),
        ("frameCount", frameCount),
        ("fps", fps),
        ("loop", loop),
        ("seed", seed),
        ("colors", colors),
        ("elementPackId", elementPackId),
    ):
        if value is not None:
            body[key] = value
    return _request("POST", "/v1/vfx", json_body=body)


@mcp.tool()
def get_vfx(vfxId: str):
    """Get a VFX effect (with inline sheet PNG) and frame/webm/zip/godot links."""
    res = _request("GET", f"/v1/vfx/{vfxId}")
    return _with_image(res, "sheet")


@mcp.tool()
def list_vfx(projectId: str | None = None):
    """List rendered VFX effects."""
    params = {"projectId": projectId} if projectId else None
    return _request("GET", "/v1/vfx", params=params)


def _body(**fields: Any) -> dict[str, Any]:
    return {key: value for key, value in fields.items() if value is not None}


@mcp.tool()
def create_vfx_elements(
    projectId: str,
    elements: list[str] | None = None,
    prompt: str | None = None,
    name: str | None = None,
    size: int | None = None,
    requestId: str | None = None,
):
    """Draw reusable effect elements in the project's style; one image per element.

    elements: flame, smoke, shard, leaf, rune (default) plus spark, droplet. `prompt` is
    an optional theme. Poll get_vfx_elements, then pass elementPackId to create_vfx.
    """
    return _request(
        "POST",
        "/v1/vfx/elements",
        json_body=_body(
            projectId=projectId, elements=elements, prompt=prompt, name=name, size=size, requestId=requestId
        ),
    )


@mcp.tool()
def get_vfx_elements(elementPackId: str):
    """Get an element pack: job status, element images and inline contact sheet."""
    return _with_image(_request("GET", f"/v1/vfx/elements/{elementPackId}"))


@mcp.tool()
def list_vfx_elements(projectId: str | None = None):
    """List AI-drawn element packs."""
    return _request("GET", "/v1/vfx/elements", params=_body(projectId=projectId))


@mcp.tool()
def create_ai_vfx(
    projectId: str,
    prompt: str,
    size: int | None = None,
    frameCount: int | None = None,
    fps: int | None = None,
    loop: bool | None = None,
    requestId: str | None = None,
):
    """Draw a complete animated effect from a prompt in one image (async; poll get_vfx).

    frameCount: 4, 6, 8, 9 (default), 12 or 16. Outputs match create_vfx.
    """
    return _request(
        "POST",
        "/v1/vfx/ai",
        json_body=_body(
            projectId=projectId,
            prompt=prompt,
            size=size,
            frameCount=frameCount,
            fps=fps,
            loop=loop,
            requestId=requestId,
        ),
    )


# --- parallax backgrounds ----------------------------------------------
@mcp.tool()
def create_parallax(
    projectId: str,
    prompt: str,
    layers: int | None = None,
    size: str | None = None,
    requestId: str | None = None,
):
    """Draw a parallax background of 2-5 layers that repeat horizontally (async).

    size: 320x180, 480x270 (default), 640x360 or 960x540. Uses one image per layer.
    Poll get_parallax for the layers, preview, Godot scene and ZIP.
    """
    return _request(
        "POST",
        "/v1/parallax",
        json_body=_body(projectId=projectId, prompt=prompt, layers=layers, size=size, requestId=requestId),
    )


@mcp.tool()
def get_parallax(parallaxId: str):
    """Get a parallax background: job status, layers with scroll speeds, inline preview."""
    return _with_image(_request("GET", f"/v1/parallax/{parallaxId}"), "preview")


@mcp.tool()
def list_parallax(projectId: str | None = None):
    """List parallax backgrounds."""
    return _request("GET", "/v1/parallax", params=_body(projectId=projectId))


# --- sound effects -----------------------------------------------------
@mcp.tool()
def generate_sound(
    projectId: str,
    prompt: str,
    durationSeconds: float | None = None,
    variations: int | None = None,
    loop: bool | None = None,
    engine: str | None = None,
    seed: int | None = None,
    requestId: str | None = None,
):
    """Make a sound effect from a description of what is heard (async; poll get_sound).

    durationSeconds is the longest length: 0.3-30 (default 2), silence is trimmed.
    variations: 1-4 different takes. loop=true makes seamless ambience of 2-60 s.
    engine: codex-sound or local-audio; leave empty for the configured order.
    """
    return _request(
        "POST",
        "/v1/sounds",
        json_body=_body(
            projectId=projectId,
            prompt=prompt,
            durationSeconds=durationSeconds,
            variations=variations,
            loop=loop,
            engine=engine,
            seed=seed,
            requestId=requestId,
        ),
    )


@mcp.tool()
def get_sound(soundId: str):
    """Poll a sound effect: status and variations with paths to wav, flac and ogg files."""
    return _request("GET", f"/v1/sounds/{soundId}")


@mcp.tool()
def list_sounds(projectId: str | None = None):
    """List sound effects."""
    return _request("GET", "/v1/sounds", params=_body(projectId=projectId))


# --- music -------------------------------------------------------------
@mcp.tool()
def generate_music(
    projectId: str,
    prompt: str,
    loop: bool = False,
    bars: int | None = None,
    bpm: float | None = None,
    key: str | None = None,
    durationSeconds: float | None = None,
    seed: int | None = None,
    requestId: str | None = None,
    webhookUrl: str | None = None,
    engine: str | None = None,
):
    """Start an async instrumental music job. Poll get_music.

    Set bpm (default 100) to fit the mood. loop=true makes a seamless loop of `bars` bars.
    engine: codex-sound, local-audio or procedural-synth; empty for the configured order.
    """
    body: dict[str, Any] = {"projectId": projectId, "prompt": prompt, "loop": loop}
    for k, val in (
        ("bars", bars),
        ("bpm", bpm),
        ("key", key),
        ("durationSeconds", durationSeconds),
        ("seed", seed),
        ("requestId", requestId),
        ("webhookUrl", webhookUrl),
        ("engine", engine),
    ):
        if val is not None:
            body[k] = val
    return _request("POST", "/v1/music", json_body=body)


@mcp.tool()
def get_music(musicId: str):
    """Poll a music job: status, formats (wav/flac/ogg), loop seam metrics."""
    return _request("GET", f"/v1/music/{musicId}")


@mcp.tool()
def list_music(projectId: str | None = None):
    """List music tracks (optionally for one project)."""
    params = {"projectId": projectId} if projectId else None
    return _request("GET", "/v1/music", params=params)


@mcp.tool()
def download_music(musicId: str, format: str = "wav"):
    """Get download path/url/size for a music track (format=wav|flac|ogg)."""
    fmt = (format or "wav").lower()
    if fmt not in ("wav", "flac", "ogg"):
        return {
            "statusCode": 400,
            "code": "VALIDATION_FAILED",
            "message": "invalid `format`: must be one of: wav, flac, ogg",
            "hint": {"action": "fix", "details": {"field": "format", "reason": "must be one of: wav, flac, ogg"}},
        }
    res = _request("GET", f"/v1/music/{musicId}")
    if not isinstance(res, dict) or "formats" not in res:
        return res
    if res.get("status") != "succeeded":
        return {
            "statusCode": 409,
            "code": "RESOURCE_NOT_FOUND",
            "message": f"music file not ready (status: {res.get('status')})",
            "hint": {"action": "poll", "details": {"musicId": musicId}},
        }
    ref = (res.get("formats") or {}).get(fmt)
    if not ref:
        return {
            "statusCode": 404,
            "code": "RESOURCE_NOT_FOUND",
            "message": f"music format not available: {fmt}",
            "hint": {"action": "fix"},
        }
    return {
        "musicId": musicId,
        "format": fmt,
        "fileName": ref.get("fileName") or f"{musicId}.{fmt}",
        "path": ref.get("path"),
        "url": ref.get("url"),
        "sizeBytes": ref.get("sizeBytes"),
        "contentType": {"wav": "audio/wav", "flac": "audio/flac", "ogg": "audio/ogg"}[fmt],
        "loop": res.get("loop"),
        "loopSeam": res.get("loopSeam"),
    }


# --- local MLX models, bench, audit ------------------------------------
@mcp.tool()
def list_models():
    """List local MLX models (Z-Image q8/q4 + pixel LoRA, BiRefNet matte, Stable Audio 3): cached/loaded/memory/offline."""
    return _request("GET", "/v1/models")


@mcp.tool()
def pull_model(model: str = "default"):
    """Download/cache local models under models_dir/hf: default | all | q8 | q4 | matte | audio (sounds and music, 6 GB)."""
    return _request("POST", "/v1/models/pull", json_body={"model": model})


@mcp.tool()
def bench(
    size: int | None = None,
    steps: int | None = None,
    quant: str | None = None,
    prompt: str | None = None,
    seed: int | None = None,
):
    """Local MLX bench: load, warmup 512, warm generation at size (default 768); checks <=60s and <=18GB."""
    body: dict[str, Any] = {}
    for key, value in (("size", size), ("steps", steps), ("quant", quant), ("prompt", prompt), ("seed", seed)):
        if value is not None:
            body[key] = value
    return _request("POST", "/v1/bench", json_body=body)


@mcp.tool()
def get_audit_log(
    projectId: str | None = None,
    since: str | None = None,
    kind: str | None = None,
    limit: int = 200,
):
    """Audit log: engine calls (remote/local), router fallbacks, offline flag + summary counts."""
    params: dict[str, Any] = {"limit": limit}
    if projectId is not None:
        params["projectId"] = projectId
    if since is not None:
        params["since"] = since
    if kind is not None:
        params["kind"] = kind
    return _request("GET", "/v1/audit", params=params)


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
