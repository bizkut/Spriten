"""Generic API-operation registry for the MCP bridge (list/describe/call)."""

from __future__ import annotations

from typing import Any, Callable

OPERATIONS: dict[str, dict[str, Any]] = {
    "createProject": {
        "method": "POST",
        "path": "/v1/projects",
        "summary": "Create a style-locked project",
        "phase": 1,
        "pathParams": [],
        "body": {
            "name": "string (required, <=100)",
            "description": "string (<=500)",
            "artStyle": "pixel_art|cartoon|anime|hand_drawn|chibi",
            "resolution": "16x16|32x32|64x64|128x128|256x256|512x512",
            "viewAngle": "side_scroll|top_down|isometric|front_facing",
            "pixelPerfect": "auto|on|off",
            "palette": "array of #RRGGBB hex strings",
            "seed": "integer",
            "engine": "configured engine name",
            "localOnly": "boolean",
        },
    },
    "listProjects": {
        "method": "GET",
        "path": "/v1/projects",
        "summary": "List projects",
        "phase": 1,
        "pathParams": [],
    },
    "getProject": {
        "method": "GET",
        "path": "/v1/projects/{projectId}",
        "summary": "Get one project",
        "phase": 1,
        "pathParams": ["projectId"],
    },
    "createGeneration": {
        "method": "POST",
        "path": "/v1/generations",
        "summary": "Start a sprite generation job",
        "phase": 1,
        "pathParams": [],
        "body": {
            "prompt": "string (required)",
            "projectId": "string (required)",
            "variantCount": "1..3 (default 1)",
            "resolution": "enum override",
            "noBase": "boolean",
            "skipBgRemoval": "boolean",
            "pixelPerfect": "auto|on|off",
            "seed": "integer",
            "model": "engine model override",
            "engine": "engine override",
            "requestId": "UUID idempotency key",
            "webhookUrl": "http(s) callback URL",
            "packItems": "1..8 (item pack sheet; requires variantCount 1)",
            "packType": "pack subject type, e.g. items|icons|props",
        },
    },
    "getGeneration": {
        "method": "GET",
        "path": "/v1/generations/{generationId}",
        "summary": "Poll a generation and get variants",
        "phase": 1,
        "pathParams": ["generationId"],
    },
    "listGenerations": {
        "method": "GET",
        "path": "/v1/generations",
        "summary": "List recent generations",
        "phase": 1,
        "pathParams": [],
        "query": ["projectId"],
    },
    "selectSpriteVariant": {
        "method": "POST",
        "path": "/v1/generations/select",
        "summary": "Select a sprite variant as final",
        "phase": 1,
        "pathParams": [],
        "body": {
            "spriteId": "string (or generationId)",
            "generationId": "string",
            "variantId": "string",
            "index": "1-based variant index",
        },
    },
    "listSprites": {
        "method": "GET",
        "path": "/v1/sprites",
        "summary": "List sprites",
        "phase": 1,
        "pathParams": [],
        "query": ["projectId"],
    },
    "getSprite": {
        "method": "GET",
        "path": "/v1/sprites/{spriteId}",
        "summary": "Get one sprite with variants",
        "phase": 1,
        "pathParams": ["spriteId"],
    },
    "getStatus": {
        "method": "GET",
        "path": "/v1/status",
        "summary": "Engine health, queue, usage, disk",
        "phase": 1,
        "pathParams": [],
    },
    "listEngines": {
        "method": "GET",
        "path": "/v1/engines",
        "summary": "List configured engines and health",
        "phase": 1,
        "pathParams": [],
    },
    "getUsage": {
        "method": "GET",
        "path": "/v1/usage",
        "summary": "Usage ledger summary",
        "phase": 1,
        "pathParams": [],
        "query": ["since"],
    },
    "previewProjectStyle": {
        "method": "POST",
        "path": "/v1/projects/{projectId}/style/previews",
        "summary": "Start a style preview batch (1-4 boards)",
        "phase": 2,
        "pathParams": ["projectId"],
        "body": {
            "description": "string (3..1000), required unless refining",
            "count": "1..4 (default 3)",
            "refineFromPreviewId": "completed preview id",
            "instruction": "3..400 chars (refine only)",
            "requestId": "UUID idempotency key",
            "referenceImageUrls": "array of URLs/local paths (max 3 total)",
            "spriteIds": "array of sprite ids (max 3 total)",
        },
    },
    "getProjectStylePreviews": {
        "method": "GET",
        "path": "/v1/projects/{projectId}/style/previews",
        "summary": "Poll style preview boards (or latest boards)",
        "phase": 2,
        "pathParams": ["projectId"],
        "query": ["batchId"],
    },
    "setProjectStyle": {
        "method": "POST",
        "path": "/v1/projects/{projectId}/style",
        "summary": "Lock project style from exactly one source",
        "phase": 2,
        "pathParams": ["projectId"],
        "body": {
            "previewId": "completed preview id",
            "spriteId": "sprite id",
            "referenceImageUrl": "URL or local image path",
            "description": "3..1000 chars (one board drawn)",
            "requestId": "UUID idempotency key",
        },
    },
    "getProjectStyle": {
        "method": "GET",
        "path": "/v1/projects/{projectId}/style",
        "summary": "Get style bible, reference and 6 material swatches",
        "phase": 2,
        "pathParams": ["projectId"],
    },
    "createAnimation": {
        "method": "POST",
        "path": "/v1/sprites/{spriteId}/animations",
        "summary": "Start a sprite-sheet animation job",
        "phase": 2,
        "pathParams": ["spriteId"],
        "body": {
            "type": "idle|walk|run|attack|jump|death|hurt|custom",
            "archetype": "humanoid_biped|quadruped|winged|amorphous|serpentine",
            "direction": "right|left|up|down|up-right|up-left|down-right|down-left",
            "weaponHand": "left|right|both",
            "weaponType": "string",
            "hasShield": "boolean",
            "quality": "standard (premium not available locally)",
            "idlePreset": "breath|lively|looking|item (idle only)",
            "customDescription": "string <=500",
            "frameCount": "2..12 (default 8)",
            "fps": "4..60 (default 12)",
            "smoothFrames": "16 or 24",
            "resolution": "enum override",
            "normalizeSize": "boolean (default true)",
            "requestId": "UUID idempotency key",
        },
    },
    "getAnimation": {
        "method": "GET",
        "path": "/v1/animations/{animationId}",
        "summary": "Poll an animation and get sheet/atlas/gif/frames",
        "phase": 2,
        "pathParams": ["animationId"],
    },
    "listSpriteAnimations": {
        "method": "GET",
        "path": "/v1/sprites/{spriteId}/animations",
        "summary": "List all animations for a sprite (latest per type+direction flagged)",
        "phase": 2,
        "pathParams": ["spriteId"],
    },
    "processAnimation": {
        "method": "POST",
        "path": "/v1/animations/{animationId}/process",
        "summary": "Non-destructive animation post-process",
        "phase": 2,
        "pathParams": ["animationId"],
        "body": {"mode": "stabilize|tight|aggressive"},
    },
    "exportCharacterPackage": {
        "method": "POST",
        "path": "/v1/sprites/{spriteId}/package",
        "summary": "Build a ZIP character package for an engine",
        "phase": 2,
        "pathParams": ["spriteId"],
        "body": {
            "engine": "godot|phaser|unity|gamemaker|rpgmaker-mz (default godot)",
            "animations": "optional array of animation ids",
        },
    },
}

_BY_ROUTE = {f"{op['method']} {op['path']}".lower(): op_id for op_id, op in OPERATIONS.items()}


def _resolve(operation_id: str) -> str | None:
    if operation_id in OPERATIONS:
        return operation_id
    key = " ".join(str(operation_id).strip().split()).lower()
    if key in _BY_ROUTE:
        return _BY_ROUTE[key]
    for op_id in OPERATIONS:
        if op_id.lower() == key:
            return op_id
    return None


def list_operations(search: str | None = None, page: int = 1) -> dict[str, Any]:
    page = max(1, int(page or 1))
    page_size = 20
    needle = (search or "").strip().lower()
    matched: list[dict[str, Any]] = []
    for op_id, op in OPERATIONS.items():
        hay = f"{op_id} {op['method']} {op['path']} {op['summary']}".lower()
        if needle and needle not in hay:
            continue
        matched.append(
            {
                "operationId": op_id,
                "method": op["method"],
                "path": op["path"],
                "summary": op["summary"],
                "phase": op["phase"],
            }
        )
    start = (page - 1) * page_size
    return {
        "operations": matched[start : start + page_size],
        "page": page,
        "pageSize": page_size,
        "total": len(matched),
    }


def describe_operation(operation_id: str) -> dict[str, Any]:
    op_id = _resolve(operation_id)
    if op_id is None:
        return {
            "statusCode": 404,
            "code": "RESOURCE_NOT_FOUND",
            "message": f"unknown operationId: {operation_id}",
            "hint": {"action": "list_api_operations"},
        }
    op = OPERATIONS[op_id]
    return {
        "operationId": op_id,
        "method": op["method"],
        "path": op["path"],
        "summary": op["summary"],
        "phase": op["phase"],
        "pathParams": op.get("pathParams", []),
        "query": op.get("query", []),
        "body": op.get("body"),
    }


def call_operation(
    operation_id: str,
    path_params: dict[str, Any] | None,
    query: dict[str, Any] | None,
    body: dict[str, Any] | None,
    request_fn: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    op_id = _resolve(operation_id)
    if op_id is None:
        return {
            "statusCode": 404,
            "code": "RESOURCE_NOT_FOUND",
            "message": f"unknown operationId: {operation_id}",
            "hint": {"action": "list_api_operations"},
        }
    op = OPERATIONS[op_id]
    path = op["path"]
    provided = dict(path_params or {})
    for name in op.get("pathParams", []):
        if name not in provided:
            return {
                "statusCode": 400,
                "code": "VALIDATION_FAILED",
                "message": f"missing path parameter: {name}",
                "hint": {"action": "describe_api_operation", "details": {"operationId": op_id}},
            }
        path = path.replace("{" + name + "}", str(provided[name]))
    method = op["method"]
    json_body = body if method in ("POST", "PUT", "PATCH") else None
    return request_fn(method, path, params=query, json_body=json_body)
