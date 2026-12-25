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
