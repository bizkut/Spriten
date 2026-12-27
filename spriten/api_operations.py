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
    # --- Phase 4: local MLX models, bench, audit ------------------------
    "listModels": {
        "method": "GET",
        "path": "/v1/models",
        "summary": "List local MLX models (Z-Image q8/q4 + pixel LoRA + BiRefNet matte): cached, loaded, memory, offline",
        "phase": 4,
        "pathParams": [],
    },
    "pullModel": {
        "method": "POST",
        "path": "/v1/models/pull",
        "summary": "Download/cache local models into models_dir/hf (default | all | q8 | q4 | matte | audio)",
        "phase": 4,
        "pathParams": [],
        "body": {"model": "default|all|q8|q4|matte|audio (sounds and music, about 6 GB)"},
    },
    "bench": {
        "method": "POST",
        "path": "/v1/bench",
        "summary": "Local MLX bench: load, warmup 512, warm generation at size (default 768); checks warm<=60s and peak<=18GB",
        "phase": 4,
        "pathParams": [],
        "body": {
            "size": "256-1024 (default 768)",
            "steps": "1-30 (default config)",
            "quant": "q8|q4 (default config)",
            "prompt": "optional",
            "seed": "integer (default 42)",
        },
    },
    "getAuditLog": {
        "method": "GET",
        "path": "/v1/audit",
        "summary": "Audit log: engine calls (remote/local), router fallbacks, offline flag; summary counts",
        "phase": 4,
        "pathParams": [],
        "query": ["projectId", "since", "kind", "limit"],
    },
    # --- Phase 3: tiles, maps, VFX, music -------------------------------
    "generateTile": {
        "method": "POST",
        "path": "/v1/tile-packs/generate",
        "summary": "Generate a style-locked seamless/iso tile into a custom tile pack (synchronous)",
        "phase": 3,
        "pathParams": [],
        "body": {
            "projectId": "string (required; style lock + palette)",
            "prompt": "string (required, <=500)",
            "projection": "top_down|isometric (default top_down)",
            "kind": "ground|feature|object (default ground)",
            "size": "top_down: 16x16..256x256; isometric: 32x16..256x128 (default 64x64 / 64x32)",
            "seamless": "boolean (default kind != object)",
            "name": "string (<=80)",
            "packId": "existing custom pack in project",
            "packName": "pack name to create/extend (default 'Custom tiles')",
            "seed": "integer (default project seed)",
            "variantCount": "0-4 palette/mirror variants (default 2)",
        },
    },
    "listTilePacks": {
        "method": "GET",
        "path": "/v1/tile-packs",
        "summary": "List built-in style material pack + custom generated tile packs",
        "phase": 3,
        "pathParams": [],
        "query": ["projectId"],
    },
    "createMap": {
        "method": "POST",
        "path": "/v1/maps",
        "summary": "Deterministically compose a map from a tile pack (BSP/cellular/iso scatter)",
        "phase": 3,
        "pathParams": [],
        "body": {
            "projectId": "string (required)",
            "name": "string (<=80)",
            "width": "integer 1-64 (required)",
            "height": "integer 1-64 (required)",
            "layout": "top_down|isometric (default from project viewAngle)",
            "method": "bsp|cellular|iso_scatter (default from layout)",
            "seed": "integer (default project seed)",
            "prompt": "string (<=500)",
            "packId": "tile pack id (default: built-in style materials or newest compatible custom pack)",
        },
    },
    "listMaps": {
        "method": "GET",
        "path": "/v1/maps",
        "summary": "List maps",
        "phase": 3,
        "pathParams": [],
        "query": ["projectId"],
    },
    "getMap": {
        "method": "GET",
        "path": "/v1/maps/{mapId}",
        "summary": "Get a map with layers, tileset entries and preview",
        "phase": 3,
        "pathParams": ["mapId"],
    },
    "updateMap": {
        "method": "PATCH",
        "path": "/v1/maps/{mapId}",
        "summary": "Update map name/prompt/layers",
        "phase": 3,
        "pathParams": ["mapId"],
        "body": {"name": "string", "prompt": "string", "layers": "ground/decor/overlay/collision arrays"},
    },
    "editMap": {
        "method": "POST",
        "path": "/v1/maps/{mapId}/ai-edit",
        "summary": "Region edit with bounded keyword intents (clear/path/add_decor/block; otherwise deterministic re-plan)",
        "phase": 3,
        "pathParams": ["mapId"],
        "body": {
            "instruction": "string: keywords choose intent (clear/open/plaza/remove, path/road/bridge, tree/forest/plant/decor/rock, water/wall/block/cliff); unknown -> deterministic re-plan",
            "x": "integer (optional region x)",
            "y": "integer (optional region y)",
            "width": "integer (optional region width)",
            "height": "integer (optional region height)",
        },
    },
    "deleteMap": {
        "method": "DELETE",
        "path": "/v1/maps/{mapId}",
        "summary": "Delete a map and its files",
        "phase": 3,
        "pathParams": ["mapId"],
    },
    "exportMap": {
        "method": "GET",
        "path": "/v1/maps/{mapId}/export/{format}",
        "summary": "Export a map as json, tmx or godot",
        "phase": 3,
        "pathParams": ["mapId", "format"],
    },
    "listVfxPresets": {
        "method": "GET",
        "path": "/v1/vfx/presets",
        "summary": "List the 43 procedural VFX presets",
        "phase": 3,
        "pathParams": [],
    },
    "getVfxCapabilities": {
        "method": "GET",
        "path": "/v1/vfx/capabilities",
        "summary": "VFX renderer capabilities (formats, sizes, frames, webm alpha)",
        "phase": 3,
        "pathParams": [],
    },
    "createVfx": {
        "method": "POST",
        "path": "/v1/vfx",
        "summary": "Render a procedural VFX effect (frames, sheet, WebM alpha, ZIP, Godot billboard)",
        "phase": 3,
        "pathParams": [],
        "body": {
            "preset": "one of list_vfx_presets",
            "projectId": "optional; tints preset colors to project palette",
            "elementPackId": "optional; draw the effect with an AI element pack",
            "size": "32-256 (default 128)",
            "frameCount": "2-64 (default 16)",
            "fps": "4-60 (default 16)",
            "loop": "boolean (default from preset)",
            "seed": "integer",
            "colors": "optional array of hex colors",
        },
    },
    "createAiVfx": {
        "method": "POST",
        "path": "/v1/vfx/ai",
        "summary": "Draw a complete animated effect from a prompt (async; poll getVfx)",
        "phase": 5,
        "pathParams": [],
        "body": {
            "projectId": "string (required)",
            "prompt": "string (required, <=500)",
            "size": "32-256 (default 128)",
            "frameCount": "4|6|8|9|12|16 (default 9)",
            "fps": "4-60 (default 12)",
            "loop": "boolean (default false)",
            "requestId": "UUID (idempotency)",
        },
    },
    "createVfxElements": {
        "method": "POST",
        "path": "/v1/vfx/elements",
        "summary": "Draw reusable effect elements in the project's style (async; one image per element)",
        "phase": 5,
        "pathParams": [],
        "body": {
            "projectId": "string (required)",
            "elements": "list of flame|smoke|shard|leaf|rune|spark|droplet (default: the first five)",
            "prompt": "optional theme (<=500), e.g. 'frozen, icy blue'",
            "name": "optional (<=80)",
            "size": "32-256 (default 128)",
            "requestId": "UUID (idempotency)",
        },
    },
    "listVfxElements": {
        "method": "GET",
        "path": "/v1/vfx/elements",
        "summary": "List AI element packs",
        "phase": 5,
        "pathParams": [],
        "query": ["projectId"],
    },
    "getVfxElements": {
        "method": "GET",
        "path": "/v1/vfx/elements/{elementPackId}",
        "summary": "Get an AI element pack with its images and job status",
        "phase": 5,
        "pathParams": ["elementPackId"],
    },
    "createParallax": {
        "method": "POST",
        "path": "/v1/parallax",
        "summary": "Draw a layered parallax background that repeats horizontally (async; one image per layer)",
        "phase": 5,
        "pathParams": [],
        "body": {
            "projectId": "string (required)",
            "prompt": "string (required, <=500)",
            "layers": "2-5 (default 3)",
            "size": "320x180|480x270|640x360|960x540 (default 480x270)",
            "requestId": "UUID (idempotency)",
        },
    },
    "listParallax": {
        "method": "GET",
        "path": "/v1/parallax",
        "summary": "List parallax backgrounds",
        "phase": 5,
        "pathParams": [],
        "query": ["projectId"],
    },
    "getParallax": {
        "method": "GET",
        "path": "/v1/parallax/{parallaxId}",
        "summary": "Get a parallax background with layers, preview, Godot scene and ZIP",
        "phase": 5,
        "pathParams": ["parallaxId"],
    },
    "getVfx": {
        "method": "GET",
        "path": "/v1/vfx/{vfxId}",
        "summary": "Get a VFX effect with frame/sheet/webm/zip links",
        "phase": 3,
        "pathParams": ["vfxId"],
    },
    "listVfx": {
        "method": "GET",
        "path": "/v1/vfx",
        "summary": "List rendered VFX effects",
        "phase": 3,
        "pathParams": [],
        "query": ["projectId"],
    },
    "generateSound": {
        "method": "POST",
        "path": "/v1/sounds",
        "summary": "Start an async sound effect job: 1-4 variations, trimmed and at an even volume",
        "phase": 6,
        "pathParams": [],
        "body": {
            "projectId": "string (required)",
            "prompt": "string (required, <=500): what is heard",
            "durationSeconds": "longest length: 0.3-30 (default 2), or 2-60 when loop (default 8)",
            "variations": "1-4 (default 1)",
            "loop": "boolean (default false), for ambience such as rain or a fire",
            "engine": "optional: codex-sound | local-audio",
            "seed": "integer",
            "requestId": "UUID for idempotency",
        },
    },
    "getSound": {
        "method": "GET",
        "path": "/v1/sounds/{soundId}",
        "summary": "Poll a sound effect job: status and variations with wav, flac and ogg files",
        "phase": 6,
        "pathParams": ["soundId"],
    },
    "listSounds": {
        "method": "GET",
        "path": "/v1/sounds",
        "summary": "List sound effects",
        "phase": 6,
        "pathParams": [],
        "query": ["projectId"],
    },
    "generateMusic": {
        "method": "POST",
        "path": "/v1/music",
        "summary": "Start an async instrumental music job",
        "phase": 3,
        "pathParams": [],
        "body": {
            "projectId": "string (required)",
            "prompt": "string (required, <=500)",
            "loop": "boolean (default false)",
            "bars": "1-32 when loop (default 16)",
            "bpm": "40-220 (default 100)",
            "key": "optional e.g. 'C minor'",
            "durationSeconds": "2-120 when not loop (default 30)",
            "engine": "optional: codex-sound | local-audio | procedural-synth",
            "seed": "integer",
            "requestId": "UUID for idempotency",
            "webhookUrl": "optional http(s) URL for music.completed|music.failed",
        },
    },
    "getMusic": {
        "method": "GET",
        "path": "/v1/music/{musicId}",
        "summary": "Poll a music job (status, formats, loopSeam + encodedLoopSeam metrics)",
        "phase": 3,
        "pathParams": ["musicId"],
    },
    "listMusic": {
        "method": "GET",
        "path": "/v1/music",
        "summary": "List music tracks",
        "phase": 3,
        "pathParams": [],
        "query": ["projectId"],
    },
    "downloadMusic": {
        "method": "GET",
        "path": "/v1/music/{musicId}/download",
        "summary": "Stream music audio bytes (format=wav|flac|ogg); MCP download_music returns file metadata",
        "phase": 3,
        "pathParams": ["musicId"],
        "query": ["format"],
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
