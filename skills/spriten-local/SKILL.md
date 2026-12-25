---
name: spriten-local
description: "Generate style-locked game assets through the local Spriten MCP server (stdio `spriten-local`): style boards + style lock, sprites, item packs, sprite-sheet animations, non-destructive reprocessing, and Godot/Phaser/Unity/GameMaker/RPG Maker exports. Tiles, maps, music and VFX arrive in Phase 3."
---

# Spriten local (Phase 2)

Local replacement for the Sprixen MCP workflow. No credits: every job runs on the
configured engine and usage is recorded per engine (`get_status`, `get_usage`).

- Server: MCP stdio `spriten-local` → daemon at `http://127.0.0.1:8787`.
- If tools return `DEPENDENCY_UNAVAILABLE`, start the daemon:
  `cd /Volumes/Thunder/AI/Spriten && uv run spriten serve`.
- Generic bridge: `list_api_operations` → `describe_api_operation` → `call_api`
  covers every REST endpoint (including ones not listed as shortcuts).
- Later-phase params (`packItems` is live now; `chainAnimation`/`chainAnimations`
  are not) return `FEATURE_DISABLED` with a hint.

## Step 0 — check status first

Call `get_status` (alias `get_credits`): engine health (`codex-cli` logged in +
`image_generation`), queue depth, active limit, measured usage, disk.
`get_usage(since="24h")` shows the ledger.

## Step 1 — one project per game

`list_projects`; reuse an existing project for the same game. Otherwise
`create_project`:

- `name` (required), `description` (≤ 500 chars)
- `artStyle`: `pixel_art` | `cartoon` | `anime` | `hand_drawn` | `chibi`
- `resolution`: `16x16` | `32x32` | `64x64` | `128x128` | `256x256` | `512x512`
- `viewAngle`: `side_scroll` | `top_down` | `isometric` | `front_facing`
- `pixelPerfect`: `auto` (default) | `on` | `off`
- `palette`: optional array of `#RRGGBB` colors (≤ 32). If omitted, setting a
  style will derive and persist a 16-color palette.
- `engine`: optional; pinned per project. `localOnly` is denied while only the
  remote `codex-cli` engine is configured (`ENGINE_UNAVAILABLE`).

## Step 1b — consistent art style (boards → style lock)

1. `preview_project_style(projectId, description, count=1..4, requestId=UUID,
   referenceImageUrls=[≤3], spriteIds=[≤3])` — starts a batch of 16:9 boards
   (1024×576). At most 2 batches in progress per project.
   - `requestId` (UUID) makes submission idempotent.
   - `referenceImageUrls` accept local paths, http(s) URLs, or Spriten file URLs;
     `spriteIds` reuse existing sprite images; max 3 references total.
2. Poll `get_project_style_previews(projectId, batchId)` until every board is
   `completed` or `failed` (~every 3–5 s). Completed boards are returned inline
   as images plus JSON (`id`, `imagePath`, `imageUrl`, `summary`, `palette`,
   `error`). **Show the boards to the user and ask which one**, unless they said
   to choose. To adjust a board: `preview_project_style(projectId,
   refineFromPreviewId=boardId, instruction="warmer sunset light")` → new 1-board
   batch with `parentPreviewId`.
3. `set_project_style(projectId, <exactly one of previewId | spriteId |
   referenceImageUrl | description>, requestId=UUID)` — locks the style.
   `description` draws one 16:9 board synchronously and uses it as the reference.
   The result contains: `status: completed`, `source`, `palette` (16 colors or
   the project palette), `styleBible` (outline, shading, light, texelDensity,
   proportions, promptBlock, negativeBlock, materials), `reference`, and
   `materials` = six 256×256 palette-locked seamless swatches (grass, stone,
   wood, metal, cloth, iron/water — names: grass, stone, wood, metal, cloth, water).
   The palette is persisted on the project and used for all later sprites.
   With a verified Claude key + `allow_metered = true`, vision may enrich board
   summaries / style hints; otherwise deterministic templates are used.
4. `get_project_style(projectId)` returns the current style (`status: "none"`
   before it is set).

## Step 2 — sprites and packs

`generate_sprite(prompt, projectId, ...)`:

- Name the subject and distinctive features ("knight in silver plate armor with a
  red cape, sword and shield"); do **not** repeat style words once the project
  style exists — the style block, palette and grid lock are applied automatically.
- `variantCount` 1–3 (default 1); ask before >1.
- `resolution` override only when this asset must differ from the project default.
- `noBase: true` for floating sprites (adds NO base / pedestal / ground / shadow).
- `skipBgRemoval: true` only for full scenes; never for characters.
- `packItems` (1–8) + `packType` (e.g. `items`, `icons`): one sheet split into
  that many 64×64 (project-res) items; requires `variantCount: 1`. The server draws
  a layout guide, slices by connected components with mis-slice detection (border
  crossing, merged cells, empty cells) and regenerates damaged/missing cells
  singly. Response variants are the pack items, each with `extra.pack` (label,
  gridRow, gridCol, flagsBeforeRegen, regenerated). Sprite meta has `pack`
  (`grid`, `attempts`, `defectsBeforeRegen`, `finalDefects`, `sheetPath`,
  `itemMeta`) — verify `finalDefects` is empty and look at the contact sheet.
- `requestId` (UUID) makes submission idempotent. Never resubmit while in flight.

Poll `get_generation(generationId)` about every 3–5 s. On success: `spriteId`,
`variants` (id, index, path, url, rawPath, width, height, palette, selected),
`sprite.anchor`, `contactSheet` (inline image). Each variant is exact project
resolution, palette-locked, transparent background, bottom-center anchored, raw
kept under `raw/`.
Choose with `select_sprite_variant(spriteId=..., variantId=...)` or
`select_sprite_variant(generationId=..., index=1..3)`; the contact sheet
regenerates `[selected]`. `list_sprites(projectId)` shows results.

## Step 3 — animations (standard; one at a time)

`generate_animation(spriteId, type, ...)`:

- `type`: `idle` | `walk` | `run` | `attack` | `jump` | `death` | `hurt` | `custom`.
- `archetype`: `humanoid_biped` (default) | `quadruped` | `winged` | `amorphous` |
  `serpentine` — pass explicitly.
- `direction`: `right` | `left` | `up` | `down` | `up-right` | `up-left` |
  `down-right` | `down-left` (generate only what the game uses; default right).
- `weaponHand` (`left|right|both`), `weaponType` (free text), `hasShield`.
- `idlePreset` (`breath|lively|looking|item`) only for `idle`;
  `customDescription` (≤ 500 chars) overrides motion text.
- `frameCount` 2–12 (default 8), `fps` 4–60 (default 12), `smoothFrames` 16|24
  (overrides frame count for smoother cycles), `resolution` (defaults to the
  sprite's), `normalizeSize` (default true).
- `quality` is `standard` only; `premium` (video path) returns `FEATURE_DISABLED`.
- `requestId` (UUID) idempotent.

The daemon renders procedural pose guides and generates each frame with the base
sprite + guide passed as references, then mattes, normalises (shared scale,
bottom-center anchor, one palette), rejects near-duplicate frames (retries once)
and assembles `sheet.png` (horizontal strip), `atlas.json`, `preview.gif`,
`frames/`, `meta.json`.

Poll `get_animation(animationId)` (~every 4 s). On success check: `frameCount`,
`frames` (each 64×64 or resolution), `anchorVariance` (≤ 1 px), `frameDiffs`
(all > 0), `loopContinuity` (`cyclic`, `ok`, `wrapDiff`), `sheet`, `atlas`, `gif`.
Inline sheet image is returned with each poll.

- `list_sprite_animations(spriteId)`: all versions, `isLatest` marks the newest
  per `type`+`direction`; take the latest unless comparing.
- `process_animation(animationId, mode)` — non-destructive post-process into
  `processed-<mode>/`; modes: `stabilize` (align bottom-centre), `tight` (crop
  each frame to content), `aggressive` (both). Deterministic; original files
  stay untouched. Returns `sheet`, `atlas`, `gif`, `frames`, `changed`.

Generate animations one at a time and in the order needed (idle first); wait for
each to finish before starting the next.

## Step 4 — exports

`export_character_package(spriteId, engine="godot", animations=[ids]?)`:

- `engine`: `godot` | `phaser` | `unity` | `gamemaker` | `rpgmaker-mz`.
  `animations` defaults to the latest completed animation per type+direction.
- The ZIP contains `README.md`, `manifest.json`, `sprite/selected.png` (+meta),
  `animations/<type>_<direction>/{sheet.png,atlas.json,preview.gif,meta.json}`,
  combined `atlas/character.png` + `character.json`, and engine files:
  - `godot/spriteframes.tres` + `godot/animations/*.png`: copy the `godot/`
    folder to the project root; load `res://godot/spriteframes.tres`
    (animations: `default` + `<type>_<direction>`). In headless Godot run
    `godot --headless --path <proj> --import` before loading.
  - `phaser/atlas.png` + `atlas.json` (TexturePacker JSON hash) +
    `animations.json` (`{name: {frames, frameRate, repeat}}`, includes `default`).
  - `unity/`, `gamemaker/`, `rpgmaker-mz/`: same atlas + animations manifest.
- Returns `exportId`, `path`, `url`, `sizeBytes`, `files`, `animations`.

## Errors (branch on `code`)

- `VALIDATION_FAILED` / `INVALID_ARGUMENT`: read `hint.details` (`field`, `reason`);
  fix once, then ask.
- `RESOURCE_NOT_FOUND`: re-list (`list_projects`, `get_generation`,
  `get_animation`, `get_project_style_previews`) and retry with a real ID.
- `ACTIVE_GENERATION_LIMIT`: too many active jobs/batches — wait and poll.
- `JOB_IN_PROGRESS`: generation/animation still running — keep polling.
- `ENGINE_UNAVAILABLE` / `PROVIDER_AUTH`: run `uv run spriten doctor`; for Codex
  `codex login`. `localOnly` requires a local engine (Phase 4).
- `DEPENDENCY_UNAVAILABLE`: daemon down — start `spriten serve`. On a job, inspect
  the existing job before resubmitting.
- `FEATURE_DISABLED`: param belongs to a later phase (e.g. `chainAnimations`,
  animation `quality: premium`, tiles/maps/music/VFX).
- `INVALID_OUTPUT` / `ENGINE_ERROR`: engine returned unusable art; retry once,
  then report the error.

## What NOT to do

- Don't create a new project per character; don't repeat style words once a style
  is set.
- Don't set `pixelPerfect: "on"` by default.
- Don't batch many characters/animations without confirming with the user.
- Don't resubmit in-flight jobs; `requestId` dedupes.
- Don't retry a failed generation more than once automatically.
- Don't paste API keys/credentials into prompts, logs or commits.

## Not yet available (Phase 3+)

Tiles (`generate_tile`, `list_tile_packs`), maps (`create_map`, `export_map`),
music (`generate_music`), VFX (`create_vfx`), 3D/Character Studio.
