---
name: spriten-local
description: "Generate style-locked game assets through the local Spriten MCP server (stdio `spriten-local`): style boards + style lock, sprites, item packs, sprite-sheet animations, non-destructive reprocessing, tiles, maps, procedural and AI-drawn VFX, parallax backgrounds, sound effects, music, local MLX (Z-Image Turbo + pixel LoRA, offline/localOnly, BiRefNet matte), and Godot/Phaser/Unity/GameMaker/RPG Maker exports."
---

# Spriten local (Phase 4)

Local replacement for the Sprixen MCP workflow. No credits: every job runs on the
configured engine and usage is recorded per engine (`get_status`, `get_usage`).

- Server: MCP stdio `spriten-local` → daemon on the `port` from `spriten.toml` / `spriten.local.toml` (default 8787).
- If tools return `DEPENDENCY_UNAVAILABLE`, start the daemon:
  `uv run spriten serve` in the Spriten folder.
- Generic bridge: `list_api_operations` → `describe_api_operation` → `call_api`
  covers every REST endpoint (including ones not listed as shortcuts).
- Later-phase params (`chainAnimation`/`chainAnimations`, animation `quality: premium`)
  return `FEATURE_DISABLED` with a hint.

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

## Step 5 — tiles (style-locked, seamless, isometric)

`generate_tile(projectId, prompt, projection="top_down"|"isometric",
kind="ground"|"feature"|"object", size?, seamless?, packId?, packName?, name?,
variantCount=0..4, seed?)` — **synchronous** (~30–60 s real Codex; `projectId` is
required so the project style bible + palette lock the tile).

- `projection`: `top_down` (square: 16x16, 32x32, 64x64, 128x128, 256x256; default
  64x64) or `isometric` (2:1 diamond: 32x16, 64x32, 128x64, 256x128; default
  64x32, exact canvas, transparent outside the diamond, bottom-centre anchored).
- `kind`: `ground` / `feature` (seamless full-bleed texture; offset-wrap +
  cross-fade seam fix + palette lock) or `object` (transparent matte cutout,
  `seamless=false`).
- Result includes `imagePath`, `imageUrl`, `rawPath`, `palette`, `seam`
  (`edgeDiff`, `interiorDiff`, `ratio`, `ok`, `method`), `variants` (palette swap /
  mirror), and for isometric `meta.iso` (`maskExact`, `opaquePixels`).
- Packs: default `packName="Custom tiles"` (appends to the project's pack); pass
  `packId` to add to an existing pack.
- `list_tile_packs(projectId)` returns custom packs plus a built-in
  `builtin:<projectId>:materials` pack (6 style-material ground tiles, 64×64)
  when the project style is set. Maps accept any pack with tiles matching the
  layout projection.

## Step 6 — maps

`create_map(projectId, width, height, name?, layout="top_down"|"isometric",
method="bsp"|"cellular"|"iso_scatter", seed?, prompt?, packId?)` — deterministic
composer (1–64 per side; `layout` defaults from project `viewAngle`; `packId`
defaults to built-in style materials or the newest compatible custom pack).

- Returns `mapId`, `layers` (`ground`, `decor`, `overlay` = 2D arrays of tileset
  entry indices / -1; `collision` = 0/1), `tileset` (atlas sheet + entries with
  `col`, `row`, `tileId`, `imageUrl`), `preview` PNG (inline when `get_map`),
  `meta` (`walkableConnected`, `walkableCount`, `method`, `featureCount`).
- Same `seed` + pack + dimensions reproduce identical layers.
- `get_map(mapId)`, `list_maps(projectId?)`, `update_map(mapId, name?, prompt?,
  layers?)`, `delete_map(mapId)`.
- `edit_map(mapId, instruction?, x?, y?, width?, height?)` — bounded keyword
  intents applied to the region (or a default half-map block), keeping
  walkability connected (`meta.editCount`, `meta.lastEdit` with `intent`,
  `method`, `applied` counts):
  - `clear` / `empty` / `plaza` / `open` / `remove` / `flatten` → make region
    walkable, clear decor/overlay (`collisionCleared`, `decorCleared`,
    `overlayCleared`).
  - `path` / `road` / `trail` / `bridge` / `corridor` / `walkway` → carve a
    1-cell corridor across the region (`pathCells`, `orientation`).
  - `tree` / `trees` / `forest` / `plant` / `bush` / `flower` / `decor` /
    `props` / `rock` / `grass` → scatter feature tiles on walkable cells
    (`featuresAdded`; falls back to re-plan if the pack has no feature tiles).
  - `water` / `river` / `pond` / `lake` / `lava` / `wall` / `block` /
    `obstacle` / `cliff` / `pit` / `chasm` / `fence` → block region cells
    (`blockedCells`; walkable area is pruned to the largest connected component).
  - Anything else → deterministic region re-plan (`method: iso_scatter|bsp`,
    `applied.rooms/features`). This is bounded keyword interpretation, not an
    open-ended AI planner.
- `export_map(mapId, format="json"|"tmx"|"godot")` — files under
  `exports/<format>/`:
  - `json`: `map.json` (portable layers + tileset metadata) + `tileset.png` +
    `preview.png`; layers round-trip with `get_map`.
  - `tmx`: `map.tmx` (Tiled 1.10, 3 layers CSV gids, collision objectgroup) +
    `tileset.png` + `preview.png`.
  - `godot`: `tileset.tres` (TileSet + TileSetAtlasSource referencing
    `res://tileset.png`; copy the folder into the Godot project) + `tileset.png`
    + `map.json` + `README.md`. Run `godot --headless --path <proj> --import`
    before loading.

## Step 7 — VFX

- `list_vfx_presets()` → 43 presets (`flame`, `ember`, `smoke`, `spark`, `leaf`,
  `rune`, `dust`, `splash`, `explosion`, `portal`, ...); `get_vfx_capabilities()`
  lists families, limits, WebM alpha, Godot billboard, element names, AI frame counts.
- `create_vfx(preset, projectId?, size=32..256, frameCount=2..64, fps=4..60,
  loop?, seed?, colors?)` — deterministic RGBA PNG frames, horizontal `sheet.png`,
  `preview.webm` (VP9 with alpha: `yuva420p` → WebM `alpha_mode=1`), `effect.zip`,
  `effect.json`, and `godot/` (`effect_frames.tres` SpriteFrames +
  `effect_billboard.tscn` AnimatedSprite3D with `billboard=1`).
  With `projectId`, preset colors are tinted to the project palette
  (`meta.styleLocked`).
- `get_vfx(vfxId)` (inline sheet, `status`), `list_vfx(projectId?)`.
- `create_vfx_elements(projectId, elements?, prompt?, size?)` → `elementPackId`; one
  image per element (`flame`, `smoke`, `shard`, `leaf`, `rune` by default, plus `spark`,
  `droplet`). `prompt` is an optional theme. Poll `get_vfx_elements(elementPackId)`, then
  call `create_vfx(preset, elementPackId=...)` as often as needed: no further images.
- `create_ai_vfx(projectId, prompt, frameCount=4|6|8|9|12|16, loop?)` draws one complete
  effect in one image; poll `get_vfx`. Use it for a unique effect, element packs for a
  consistent set. On `INVALID_OUTPUT` retry with fewer frames. The local engine
  ignores layout guides and can misread element prompts: in `localOnly` projects use
  the plain presets (`create_vfx` without a pack).

### Parallax backgrounds

- `create_parallax(projectId, prompt, layers=2..5, size?)` draws one image per layer
  (sky, far, mid, near, foreground). Poll `get_parallax(parallaxId)`: `layers` back to
  front with `scroll` speeds and `seam.ok`, `preview`, `godotScene`, `zip`.

## Step 8 — sound effects and music

Default order: local first for short sounds and music, Codex first for looping ambience.
Engines: `codex-sound` (Codex's Sound plugin, 20–40 s),
`local-audio` (Stable Audio 3 on this Mac, about 5 s; needs `pull_model("audio")` once)
and, for music only, `procedural-synth` (simple synthesizer). `localOnly` projects never
use Codex. `skippedEngines` in a result says why an earlier engine was not used.

- `generate_sound(projectId, prompt, durationSeconds?, variations=1..4, loop?, engine?,
  seed?, requestId?)` → poll `get_sound(soundId)`. Describe what is **heard**, not what is
  seen: "short wooden thud with a metal rattle", not "chest". `durationSeconds` is the
  longest length (0.3–30, default 2); silence is trimmed, so results are often shorter.
  Ask for 2–4 variations of sounds that repeat, such as footsteps and hits.
- `loop=true` makes seamless ambience of exactly 2–60 s (rain, wind, a campfire). Prefer
  `codex-sound` for these: `local-audio` ambience can hiss or sound muffled. If only the
  local model is available, make 3–4 variations and let the user pick.
- Every variation has `formats.wav|flac|ogg` with `path` and `url`. Use OGG or WAV in games.
- On `CONTENT_BLOCKED`, do not retry with another engine: describe a different sound.
- You cannot hear the results. Tell the user which files to listen to.
- `generate_music(projectId, prompt, loop=false, bars=1..32 (default 16 when loop),
  bpm=40..220 (default 100), key?, durationSeconds=2..120 (default 30, non-loop),
  engine?, seed?, requestId?, webhookUrl?)`. Instrumental only. Always set `bpm` to fit the
  mood (calm 60–80, town 90–110, battle 130–160) and name instruments in the prompt.
- Poll `get_music(musicId)` until `succeeded`/`failed`. Loop mode generates an
  extra tail, trims at the bar boundary, equal-power crossfades the seam and adds
  a 2 ms declick; `loopSeam` reports `seamDiff`, `clickThreshold`, `ok`,
  `seamDiff <= clickThreshold`, `bars`, `bpm`, `fadeSamples`, `declickSamples`.
  `encodedLoopSeam` re-checks the seam on the final encoded→decoded WAV/FLAC/OGG
  artifacts (`encodedLoopSeam.ok` requires all three; lossy OGG verified).
- Formats: `wav` (48 kHz stereo PCM24), `flac`, `ogg` (Vorbis); `downloadUrl`
  points at the WAV. `download_music(musicId, format="wav"|"flac"|"ogg")` returns
  path/url/size (HTTP: `GET /v1/music/{id}/download?format=`).
- `list_music(projectId?)`. Optional `webhookUrl` receives
  `music.completed` / `music.failed` payloads.

## Step 9 — local MLX engine, offline/localOnly, models, bench, audit

`local-mlx` is the local image engine: mflux Z-Image Turbo (q4 default, q8
selectable) + pixel-art LoRA; no credits, no network once cached.

- Project pinning: `create_project(..., engine="local-mlx", localOnly=true)`.
  `localOnly` hard-denies remote engines; offline mode (`[local] offline=true`
  or env `SPRITEN_OFFLINE=1`) filters remote engines and sets HF offline env.
- Router: `[engines] fallback = ["codex-cli", "local-mlx"]` — if the pinned /
  requested engine is disabled or unhealthy, generation falls back down the
  chain (filtered by localOnly/offline) and records `router_fallback` in audit.
- `list_models()` → cached/loaded state for `z-image-turbo-q8`, `-q4`, pixel
  LoRA and BiRefNet_lite matte, health (offline, quant, steps, memory, mflux
  version), loaded model info. `pull_model(model="default"|"all"|"q8"|"q4"|"matte"|"audio")`
  downloads/caches into `models_dir/hf/hub` (fails cleanly in offline mode).
- `bench(size=768, steps?, quant?, prompt?, seed?)` → load + 512 warmup + warm
  `size²` generation; returns `warmSeconds` (limit 60), `peakWorkingSetGb`
  (limit 18), `memoryOk`, `warmUnder60`, `pass`. Measured q4 8-step 768²:
  warm 57.7 s, peak 9.34 GB, load 8.6 s; q8 9-step 768² ~108 s / 12.64 GB.
- Engine capabilities: seed yes, negative prompt no (Z-Image Turbo CFG
  disabled), single-reference img2img yes, RGBA no, deterministic yes.
  Idle unload 10 min; memory guard (`max_working_set_gb=18`).
- Matte: BiRefNet_lite ONNX when `[local] matte_backend=auto|birefnet` and the
  model is cached; deterministic border flood fallback. Sprite variants report
  `matteMethod` (via `get_sprite`).
- `get_audit_log(projectId?, since?, kind?, limit?)` → engine calls (remote flag,
  networkUsed, role, duration), router fallbacks, summary counts
  (`remoteEngineCalls`, `localEngineCalls`, `routerFallbacks`, `byEngine`),
  offline flag. Offline/localOnly runs should show `remoteEngineCalls=0`.
- Local text/vision (Qwen3/VLM) is not enabled (skipped per user directive
  "skip local LLM"); prompt compilation stays deterministic templates.

### Paid image engines

`openai-api` and `opencode-api` bill the user per image. Use them only when the user
asks: `create_project(..., engine="opencode-api")`. `list_engines` marks them
`metered: true`. Ask before making several images with one. `get_status` shows
`paidToday`. On `QUOTA_EXCEEDED` stop and tell the user; do not switch engines or raise
the limit yourself.

## Gallery

The server's address in a browser is a gallery of everything made. After making assets,
give the user the link `<base URL>/#<projectId>` (base URL: `baseUrl` from `get_status`),
above all for sounds, which you cannot judge. The user deletes unwanted assets there. Do
not delete anything yourself unless the user asks for exactly that.

## Errors (branch on `code`)

- `ASSET_IN_USE`: something else needs it, such as a map its tiles.
- `ORIGIN_REFUSED`: a web page from another address tried to change something.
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
  animation `quality: premium`).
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

## Not yet available (Phase 5+)

Sung vocals and speech, local
text/vision LLM (skipped per directive), 3D/Character Studio.
