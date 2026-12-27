# Spriten — build plan

Self-hosted Sprixen replacement: a local daemon + MCP server that turns prompts
into style-locked game assets. Detailed rationale and option analysis live in
`SPEC.md`; this file is the work order.

## Locked decisions

- **Stack**: Python 3.12 + uv. FastAPI/uvicorn daemon on `127.0.0.1` (default port
  8787; override it in the untracked `spriten.local.toml`), SQLite
  (`var/spriten.db`), asset store under `/Volumes/Thunder/AI/Spriten/var`, MCP stdio
  proxy (`spriten-mcp`) → daemon HTTP. Optional Streamable HTTP `/mcp` later.
- **Auth**: `codex-cli` uses the existing ChatGPT login in `~/.codex/auth.json`
  managed by `codex login` (never parsed/copied by us). `claude-api` uses
  `ANTHROPIC_API_KEY` only after verification; `claude-cli` would use the Claude
  Code login via Keychain (not installed today).
- **Engines** (pluggable adapters behind one interface, pinned per project):
  - `codex-cli` — verified image backend: `codex exec` with built-in
    `image_generation`, ChatGPT login, `gpt-6.1-terra` default / `gpt-6.1-sol` for
    structure-critical geometry. ~30–80 s/image, ~1254² PNG, opaque bg. No seed,
    ~2 concurrent, subject to ChatGPT plan limits.
  - `claude-api` — text + vision only (prompt compile, style bible, cell labels,
    QA); enabled only after `doctor` minimal request passes and `allowMetered = true`.
    Never an image backend. Credential presence alone is not "enabled".
    Optional `claude-cli` alternative: shell out to Claude Code (`claude -p
    --output-format json`, subscription login) once installed/logged in; same
    text/vision roles, same gating; never image generation.
  - `local-mlx` — Phase 4: Z-Image Turbo + pixel LoRA, ACE-Step music, BiRefNet
    matte, local Qwen3/VLM; offline and `localOnly`.
  - `localOnly` projects hard-deny `remote_engines = [codex-cli, claude-api, claude-cli, fm]`.
    `fm` (Apple PCC) is off-device and never in a localOnly route.
- **Style lock is engine-independent**: post-process guarantees palette membership,
  target pixel grid, max color count, transparent background; quality gates
  (silhouette, crispness, style similarity) can fail and trigger retry. Raw engine
  output always retained beside processed asset.
- **No credits**: usage ledger (`usage_events`) records images/tokens/ms per engine;
  subscription quota is reported `unknown` where no quota API exists.
- **MCP tools mirror Sprixen names** so agent workflows transfer. Sprixen has 58
  shortcut tools + `list_api_operations` / `describe_api_operation` / `call_api`
  (generic bridge over 120+ REST ops); we implement a phased subset + the bridge.
  Sprixen has no `create_project` shortcut (projects are made through the bridge);
  we add `create_project` as a convenience alias and keep the bridge.
- **Sprixen contract** (verified 2026-12-25 from `llms-full.txt` + `SKILL.md`):
  `artStyle` = pixel_art|cartoon|anime|hand_drawn|chibi; `resolution` =
  16x16|32x32|64x64|128x128|256x256|512x512 (fixed enum); `viewAngle` =
  side_scroll|top_down|isometric|front_facing; `pixelPerfect` default `auto`
  (`on` = nearest-neighbor, destroys detail above small pixel art); palette = hex[]
  (16-color default) or preset; project `description` ≤ 500 chars. Style =
  16-color palette, texel density, filter, proportions, light + six seamless
  material swatches. Preview boards: 1–4 16:9 (no text/logos), `batchId`, ≤2
  batches in progress, up to 3 reference images, refine via
  `refineFromPreviewId`+`instruction`, `requestId` = UUID. Animations: standard =
  Gemini sprite sheet (2–12 frames; `smoothFrames` 16|24), premium = Veo
  image-to-video (up to 96 frames); archetype explicit skips vision classification;
  `idlePreset` breath|lively|looking|item; `customDescription` ≤ 500 overrides
  preset. Error codes are stable (`VALIDATION_FAILED`/`INVALID_ARGUMENT`,
  `ACTIVE_GENERATION_LIMIT`, `RESOURCE_NOT_FOUND`, `FEATURE_DISABLED`,
  `DEPENDENCY_UNAVAILABLE`, `TIMEOUT`, `RATE_LIMITED`).
- **Disk**: models and all data on Thunder; never `~/.cache` (31 GB internal free).

## Build order

| Phase | Outcome | Gate in one line |
|---|---|---|
| 0 | Codex adapter + bench | 6-prompt bench written; doctor passes |
| 1 | Daemon, sprites, MCP end-to-end | omp creates project → 3 sprites → selects, via MCP only |
| 2 | Style boards, packs, animations, exports | walk cycle + clean 6-item pack + Godot export loads |
| 3 | Tiles, maps, music, VFX | seamless tile, map export, loop seam clean |
| 4 | Local MLX engine + offline/localOnly | Phase 1 demo repeats on `local-mlx` with network off |
| 5 | Optional: 3D library, 8-dir Character Studio | CC0 model GLB imports; 8-dir sheet consistent |

---

## Phase 0 — scaffold + Codex adapter + bench

1. `uv init`; `pyproject.toml` deps: `fastapi uvicorn pydantic httpx pillow numpy
   scipy mcp soundfile` (later extras: `onnxruntime`, `mflux`, `mlx-lm`,
   `mlx-audio`); dev: `pytest`. `.gitignore`: `.venv/ models/ var/`.
2. `spriten.toml`: port 8787, `data_dir = /Volumes/Thunder/AI/Spriten/var`,
   `[engines] image = ["codex-cli"]`, codex model `gpt-6.1-terra`,
   `allowMetered = false`, `remote_engines = ["codex-cli","claude-api","claude-cli","fm"]`.
3. `spriten/engines/base.py`: protocols `ImageEngine.generate(spec) → RawImage`
   (path, dims, engine, model, session, tokens, duration), `TextEngine.complete_json`,
   `VisionEngine.analyze`, capabilities flags (seed, negative, refs, rgba).
4. `spriten/engines/codex_cli.py`:
   - run `codex exec -m <model> -s workspace-write --skip-git-repo-check
     "<prompt>" [-i ref...]` in a per-job scratch dir; prompt before `-i`;
     prompt names the save file and asks for pixel size + solid background;
   - copy result from `~/.codex/generated_images/<session>/` (locate from output or
     newest matching), verify PNG dims; parse session id + token counts;
   - semaphore 2; timeout; map failures to `PROVIDER_AUTH` / `ENGINE_UNAVAILABLE` /
     `ENGINE_ERROR`; record `model_runs`-shaped dict.
5. `tools/bench.py`: 6 prompts (knight, potion, isometric tree, chest, character
   front, pack of 4 items) through the adapter + one `-i` reference-image run;
   write `var/bench/<ts>/` PNGs and `var/bench.md` (time, size, tokens, notes).
6. `spriten doctor` v0: codex version/login/feature check, optional 1-image smoke,
   disk/paths writable.

**Deliverable**: bench images + `var/bench.md`; adapter usable from a script.
**Gate**: `uv run python -m spriten doctor` exits 0; `uv run python tools/bench.py`
produces 6 PNGs and a guided reference-image output; bench notes written.

## Phase 1 — daemon, style lock, sprites, MCP

1. `spriten/server/db.py`: SQLite schema + migration runner. Tables: `projects`
   (incl. `engine_id`, `local_only`, palette, art_style, resolution, view_angle,
   pixel_perfect, seed), `styles`, `jobs`, `generations`, `variants`, `model_runs`,
   `usage_events`, `files`.
2. `spriten/server/store.py`: `var/projects/<id>/sprites/<spriteId>/`
   `{v1.png…, selected.json, meta.json, raw/v1-<engine>.png}`; content-addressed
   `files`; project file helpers.
3. `spriten/server/jobs.py`: SQLite-backed queue, idempotent `requestId` (UUID),
   states `queued|running|succeeded|failed|cancelled`, progress + stage, active-job
   limit, worker thread. Poll `get_generation` (~5 s); never resubmit while in
   flight; optional `webhookUrl` callback. Error codes mirror Sprixen where they
   apply: `VALIDATION_FAILED`/`INVALID_ARGUMENT`, `RESOURCE_NOT_FOUND`,
   `ACTIVE_GENERATION_LIMIT`, `DEPENDENCY_UNAVAILABLE`, `TIMEOUT`, `RATE_LIMITED`,
   `FEATURE_DISABLED` — plus local `ENGINE_UNAVAILABLE`, `PROVIDER_AUTH`,
   `INVALID_OUTPUT`.
4. Post-process pipeline (`spriten/pipeline/`):
   - `matte.py` — v1 deterministic background removal: border flood-fill color
     distance + alpha threshold (paper/plain bg from Codex); keep interface for
     BiRefNet swap in Phase 4.
   - `anchor.py` — crop to content bbox, compute bottom-center anchor, optional
     `no_base` strip.
   - `pixelize.py` — nearest downsample to target resolution, pixel-grid snap.
   - `palette.py` — OKLab nearest quantization to project palette/preset, max-color
     cap, anti-alias/orphan-pixel cleanup, optional dither.
   - `contact_sheet.py` — variant preview sheet.
5. `spriten/server/service.py`: `create_project` (enum validation: artStyle,
   resolution, viewAngle, pixelPerfect, palette; description ≤ 500),
   `generate_sprite` (compile prompt from subject + style fields, call engine per
   project, `variantCount` 1–3 default 1, `resolution` override, `noBase`,
   `skipBgRemoval` scenes only, `pixelPerfect`, postprocess, save, usage event),
   `get_generation`, `list_sprites`, `select_sprite_variant`, `list_projects`,
   `get_status` (engines health, queue, measured usage, ETA, disk/RAM),
   `list_engines`, `get_usage`.
6. `spriten/server/app.py`: REST `/v1/projects`, `/v1/generations` (+ `/select`),
   `/v1/status`, `/v1/engines`, `/v1/usage`, `/v1/sprites/*`; `/files/*` static.
7. `spriten/mcp_server.py`: FastMCP stdio proxy to daemon; tools: `get_credits`
   (alias `get_status`), `list_engines`, `get_usage`, `list_projects`,
   `create_project`, `get_project`, `generate_sprite`, `get_generation`,
   `list_sprites`, `select_sprite_variant`, `list_api_operations`,
   `describe_api_operation`, `call_api`. Results return path + URL + inline
   contact-sheet PNG.
8. CLI: `spriten serve|doctor|generate sprite --project P "prompt"`.
9. Register `spriten-local` in `~/.omp/agent/mcp.json` (stdio wrapper).
10. `skills/spriten-local/SKILL.md`: adapted Sprixen skill (status → one project
    per game → style → sprite → animations one at a time → export; poll don't
    resubmit; verify pack cells; prompt rules: name subject features, no style
    words once project exists, describe motion for animations; error handling).

**Deliverable**: working sprites via MCP.
**Gate**: fresh omp session, agent-only: create 64×64 `pixel_art` project with 16-color
palette → `generate_sprite` 3 variants ("wooden treasure chest") → poll
`get_generation` → `list_sprites` → `select_sprite_variant`. Assert: output exactly
64×64; colors ⊆ palette; transparent outside sprite; bottom-center anchor; raw file
retained; usage event recorded; invalid enum returns `VALIDATION_FAILED`/
`INVALID_ARGUMENT`; duplicate `requestId` does not run twice; kill daemon mid-job
→ restart → state is clean and pollable.

## Phase 2 — style boards, packs, animations, exports

1. Style flow: `preview_project_style` (1–4 16:9 1024×576 boards, no text/logos,
   each with summary + extracted palette; `batchId`; `requestId` UUID; ≤2 batches
   in progress; up to 3 reference images), `get_project_style_previews(batchId)`
   (show boards to the user unless autonomous), refine via `refineFromPreviewId` +
   `instruction`, `set_project_style` with exactly one of
   `previewId|spriteId|referenceImageUrl|description`, `get_project_style`. Style
   bible JSON: 16-color palette, maxColors, outline, shading, light, texelDensity,
   filter, proportions, promptBlock, negativeBlock, plus six 256² palette-locked
   seamless material swatches. Vision extraction: `claude-api` only when verified
   + `allowMetered`; else deterministic palette + template (local VLM in Phase 4).
2. Packs: `generate_sprite` `packItems` (≤8) + `packType` (small items only, not
   characters); one PIL guide-grid sheet; `pipeline/slicer.py` connected components
   on alpha, reject/flag border-touching or merged cells, label by content (vision
   if available, else cell order), regenerate damaged items singly.
3. Animation params: `type` idle|walk|run|attack|jump|death|hurt|custom; explicit
   `archetype` (skips classification); `direction` 8 compass (generate only what
   the game uses; side-view default right); `weaponHand`, `weaponType`,
   `hasShield`; `quality` standard|premium; `idlePreset` breath|lively|looking|item;
   `customDescription` ≤ 500 chars (overrides preset; motion only); `frameCount`
   2–12; `fps` 4–60; `smoothFrames` 16|24 (standard); `resolution` (only to match
   a base-sprite override); `normalizeSize`. Standard: `pipeline/rig.py` +
   `pose_guide.py` frame pipeline via codex-cli `-i base_sprite -i pose_guide` →
   post-process per frame → bbox/anchor normalize → near-duplicate rejection → loop
   check → sheet + atlas + GIF. Premium: video path (optional; Sprixen uses Veo,
   up to 96 frames). Add `process_animation` (stabilize|tight|aggressive) and
   `list_sprite_animations` (latest per type+direction wins).
4. Exports: `pipeline/exports/atlas.py` (Aseprite/TexturePacker JSON), `godot.py`
   (SpriteFrames `.tres`), `phaser.py`; `export_character_package` for
   `godot|phaser|unity|gamemaker|rpgmaker-mz` → ZIP with normalized sheets, atlas
   JSON, engine-native file, README.
5. Tools: `preview_project_style`, `get_project_style_previews`,
   `set_project_style`, `get_project_style`, `generate_animation`, `get_animation`,
   `process_animation`, `list_sprite_animations`, `export_character_package`;
   REST mirror. `generate_sprite` extras: `noBase` adds "NO base, NO pedestal, NO
   ground plane, NO ground shadow"; `skipBgRemoval` only for full scenes; optional
   `chainAnimation(s)`.

**Deliverable**: style lock via boards, packs, animation sheets, engine exports.
**Gate**: pick a style board → style bible + 6 material swatches written; pack of 6
items yields 6 valid cells (0 border-crossing, 0 merged); 6-frame humanoid
walk-right: every frame on-grid and palette-locked, anchor variance ≤ 1 px, frame
diffs non-zero, loop continuity passes; exported Godot `.tres` parses and loads in
a sample scene; Phaser atlas valid JSON; `process_animation` tight/stabilize
changes output deterministically.

> **Update, December 27, 2026:** sounds and music now come from `codex-sound` (Codex's
> Sound plugin) and `local-audio` (Stable Audio 3 medium on MLX), with `procedural-synth`
> as the last fallback for music. Code: `engines/codex_sound.py`, `engines/stable_audio.py`,
> `pipeline/sound.py`, `server/audio_api.py`. Another engine takes over only when surely
> nothing was made; never after a content block. ACE-Step is no longer planned.
>
> **Gallery:** `server/gallery_api.py` (listing, exact deletion, cancelling) and
> `server/web/` (plain HTML, CSS and JavaScript, no build step). Every asset has its own
> folder, which is what deletion removes.

## Phase 3 — tiles, maps, music, VFX

1. Tiles (`pipeline/tile.py`): `generate_tile` via codex-cli **with project style
   lock** (Sprixen's tile call takes no projectId and ignores its lock — deliberate
   improvement here); seam fix (offset-wrap + edge cross-fade); isometric =
   top-down square → 2:1 diamond resample on 64×32 / 128×64 anchored bottom-center,
   exact tile return; autotile/mask variants by compositing + palette swaps;
   `list_tile_packs` (built-in + custom).
2. Maps (`pipeline/mapgen.py`): deterministic composer per view angle (BSP rooms /
   cellular noise / iso scatter), layers ground/decor/overlay/collision, connected
   walkability, edge autotiling, feature placement, preview PNG render; fields
   name, width, height, dimensions 1–64; `create_map`, `list_maps`, `get_map`,
   `update_map`, `edit_map` (bounded keyword intents clear/path/add_decor/block,
   else deterministic region re-plan), `delete_map`, `export_map`
   (json, tmx, godot). 3D planet/world maps are out of scope.
3. Music (implemented with the explicit `procedural-synth` engine; local LLM
   skipped per user directive — ACE-Step 1.5 MLX deferred, not claimed):
   `engines/music.py` deterministic 48 kHz stereo synth → loop mode = extra tail →
   bar-boundary trim → equal-power crossfade + 2 ms declick; export FLAC
   (Sprixen parity) + WAV/OGG + loop metadata; seam re-checked on encoded→decoded
   WAV/FLAC/OGG; download endpoint. Tools `generate_music`, `get_music`,
   `list_music`, `download_music`; optional `webhookUrl`
   (`music.completed|failed`).
4. VFX (`pipeline/vfx.py`): procedural particle/sheet renderer presets (flame,
   ember, smoke, spark, leaf, rune, dust, splash, …; catalogue matching Sprixen's
   ~43 families), transparent WebM (VP9 alpha) + PNG sequence + ZIP + Godot 3D
   billboard scene; `list_vfx_presets`, `get_vfx_capabilities`, `create_vfx`,
   `get_vfx`, `list_vfx`. AI-drawn VFX (`create_ai_vfx`, `create_vfx_elements`,
   `list_vfx_elements`, `elementPackId`) stay optional in Phase 5.

**Deliverable**: tilesets, maps, music loops, procedural VFX.
**Gate**: tile seam error (edge diff) ≤ interior diff threshold; iso tile lands in
64×32 diamond and repeats cleanly on test grid; TMX parses and Godot TileSet loads;
map export round-trips; 16-bar loop seam diff below click threshold; VFX WebM has
alpha and loops.

## Phase 4 — local MLX engine + offline/localOnly

1. Install `mflux` in project venv; set `HF_HOME` / `SPRITEN_MODELS` to Thunder.
   Pull Z-Image Turbo q8 + `tarn59/pixel_art_style_lora_z_image_turbo` (LoRA bake
   mode per installed mflux: direct-delta = baked, others may need
   `--no-bake-lora`; verify empirically). Measure q4 fallback. Run the Phase 0
   6-prompt bench; append to `var/bench.md`.
2. `engines/mflux_engine.py`: text2img with seed/steps/resolution/negative/LoRA;
   single resident model, idle unload 10 min, ~18 GB working-set cap, memory guard;
   capability flags. Optional: Qwen-Image 2.1 for RGBA/reference edit.
3. Router: fallback chains per role, `localOnly` hard filter, engine pin per
   project, `list_models`, `pull_model`, `bench` tools.
4. Upgrade matte to BiRefNet (onnxruntime) with deterministic border matte fallback.
5. Optional local text/vision: Qwen3 4B/8B via `mlx_lm.server` for prompt compile
   and offline fallback.

**Deliverable**: fully local path; engine-agnostic project demo.
**Gate**: repeat the Phase 1 MCP demo with project engine `local-mlx` and
`localOnly = true` while the network is disconnected; audit logs show zero remote
calls; local bench peak RAM < 18 GB and warm 768² sprite ≤ 60 s; disable
codex-cli → chain falls back to local cleanly.

## Phase 5 — optional extensions

- 3D: CC0 library index (Poly Haven/Kenney/Sketchfab CC0), Blender-headless style
  adaptation → GLB (real meters, ground pivot). Tools: `search_3d_library`,
  `adapt_3d_library_model`, `plan_3d_kit`, `build_3d_kit`, `get_3d_kit`,
  `generate_3d_model`, `get_3d_model`, `list_3d_models`, `animate_3d_model`,
  `get_3d_animation`.
- Character Studio 8-direction (Sprixen uses a 3D library, not 8 separate
  generations): `list_3d_character_library` (knight, barbarian, mage, rogue,
  rogue_hooded + accessories), `customize_3d_character` (baseSlug, prompt,
  fromModelId) → poll `get_3d_character`, `render_3d_sprite_sheet`
  (animationType idle|walk|run|attack|jump|death|hurt, frames default 8, size
  64–256 default 128) → poll `get_3d_sprite_render`; result is a Sprite with 8
  directional animations so existing exports work. `create_character_moveset`
  (poses relaxed/victory + idle/combat idle/walk/run/combos/hurt/death/jump/
  flourish/dodge/special/victory; dryRun; ZIP moveset.json).
- AI VFX: `create_ai_vfx`, `create_vfx_elements`, `list_vfx_elements`, element
  packs; parallax backgrounds; project style LoRA only if the similarity gate
  proves it necessary; minimal web UI; Streamable HTTP MCP for non-omp clients.
- Explicitly NOT planned: AI Game Builder, Sprixen Live game servers, game-dev
  skill marketplace, billing, 3D planet world builder.

**Gate**: adapted CC0 GLB imports into Blender/Godot at real scale; Character
Studio 8-dir sheet consistent across directions; character package ZIP imports into
sample project; moveset ZIP includes poses + moveset.json.

## Sprixen alignment check (2026-12-25)

Re-checked `https://sprixen.com/llms-full.txt` (unchanged since first fetch) and
`https://sprixen.com/skills/sprixen/SKILL.md` (updated wording). Changes made above:

- Contract enums/defaults added: fixed resolution enum, 16-color style palette,
  six material swatches, `batchId` + ≤2 preview batches, 3 reference images,
  `customDescription`, `idlePreset`, `smoothFrames`, `packType`, `noBase` wording,
  `ACTIVE_GENERATION_LIMIT`, Sprixen error codes.
- Phase 1: generic bridge tools (`list_api_operations`/`describe_api_operation`/
  `call_api`) + `create_project` alias (Sprixen has no create-project shortcut) and
  `skills/spriten-local/SKILL.md`.
- Phase 2: `process_animation`, export engines
  `godot|phaser|unity|gamemaker|rpgmaker-mz`; animation standard = Gemini sprite
  sheet / premium = Veo per Sprixen docs.
- Phase 3: `update_map`/`delete_map`, map dimensions 1–64, music FLAC download,
  VFX capabilities/list/elements tools, transparent WebM + Godot billboard.
- Phase 5: real 3D kit tools and Character Studio tool names/flow.
- Deliberate deviations kept: style-locked `generate_tile` (Sprixen ignores its
  lock), engine pinning, local-only routing, raw-output retention, mechanical
  palette/grid post-process, no credits.
- Model attribution, with sources: sprixen.com homepage JSON-LD says "AI sprite
  generation with Google Gemini"; `SKILL.md` says standard animation = Gemini sprite
  sheet, premium = Veo image-to-video. `llms-full.txt` does not name sprite models;
  no model versions or providers for 3D/music/matting are disclosed.
- Out of scope: AI Game Builder, Sprixen Live, game-dev skills marketplace,
  billing, 3D planet world builder.

## Status

- Phase 0 done: codex adapter + bench (6/6 + guided), doctor, `var/bench.md`.
- Phase 1 implemented: daemon (FastAPI :8787, SQLite, job queue), sprite pipeline
  (matte → anchor → pixelize → palette → contact sheet), REST `/v1` + `/files`,
  MCP stdio `spriten-local` (14 tools incl. generic bridge), CLI `serve`/`generate`,
  `skills/spriten-local/SKILL.md`, tests (24 passed).
  Verified with a standalone MCP stdio client (`tools/phase1_gate.py` spawns
  `spriten-mcp` + `ClientSession`): 3 chest variants end-to-end, 64x64, palette
  subset, alpha {0,255}, bottom-center anchor, raw retained, idempotent requestId,
  invalid enum, selection, usage, api bridge, restart-mid-job cleanly failed.
  **Fresh omp session gate passed** once `spriten-local` MCP tools loaded in-session:
  project `prj_799fea2e7773` → 3 chest variants (`spr_bffe6ed13dfe`) via
  `mcp-spriten_local` tools only (`create_project`, `generate_sprite` with
  `requestId` + replay, `get_generation` poll incl. inline contact sheet,
  `list_sprites`, `select_sprite_variant` index 2, `get_usage`), assets verified
  (64x64, palette subset, alpha {0,255}, bottom-center anchor, raw retained;
  contact sheet refreshes `[selected]` on selection).
  Daemon runs as service `spriten` (restart with `o2ctl services restart spriten`).
- Phase 2 implemented + verified (see `var/phase2-gate.json`):
  - Style: preview batches (16:9 1024×576, ≤2 in progress, UUID idempotency, refine,
    ≤3 refs), `set_project_style` from exactly one of preview/sprite/reference/
    description, deterministic style bible + 6 palette-locked 256² material swatches,
    project palette persisted; optional Claude vision only when `allow_metered` +
    verified key (default deterministic templates).
  - Packs: `generate_sprite(packItems 1-8, packType)` → PIL guide grid → matte →
    connected-component slicer with border/merged/empty flags → single-item
    regeneration; 6-item real gate: `finalDefects=0`, grid 2×3, attempts=1, regen=0.
  - Animations: procedural pose guides (5 archetypes), parallel frame generation
    (2 workers), shared-scale normalization, palette lock, duplicate-frame retry,
    loop metrics, sheet/atlas/GIF; `process_animation` stabilize/tight/aggressive
    (deterministic, non-destructive); `list_sprite_animations` latest flags.
  - Exports: `export_character_package` for godot/phaser/unity/gamemaker/rpgmaker-mz;
    Godot `.tres` loaded in headless Godot 4.8 (SpriteFrames, default + walk_right,
    6 frames); Phaser atlas+animations JSON verified.
  - Tests: 33 passed, incl. stub-engine style/pack/animation/export flow, HTTP
    routes, slicer flags, seamless swatch, and real Godot headless load.
  - Real MCP gate (`tools/phase2_gate.py`, standalone MCP stdio client, 23 tools):
    PASS (style board → style lock → 6-item pack → knight sprite → 6-frame
    walk-right: anchorVariance {x:1,y:0}, diffs>0, loop ok → process → exports).
  - Deviations: animation `quality: premium` (video path) and `chainAnimation(s)`
    return `FEATURE_DISABLED` (use `generate_animation`); Codex adapter now passes
    `-c daybreak=false` (`[codex] daybreak=false`) because the user's global Codex
    config enables Daybreak, which is unavailable for `gpt-6.1-terra`.
- Phase 3 implemented + verified (see `var/phase3-gate.json`):
  - Tiles (`pipeline/tile.py`, `server/tile_api.py`): `generate_tile` is
    style-locked (requires `projectId`; prompt includes style bible block + project
    palette; `kind` ground/feature/object; `projection` top_down/isometric).
    Seamless ground = downscale → palette lock → offset-wrap + center cross-fade →
    seam metrics (edge diff vs interior diff, `ok`) → mirror fallback; isometric =
    seamless top-down square → exact 2:1 diamond (64×32 / 128×64, mask exact,
    transparent outside, wraps in source space); objects = matte/cutout.
    Deterministic palette-swap/mirror variants; `list_tile_packs` returns custom
    packs + built-in style material pack (6 tiles derived from style swatches).
  - Maps (`pipeline/mapgen.py`, `server/map_api.py`): deterministic composer
    (top_down BSP rooms+corridors, isometric iso_scatter / cellular), layers
    ground/decor/overlay/collision, connected walkability verified, neighbor-mask
    variant autotiling, feature placement; preview PNG render (2:1 iso painter
    order); `create_map`/`list_maps`/`get_map`/`update_map`/`edit_map`/`delete_map`/
    `export_map` (json round-trip, TMX with 3 layers + collision objectgroup,
    Godot TileSet `.tres` + atlas + map.json loaded in headless Godot 4.8).
    Dimensions 1–64. `edit_map` uses bounded keyword intents on the region
    (`clear`, `path`, `add_decor`, `block`) and falls back to deterministic
    region re-plan; applied counts recorded in `meta.lastEdit`; walkability is
    pruned to the largest connected component.
  - VFX (`pipeline/vfx.py`, `server/vfx_api.py`): 43 procedural presets across 8
    families (flame, particles, puff, rune, burst, ring, splash, streak);
    deterministic RGBA frames, horizontal sheet, VP9 WebM with alpha
    (`yuva420p` → WebM `alpha_mode=1`, decoded alpha verified), deterministic ZIP,
    Godot SpriteFrames + AnimatedSprite3D billboard scene (loads headless);
    `list_vfx_presets`, `get_vfx_capabilities`, `create_vfx`, `get_vfx`, `list_vfx`.
    AI-drawn VFX deferred to Phase 5.
  - Music (`engines/music.py`, `pipeline/music.py`, `server/music_api.py`): async
    job kind `music`; explicit `procedural-synth` engine (48 kHz stereo,
    prompt style/key/bpm/seed; no model, local LLM skipped per user directive) →
    loop = extra tail + bar-boundary trim + equal-power crossfade + 2 ms declick →
    WAV/FLAC/OGG + loop metadata; `loopSeam` pre-encode and `encodedLoopSeam`
    re-checked on decoded WAV/FLAC/OGG; `generate_music`, `get_music`,
    `list_music`, `download_music`, `/v1/music/{id}/download`;
    `music.completed|failed` webhooks; idempotent `requestId`.
    `engine="procedural-synth"`, `aceStepAvailable=false`; ACE-Step 1.5 MLX is
    deferred/not claimed.
  - Tests: 40 passed (7 new Phase 3 tests: tile seam/iso pipeline, style-locked
    tiles + packs, maps + exports + Godot TileSet + round-trip + semantic edit
    intents clear/path/add_decor/block/replan, VFX render/WebM alpha/Godot
    billboard, 16-bar loop seam + encoded OGG/FLAC seam + formats, async music
    service + validation/failure, HTTP Phase 3 routes).
  - Real MCP gate (`tools/phase3_gate.py`, standalone MCP stdio client): PASS —
    real Codex style board + style lock → real tiles (top-down 64×64 seam ok,
    iso 64×32 exact diamond + lattice tiling, object tile) → iso map + semantic
    clear edit (region walkable, connected) + JSON/TMX/Godot exports (Godot
    TileSet loads) → VFX flame VP9 alpha + Godot billboard → 16-bar music loop
    seam ≤ click threshold (pre-encode seamDiff 0.0; decoded OGG seam 0.0095 ≤
    threshold 0.2687) + FLAC/WAV/OGG download.
- Phase 4 implemented + verified (see `var/phase4-gate.json`):
  - Installed `mflux` 0.25.0 + `onnxruntime` in the project venv; models cached on
    Thunder under `models/hf/hub`: `mflux-community/z-image-turbo-mflux-q8` (11 GB)
    and `-q4` (5.9 GB), `tarn59/pixel_art_style_lora_z_image_turbo` (170 MB),
    `onnx-community/BiRefNet_lite-ONNX` (224 MB). HF_HOME forced to
    `models_dir/hf`.
  - Engine (`engines/mflux_engine.py`): Z-Image Turbo + pixel LoRA (baked,
    scale 0.8; 480/480 keys matched; baked retains ~74-79% update due to
    quantization rounding; `bake_lora` configurable), seed/steps/size/single-ref
    img2img, capabilities `seed=True, negative_prompt=False (CFG disabled),
    reference_images=True, deterministic=True`. Single resident model with RLock,
    idle unload 10 min, memory guard (`max_working_set_gb=18`; conservative 75%
    available-memory threshold), peak memory recorded per run. q4 is default
    (768² 8-step warm 57.67 s, peak 9.34 GB); q8 measured 768² 9-step ~108 s,
    peak 12.64 GB (selectable via `model="q8"` / `[local] model`).
  - Router (`Service._resolve_engine`): per-role fallback chain
    `[engines] fallback`, `localOnly` and offline hard-filter remote engines,
    engine pin per project, health cache (20 s); fallback recorded in audit
    (`router_fallback`) and generation params. Applied to sprites, style,
    animations, tiles.
  - Audit (`audit_events`, migration v4): every image call records `engine_call`
    (remote flag, networkUsed, role, model, duration) and router fallbacks;
    `get_audit_log` returns events + summary counts. `offline` mode
    (`[local] offline=true` or `SPRITEN_OFFLINE=1`) blocks remote engines and sets
    `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`.
  - Matte (`pipeline/matte.py`): optional BiRefNet_lite ONNX backend (1024²
    normalized input, binary alpha) with deterministic border flood fallback;
    selected via `[local] matte_backend=auto|birefnet|border` (default border in
    tests, auto in `spriten.toml`).
  - Tools/REST: `list_models`, `pull_model` (default/all/q8/q4/matte), `bench`
    (load + 512 warmup + warm 768², checks ≤60 s and ≤18 GB), `get_audit_log`,
    plus MCP `get_sprite`; `/v1/models`, `/v1/models/pull`, `/v1/bench`,
    `/v1/audit`; api_operations entries.
  - Phase 0 6-prompt bench rerun with local-mlx q4 512² 8 steps appended to
    `var/bench.md`: 6/6 raw ok (23.7-31.1 s each; guided img2img ok 90 s).
  - Local text/vision (Qwen3 4B/8B / Qwen3-VL) skipped per user directive "skip
    local LLM"; prompt compile remains deterministic templates.
  - Tests: 45 passed (5 new Phase 4 tests: router localOnly/offline/fallback/audit,
    model cache/pull/health/memory guard, bench service, BiRefNet+fallback matte,
    HTTP Phase 4 routes).
  - Real MCP gate (`tools/phase4_gate.py`, standalone MCP stdio clients + temp
    daemons): PASS — bench q4 768² steps=8 warm 57.67 s (≤60), peak 9.34 GB
    (≤18), load 8.61 s; offline daemon (SPRITEN_OFFLINE/HF_HUB_OFFLINE,
    blackhole proxy, engines.image=[local-mlx]) localOnly project: 3 chest
    variants 64×64 palette/alpha/anchor/raw ok, matte=birefnet, idempotent
    requestId, select, usage local-mlx metered 0, audit remoteEngineCalls=0,
    localEngineCalls=3; second daemon with codex-cli disabled: project pinned to
    codex-cli generated via local-mlx with audit routerFallback requested
    codex-cli -> used local-mlx, remoteEngineCalls=0.
- After Phase 4: Claude Haiku 5.5 is the optional metered text/vision helper for style
  boards and style bibles (never images). `localOnly` projects and offline mode never
  reach Claude, not even its availability probe. Every Claude call is in the usage
  ledger (successful ones) and the audit log (all, with the error if it failed).
- `claude-cli` implemented: `[claude] provider = "cli"` sends the same requests through
  Claude Code's own sign-in, with tools and customizations off and API keys removed.
- API keys: `[keys]` in the untracked `spriten.local.toml` (refused in `spriten.toml`),
  else environment variables. Paid image engines `openai-api` and `opencode-api` need
  `allow_metered` and are used only when pinned, requested or listed first. OpenCode
  requests always send `x-opencode-session`; reported cost lands in the usage ledger.
- `agy-cli` image engine: Google Antigravity CLI in headless mode with its own sign-in
  (allowed by Google's terms; never use its token directly). The CLI reports SUCCESS when
  its image tool failed, so the image file decides. A quota error blocks the engine until
  the stated reset time.
- Daily limits `paid_images_per_day` / `paid_texts_per_day` count every request sent with
  an API key (audit kinds `paid_image`, `paid_text`); over the limit: `QUOTA_EXCEEDED`.
- GitHub Actions runs the tests on Apple silicon for every push and pull request.
- Phase 5, effects and parallax implemented:
  - Element packs (`create_vfx_elements`, `list_vfx_elements`, `get_vfx_elements`): one
    image per element on a chroma key; `create_vfx(elementPackId)` moves them through
    any of the 43 presets without further images.
  - `create_ai_vfx`: all frames in one image, assigned to frames by connected shape so
    particles are not cut; one retry, then `INVALID_OUTPUT` with the bad frames.
  - Parallax (`create_parallax`, `get_parallax`, `list_parallax`): 2–5 layers that repeat
    horizontally through a least-difference cut (no blending), Godot `Parallax2D` scene.
- Shared settings live in `spriten.toml`, personal ones in the untracked
  `spriten.local.toml`; relative paths start at the config file.
- Decided against: rigging (small pixel art rotates badly; Godot/Spine do it better).
- Still open in Phase 5: 3D library, 8-direction Character Studio.
