---
name: spriten-local
description: "Generate style-locked game sprites through the local Spriten MCP server (stdio `spriten-local`). Phase 1 covers projects and sprites; style boards, animations, packs, tiles, maps, music and VFX arrive later."
---

# Spriten local (Phase 1)

Local replacement for the Sprixen MCP workflow. No credits or billing: every job
runs on your configured engine and its measurable usage is recorded.

- Server: MCP stdio `spriten-local` (proxies to the daemon at `http://127.0.0.1:8787`).
- If tools report `DEPENDENCY_UNAVAILABLE`, start the daemon:
  `cd /Volumes/Thunder/AI/Spriten && uv run spriten serve`.

## Step 0 — check status first

Call `get_status` (alias `get_credits`). It reports engine health
(`codex-cli` logged in + `image_generation` feature), queue depth, active limit,
measured usage and disk. `get_usage(since="24h")` shows the ledger.

## Step 1 — one project per game

1. `list_projects`; reuse an existing project for this game instead of creating a
   project per character.
2. If none exists, `create_project`:
   - `name` (required), `description` (<= 500 chars)
   - `artStyle`: `pixel_art` | `cartoon` | `anime` | `hand_drawn` | `chibi`
     (default `pixel_art`)
   - `resolution`: `16x16` | `32x32` | `64x64` | `128x128` | `256x256` | `512x512`
     (default `128x128`)
   - `viewAngle`: `side_scroll` | `top_down` | `isometric` | `front_facing`
     (default `side_scroll`)
   - `pixelPerfect`: `auto` (default) | `on` | `off`. Leave `auto`; `on` is for a
     deliberately chunky look.
   - `palette`: optional array of `#RRGGBB` colors (up to 32). When set, every
     exported sprite is snapped exactly to these colors.
   - `engine`: optional; default is the first configured engine. Pinned per
     project. `localOnly: true` requires a local engine (Phase 4; fails with
     `ENGINE_UNAVAILABLE` until then).
3. The generic bridge also works: `list_api_operations` → `describe_api_operation`
   → `call_api` (e.g. `createProject`, `createGeneration`, `getGeneration`).

## Step 2 — generate sprites

Call `generate_sprite` with a concrete subject `prompt` and `projectId`:

- Name the subject and distinctive features ("knight in silver plate armor with a
  red cape and a sword and shield"); do **not** repeat style words (art style,
  palette, resolution) once the project exists — the project and post-process lock
  them.
- `variantCount` 1–3 (default 1). Ask before requesting more than 1 unless the
  user wants options.
- `resolution` override only when this asset must differ from the project default.
- `noBase: true` for floating sprites (adds NO base / pedestal / ground plane /
  ground shadow to the prompt).
- `skipBgRemoval: true` only for full-scene art; never for character sprites.
- `requestId`: UUID for idempotency; reuse it when retrying the same request.
- Small resolutions (<= 64) read best with simple, high-contrast silhouettes.

Returns `generationId` and `status: "queued"` immediately (or the existing job with
`idempotentReplay: true` for a repeated `requestId`).

## Step 3 — poll, then select

Poll `get_generation(generationId)` about every 5 s:

- status: `queued` | `running` | `succeeded` | `failed` | `cancelled`; `stage` and
  `progress` show what is happening.
- Never resubmit while the job is in flight. If a call times out, poll
  `get_generation` before resubmitting.
- On success: `spriteId`, `variants` (each with `id`, `index`, local `path`, `url`,
  `rawPath`, `width`, `height`, `palette`, `selected`), `sprite.anchor`, and an
  inline contact-sheet PNG (`contactSheet.path` / `url`). Look at it.
- Each variant is exactly the project resolution, snapped to the project palette
  (or a derived <= 16-color palette), transparent background, anchored bottom
  center. The raw engine output is kept under `raw/`.
- Choose with `select_sprite_variant(spriteId=..., variantId=...)` or
  `select_sprite_variant(generationId=..., index=1..3)`. First variant is selected
  by default.
- `list_sprites(projectId)` / `get_project(projectId)` show saved results.

## Errors (branch on `code`)

- `VALIDATION_FAILED` / `INVALID_ARGUMENT`: read `hint.details` (`field`, `reason`)
  — fix once; if it fails again ask the user instead of guessing.
- `RESOURCE_NOT_FOUND`: call `list_projects` / `get_generation` / `list_sprites`
  and retry with an existing ID.
- `ACTIVE_GENERATION_LIMIT`: wait for active jobs (poll their IDs) before
  submitting another.
- `JOB_IN_PROGRESS`: generation not finished yet — keep polling.
- `ENGINE_UNAVAILABLE` / `PROVIDER_AUTH`: engine missing or not logged in; run
  `uv run spriten doctor`; for Codex CLI use `codex login`.
- `DEPENDENCY_UNAVAILABLE`: daemon not reachable — start `spriten serve`.
- `DEPENDENCY_UNAVAILABLE` / `TIMEOUT` on a job: inspect the existing generation
  before resubmitting.
- `FEATURE_DISABLED`: parameter belongs to a later phase (e.g. `packItems`,
  `chainAnimation`).
- `INVALID_OUTPUT` / `ENGINE_ERROR`: engine returned unusable art; retry once,
  then report the error.

## What NOT to do

- Don't create a new project per character when building one game.
- Don't repeat style words in prompts once the project exists.
- Don't set `pixelPerfect: "on"` by default.
- Don't retry a failed generation more than once automatically.
- Don't paste API keys or credentials into prompts, logs, or commits.

## Not yet available (Phase 2+)

Project style boards (`preview_project_style`, `set_project_style`), packs
(`packItems`), animations (`generate_animation`, `process_animation`),
tiles/maps/music/VFX, 3D and Character Studio. They appear in later phases.
