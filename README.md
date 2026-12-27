# Spriten

[![Tests](https://github.com/bizkut/Spriten/actions/workflows/tests.yml/badge.svg)](https://github.com/bizkut/Spriten/actions/workflows/tests.yml)

Self-hosted game asset generator for AI agents. Describe your game's look once, and every sprite, tile, effect and background after that is locked to the same palette, pixel grid and style. It makes the sounds and music too.

Spriten runs as a small server on your own computer. Your coding agent talks to it over [MCP](https://modelcontextprotocol.io), and your scripts can use its REST API.

![A fox adventurer, loot items, an explosion and a forest background, all generated in one project](docs/images/showcase.png)

## What it makes

| Asset | How | Output |
|---|---|---|
| Style | 1–4 concept boards from a description; pick one to lock | 16-color palette, style rules, 6 material swatches |
| Sprites and item packs | AI-drawn, background removed | PNG at exact size, 1–3 variants or up to 8 items per sheet |
| Animations | AI-drawn frames guided by a pose skeleton | Sprite sheet, atlas, GIF |
| Tiles and maps | AI-drawn seamless or isometric tiles, generated maps | PNG, Tiled TMX, Godot TileSet, JSON |
| Effects | 43 built-in presets, AI-drawn elements, or complete AI effects | Frames, sheet, transparent WebM, Godot scene |
| Parallax backgrounds | 2–5 AI-drawn layers that repeat sideways | PNG layers, Godot `Parallax2D` scene |
| Sound effects | AI-made from a description, 1–4 variations, or looping ambience | WAV, FLAC and OGG, trimmed and at an even volume |
| Music | AI-made instrumental tracks, or a simple built-in synthesizer | WAV, FLAC and OGG, with seamless loops of an exact number of bars |

Character packages export to Godot, Phaser, Unity, GameMaker and RPG Maker MZ.

![An animated flame, explosion and magic circle](docs/images/effects.gif)

*The flame and magic circle move AI-drawn elements through built-in presets. The explosion is a complete AI-drawn effect.*

**The style lock doesn't depend on the AI behaving.** After an image is generated, Spriten itself removes the background, fits it to the pixel grid and maps every pixel to your project's palette. The untouched original is always kept next to the result.

## Requirements

- A Mac with Apple silicon. Developed and tested only there.
- [uv](https://docs.astral.sh/uv/) (it installs the right Python, 3.12 to 3.14, for you) and `ffmpeg`: `brew install uv ffmpeg`
- At least one image engine:

| Engine | Needs | Speed | Runs offline |
|---|---|---|---|
| `codex-cli` | [Codex CLI](https://github.com/openai/codex), signed in with ChatGPT | about 30–80 s per image | No |
| `local-mlx` | about 6 GB of disk, 10 GB of free memory | about 25–60 s per image on an M4 Pro | Yes |
| `agy-cli` | [Antigravity CLI](https://antigravity.google/docs/cli/headless), signed in with Google | about 20–35 s per image | No |
| `openai-api` | OpenAI API key | varies | No |
| `opencode-api` | [OpenCode](https://opencode.ai/docs/console/) API key with a balance | varies | No |

Spriten itself has no credits or subscription. Codex images count towards your ChatGPT plan's limits. The two API engines are billed per image by their provider.

`codex-cli` and `local-mlx` are on by default. To use another one, add it to `image` under `[engines]` in your settings. Antigravity makes good images but allows few: a personal account got 3 before a wait of about 5 hours (December 2026). Spriten notices this and uses your other engines until the quota is back.

### Sounds and music

Short sounds and music use the local model if you downloaded it, then Codex. Looping ambience uses Codex first, because it sounds better there. The synthesizer is the last resort for music.

| Engine | Needs | Speed | Runs offline |
|---|---|---|---|
| `codex-sound` | [Codex CLI](https://github.com/openai/codex) with its Sound plugin, signed in with a paid ChatGPT plan | about 20–40 s per sound or track | No |
| `local-audio` | 6 GB of disk, 8 GB of free memory, and the download below | about 5 s per sound, 20 s for a 2-minute track (M4 Pro) | Yes |
| `procedural-synth` | nothing; music only, simple | instant | Yes |

`local-audio` runs Stable Audio 3. **Powered by Stability AI.** Its [license](https://huggingface.co/stabilityai/stable-audio-3-medium/blob/main/LICENSE.md) is separate from Spriten's: free if you earn less than US$1 million a year, and commercial use needs a [free registration](https://stability.ai/community-license). You own what you make with it. Codex sounds carry an inaudible SynthID watermark.

Change the order with `sound`, `ambience` and `music` under `[engines]`, or pass `engine` with a single request.

## Get started

```sh
git clone https://github.com/bizkut/Spriten.git
cd Spriten
git checkout v0.2.0     # a released version; skip this for the newest changes
uv sync --locked
uv run spriten doctor   # checks the setup and your engines
uv run spriten serve    # leave this running
```

To use the local engines, download their models once while the server is running:

```sh
# images
curl -X POST localhost:8787/v1/models/pull -H 'content-type: application/json' -d '{"model": "default"}'
# sounds and music
curl -X POST localhost:8787/v1/models/pull -H 'content-type: application/json' -d '{"model": "audio"}'
```

### Connect your agent

Add Spriten to your MCP client's configuration, with the real path to this folder:

```json
{
  "mcpServers": {
    "spriten-local": {
      "command": "/path/to/Spriten/.venv/bin/spriten-mcp",
      "env": { "SPRITEN_CONFIG": "/path/to/Spriten/spriten.toml" }
    }
  }
}
```

Then ask for something like:

> Create a pixel art project for a cozy forest game, show me two style boards, and make a fox adventurer once I pick one.

[`skills/spriten-local/SKILL.md`](skills/spriten-local/SKILL.md) teaches an agent the full workflow. Copy it to your agent's skills folder.

### See what you have

Open <http://localhost:8787> in your browser for the gallery: all sprites, animations, effects, tiles, maps, backgrounds, sounds and music of a project, with players, downloads and running jobs.

![The gallery with sprites and effects of one project](docs/images/gallery.png)

You can also pick another variant of a sprite, cancel waiting jobs, and delete assets or whole projects. Deleting removes the files from your disk for good. Only the gallery and the REST API can do that; there is no delete tool for agents, except for maps.

### Or use the REST API

Interactive API documentation is at <http://localhost:8787/docs>.

```sh
curl -X POST localhost:8787/v1/projects -H 'content-type: application/json' \
  -d '{"name": "Emberwood", "artStyle": "pixel_art", "resolution": "64x64"}'
```

## Settings

`spriten.toml` holds the defaults. Put your own changes in `spriten.local.toml`, which git ignores:

```toml
port = 8790

[engines]
image = ["local-mlx"]
```

- **Work offline:** set `offline = true` under `[local]`, or start the server with `SPRITEN_OFFLINE=1`.
- **Keep one project private:** create it with `localOnly: true`. Remote engines are then refused for that project.
- **Claude (optional):** set `allow_metered = true` under `[engines]` and Claude describes style boards and refines the style rules. `provider` under `[claude]` picks how: `"api"` (Anthropic key), `"opencode"` (OpenCode key), or `"cli"` (an installed [Claude Code](https://code.claude.com/docs) signed in with a Claude subscription). Claude never draws images, and is never used for `localOnly` projects.

### API keys

Keys go in `spriten.local.toml`. Spriten refuses to start if it finds one in `spriten.toml`, because that file is shared through git.

```toml
[keys]
openai = "sk-..."
opencode = "oc_sk_..."
anthropic = "sk-ant-..."

[engines]
image = ["codex-cli", "local-mlx", "opencode-api"]
allow_metered = true
```

- Without an entry, `OPENAI_API_KEY`, `OPENCODE_API_KEY` and `ANTHROPIC_API_KEY` from the environment are used.
- Choose a paid image engine per project with `engine: "opencode-api"`, or list it first to make it the default. It is never used as an automatic fallback.
- **Daily limit:** at most 20 paid images and 200 paid text requests per day. Every attempt counts, also a failed one. Change `paid_images_per_day` and `paid_texts_per_day` under `[engines]`; `get_status` shows today's count. The limit is on requests, not dollars, because most providers don't report the price.
- Model names are under `[openai]` and `[opencode]`. **Check the price first:** on OpenCode, one image costs 2–3.5 cents with `seedream-5.5` but about $1 with `gpt-image-2.5-sunburst` (December 2026).
- OpenCode requests carry the `x-opencode-session` header and a `spriten/<version>` user agent, as OpenCode asks. The Go plan doesn't include images.

`get_usage` shows what each engine was used for, and `get_audit_log` lists every engine call and whether it left your computer.

> [!WARNING]
> The server has no login. It listens only on your own computer by default; don't expose it to a network or the internet. Other websites open in your browser can't make or delete anything: such requests are refused. If you reach Spriten through a host name of your own, add it to `allowed_hosts` under `[server]`.

## Limits

- The local engine is fine for simple single objects, such as a potion or a chest. It is clearly weaker than Codex at characters and backgrounds, can misread prompts for effect elements, and can't follow layout guides. Use Codex for animations, item packs and effects.
- AI results vary. Failed images are detected and retried once, but look at the previews before you ship them.
- Sounds and music are checked for silence, length and clean loops, but not for how they sound. Listen before you ship them.
- In a small listening test, the local model matched Codex for short sounds but not for looping ambience: its campfires had hiss or sounded muffled. Prefer Codex for ambience, or make several variations and pick one.
- Music is instrumental only.
- No 3D models and no video-based animation.

## Development

```sh
brew install --cask godot   # optional: without it, the Godot tests are skipped
uv run pytest -q
```

The tests use a stand-in image engine, so they cost nothing. They run on GitHub for every change. [`PLAN.md`](PLAN.md) records what is built and why, and [`SPEC.md`](SPEC.md) is the original design.

## License and credits

[MIT](LICENSE). The models are downloaded separately and have their own licenses: [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) and the [pixel art LoRA](https://huggingface.co/tarn59/pixel_art_style_lora_z_image_turbo) are Apache 2.0, and [BiRefNet](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX) is MIT. Local images run on [mflux](https://github.com/filipstrand/mflux).

Spriten's tools follow the naming of [Sprixen](https://sprixen.com), a hosted service, so that agent workflows carry over. This is an independent project, not affiliated with or endorsed by Sprixen.
