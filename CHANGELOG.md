# Changelog

## 0.3.0 (2026-12-27)

- New: a gallery page at the server's address. See and play everything in a project, download files, pick sprite variants, follow and cancel jobs, and delete assets or whole projects.
- Security: requests from other websites open in your browser are refused when they would change something. Use `allowed_hosts` under `[server]` if you reach Spriten through your own host name.
- Changed: short sounds and music now use the local model first if it is downloaded. Looping ambience still uses Codex first; the new `ambience` setting controls its order.
- Changed: looping ambience from the local model is less muffled, but some takes have hiss. Codex remains the better choice for ambience.
- Fixed: the error of a failed Codex sound could show the Sound plugin's private task ID.

## 0.2.0 (2026-12-27)

- New: sound effects. Describe a sound and get 1–4 variations, trimmed, at an even volume, as WAV, FLAC and OGG. Ambience such as rain or a campfire can be made as a seamless loop.
- New: AI music. Loops keep an exact number of bars and are cut where the end best matches the start.
- New engines for both: `codex-sound` (OpenAI's Sound plugin through the Codex CLI, needs a paid ChatGPT plan) and `local-audio` (Stable Audio 3 on your Mac, private and offline after a 6 GB download). The built-in synthesizer remains as a last resort for music.
- Changed: `generate_music` uses Codex first when it is available. Pass `engine: "procedural-synth"` for the old behavior.
- Fixed: the server crashed on music tracks of about 90 seconds or longer.

## 0.1.1 (2026-12-27)

- Fixed: `spriten doctor --smoke` could make a paid image that the daily limit did not count. It now uses only unpaid engines, and paid engines refuse to run outside the server.

## 0.1.0 (2026-12-27)

First release, for Macs with Apple silicon.

- Projects with a locked style: palette, pixel grid, style boards and material swatches.
- Sprites, item packs, animations, seamless and isometric tiles, maps and synthesizer music.
- Effects: 43 presets, AI-drawn element packs and complete AI-drawn effects.
- Parallax backgrounds with 2–5 layers that repeat sideways.
- Exports for Godot, Phaser, Unity, GameMaker, RPG Maker MZ and Tiled.
- MCP server for AI agents, REST API and a small command line tool.
- Image engines: Codex with a ChatGPT sign-in, Z-Image Turbo on your own Mac, Antigravity with a Google sign-in, and OpenAI or OpenCode with an API key.
- Optional style descriptions by Claude: with an Anthropic or OpenCode key, or a Claude Code sign-in.
- Offline mode and private projects that never use a remote service.
- Usage ledger, audit log and daily limits on paid requests.
