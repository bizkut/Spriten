#!/usr/bin/env python3
"""Phase 0 bench: 6 raw prompts + 1 style-reference-guided run through codex-cli.

Writes PNGs + meta.json under var/bench/<timestamp>/, a contact sheet, and
var/bench.md. Raw engine output only: no post-processing here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw  # noqa: E402

from spriten.config import Config, load_config  # noqa: E402
from spriten.engines import get_image_engine  # noqa: E402
from spriten.engines.base import EngineError, ImageRequest  # noqa: E402

PROMPTS: list[tuple[str, str]] = [
    (
        "p01_knight",
        "A single game sprite of a brave knight standing in a neutral pose, side view, "
        "full body, centered on a plain solid white background, no text, no border.",
    ),
    (
        "p02_potion",
        "A single game item icon of a round red health potion bottle with a cork, "
        "centered on a plain solid white background, no text, no border.",
    ),
    (
        "p03_iso_tree",
        "A single isometric game tile asset of an oak tree on a small grassy base, "
        "2:1 isometric view, centered on a plain solid white background, no text, no border.",
    ),
    (
        "p04_chest",
        "A single game sprite of a closed wooden treasure chest with iron bands, "
        "three-quarter view, centered on a plain solid white background, no text, no border.",
    ),
    (
        "p05_character_front",
        "A single game sprite of a hooded adventurer character standing, front view, "
        "full body, centered on a plain solid white background, no text, no border.",
    ),
    (
        "p06_pack4",
        "A 2x2 grid sheet of four game item icons: sword, shield, apple, key; each in "
        "its own cell, evenly spaced, on a plain solid white background, no labels, "
        "no text, no cell borders.",
    ),
]

GUIDED_PROMPT = (
    "A single game sprite of an elderly wizard in a blue robe holding a wooden staff, "
    "side view, full body, centered on a plain solid white background, no text, no border."
)
GUIDED_NOTE = (
    "STYLE reference only: match its palette, outline weight, shading and level of "
    "detail; do not copy its subject."
)


def run_prompt(engine, prompt: str, out_dir: Path, model: str | None, **req_kw) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    req = ImageRequest(prompt=prompt, out_dir=out_dir, model=model, **req_kw)
    t0 = time.monotonic()
    try:
        raw = engine.generate(req)
        meta = {"status": "ok", **raw.record()}
    except EngineError as exc:
        meta = {"status": "error", "error": exc.to_dict(), "duration_s": round(time.monotonic() - t0, 2)}
    except Exception as exc:  # bench should record, not die
        meta = {
            "status": "error",
            "error": {"code": "BENCH_ERROR", "message": f"{type(exc).__name__}: {exc}"},
            "duration_s": round(time.monotonic() - t0, 2),
        }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def make_contact_sheet(results: list[dict], out_path: Path) -> None:
    ok = [r for r in results if r.get("status") == "ok" and Path(r["path"]).is_file()]
    if not ok:
        return
    thumb = 256
    cell_w, cell_h, pad = 288, 312, 16
    cols = 3
    rows = (len(ok) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    for i, r in enumerate(ok):
        x = (i % cols) * cell_w
        y = (i // cols) * cell_h
        try:
            with Image.open(r["path"]) as src:
                img = src.convert("RGBA")
                bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                img = Image.alpha_composite(bg, img).convert("RGB")
                img.thumbnail((thumb, thumb))
                cx = x + (cell_w - img.width) // 2
                cy = y + pad + (thumb - img.height) // 2
                canvas.paste(img, (cx, cy))
        except Exception:
            pass
        label = f"{r.get('id', '?')}  {r.get('width')}x{r.get('height')}  {r.get('duration_s')}s"
        draw.text((x + 12, y + cell_h - 22), label, fill=(30, 30, 30))
    canvas.save(out_path)


def write_markdown(path: Path, summary: dict, results: list[dict], guided: dict, *, append: bool = False) -> None:
    title = f"# Spriten Phase 0 bench ({summary['engine']}, raw outputs)"
    lines = [
        title,
        "",
        f"- when: {summary['generated_at']}",
        f"- engine: `{summary['engine']}` model: `{summary['model']}`",
        f"- output dir: `{summary['out_root']}`",
        f"- post-processing: none (raw engine output)",
        f"- params: {summary.get('params', '-')}",
        "",
        "| id | status | size | seconds | tokens | path |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        if r.get("status") == "ok":
            lines.append(
                f"| {r['id']} | ok | {r['width']}x{r['height']} | {r['duration_s']} | "
                f"{r.get('tokens') if r.get('tokens') is not None else '-'} | `{r['path']}` |"
            )
        else:
            err = r.get("error", {})
            lines.append(
                f"| {r['id']} | error: {err.get('code', '?')} | - | {r.get('duration_s', '-')} | - | "
                f"{str(err.get('message', ''))[:120]} |"
            )
    lines.append("")
    lines.append("## Guided reference run (-i style reference)")
    lines.append("")
    if guided.get("status") == "ok":
        lines.append(
            f"- ok: {guided['width']}x{guided['height']}, {guided['duration_s']}s, "
            f"reference=`{summary.get('guided_ref')}`, output=`{guided['path']}`"
        )
    else:
        err = guided.get("error", {})
        lines.append(f"- error: {err.get('code', '?')} {err.get('message', guided)}")
    lines.append("")
    ok_n = sum(1 for r in results if r.get("status") == "ok")
    lines.append(f"Summary: {ok_n}/{len(results)} raw prompts ok; guided: {guided.get('status')}")
    lines.append("")
    lines.append(
        "Notes: raw output is opaque plain background; matte + pixelize + "
        "palette quantization happen in the sprite pipeline. Record eyeball notes here."
    )
    lines.append("")
    text = "\n".join(lines)
    if append and path.exists():
        path.write_text(path.read_text(encoding="utf-8").rstrip() + "\n\n" + text, encoding="utf-8")
    else:
        path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 0 codex-cli bench")
    parser.add_argument("--config", default=None, help="path to spriten.toml")
    parser.add_argument("--model", default=None, help="override codex model")
    parser.add_argument("--out", default=None, help="output dir (default var/bench/<ts>)")
    parser.add_argument("--only", default=None, help="comma list of prompt ids (p01_knight,...)")
    parser.add_argument("--skip-guided", action="store_true")
    parser.add_argument("--skip-compile", action="store_true", help="do not compile the markdown/contact sheet")
    parser.add_argument("--engine", choices=("codex-cli", "local-mlx"), default="codex-cli")
    parser.add_argument("--size", type=int, default=512, help="local-mlx generation size (default 512)")
    parser.add_argument("--steps", type=int, default=None, help="local-mlx inference steps override")
    args = parser.parse_args(argv)

    cfg: Config = load_config(args.config)
    cfg.ensure_dirs()
    engine = get_image_engine(args.engine, cfg)
    req_kw: dict = {}
    if args.engine == "local-mlx":
        health = engine.health()
        if not health.get("ok"):
            print(f"[bench] local-mlx unavailable: {health.get('error')}", flush=True)
            return 1
        req_kw = {"width": args.size, "height": args.size}
        if args.steps is not None:
            req_kw["metadata"] = {"steps": args.steps}
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_root = Path(args.out).expanduser() if args.out else cfg.data_dir / "bench" / ts
    out_root.mkdir(parents=True, exist_ok=True)

    selected = PROMPTS
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        selected = [(pid, p) for pid, p in PROMPTS if pid in wanted]

    results: list[dict] = []
    for pid, prompt in selected:
        print(f"[bench] {pid} ...", flush=True)
        meta = run_prompt(engine, prompt, out_root / pid, None if args.engine == "local-mlx" else args.model, **req_kw)
        meta = {"id": pid, "prompt": prompt, **meta}
        results.append(meta)
        if meta["status"] == "ok":
            print(
                f"[bench] {pid} ok {meta['width']}x{meta['height']} in {meta['duration_s']}s",
                flush=True,
            )
        else:
            print(f"[bench] {pid} ERROR {meta.get('error')}", flush=True)

    style_ref = None
    for r in results:
        if r.get("status") == "ok":
            style_ref = Path(r["path"])
            break

    guided: dict = {"status": "skipped"}
    if not args.skip_guided:
        gdir = out_root / "guided_ref"
        if style_ref is None:
            guided = {
                "status": "error",
                "error": {"code": "NO_STYLE_REF", "message": "no successful prompt to use as style reference"},
            }
            (gdir).mkdir(parents=True, exist_ok=True)
            (gdir / "meta.json").write_text(json.dumps(guided, indent=2), encoding="utf-8")
        else:
            print(f"[bench] guided_ref (style ref: {style_ref.name}) ...", flush=True)
            meta = run_prompt(
                engine,
                GUIDED_PROMPT,
                gdir,
                None if args.engine == "local-mlx" else args.model,
                reference_images=[style_ref],
                reference_notes=[GUIDED_NOTE],
                **req_kw,
            )
            guided = {"id": "guided_ref", "prompt": GUIDED_PROMPT, **meta}
            if guided["status"] == "ok":
                print(
                    f"[bench] guided_ref ok {guided['width']}x{guided['height']} in {guided['duration_s']}s",
                    flush=True,
                )
            else:
                print(f"[bench] guided_ref ERROR {guided.get('error')}", flush=True)

    if args.engine == "local-mlx":
        from importlib.metadata import version as pkg_version

        try:
            mflux_ver = pkg_version("mflux")
        except Exception:
            mflux_ver = "?"
        model_label = f"z-image-turbo-{cfg.local.model}+pixel-lora@{cfg.local.lora_scale:g} (mflux {mflux_ver})"
        params = f"size={args.size}x{args.size}, steps={args.steps or cfg.local.steps}, bake_lora={cfg.local.bake_lora}, offline={cfg.local.offline}"
    else:
        model_label = args.model or cfg.codex.model
        params = "codex exec image_generation (native ~1254px)"
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engine": args.engine,
        "model": model_label,
        "out_root": str(out_root),
        "guided_ref": str(style_ref) if style_ref else None,
        "params": params,
    }
    (out_root / "bench.json").write_text(
        json.dumps({"summary": summary, "results": results, "guided": guided}, indent=2),
        encoding="utf-8",
    )
    all_rows = results + ([guided] if guided.get("status") != "skipped" else [])
    if not args.skip_compile:
        make_contact_sheet(all_rows, out_root / "contact.png")
        write_markdown(cfg.data_dir / "bench.md", summary, results, guided, append=(args.engine == "local-mlx"))

    ok_n = sum(1 for r in results if r.get("status") == "ok")
    print(
        f"[bench] done: {ok_n}/{len(results)} raw ok; guided={guided.get('status')}; "
        f"out={out_root}; notes={cfg.data_dir / 'bench.md'}",
        flush=True,
    )
    all_ok = ok_n == len(results) and guided.get("status") in ("ok", "skipped")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
