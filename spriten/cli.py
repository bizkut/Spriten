from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .config import METERED_ENGINES, ConfigError, load_config
from .engines import get_audio_engine, get_image_engine
from .engines.base import EngineError, ImageRequest

SMOKE_PROMPT = (
    "A single game item icon of a small red potion bottle, centered on a plain solid "
    "white background, no text, no border."
)


def _writable_dir(path: Path) -> tuple[bool, str]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".write-test-{time.time_ns()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True, ""
    except OSError as exc:
        return False, str(exc)


def cmd_doctor(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {"spriten_version": __version__, "ok": False, "checks": {}}
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        report["checks"]["config"] = {"ok": False, "error": str(exc)}
        _emit_doctor(report, args.json)
        return 1

    report["config"] = str(cfg.source)
    report["checks"]["config"] = {"ok": True, "path": str(cfg.source)}

    dirs: dict[str, Any] = {}
    all_dirs_ok = True
    for label, path in (("data_dir", cfg.data_dir), ("models_dir", cfg.models_dir)):
        ok, err = _writable_dir(path)
        info: dict[str, Any] = {"ok": ok, "path": str(path)}
        if ok:
            free_gb = shutil.disk_usage(path).free / 1e9
            info["free_gb"] = round(free_gb, 1)
        else:
            info["error"] = err
            all_dirs_ok = False
        dirs[label] = info
    report["checks"]["dirs"] = {"ok": all_dirs_ok, **dirs}

    engines_ok = True
    engines_report: dict[str, Any] = {}
    any_ok = False
    for name in cfg.engines.image:
        try:
            engine = get_image_engine(name, cfg)
            health = engine.health()
        except EngineError as exc:
            health = {"engine": name, "ok": False, "error": exc.message, "code": exc.code}
        engines_report[name] = health
        if health.get("ok"):
            any_ok = True
        else:
            engines_ok = False
    report["checks"]["engines"] = {"ok": engines_ok and any_ok, "engines": engines_report}

    # Sounds are optional: reported, but not needed for an OK.
    audio: dict[str, Any] = {}
    for name in dict.fromkeys((*cfg.engines.sound, *cfg.engines.ambience, *cfg.engines.music)):
        audio[name] = get_audio_engine(name, cfg).health()
    report["checks"]["audio"] = audio

    smoke_ok = True
    if args.smoke:
        smoke_info: dict[str, Any] = {"ok": False}
        name = next(
            (n for n, h in engines_report.items() if h.get("ok") and n not in METERED_ENGINES), None
        )
        if name:
            try:
                engine = get_image_engine(name, cfg)
                out_dir = cfg.data_dir / "tmp" / f"doctor-smoke-{time.strftime('%Y%m%d-%H%M%S')}"
                raw = engine.generate(
                    ImageRequest(prompt=SMOKE_PROMPT, out_dir=out_dir, filename="smoke.png")
                )
                smoke_info = {"ok": True, **raw.record()}
            except EngineError as exc:
                smoke_info = {"ok": False, "error": exc.to_dict()}
            except Exception as exc:  # doctor must report, not crash
                smoke_info = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            smoke_ok = bool(smoke_info.get("ok"))
        else:
            smoke_info["error"] = "no healthy unpaid image engine to smoke-test (paid ones are never used here)"
            smoke_ok = False
        report["checks"]["smoke"] = smoke_info

    report["ok"] = all_dirs_ok and engines_ok and any_ok and smoke_ok
    _emit_doctor(report, args.json)
    return 0 if report["ok"] else 1


def _emit_doctor(report: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, indent=2))
        return
    checks = report.get("checks", {})
    if "config" in checks:
        cfg = checks["config"]
        print(f"config: {'ok' if cfg['ok'] else 'FAIL'} {cfg.get('path', '')}{cfg.get('error', '')}")
    if "dirs" in checks:
        for label in ("data_dir", "models_dir"):
            info = checks["dirs"].get(label, {})
            if info.get("ok"):
                print(f"{label}: ok {info['path']} ({info['free_gb']} GB free)")
            else:
                print(f"{label}: FAIL {info.get('path', '')} {info.get('error', '')}")
    if "engines" in checks:
        for name, h in checks["engines"].get("engines", {}).items():
            if h.get("ok"):
                print(
                    f"engine {name}: ok ({h.get('version', '?')}; login={h.get('login', '?')}; "
                    f"image_generation={h.get('image_generation')})"
                )
            else:
                print(f"engine {name}: FAIL ({h.get('error', 'unknown error')})")
    for name, h in checks.get("audio", {}).items():
        print(f"sound {name}: ok" if h.get("ok") else f"sound {name}: not available ({h.get('error', 'unknown error')})")
    if "smoke" in checks:
        s = checks["smoke"]
        if s.get("ok"):
            print(f"smoke: ok {s['width']}x{s['height']} {s['duration_s']}s -> {s['path']}")
        else:
            print(f"smoke: FAIL ({s.get('error')})")
    print(f"doctor: {'OK' if report.get('ok') else 'FAIL'}")


def cmd_serve(args: argparse.Namespace) -> int:
    if args.config:
        os.environ["SPRITEN_CONFIG"] = str(Path(args.config).expanduser().resolve())
    if args.port:
        os.environ["SPRITEN_PORT"] = str(args.port)
    if args.host:
        os.environ["SPRITEN_HOST"] = args.host
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"spriten: {exc}", file=sys.stderr)
        return 1
    cfg.ensure_dirs()
    import uvicorn

    from .server.app import create_app

    host = args.host or os.environ.get("SPRITEN_HOST", cfg.server.host)
    port = args.port or int(os.environ.get("SPRITEN_PORT", cfg.port))
    uvicorn.run(create_app(cfg), host=host, port=port, log_level=args.log_level)
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    import httpx

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(json.dumps({"code": "VALIDATION_FAILED", "message": str(exc)}))
        return 1
    base = cfg.base_url
    body: dict[str, Any] = {
        "prompt": args.prompt,
        "projectId": args.project,
        "variantCount": args.variants,
    }
    if args.resolution:
        body["resolution"] = args.resolution
    if args.request_id:
        body["requestId"] = args.request_id
    if args.no_base:
        body["noBase"] = True
    try:
        with httpx.Client(base_url=base, timeout=60.0) as client:
            resp = client.post("/v1/generations", json=body)
            data = resp.json()
            if resp.status_code >= 400 or "generationId" not in data:
                print(json.dumps(data, indent=2))
                return 1
            gid = data["generationId"]
            deadline = time.monotonic() + args.timeout
            last_stage = None
            while True:
                poll = client.get(f"/v1/generations/{gid}").json()
                status = poll.get("status")
                if status != last_stage:
                    print(f"[{status}] {poll.get('stage', '')}", file=sys.stderr, flush=True)
                    last_stage = status
                if status in ("succeeded", "failed", "cancelled"):
                    print(json.dumps(poll, indent=2))
                    return 0 if status == "succeeded" else 1
                if time.monotonic() >= deadline:
                    print(
                        json.dumps(
                            {
                                "code": "TIMEOUT",
                                "message": f"generation still {status} after {args.timeout}s",
                                "generationId": gid,
                                "hint": {"action": "poll", "details": {"tool": "get_generation"}},
                            },
                            indent=2,
                        )
                    )
                    return 1
                time.sleep(args.poll_interval)
    except httpx.HTTPError as exc:
        print(
            json.dumps(
                {
                    "code": "DEPENDENCY_UNAVAILABLE",
                    "message": f"spriten daemon is not reachable at {base} ({exc}); run `spriten serve`",
                    "hint": {"action": "start_daemon"},
                },
                indent=2,
            )
        )
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spriten", description="Spriten local asset system")
    parser.add_argument("--version", action="version", version=f"spriten {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="check config, dirs, and engine health")
    p_doc.add_argument("--config", default=None, help="path to spriten.toml")
    p_doc.add_argument("--smoke", action="store_true", help="generate one smoke image")
    p_doc.add_argument("--json", action="store_true", help="emit JSON report")

    p_srv = sub.add_parser("serve", help="run the daemon (FastAPI on 127.0.0.1, port from config)")
    p_srv.add_argument("--config", default=None, help="path to spriten.toml")
    p_srv.add_argument("--port", type=int, default=None, help="override port")
    p_srv.add_argument("--host", default=None, help="override host")
    p_srv.add_argument("--log-level", default="info")

    p_gen = sub.add_parser("generate", help="generate assets through the daemon")
    gen_sub = p_gen.add_subparsers(dest="kind", required=True)
    p_sprite = gen_sub.add_parser("sprite", help="generate one sprite (3 variants optional)")
    p_sprite.add_argument("--config", default=None)
    p_sprite.add_argument("--project", required=True, help="project id")
    p_sprite.add_argument("prompt", help="subject prompt")
    p_sprite.add_argument("--variants", type=int, default=1)
    p_sprite.add_argument("--resolution", default=None)
    p_sprite.add_argument("--request-id", default=None)
    p_sprite.add_argument("--no-base", action="store_true")
    p_sprite.add_argument("--timeout", type=float, default=600.0)
    p_sprite.add_argument("--poll-interval", type=float, default=2.0)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "doctor":
        return cmd_doctor(args)
    if args.cmd == "serve":
        return cmd_serve(args)
    if args.cmd == "generate":
        if args.kind == "sprite":
            return cmd_generate(args)
        parser.error(f"unknown generate kind: {args.kind}")
    parser.error(f"unknown command: {args.cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
