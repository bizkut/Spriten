from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .config import ConfigError, load_config
from .engines import get_image_engine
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

    smoke_ok = True
    if args.smoke:
        smoke_info: dict[str, Any] = {"ok": False}
        if any_ok:
            name = cfg.engines.image[0]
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
            smoke_info["error"] = "no healthy image engine to smoke-test"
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
    if "smoke" in checks:
        s = checks["smoke"]
        if s.get("ok"):
            print(
                f"smoke: ok {s['width']}x{s['height']} {s['duration_s']}s -> {s['path']}"
            )
        else:
            print(f"smoke: FAIL ({s.get('error')})")
    print(f"doctor: {'OK' if report.get('ok') else 'FAIL'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spriten", description="Spriten local asset system")
    parser.add_argument("--version", action="version", version=f"spriten {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="check config, dirs, and engine health")
    p_doc.add_argument("--config", default=None, help="path to spriten.toml")
    p_doc.add_argument("--smoke", action="store_true", help="generate one smoke image")
    p_doc.add_argument("--json", action="store_true", help="emit JSON report")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "doctor":
        return cmd_doctor(args)
    parser.error(f"unknown command: {args.cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
