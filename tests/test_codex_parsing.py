from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from spriten.config import CodexConfig  # noqa: E402
from spriten.engines.base import EngineError, ImageRequest  # noqa: E402
from spriten.engines.codex_cli import (  # noqa: E402
    CodexCliEngine,
    build_command,
    build_prompt,
    find_generated_image,
    inspect_png,
    map_failure,
    parse_feature_enabled,
    parse_session_id,
    parse_tokens_used,
)

SMOKE_OUTPUT = """
workdir: /tmp/wd
model: gpt-6.1-terra
provider: openai
session id: 01a2ac5f-38ed-7bc3-b341-ac65487a92bc
--------
codex
I'll generate the icon.
tokens used
5,603
"""


def test_build_prompt_places_subject_and_operational_instructions():
    p = build_prompt("a wooden chest", "raw.png", ["STYLE reference only: match palette"])
    assert "a wooden chest" in p
    assert "Do not copy, re-encode, base64-encode" in p
    assert "IMAGE 1: STYLE reference only: match palette" in p
    assert p.index("a wooden chest") < p.index("IMAGE 1")


def test_build_command_prompt_before_images():
    refs = [Path("/tmp/style.png"), Path("/tmp/guide.png")]
    cmd = build_command("codex", "gpt-6.1-terra", "workspace-write", "PROMPT", refs)
    assert cmd[0] == "codex" and cmd[1] == "exec"
    assert cmd.index("PROMPT") < cmd.index("-i")
    assert cmd[cmd.index("-i") + 1] == str(refs[0].resolve())
    assert cmd.count("-i") == 2
    assert "--skip-git-repo-check" in cmd


def test_parse_session_and_tokens():
    assert parse_session_id(SMOKE_OUTPUT) == "01a2ac5f-38ed-7bc3-b341-ac65487a92bc"
    assert parse_tokens_used(SMOKE_OUTPUT) == 5603
    assert parse_tokens_used("no usage line") is None


def test_parse_feature_enabled():
    listing = "\n".join(
        [
            "compaction_image_budget                  stable             true",
            "image_generation                         stable             true",
            "image_generation_animation               under development  false",
        ]
    )
    assert parse_feature_enabled(listing, "image_generation") is True
    assert parse_feature_enabled("other stable true\n", "image_generation") is None
    assert parse_feature_enabled("image_generation stable false\n", "image_generation") is False


def test_map_failure_codes():
    assert map_failure(1, "Not logged in; run codex login").code == "PROVIDER_AUTH"
    assert map_failure(1, "429 Too Many Requests").code == "RATE_LIMITED"
    e = map_failure(2, "something exploded")
    assert e.code == "ENGINE_ERROR" and "exploded" in e.message


def test_inspect_png_rejects_non_png(tmp_path):
    png = tmp_path / "ok.png"
    Image.new("RGB", (8, 6), (255, 0, 0)).save(png, format="PNG")
    assert inspect_png(png) == (8, 6, "RGB", "PNG")

    jpg = tmp_path / "fake.png"
    Image.new("RGB", (8, 6), (255, 0, 0)).save(jpg, format="JPEG")
    try:
        inspect_png(jpg)
        raise AssertionError("JPEG disguised as PNG must be rejected")
    except EngineError as exc:
        assert exc.code == "INVALID_OUTPUT"
        assert "got JPEG" in exc.message

    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    try:
        inspect_png(bad)
        raise AssertionError("corrupt file must be rejected")
    except EngineError as exc:
        assert exc.code == "INVALID_OUTPUT"


def _save_png(path: Path) -> Path:
    Image.new("RGB", (4, 4), (255, 0, 0)).save(path, format="PNG")
    return path


def test_find_generated_image_prefers_requested_then_newest(tmp_path):
    workdir = tmp_path / "work"
    workdir.mkdir()
    generated = tmp_path / "generated"
    generated.mkdir()
    assert find_generated_image(workdir, "raw.png", None, generated, 0.0) is None

    other = _save_png(workdir / "other.png")
    assert find_generated_image(workdir, "raw.png", None, generated, 0.0) == other

    target = _save_png(workdir / "raw.png")
    assert find_generated_image(workdir, "raw.png", None, generated, 0.0) == target

    # session fallback when workdir has no png
    workdir2 = tmp_path / "work2"
    workdir2.mkdir()
    sdir = generated / "sess123"
    sdir.mkdir()
    sess_png = _save_png(sdir / "exec-1.png")
    assert find_generated_image(workdir2, "raw.png", "sess123", generated, 0.0) == sess_png


def test_find_generated_image_skips_empty_placeholder(tmp_path):
    """Regression for bench p04: agent left a 0-byte raw.png; fall back to session image."""
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "raw.png").write_bytes(b"")
    generated = tmp_path / "generated"
    sdir = generated / "sessXYZ"
    sdir.mkdir(parents=True)
    sess_png = _save_png(sdir / "exec-9.png")
    assert find_generated_image(workdir, "raw.png", "sessXYZ", generated, 0.0) == sess_png


def test_generate_does_not_wait_for_the_daemons_stdin(tmp_path):
    """Run as a service, the daemon's stdin is a pipe that never closes."""
    art = _save_png(tmp_path / "art.png")
    fake = tmp_path / "codex"
    fake.write_text(f'#!/bin/sh\ncat > /dev/null\ncp "{art}" raw.png\n')
    fake.chmod(0o755)
    engine = CodexCliEngine(CodexConfig(binary=str(fake), timeout_s=5), generated_root=tmp_path / "none")
    read_end, write_end = os.pipe()
    saved = os.dup(0)
    os.dup2(read_end, 0)
    try:
        raw = engine.generate(ImageRequest(prompt="x", out_dir=tmp_path / "out"))
    finally:
        os.dup2(saved, 0)
        for fd in (read_end, write_end, saved):
            os.close(fd)
    assert raw.path.is_file()


def test_find_generated_image_skips_non_png(tmp_path):
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "raw.png").write_bytes(b"not a png at all")
    assert find_generated_image(workdir, "raw.png", None, tmp_path / "none", 0.0) is None
