from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from spriten.pipeline.anchor import strip_base
from spriten.pipeline.contact_sheet import make_contact_sheet
from spriten.pipeline.matte import remove_background
from spriten.pipeline.palette import derive_palette, hex_to_rgb, normalize_hex
from spriten.pipeline.pixelize import remove_orphan_pixels
from spriten.pipeline.sprite import SpritePostOptions, postprocess_sprite

from .helpers import PALETTE


def make_raw(path):
    img = Image.new("RGB", (400, 400), (254, 254, 254))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([120, 120, 280, 320], radius=12, fill=(190, 110, 70), outline=(40, 30, 40), width=4)
    d.rectangle([140, 160, 260, 200], fill=(240, 205, 110))
    d.rectangle([150, 300, 180, 340], fill=(60, 50, 60))
    d.rectangle([220, 300, 250, 340], fill=(60, 50, 60))
    img.save(path, format="PNG")
    return path


def test_derived_palette_keeps_small_accents_in_dark_scenes():
    rng = np.random.default_rng(0)
    night = rng.integers(0, 28, (9_800, 3))  # thousands of near-identical blacks
    lamp = rng.integers(-6, 7, (120, 3)) + (240, 170, 50)
    cloak = rng.integers(-6, 7, (80, 3)) + (180, 40, 50)
    pixels = np.concatenate([night, lamp, cloak]).astype(np.uint8)
    pal = np.array(derive_palette(pixels, 16), dtype=int)
    assert len(pal) <= 16 and pal[0].max() < 28
    for accent in ((240, 170, 50), (180, 40, 50)):
        assert np.abs(pal - accent).max(axis=1).min() <= 8, accent
    assert {tuple(c) for c in pal} <= {tuple(int(v) for v in p) for p in pixels}
    assert derive_palette(pixels[::-1], 16) == derive_palette(pixels, 16)


def test_postprocess_sprite_grid_palette_alpha_anchor(tmp_path):
    raw = make_raw(tmp_path / "raw.png")
    res = postprocess_sprite(
        raw, SpritePostOptions(target_width=64, target_height=64, palette=list(PALETTE))
    )
    assert res.image.size == (64, 64)
    arr = np.array(res.image)
    assert set(np.unique(arr[:, :, 3]).tolist()) <= {0, 255}
    assert 0 in set(np.unique(arr[:, :, 3]).tolist())

    opaque = arr[:, :, 3] > 0
    assert opaque.any()
    colors = {tuple(int(v) for v in px) for px in arr[:, :, :3][opaque]}
    assert colors <= {hex_to_rgb(h) for h in PALETTE}
    assert set(res.palette) <= set(PALETTE)

    ys, xs = np.nonzero(opaque)
    assert int(ys.max()) == 63  # touches the bottom edge
    assert abs((int(xs.min()) + int(xs.max()) + 1) // 2 - 32) <= 1
    assert res.anchor_x == (int(xs.min()) + int(xs.max()) + 1) // 2
    assert res.anchor_y == 64
    assert res.matte_method == "flood-color"
    assert arr[0, 0, 3] == 0
    assert res.background_rgb is not None and min(res.background_rgb) > 240


def test_postprocess_without_palette_derives_at_most_16(tmp_path):
    raw = make_raw(tmp_path / "raw.png")
    res = postprocess_sprite(raw, SpritePostOptions(target_width=64, target_height=64))
    arr = np.array(res.image)
    opaque = arr[:, :, 3] > 0
    colors = {tuple(int(v) for v in px) for px in arr[:, :, :3][opaque]}
    assert 1 <= len(colors) <= 16
    assert len(res.palette) == len(colors)
    assert (np.asarray(res.image)[:, :, 3] == 0).any()


def test_derive_palette_deterministic_and_capped():
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, size=(500, 3), dtype=np.uint8)
    p1 = derive_palette(pixels, 16)
    p2 = derive_palette(pixels, 16)
    assert 1 <= len(p1) <= 16
    assert p1 == p2
    assert all(all(isinstance(v, int) for v in c) for c in p1)


def test_matte_keeps_existing_alpha():
    img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    img.putpixel((5, 5), (255, 0, 0, 255))
    res = remove_background(img)
    assert res.method == "existing-alpha"
    assert res.background_fraction > 0.9


def test_strip_base_removes_wide_short_bottom_band():
    img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([35, 20, 65, 70], fill=(200, 50, 50, 255))
    d.rectangle([10, 77, 90, 82], fill=(80, 80, 80, 255))
    out = strip_base(img)
    arr = np.array(out)
    assert arr[77:83, :, 3].max() == 0
    assert arr[20:71, :, 3].max() == 255
    assert np.array(img)[77:83, :, 3].max() == 255  # input untouched


def test_orphan_cleanup_and_contact_sheet(tmp_path):
    img = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    img.putpixel((0, 0), (255, 0, 0, 255))
    img.putpixel((4, 4), (0, 255, 0, 255))
    img.putpixel((4, 5), (0, 255, 0, 255))
    out = remove_orphan_pixels(img)
    arr = np.array(out)
    assert arr[0, 0, 3] == 0
    assert arr[4, 4, 3] == 255 and arr[5, 4, 3] == 255
    f = tmp_path / "v.png"
    out.save(f)
    sheet = make_contact_sheet(
        [{"index": 1, "path": f, "width": 8, "height": 8, "selected": True}],
        tmp_path / "contact.png",
    )
    with Image.open(sheet) as im:
        assert im.width > 0 and im.height > 0


def test_normalize_hex():
    assert normalize_hex("#abc123") == "#ABC123"
    assert normalize_hex("abc123") == "#ABC123"
