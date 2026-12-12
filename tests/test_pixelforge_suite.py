"""Comprehensive behavioral & end-to-end test suite for universal PixelForge plugin."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PLUGIN_ROOT / "skills" / "pixelforge" / "scripts"
RUN_PY = SCRIPTS_DIR / "run.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pixelforge import (
    BUILTIN_PALETTES,
    ConversionConfig,
    apply_pixel_patch,
    build_critic_sheet,
    build_tile_preview,
    convert_to_true_pixel_art,
    detect_pixel_grid,
    load_palette_file,
    load_resolved_settings,
    resolve_palette,
    slice_sprite_sheet,
    write_default_config,
)


def _make_pixel_sprite(size: int = 16, scale: int = 8, bg=(255, 0, 255), blur: bool = False) -> Image.Image:
    base = Image.new("RGB", (size, size), bg)
    px = base.load()
    assert px is not None
    m = max(2, size // 6)
    for y in range(m, size - m):
        for x in range(m, size - m):
            if y in (m, size - m - 1) or x in (m, size - m - 1):
                px[x, y] = (32, 22, 18)
            elif y < size // 2:
                px[x, y] = (220, 90, 70) if (x + y) % 2 == 0 else (185, 65, 50)
            else:
                px[x, y] = (235, 195, 140)
    # Bright gold accent in center
    cx, cy = size // 2, size // 2 + 1
    px[cx, cy] = (250, 212, 82)
    big = base.resize((size * scale, size * scale), Image.Resampling.NEAREST)
    if blur:
        big = big.filter(ImageFilter.GaussianBlur(radius=0.7))
    return big


@pytest.mark.parametrize("grid_n,scale", [(16, 48), (24, 16), (32, 8), (48, 4)])
def test_grid_detect_handles_tiny_16x16_through_detailed_blocks(grid_n: int, scale: int) -> None:
    img = _make_pixel_sprite(size=grid_n, scale=scale, blur=(scale >= 8))
    grid = detect_pixel_grid(img, min_cell=3.0, max_cell=72.0)
    assert abs(grid.cell_w - scale) <= max(0.5, scale * 0.06), f"Expected ~{scale}, got {grid.cell_w}"
    assert abs(grid.cell_h - scale) <= max(0.5, scale * 0.06)


def test_single_side_width_or_height_computes_proportional_other_dimension() -> None:
    wide = Image.new("RGB", (200, 100), (70, 140, 200))
    res_w = convert_to_true_pixel_art(
        wide,
        ConversionConfig(target_cols=32, remove_background=False, crop_to_content=False),
    )
    assert res_w.image.size == (32, 16)

    res_h = convert_to_true_pixel_art(
        wide,
        ConversionConfig(target_rows=20, remove_background=False, crop_to_content=False),
    )
    assert res_h.image.size == (40, 20)


def test_fit_canvas_and_anchors_preserve_square_pixels_without_stretching() -> None:
    # Tall 1:2 sprite on magenta background -> fit into 32x32 bottom-center
    base = Image.new("RGB", (24, 24), (255, 0, 255))
    px = base.load()
    assert px is not None
    for y in range(4, 20):
        for x in range(9, 15):
            px[x, y] = (30, 20, 18) if (x in (9, 14) or y in (4, 19)) else (80, 175, 225)
    big = base.resize((24 * 8, 24 * 8), Image.Resampling.NEAREST)

    res = convert_to_true_pixel_art(
        big,
        ConversionConfig(
            fit_canvas=(32, 32),
            anchor="bottom-center",
            content_padding=1,
            bg_color_rgb=(255, 0, 255),
            remove_background=True,
        ),
    )
    assert res.image.size == (32, 32)
    arr = np.asarray(res.image)
    ys, xs = np.where(arr[:, :, 3] > 0)
    assert len(xs) > 0
    # Subject must stay tall (width < height) — proving square pixels & zero stretching!
    sub_w = int(xs.max() - xs.min() + 1)
    sub_h = int(ys.max() - ys.min() + 1)
    assert sub_w < sub_h
    # Feet must be anchored right near bottom (row 30 with content_padding=1)
    assert int(ys.max()) == 30


def test_despill_eliminates_magenta_edge_halos_while_protecting_interior_pink() -> None:
    # 16x16 sprite on #FF00FF with dark purple fringe (#511936) on outer edge + bright pastel pink (#ff99cc) inside!
    base = Image.new("RGB", (16, 16), (255, 0, 255))
    px = base.load()
    assert px is not None
    for y in range(3, 13):
        for x in range(3, 13):
            if y in (3, 12) or x in (3, 12):
                px[x, y] = (81, 25, 54)  # contaminated dark magenta fringe #511936!
            elif y in (4, 11) or x in (4, 11):
                px[x, y] = (46, 32, 24)  # clean dark brown outline right inside
            else:
                px[x, y] = (255, 153, 204)  # intentional bright pastel pink interior #ff99cc!
    big = base.resize((16 * 6, 16 * 6), Image.Resampling.NEAREST)

    res = convert_to_true_pixel_art(
        big,
        ConversionConfig(
            target_cols=16,
            target_rows=16,
            bg_color_rgb=(255, 0, 255),
            remove_background=True,
            despill=True,
            crop_to_content=False,
        ),
    )
    assert res.despilled_pixels > 0
    assert "#511936" not in res.palette_hex
    # Bright pastel pink interior MUST be preserved intact!
    assert "#ff99cc" in res.palette_hex


def test_chroma_key_global_clears_enclosed_holes_and_preserves_tiny_gold_accents() -> None:
    base = Image.new("RGB", (16, 16), (255, 0, 255))
    px = base.load()
    assert px is not None
    for y in range(2, 14):
        for x in range(2, 14):
            if 6 <= x <= 9 and 6 <= y <= 9:
                continue  # enclosed magenta hole
            px[x, y] = (70, 175, 220) if (x + y) % 2 == 0 else (55, 145, 195)
    for pt in ((4, 4), (5, 4), (4, 5), (5, 5)):
        px[pt] = (247, 207, 84)
    big = base.resize((16 * 6, 16 * 6), Image.Resampling.NEAREST)

    res = convert_to_true_pixel_art(
        big,
        ConversionConfig(
            target_cols=16,
            target_rows=16,
            max_colors=6,
            remove_background=True,
            bg_color_rgb=(255, 0, 255),
            bg_tolerance_lab=25.0,
            chroma_key_global=True,
            crop_to_content=False,
        ),
    )
    arr = np.asarray(res.image)
    assert arr[7, 7, 3] == 0
    r, g, b, a = arr[4, 4]
    assert a == 255 and int(r) > 210 and int(g) > 170 and int(b) < 120


def test_all_builtin_palettes_and_lospec_hex_and_gpl_loaders(tmp_path: Path) -> None:
    for name, colors in BUILTIN_PALETTES.items():
        resolved = resolve_palette(name)
        assert resolved == colors
        assert len(resolved) >= 4

    hex_file = tmp_path / "custom.hex"
    hex_file.write_text("#112233\n445566\n// comment\n#aabbcc\n", encoding="utf-8")
    assert load_palette_file(hex_file) == ("#112233", "#445566", "#aabbcc")

    gpl_file = tmp_path / "custom.gpl"
    gpl_file.write_text(
        "GIMP Palette\nName: Mini\n#\n15 56 15 Dark\n155 188 15 Light\n",
        encoding="utf-8",
    )
    assert load_palette_file(gpl_file) == ("#0f380f", "#9bbc0f")


def test_bayer_dithering_creates_retro_pattern_on_smooth_gradient_with_gameboy_palette() -> None:
    # Smooth horizontal gradient 64x32
    grad = np.zeros((32, 64, 3), dtype=np.uint8)
    for x in range(64):
        v = int(round(x * 255 / 63.0))
        grad[:, x, :] = (v, v, v)
    img = Image.fromarray(grad, mode="RGB")

    res = convert_to_true_pixel_art(
        img,
        ConversionConfig(
            preset="scene",
            target_cols=64,
            target_rows=32,
            remove_background=False,
            outline_boost=False,
            crop_to_content=False,
            lock_palette=BUILTIN_PALETTES["gameboy"],
            dither="bayer4",
        ),
    )
    assert res.image.size == (64, 32)
    assert set(res.palette_hex).issubset(set(BUILTIN_PALETTES["gameboy"]))
    assert len(res.palette_hex) == 4
    # Verify Bayer dithering introduced vertical variation (not pure flat vertical stripes!)
    arr = np.asarray(res.image)[:, :, 0]
    row_diffs = np.abs(np.diff(arr.astype(np.int32), axis=0)).sum()
    assert row_diffs > 0


def test_tile_scene_photo_presets_keep_full_bleed_and_lineless_protects_neon_stars() -> None:
    # Lineless dark night sprite with tiny bright cyan stars: outline_boost=False must keep bright star!
    base = Image.new("RGB", (16, 16), (255, 0, 255))
    px = base.load()
    assert px is not None
    for y in range(2, 14):
        for x in range(2, 14):
            px[x, y] = (15, 10, 32)  # very dark night indigo
    big = base.resize((16 * 8, 16 * 8), Image.Resampling.NEAREST)
    # Paint a 4x4 bright cyan dot strictly inside cell (8, 8) (25% of cell bright, 75% dark -> outline_boost=True would kill it!)
    bpx = big.load()
    assert bpx is not None
    for yy in range(8 * 8 + 2, 8 * 8 + 6):
        for xx in range(8 * 8 + 2, 8 * 8 + 6):
            bpx[xx, yy] = (110, 242, 255)

    res_lineless = convert_to_true_pixel_art(
        big,
        ConversionConfig(
            preset="lineless",
            target_cols=16,
            target_rows=16,
            outline_boost=False,
            core_fraction=0.45,
            remove_background=True,
            bg_color_rgb=(255, 0, 255),
            crop_to_content=False,
        ),
    )
    arr = np.asarray(res_lineless.image)
    # Center cell (8,8) MUST stay bright cyan, NOT swallowed by surrounding dark indigo!
    assert arr[8, 8, 2] > 200 and arr[8, 8, 1] > 200

    # Tile preset: full opaque grass tile with no holes!
    tile_src = Image.new("RGB", (64, 64), (82, 145, 67))
    res_tile = convert_to_true_pixel_art(
        tile_src,
        ConversionConfig(
            preset="tile",
            fit_canvas=(16, 16),
            remove_background=False,
            outline_boost=False,
            crop_to_content=False,
        ),
    )
    assert res_tile.image.size == (16, 16)
    assert int(np.asarray(res_tile.image)[:, :, 3].min()) == 255


def test_slicer_splits_4_frame_sheet_with_aligned_baseline_and_shared_palette() -> None:
    # Build a 4x1 sprite sheet (256x64) where characters vary slightly in height -> all align to 16x16 bottom-center!
    sheet = Image.new("RGB", (256, 64), (255, 0, 255))
    px = sheet.load()
    assert px is not None
    heights = (36, 40, 36, 32)
    for idx, ch in enumerate(heights):
        cx = idx * 64 + 32
        y0 = 10
        for y in range(y0, y0 + ch):
            for x in range(cx - 10, cx + 10):
                px[x, y] = (32, 22, 18) if (x in (cx - 10, cx + 9) or y in (y0, y0 + ch - 1)) else (70, 175, 220)

    res = slice_sprite_sheet(
        sheet,
        cols=4,
        rows=1,
        config=ConversionConfig(bg_color_rgb=(255, 0, 255), remove_background=True, content_padding=1),
        frame_size=(16, 16),
        anchor="bottom-center",
    )
    assert len(res.frames) == 4
    assert res.frame_size == (16, 16)
    assert res.packed_sheet.size == (64, 16)
    for f in res.frames:
        assert f.size == (16, 16)
        ys, _ = np.where(np.asarray(f)[:, :, 3] > 0)
        # Every single frame has its feet pinned cleanly at bottom row (y=14 with padding=1)!
        assert int(ys.max()) == 14


def test_layered_config_precedence_and_init_config(tmp_path: Path) -> None:
    ws = tmp_path / "game_project"
    ws.mkdir()
    ws_cfg = write_default_config(ws / "pixelforge.json", preset="tile", palette="pico8")
    assert ws_cfg.exists()

    # Workspace config wins over builtin defaults, WITHOUT breaking other presets via null inheritance!
    r1 = load_resolved_settings(cwd=ws)
    assert r1.values["preset"] == "tile"
    assert r1.values["palette"] == "pico8"
    assert r1.values["remove_background"] is False  # inherited from tile preset!
    assert r1.values["despill"] is False  # inherited cleanly because init-config wrote null!
    assert r1.values["max_colors"] == 16  # inherited from tile preset!

    # Switching to --preset photo even when init-config pixelforge.json exists MUST keep bayer4 dithering!
    r_photo_with_cfg = load_resolved_settings(cwd=ws, overrides={"preset": "photo"})
    assert r_photo_with_cfg.values["dither"] == "bayer4"
    assert r_photo_with_cfg.values["fit"] == "64x64"

    # Explicit CLI overrides win over workspace config
    r2 = load_resolved_settings(cwd=ws, overrides={"palette": "gameboy", "max_colors": 4})
    assert r2.values["palette"] == "gameboy"
    assert r2.values["max_colors"] == 4

    # Photo preset automatically provides safe 64x64 default_fit when no size set
    r3 = load_resolved_settings(cwd=tmp_path, overrides={"preset": "photo"})
    assert r3.values["fit"] == "64x64"
    assert r3.values["dither"] == "bayer4"
    assert r3.values["remove_background"] is False


def test_patcher_all_operations_including_mirror_symmetry() -> None:
    base = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    base.putpixel((1, 2), (0xE6, 0xA4, 0x35, 255))
    patched = apply_pixel_patch(
        base,
        {
            "replace_color": {"#e6a435": "#f7cf54"},
            "set": [[2, 3, "#3a7eb0"]],
            "mirror_left_to_right": True,
        },
    )
    assert patched.getpixel((1, 2)) == (0xF7, 0xCF, 0x54, 255)
    assert patched.getpixel((6, 2)) == (0xF7, 0xCF, 0x54, 255)  # mirrored cleanly!
    assert patched.getpixel((5, 3)) == (0x3A, 0x7E, 0xB0, 255)


def test_critic_sheet_aspect_preservation_and_tile_preview() -> None:
    orig = Image.new("RGBA", (100, 50), (255, 0, 255, 255))
    sprite = Image.new("RGBA", (16, 16), (70, 175, 220, 255))
    sheet = build_critic_sheet(orig, sprite, title="Aspect Check", palette_hex=["#46afdc"], panel_size=160)
    assert sheet.getpixel((24 + 80, 62 + 5)) == (28, 24, 21, 255)  # clean dark letterbox
    assert sheet.getpixel((24 + 80, 62 + 80)) == (255, 0, 255, 255)

    tp = build_tile_preview(sprite, repeat=3, scale=4)
    assert tp.size == (16 * 3 * 4, 16 * 3 * 4)


def test_cli_end_to_end_doctor_palettes_init_convert_patch_slice(tmp_path: Path) -> None:
    py = sys.executable

    # 1. doctor
    doc = subprocess.run([py, str(RUN_PY), "doctor"], capture_output=True, text=True, check=True)
    doc_data = json.loads(doc.stdout)
    assert doc_data["status"] == "ok"
    assert "pico8" in doc_data["palettes"]

    # 2. palettes
    pal = subprocess.run([py, str(RUN_PY), "palettes"], capture_output=True, text=True, check=True)
    pal_data = json.loads(pal.stdout)
    assert len(pal_data["palettes"]) >= 8

    # 3. init-config
    cfg_path = tmp_path / "pixelforge.json"
    subprocess.run([py, str(RUN_PY), "init-config", "-o", str(cfg_path), "--palette", "endesga32"], check=True)
    assert cfg_path.exists()

    # 4. convert with --fit, --scale-preview, --sheet, --tile-preview
    src_path = tmp_path / "src.png"
    _make_pixel_sprite(size=16, scale=8).save(src_path)
    out_path = tmp_path / "out.png"
    sheet_path = tmp_path / "critic.png"
    tile_path = tmp_path / "tile3x3.png"
    conv = subprocess.run(
        [
            py, str(RUN_PY), "convert", str(src_path),
            "-o", str(out_path),
            "--config", str(cfg_path),
            "--fit", "24x24",
            "--scale-preview", "4",
            "--sheet", str(sheet_path),
            "--tile-preview", str(tile_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    conv_data = json.loads(conv.stdout)
    assert conv_data["size"] == [24, 24]
    assert out_path.exists() and sheet_path.exists() and tile_path.exists()
    assert Path(conv_data["preview"]).exists()
    assert Image.open(conv_data["preview"]).size == (96, 96)

    # 5. patch (including UTF-8 BOM JSON from Windows PowerShell + --sheet WITHOUT --reference!)
    pj = tmp_path / "fix.json"
    pj.write_bytes(b"\xef\xbb\xbf" + json.dumps({"set": [[0, 0, "#ffffff"]]}).encode("utf-8"))
    patch_sheet = tmp_path / "patch_only_critic.png"
    p_proc = subprocess.run(
        [py, str(RUN_PY), "patch", str(out_path), "--patch-json", str(pj), "--sheet", str(patch_sheet)],
        capture_output=True,
        text=True,
        check=True,
    )
    p_data = json.loads(p_proc.stdout)
    assert p_data["critic_sheet"] == str(patch_sheet) and patch_sheet.exists()
    assert Image.open(out_path).convert("RGBA").getpixel((0, 0)) == (255, 255, 255, 255)

    # 6. export_critic_sheet=true in config auto-generates <stem>_critic.png (unless --no-sheet!)
    auto_cfg = tmp_path / "auto_sheet.json"
    auto_cfg.write_text(json.dumps({"export_critic_sheet": True}), encoding="utf-8")
    out2 = tmp_path / "auto_out.png"
    c2 = subprocess.run(
        [py, str(RUN_PY), "convert", str(src_path), "-o", str(out2), "--config", str(auto_cfg), "--fit", "16x16"],
        capture_output=True,
        text=True,
        check=True,
    )
    c2_data = json.loads(c2.stdout)
    assert c2_data["critic_sheet"] and Path(c2_data["critic_sheet"]).exists()

    # 7. init-config rejects invalid palette names cleanly
    bad_init = subprocess.run([py, str(RUN_PY), "init-config", "-o", str(tmp_path / "bad.json"), "--palette", "nonexistent"], capture_output=True)
    assert bad_init.returncode != 0


def test_plugin_manifest_skill_logo_examples_and_zero_private_leaks() -> None:
    """Strict Antigravity official schema (v1/plugin.json) verification gate."""
    allowed_fields = {
        "$schema",
        "name",
        "displayName",
        "version",
        "description",
        "author",
        "homepage",
        "repository",
        "license",
        "keywords",
        "logo",
        "suggestedPrompts",
        "skills",
        "extensions",
        "disabled",
    }
    manifest_path = PLUGIN_ROOT / "plugin.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    unknown = set(manifest.keys()) - allowed_fields
    assert not unknown, f"Unknown top-level plugin.json fields: {unknown}"
    assert manifest["name"] == "pixelforge"
    assert isinstance(manifest.get("repository"), str), "Official schema requires repository to be a string URL"
    assert len(manifest.get("description", "")) <= 160, "Marketplace recommends 120-160 char description"
    assert len(manifest.get("suggestedPrompts", [])) == 3
    assert all(isinstance(p, str) and p.strip() for p in manifest["suggestedPrompts"])

    # Logo must be a relative path to an existing >=128x128 square transparent PNG!
    logo_rel = manifest["logo"]
    assert not logo_rel.startswith(("http://", "https://", "/", "\\"))
    logo_path = PLUGIN_ROOT / logo_rel
    assert logo_path.is_file()
    logo_img = Image.open(logo_path).convert("RGBA")
    assert logo_img.width == logo_img.height and logo_img.width >= 128
    assert int(np.asarray(logo_img)[:, :, 3].min()) == 0  # transparent background!

    # SKILL.md frontmatter + required references + README + LICENSE + FUNDING.yml
    skill_md = (PLUGIN_ROOT / "skills" / "pixelforge" / "SKILL.md").read_text(encoding="utf-8")
    assert skill_md.startswith("---\n")
    assert "name: pixelforge" in skill_md
    assert "description:" in skill_md
    for rel in (
        "README.md",
        "LICENSE",
        "pyproject.toml",
        ".github/FUNDING.yml",
        "config/pixelforge.default.json",
        "assets/showcase_banner.png",
        "skills/pixelforge/references/prompt-recipes.md",
        "skills/pixelforge/references/palettes.md",
        "skills/pixelforge/references/config-guide.md",
    ):
        assert (PLUGIN_ROOT / rel).is_file(), f"Missing required plugin file: {rel}"

    # Verify zero local absolute paths, machine leaks, or leftover template placeholders!
    forbidden = ("ai-enterprise", "C:\\Users\\", "C:/Users/", "/Users/", "/home/", "<YOUR_HANDLE>")
    this_test = Path(__file__).resolve()
    for p in PLUGIN_ROOT.rglob("*"):
        if not p.is_file() or p.resolve() == this_test or p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pyc", ".webp"):
            continue
        if ".git" in p.parts or "__pycache__" in p.parts:
            continue
        content = p.read_text(encoding="utf-8", errors="ignore")
        for leak in forbidden:
            assert leak not in content, f"Machine-specific path leak {leak!r} found in {p}"

