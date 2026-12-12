"""Unified CLI entrypoint for PixelForge (convert / patch / slice / palettes / init-config / doctor)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from .config import PRESETS, load_resolved_settings, parse_size_spec, write_default_config
from .palettes import BUILTIN_PALETTES, PALETTE_DESCRIPTIONS, resolve_palette


def _parse_rgb_arg(raw_hex: str) -> tuple[int, int, int]:
    h = raw_hex.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Expected 6-digit hex color (e.g. ff00ff), got: {raw_hex!r}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _build_conversion_config(args: argparse.Namespace):
    from .sampler import ConversionConfig

    overrides: dict[str, Any] = {}
    if getattr(args, "preset", None):
        overrides["preset"] = args.preset
    if getattr(args, "palette", None):
        overrides["palette"] = args.palette
    if getattr(args, "palette_file", None):
        overrides["palette_file"] = args.palette_file
    if getattr(args, "colors", None) is not None:
        overrides["max_colors"] = args.colors
    if getattr(args, "width", None) is not None:
        overrides["target_width"] = args.width
    if getattr(args, "height", None) is not None:
        overrides["target_height"] = args.height
    if getattr(args, "fit", None):
        overrides["fit"] = args.fit
    if getattr(args, "anchor", None):
        overrides["anchor"] = args.anchor
    if getattr(args, "dither", None):
        overrides["dither"] = args.dither
    if getattr(args, "bg_hex", None):
        overrides["bg_hex"] = args.bg_hex
    if getattr(args, "bg_tol", None) is not None:
        overrides["bg_tol"] = args.bg_tol
    if getattr(args, "chroma_key", None) is not None:
        overrides["chroma_key"] = args.chroma_key
    if getattr(args, "despill", None) is not None:
        overrides["despill"] = args.despill
    if getattr(args, "outline_boost", None) is not None:
        overrides["outline_boost"] = args.outline_boost
    if getattr(args, "preserve_features", None) is not None:
        overrides["preserve_features"] = args.preserve_features
    if getattr(args, "remove_background", None) is not None:
        overrides["remove_background"] = args.remove_background
    if getattr(args, "trim", None) is not None:
        overrides["crop_to_content"] = args.trim
    if getattr(args, "padding", None) is not None:
        overrides["content_padding"] = args.padding
    if getattr(args, "core_fraction", None) is not None:
        overrides["core_fraction"] = args.core_fraction
    if getattr(args, "outline_luma", None) is not None:
        overrides["outline_luma"] = args.outline_luma
    if getattr(args, "outline_ratio", None) is not None:
        overrides["outline_ratio"] = args.outline_ratio
    if getattr(args, "heal_outline", None) is not None:
        overrides["heal_outline"] = args.heal_outline
    if getattr(args, "outline_color", None) is not None:
        overrides["outline_color"] = args.outline_color
    if getattr(args, "outline_max_luma", None) is not None:
        overrides["outline_max_luma"] = args.outline_max_luma
    if getattr(args, "scale_preview", None) is not None:
        overrides["scale_preview"] = args.scale_preview
    if getattr(args, "max_cell", None) is not None:
        overrides["max_cell"] = args.max_cell
    if getattr(args, "no_sheet", False):
        overrides["export_critic_sheet"] = False

    resolved = load_resolved_settings(
        explicit_path=getattr(args, "config", None) or None,
        overrides=overrides,
    )
    v = resolved.values
    lock_pal = resolve_palette(
        v.get("palette", "auto"),
        palette_file=v.get("palette_file") or None,
    )
    fit_tuple = parse_size_spec(v.get("fit"))
    cfg = ConversionConfig(
        preset=str(v.get("preset", "sprite")),
        target_cols=int(v["target_width"]) if int(v.get("target_width") or 0) > 0 else None,
        target_rows=int(v["target_height"]) if int(v.get("target_height") or 0) > 0 else None,
        fit_canvas=fit_tuple,
        anchor=str(v.get("anchor", "center")),
        max_colors=int(v.get("max_colors") or 24),
        core_fraction=float(v.get("core_fraction", 0.52)),
        outline_boost=bool(v.get("outline_boost", True)),
        outline_dark_luma=float(v.get("outline_luma") if v.get("outline_luma") is not None else 76.0),
        outline_ratio_threshold=float(v.get("outline_ratio") if v.get("outline_ratio") is not None else 0.18),
        preserve_features=bool(v.get("preserve_features", False)),
        heal_outline=str(v.get("heal_outline") or "off"),
        outline_color=str(v.get("outline_color") or "auto"),
        outline_max_luma=float(v.get("outline_max_luma") if v.get("outline_max_luma") is not None else 86.0),
        remove_background=bool(v.get("remove_background", True)),
        bg_tolerance_lab=float(v.get("bg_tol", 26.0)),
        bg_color_rgb=_parse_rgb_arg(v["bg_hex"]) if str(v.get("bg_hex") or "").strip() else None,
        chroma_key_global=bool(v.get("chroma_key", True)),
        despill=bool(v.get("despill", True)),
        dither=str(v.get("dither") or "none"),
        clean_orphans=not bool(getattr(args, "keep_orphans", False)) and bool(v.get("clean_orphans", True)),
        lock_palette=lock_pal,
        auto_trim_source=bool(getattr(args, "auto_trim", False)),
        crop_to_content=bool(v.get("crop_to_content", True)),
        content_padding=int(v.get("content_padding") if v.get("content_padding") is not None else 1),
        min_cell=float(v.get("min_cell", 3.0)),
        max_cell=float(v.get("max_cell", 72.0)),
    )
    return cfg, v, resolved.loaded_files


def _save_preview_if_requested(img: Any, out_path: Path, scale: int, preview_path: str = "") -> str | None:
    from PIL import Image

    if scale <= 1 and not preview_path:
        return None
    eff_scale = max(2, scale) if scale > 1 else max(2, 256 // max(1, max(img.size)))
    up = img.resize((img.width * eff_scale, img.height * eff_scale), Image.Resampling.NEAREST)
    dest = Path(preview_path) if preview_path else out_path.with_name(f"{out_path.stem}_{eff_scale}x{out_path.suffix}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    up.save(dest)
    return str(dest)


def _cmd_convert(args: argparse.Namespace) -> int:
    from PIL import Image
    from .critic_sheet import build_critic_sheet, build_tile_preview
    from .sampler import convert_to_true_pixel_art

    src = Image.open(args.input)
    if args.crop:
        x0, y0, x1, y1 = (int(v) for v in args.crop.split(","))
        src = src.crop((x0, y0, x1, y1))

    cfg, vals, loaded_cfgs = _build_conversion_config(args)
    res = convert_to_true_pixel_art(src, cfg)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res.image.save(out_path)

    preview_saved = _save_preview_if_requested(
        res.image,
        out_path,
        int(vals.get("scale_preview") or 0),
        getattr(args, "preview_output", "") or "",
    )

    sheet_saved: str | None = None
    eff_sheet_path = args.sheet or (
        str(out_path.with_name(f"{out_path.stem}_critic.png"))
        if bool(vals.get("export_critic_sheet", False)) and not getattr(args, "no_sheet", False)
        else ""
    )
    if eff_sheet_path:
        sheet = build_critic_sheet(
            res.reference_crop or src,
            res.image,
            title=args.title or f"{cfg.preset} | {out_path.stem}",
            palette_hex=res.palette_hex,
        )
        sheet_path = Path(eff_sheet_path)
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(sheet_path)
        sheet_saved = str(sheet_path)

    tile_saved: str | None = None
    if args.tile_preview:
        tp = build_tile_preview(res.image, repeat=3, scale=max(2, 256 // max(1, max(res.image.size) * 3) + 2))
        tp_path = Path(args.tile_preview)
        tp_path.parent.mkdir(parents=True, exist_ok=True)
        tp.save(tp_path)
        tile_saved = str(tp_path)

    print(
        json.dumps(
            {
                "output": str(out_path),
                "preview": preview_saved,
                "critic_sheet": sheet_saved,
                "tile_preview": tile_saved,
                "preset": cfg.preset,
                "palette_mode": vals.get("palette_file") or vals.get("palette", "auto"),
                "dither": cfg.dither,
                "size": list(res.image.size),
                "detected_cell": [round(res.grid.cell_w, 2), round(res.grid.cell_h, 2)],
                "confidence": round(res.grid.confidence, 3),
                "colors": len(res.palette_hex),
                "palette": res.palette_hex,
                "opaque_pixels": res.opaque_pixels,
                "despilled_pixels": res.despilled_pixels,
                "preserve_features": bool(cfg.preserve_features),
                "preserved_feature_pixels": res.preserved_feature_pixels,
                "heal_outline": cfg.heal_outline,
                "detected_outline": res.detected_outline_hex,
                "healed_outline_pixels": res.healed_outline_pixels,
                "healed_fringe_pixels": res.healed_fringe_pixels,
                "mixel_warning": res.mixel_warning,
                "loaded_configs": loaded_cfgs,
            },
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_patch(args: argparse.Namespace) -> int:
    import numpy as np
    from PIL import Image
    from .critic_sheet import build_critic_sheet
    from .patcher import apply_pixel_patch

    img = Image.open(args.input).convert("RGBA")
    patch_data = json.loads(Path(args.patch_json).read_text(encoding="utf-8-sig"))
    patched = apply_pixel_patch(img, patch_data)
    out_path = Path(args.output or args.input)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    patched.save(out_path)

    preview_saved = _save_preview_if_requested(patched, out_path, int(args.scale_preview or 0))

    sheet_saved: str | None = None
    if args.sheet:
        if args.reference:
            ref = Image.open(args.reference)
            if args.crop:
                x0, y0, x1, y1 = (int(v) for v in args.crop.split(","))
                ref = ref.crop((x0, y0, x1, y1))
        else:
            # Fall back to crisp upscaled pre-patch image so `--sheet` without `--reference` NEVER silently no-ops!
            ref = img.resize((img.width * 8, img.height * 8), Image.Resampling.NEAREST)
        rgba = patched.convert("RGBA")
        arr = np.asarray(rgba)
        op = arr[arr[:, :, 3] > 0][:, :3]
        uniq_arr = np.unique(op, axis=0) if len(op) else np.empty((0, 3), dtype=np.uint8)
        uniq = sorted(f"#{int(p[0]):02x}{int(p[1]):02x}{int(p[2]):02x}" for p in uniq_arr)
        sheet = build_critic_sheet(ref, rgba, title=args.title or out_path.stem, palette_hex=uniq)
        sheet_path = Path(args.sheet)
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(sheet_path)
        sheet_saved = str(sheet_path)

    print(
        json.dumps(
            {
                "patched": str(out_path),
                "preview": preview_saved,
                "critic_sheet": sheet_saved,
                "size": list(patched.size),
            },
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_slice(args: argparse.Namespace) -> int:
    from PIL import Image
    from .slicer import slice_sprite_sheet

    src = Image.open(args.input)
    cfg, vals, loaded_cfgs = _build_conversion_config(args)
    frame_sz = parse_size_spec(args.frame_size) if args.frame_size else cfg.fit_canvas
    res = slice_sprite_sheet(
        src,
        cols=args.cols,
        rows=args.rows,
        config=cfg,
        frame_size=frame_sz,
        anchor=args.anchor or vals.get("anchor", "bottom-center"),
        inset_px=args.inset,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_paths: list[str] = []
    for idx, frame in enumerate(res.frames):
        fp = out_dir / f"{args.prefix}_{idx:02d}.png"
        frame.save(fp)
        frame_paths.append(str(fp))

    sheet_out = Path(args.sheet_out) if args.sheet_out else (out_dir / f"{args.prefix}_sheet.png")
    res.packed_sheet.save(sheet_out)
    preview_saved = _save_preview_if_requested(res.packed_sheet, sheet_out, int(vals.get("scale_preview") or 0))

    print(
        json.dumps(
            {
                "sheet": str(sheet_out),
                "preview": preview_saved,
                "frames": frame_paths,
                "frame_count": len(frame_paths),
                "frame_size": list(res.frame_size),
                "sheet_size": list(res.packed_sheet.size),
                "colors": len(res.palette_hex),
                "loaded_configs": loaded_cfgs,
            },
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_palettes(_args: argparse.Namespace) -> int:
    info = [
        {
            "name": name,
            "colors": 0 if name == "auto" else len(BUILTIN_PALETTES[name]),
            "description": PALETTE_DESCRIPTIONS[name],
            "sample": [] if name == "auto" else list(BUILTIN_PALETTES[name][:8]),
        }
        for name in ["auto", *BUILTIN_PALETTES.keys()]
    ]
    print(json.dumps({"palettes": info, "presets": {k: v["description"] for k, v in PRESETS.items()}}, indent=2, ensure_ascii=False))
    return 0


def _cmd_init_config(args: argparse.Namespace) -> int:
    dest = write_default_config(args.output, preset=args.preset, palette=args.palette)
    print(json.dumps({"created": str(dest), "preset": args.preset, "palette": args.palette}, ensure_ascii=False))
    return 0


def _probe_pkg_version(module_name: str) -> str | None:
    if importlib.util.find_spec(module_name) is None:
        return None
    try:
        mod = __import__(module_name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return None


def _cmd_doctor(args: argparse.Namespace) -> int:
    from . import __version__

    pil_ver = _probe_pkg_version("PIL")
    np_ver = _probe_pkg_version("numpy")
    missing = [pkg for mod, pkg in ((pil_ver, "pillow"), (np_ver, "numpy")) if mod is None]

    # Check if isolated cache venv already exists
    sys_name = platform.system()
    if os.environ.get("PIXELFORGE_VENV", "").strip():
        venv_dir = Path(os.environ["PIXELFORGE_VENV"].strip())
    elif sys_name == "Windows":
        venv_dir = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "pixelforge" / "venv"
    elif sys_name == "Darwin":
        venv_dir = Path.home() / "Library" / "Caches" / "pixelforge" / "venv"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        venv_dir = (Path(xdg) if xdg else (Path.home() / ".cache")) / "pixelforge" / "venv"
    venv_py = (venv_dir / "Scripts" / "python.exe") if sys_name == "Windows" else (venv_dir / "bin" / "python")

    resolved = load_resolved_settings(explicit_path=args.config or None)
    status = "ok" if not missing else ("ready_via_cache_venv" if venv_py.is_file() else "auto_bootstrap_on_first_run")
    print(
        json.dumps(
            {
                "status": status,
                "version": __version__,
                "python": platform.python_version(),
                "executable": sys.executable,
                "platform": sys_name,
                "uv_available": shutil.which("uv") is not None,
                "managed_venv": str(venv_py) if venv_py.is_file() else None,
                "pillow": pil_ver,
                "numpy": np_ver,
                "missing_in_current_python": missing,
                "loaded_configs": resolved.loaded_files,
                "effective_defaults": resolved.values,
                "presets": list(PRESETS.keys()),
                "palettes": ["auto", *BUILTIN_PALETTES.keys()],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _add_shared_conversion_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="", help="Path to custom pixelforge.json")
    p.add_argument("--preset", choices=list(PRESETS.keys()), default=None, help="Style preset (default from config: sprite)")
    p.add_argument("--palette", default=None, help="Built-in palette name (auto, stardew, pico8, gameboy, nes, endesga32, cyberpunk, pastel)")
    p.add_argument("--palette-file", default="", help="Path to custom Lospec .hex or GIMP/Aseprite .gpl palette file")
    p.add_argument("--colors", type=int, default=None, help="Max adaptive colors (2..256)")
    p.add_argument("-W", "--width", type=int, default=None, help="Target pixel width (proportional height if -H omitted)")
    p.add_argument("-H", "--height", type=int, default=None, help="Target pixel height (proportional width if -W omitted)")
    p.add_argument("--fit", default="", help="Exact final canvas WxH (e.g. 16x16, 32x32, 64x48) keeping 100% square pixels")
    p.add_argument("--anchor", default=None, help="Canvas alignment when using --fit (center, bottom-center, top-left, etc.)")
    p.add_argument("--dither", choices=["none", "bayer2", "bayer4"], default=None, help="Ordered Bayer dithering mode")
    p.add_argument("--bg-hex", default="", help="Explicit background hex (e.g. ff00ff or ffffff)")
    p.add_argument("--bg-tol", type=float, default=None, help="CIELAB background cutout tolerance")
    p.add_argument("--chroma-key", dest="chroma_key", action="store_true", default=None, help="Clear enclosed holes matching chroma-key bg")
    p.add_argument("--no-chroma-key", dest="chroma_key", action="store_false", help="Only flood-fill outer border")
    p.add_argument("--despill", dest="despill", action="store_true", default=None, help="Auto-neutralize chroma-key edge halos")
    p.add_argument("--no-despill", dest="despill", action="store_false", help="Disable edge chroma despill")
    p.add_argument("--outline-boost", dest="outline_boost", action="store_true", default=None, help="Preserve 1px dark contour outlines")
    p.add_argument("--no-outline-boost", dest="outline_boost", action="store_false", help="Disable dark outline boosting (for lineless/dark styles)")
    p.add_argument("--preserve-features", dest="preserve_features", action="store_true", default=None, help="Preserve compact high-contrast interior micro-features (eyes, glasses, smiles, glints) without thickening outlines")
    p.add_argument("--no-preserve-features", dest="preserve_features", action="store_false", help="Disable interior micro-feature preservation")
    p.add_argument("--keep-bg", dest="remove_background", action="store_false", default=None, help="Keep full opaque background (no alpha cutout)")
    p.add_argument("--remove-bg", dest="remove_background", action="store_true", help="Remove background to transparent alpha")
    p.add_argument("--trim", dest="trim", action="store_true", default=None, help="Crop transparent margins tightly around sprite")
    p.add_argument("--no-trim", dest="trim", action="store_false", help="Keep full grid without trimming margins")
    p.add_argument("--padding", type=int, default=None, help="Transparent margin pixels when trimming or fitting")
    p.add_argument("--core-fraction", type=float, default=None)
    p.add_argument("--outline-luma", type=float, default=None)
    p.add_argument("--outline-ratio", type=float, default=None)
    p.add_argument(
        "--heal-outline",
        choices=["off", "reinforce", "wrap"],
        default=None,
        help="Repair broken 1px outer contours on transparent sprites (off | reinforce | wrap; default from preset)",
    )
    p.add_argument(
        "--outline-color",
        default=None,
        help="Contour color for --heal-outline: 'auto' (infer sprite's own dark outline) or #RRGGBB",
    )
    p.add_argument(
        "--outline-max-luma",
        type=float,
        default=None,
        help="Exterior pixel luma above which a silhouette pixel is treated as a broken outline gap (default 86.0)",
    )
    p.add_argument("--max-cell", type=float, default=None, help="Max auto-detected pixel cell size (default 72)")
    p.add_argument("--keep-orphans", action="store_true")
    p.add_argument("--auto-trim", action="store_true")
    p.add_argument("--scale-preview", type=int, default=None, help="Also save an integer Nearest-Neighbor upscaled preview PNG (e.g. 4 or 8)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PixelForge: Universal True Pixel Art converter, slicer & visual patcher")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="Convert any image into crisp 1px=1px true pixel art PNG")
    p_conv.add_argument("input", help="Source image path")
    p_conv.add_argument("-o", "--output", required=True, help="Output 1px=1px true pixel PNG path")
    p_conv.add_argument("--crop", default="", help="Optional source crop x0,y0,x1,y1")
    p_conv.add_argument("--preview-output", default="", help="Optional explicit path for upscaled preview PNG")
    p_conv.add_argument("--sheet", default="", help="Optional path for 3-panel Visual Critic PNG")
    p_conv.add_argument("--no-sheet", action="store_true", help="Disable critic sheet even when export_critic_sheet=true in config")
    p_conv.add_argument("--tile-preview", default="", help="Optional path for 3x3 seamless tile verification PNG")
    p_conv.add_argument("--title", default="")
    _add_shared_conversion_args(p_conv)

    p_patch = sub.add_parser("patch", help="Apply declarative JSON pixel patches to a true pixel PNG")
    p_patch.add_argument("input", help="Existing true pixel PNG")
    p_patch.add_argument("--patch-json", required=True, help="JSON file with set/clear/rect/replace_color/mirror_left_to_right")
    p_patch.add_argument("-o", "--output", default="", help="Output path (defaults to overwrite input)")
    p_patch.add_argument("--reference", default="", help="Optional original reference image for critic sheet (defaults to pre-patch image)")
    p_patch.add_argument("--crop", default="")
    p_patch.add_argument("--sheet", default="")
    p_patch.add_argument("--title", default="")
    p_patch.add_argument("--scale-preview", type=int, default=0)

    p_slice = sub.add_parser("slice", help="Slice a CxR sprite sheet or tileset into aligned true-pixel frames + repacked sheet")
    p_slice.add_argument("input", help="Source sprite sheet image")
    p_slice.add_argument("--cols", type=int, required=True, help="Number of horizontal frames")
    p_slice.add_argument("--rows", type=int, default=1, help="Number of vertical rows")
    p_slice.add_argument("--frame-size", default="", help="Exact output size per frame (e.g. 32x32)")
    p_slice.add_argument("--out-dir", required=True, help="Directory for extracted frames and repacked sheet")
    p_slice.add_argument("--sheet-out", default="", help="Optional explicit path for repacked sprite sheet PNG")
    p_slice.add_argument("--prefix", default="frame", help="Filename prefix for individual frames")
    p_slice.add_argument("--inset", type=int, default=2, help="Source cell border inset pixels to avoid divider bleed")
    _add_shared_conversion_args(p_slice)

    sub.add_parser("palettes", help="List built-in palettes and style presets")

    p_init = sub.add_parser("init-config", help="Create a customizable pixelforge.json defaults file")
    p_init.add_argument("-o", "--output", default="pixelforge.json", help="Config file path to create")
    p_init.add_argument("--preset", choices=list(PRESETS.keys()), default="sprite")
    p_init.add_argument("--palette", choices=["auto", *BUILTIN_PALETTES.keys()], default="auto")

    p_doc = sub.add_parser("doctor", help="Check Python/Pillow/NumPy dependencies and effective config layers")
    p_doc.add_argument("--config", default="")

    args = parser.parse_args(argv)
    if args.cmd == "convert":
        return _cmd_convert(args)
    if args.cmd == "patch":
        return _cmd_patch(args)
    if args.cmd == "slice":
        return _cmd_slice(args)
    if args.cmd == "palettes":
        return _cmd_palettes(args)
    if args.cmd == "init-config":
        return _cmd_init_config(args)
    return _cmd_doctor(args)


if __name__ == "__main__":
    raise SystemExit(main())
