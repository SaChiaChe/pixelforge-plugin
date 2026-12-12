"""Layered, user-customizable configuration & style presets for PixelForge."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# General-purpose style presets tuned for different pixel-art categories
PRESETS: dict[str, dict[str, Any]] = {
    "sprite": {
        "description": "Standalone outlined character, pet, prop, or building sprite (transparent background)",
        "remove_background": True,
        "outline_boost": True,
        "outline_dark_luma": 76.0,
        "outline_ratio_threshold": 0.18,
        "preserve_features": True,
        "heal_outline": "reinforce",
        "outline_max_luma": 86.0,
        "despill": True,
        "dither": "none",
        "crop_to_content": True,
        "content_padding": 1,
        "clean_orphans": True,
        "max_colors": 24,
    },
    "lineless": {
        "description": "Modern lineless indie / glowing neon / soft pastel sprite without dark contour outlines",
        "remove_background": True,
        "outline_boost": False,
        "preserve_features": False,
        "heal_outline": "off",
        "despill": True,
        "dither": "none",
        "crop_to_content": True,
        "content_padding": 1,
        "clean_orphans": True,
        "max_colors": 24,
    },
    "icon": {
        "description": "Crisp small UI / RPG inventory icon (16x16 to 32x32, compact palette)",
        "remove_background": True,
        "outline_boost": True,
        "outline_dark_luma": 68.0,
        "outline_ratio_threshold": 0.30,
        "preserve_features": True,
        "heal_outline": "off",
        "despill": True,
        "dither": "none",
        "crop_to_content": True,
        "content_padding": 0,
        "clean_orphans": True,
        "max_colors": 16,
    },
    "tile": {
        "description": "Full-bleed seamless top-down ground, water, or wall tile (keeps edges intact, no alpha cutout)",
        "remove_background": False,
        "outline_boost": False,
        "preserve_features": False,
        "heal_outline": "off",
        "despill": False,
        "dither": "none",
        "crop_to_content": False,
        "content_padding": 0,
        "clean_orphans": False,
        "max_colors": 16,
    },
    "scene": {
        "description": "Full-bleed pixel-art background, landscape, or banner (keeps background, subtle dithering option)",
        "remove_background": False,
        "outline_boost": False,
        "preserve_features": False,
        "heal_outline": "off",
        "despill": False,
        "dither": "bayer2",
        "crop_to_content": False,
        "content_padding": 0,
        "clean_orphans": False,
        "max_colors": 32,
    },
    "photo": {
        "description": "Convert a real photograph, avatar selfie, or smooth illustration into authentic retro pixel art",
        "remove_background": False,
        "outline_boost": False,
        "preserve_features": False,
        "heal_outline": "off",
        "despill": False,
        "dither": "bayer4",
        "crop_to_content": False,
        "content_padding": 0,
        "clean_orphans": False,
        "max_colors": 24,
        "default_fit": "64x64",
    },
}

# General defaults — null fields inherit cleanly from whichever --preset is active!
DEFAULT_SETTINGS: dict[str, Any] = {
    "preset": "sprite",
    "palette": "auto",
    "palette_file": "",
    "max_colors": None,         # None -> inherit from preset
    "target_width": 0,
    "target_height": 0,
    "fit": "",
    "anchor": "center",
    "dither": None,             # None -> inherit from preset (none / bayer2 / bayer4)
    "bg_hex": "",
    "bg_tol": 26.0,
    "chroma_key": True,
    "despill": None,            # None -> inherit from preset
    "outline_boost": None,      # None -> inherit from preset
    "remove_background": None,  # None -> inherit from preset
    "crop_to_content": None,    # None -> inherit from preset
    "content_padding": None,    # None -> inherit from preset
    "clean_orphans": None,      # None -> inherit from preset
    "core_fraction": 0.52,
    "outline_luma": None,       # None -> inherit from preset (76.0 for sprite, 68.0 fallback)
    "outline_ratio": None,      # None -> inherit from preset (0.18 for sprite, 0.28 fallback)
    "preserve_features": None,  # None -> inherit from preset (True for sprite/icon, False for others)
    "heal_outline": None,       # None -> inherit from preset ("reinforce" for sprite, "off" for others)
    "outline_color": "auto",    # "auto" (infer sprite's own contour color) or "#RRGGBB"
    "outline_max_luma": None,   # None -> inherit from preset (86.0)
    "scale_preview": 0,
    "export_critic_sheet": False,
    "min_cell": 3.0,
    "max_cell": 72.0,
}


@dataclass
class ResolvedSettings:
    """Merged settings produced from defaults -> user config -> workspace config -> CLI overrides."""

    values: dict[str, Any]
    loaded_files: list[str]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.values)


def parse_size_spec(spec: str | None) -> tuple[int, int] | None:
    """Parse '32' -> (32, 32) or '64x48' -> (64, 48). Empty string -> None."""
    raw = (spec or "").strip().lower()
    if not raw:
        return None
    if "x" in raw:
        parts = raw.split("x", 1)
        w, h = int(parts[0].strip()), int(parts[1].strip())
    else:
        w = h = int(raw)
    if w < 1 or h < 1:
        raise ValueError(f"Size must be positive integers, got: {spec!r}")
    return (w, h)


def discover_config_paths(
    *,
    explicit_path: str | Path | None = None,
    cwd: str | Path | None = None,
) -> list[Path]:
    """Return existing config files in precedence order (lowest to highest)."""
    home = Path.home()
    work = Path(cwd) if cwd else Path.cwd()
    candidates: list[Path] = [
        home / ".config" / "pixelforge" / "config.json",
        home / ".pixelforge.json",
    ]
    env_cfg = os.environ.get("PIXELFORGE_CONFIG", "").strip()
    if env_cfg:
        candidates.append(Path(env_cfg))
    candidates.extend([
        work / ".pixelforge.json",
        work / "pixelforge.json",
    ])
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Explicit PixelForge config not found: {p}")
        candidates.append(p)

    seen: set[Path] = set()
    existing: list[Path] = []
    for c in candidates:
        try:
            resolved = c.resolve()
        except OSError:
            resolved = c
        if resolved not in seen and c.is_file():
            seen.add(resolved)
            existing.append(c)
    return existing


def load_resolved_settings(
    *,
    explicit_path: str | Path | None = None,
    cwd: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> ResolvedSettings:
    """
    Merge PixelForge configuration layers cleanly:
    1. Built-in general defaults
    2. User global config (~/.config/pixelforge/config.json, ~/.pixelforge.json)
    3. PIXELFORGE_CONFIG env var
    4. Workspace config (.pixelforge.json / pixelforge.json)
    5. Explicit --config file
    6. Preset defaults for any `null` / unset fields (so `init-config` never breaks other presets!)
    7. Direct CLI overrides (highest priority)
    """
    merged = dict(DEFAULT_SETTINGS)
    loaded: list[str] = []

    for cfg_path in discover_config_paths(explicit_path=explicit_path, cwd=cwd):
        raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError(f"Config file {cfg_path} must contain a JSON object")
        for k, v in raw.items():
            if k.startswith("_"):
                continue
            merged[k] = v
        loaded.append(str(cfg_path))

    cli_overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    preset_name = str(cli_overrides.get("preset", merged.get("preset") or "sprite")).strip().lower()
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}. Valid presets: {', '.join(PRESETS.keys())}")
    merged["preset"] = preset_name
    preset_defaults = PRESETS[preset_name]

    # Fill EVERY preset-driven field whenever the config left it as `null` (inherit)
    preset_field_map = {
        "remove_background": "remove_background",
        "outline_boost": "outline_boost",
        "crop_to_content": "crop_to_content",
        "content_padding": "content_padding",
        "despill": "despill",
        "dither": "dither",
        "clean_orphans": "clean_orphans",
        "max_colors": "max_colors",
        "outline_luma": "outline_dark_luma",
        "outline_ratio": "outline_ratio_threshold",
        "preserve_features": "preserve_features",
        "heal_outline": "heal_outline",
        "outline_max_luma": "outline_max_luma",
    }
    for cfg_key, preset_key in preset_field_map.items():
        if merged.get(cfg_key) is None and preset_key in preset_defaults:
            merged[cfg_key] = preset_defaults[preset_key]

    # Neutral fallbacks for preset-driven fields omitted on non-outlined presets
    if merged.get("outline_luma") is None:
        merged["outline_luma"] = 68.0
    if merged.get("outline_ratio") is None:
        merged["outline_ratio"] = 0.28
    if merged.get("preserve_features") is None:
        merged["preserve_features"] = False
    if merged.get("heal_outline") is None:
        merged["heal_outline"] = "off"
    if merged.get("outline_max_luma") is None:
        merged["outline_max_luma"] = 86.0
    if not merged.get("outline_color"):
        merged["outline_color"] = "auto"

    # Apply final CLI overrides (highest precedence)
    merged.update(cli_overrides)

    # Photo preset safety fallback when no size/fit provided
    if (
        preset_name == "photo"
        and not merged.get("fit")
        and not merged.get("target_width")
        and not merged.get("target_height")
    ):
        merged["fit"] = preset_defaults.get("default_fit", "64x64")

    return ResolvedSettings(values=merged, loaded_files=loaded)


def write_default_config(dest: str | Path, *, preset: str = "sprite", palette: str = "auto") -> Path:
    """Create a clean, self-documented user-editable `pixelforge.json` that respects preset inheritance."""
    from .palettes import BUILTIN_PALETTES

    pal_norm = (palette or "auto").strip().lower()
    valid_palettes = {"auto", *BUILTIN_PALETTES.keys()}
    if pal_norm not in valid_palettes:
        raise ValueError(f"Unknown palette {palette!r}. Choose from: {', '.join(sorted(valid_palettes))}")
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose from: {', '.join(PRESETS.keys())}")

    p = Path(dest)
    p.parent.mkdir(parents=True, exist_ok=True)
    template = {
        "_comment": "PixelForge customizable defaults. Set preset-driven fields to null to inherit cleanly from --preset; CLI flags always override this file.",
        "preset": preset,
        "palette": pal_norm,
        "palette_file": "",
        "max_colors": None,
        "fit": "",
        "anchor": "center",
        "dither": None,
        "bg_hex": "",
        "bg_tol": 26.0,
        "chroma_key": True,
        "despill": None,
        "preserve_features": None,
        "heal_outline": None,
        "outline_color": "auto",
        "outline_max_luma": None,
        "scale_preview": 4,
        "export_critic_sheet": False,
    }
    p.write_text(json.dumps(template, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p
