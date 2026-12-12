"""PixelForge — Universal True Pixel Art conversion, multi-palette, slicing, critique & patching toolkit."""
from __future__ import annotations

from typing import Any

from .config import DEFAULT_SETTINGS, PRESETS, ResolvedSettings, load_resolved_settings, parse_size_spec, write_default_config
from .palettes import BUILTIN_PALETTES, PALETTE_DESCRIPTIONS, STARDEW_COZY_PALETTE, load_palette_file, resolve_palette

__version__ = "1.0.3"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ConversionConfig": (".sampler", "ConversionConfig"),
    "ConversionResult": (".sampler", "ConversionResult"),
    "DetectedGrid": (".grid_detect", "DetectedGrid"),
    "OutlineHealStats": (".sampler", "OutlineHealStats"),
    "SliceResult": (".slicer", "SliceResult"),
    "apply_pixel_patch": (".patcher", "apply_pixel_patch"),
    "build_critic_sheet": (".critic_sheet", "build_critic_sheet"),
    "build_tile_preview": (".critic_sheet", "build_tile_preview"),
    "convert_to_true_pixel_art": (".sampler", "convert_to_true_pixel_art"),
    "detect_pixel_grid": (".grid_detect", "detect_pixel_grid"),
    "heal_sprite_outline": (".sampler", "heal_sprite_outline"),
    "optimize_grid_phase": (".grid_detect", "optimize_grid_phase"),
    "slice_sprite_sheet": (".slicer", "slice_sprite_sheet"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        import importlib

        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BUILTIN_PALETTES",
    "ConversionConfig",
    "ConversionResult",
    "DEFAULT_SETTINGS",
    "DetectedGrid",
    "OutlineHealStats",
    "PALETTE_DESCRIPTIONS",
    "PRESETS",
    "ResolvedSettings",
    "STARDEW_COZY_PALETTE",
    "SliceResult",
    "__version__",
    "apply_pixel_patch",
    "build_critic_sheet",
    "build_tile_preview",
    "convert_to_true_pixel_art",
    "detect_pixel_grid",
    "heal_sprite_outline",
    "load_palette_file",
    "load_resolved_settings",
    "optimize_grid_phase",
    "parse_size_spec",
    "resolve_palette",
    "slice_sprite_sheet",
    "write_default_config",
]
