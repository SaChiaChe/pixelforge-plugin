"""PixelForge — Universal True Pixel Art conversion, multi-palette, slicing, critique & patching toolkit."""
from __future__ import annotations

from .config import DEFAULT_SETTINGS, PRESETS, ResolvedSettings, load_resolved_settings, parse_size_spec, write_default_config
from .critic_sheet import build_critic_sheet, build_tile_preview
from .grid_detect import DetectedGrid, detect_pixel_grid, optimize_grid_phase
from .palettes import BUILTIN_PALETTES, PALETTE_DESCRIPTIONS, STARDEW_COZY_PALETTE, load_palette_file, resolve_palette
from .patcher import apply_pixel_patch
from .sampler import ConversionConfig, ConversionResult, convert_to_true_pixel_art
from .slicer import SliceResult, slice_sprite_sheet

__version__ = "1.0.0"

__all__ = [
    "BUILTIN_PALETTES",
    "ConversionConfig",
    "ConversionResult",
    "DEFAULT_SETTINGS",
    "DetectedGrid",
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
    "load_palette_file",
    "load_resolved_settings",
    "optimize_grid_phase",
    "parse_size_spec",
    "resolve_palette",
    "slice_sprite_sheet",
    "write_default_config",
]
