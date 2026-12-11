"""Built-in classic & modern pixel-art palettes plus Lospec .hex / GIMP .gpl loader."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

# Curated general-purpose & retro console palettes (all lowercase #rrggbb)
BUILTIN_PALETTES: dict[str, tuple[str, ...]] = {
    # Iconic 4-color DMG Game Boy green
    "gameboy": (
        "#0f380f", "#306230", "#8bac0f", "#9bbc0f",
    ),
    # Official 16-color PICO-8 fantasy console palette
    "pico8": (
        "#000000", "#1d2b53", "#7e2553", "#008751",
        "#ab5236", "#5f574f", "#c2c3c7", "#fff1e8",
        "#ff004d", "#ffa300", "#ffec27", "#00e436",
        "#29adff", "#83769c", "#ff77a8", "#ffccaa",
    ),
    # Vibrant 16-color neon cyberpunk / synthwave palette
    "cyberpunk": (
        "#0d0819", "#1d1338", "#351d63", "#5c2a8c",
        "#0f2d4a", "#175e7a", "#19a8c7", "#6ef2ff",
        "#59143d", "#b51f6c", "#ff3b9a", "#ff99cc",
        "#4a2b18", "#d96b1f", "#ffbe3b", "#f4f7ff",
    ),
    # Soft 20-color kawaii pastel / cozy UI palette
    "pastel": (
        "#3b2e3d", "#634f66", "#967d99", "#c9b3cc", "#fff7fb",
        "#d97592", "#f5a3bc", "#ffd4e2",
        "#e09872", "#ffc29e", "#ffe3c2",
        "#d9bd5b", "#f7e38d",
        "#6eb585", "#9ee0a8", "#d4f7d4",
        "#689cd2", "#9bc7f5", "#cfe8ff",
        "#a88be0",
    ),
    # Authentic curated 24-color NES / Famicom retro palette
    "nes": (
        "#000000", "#3c3c3c", "#7c7c7c", "#bcbcbc", "#fcfcfc",
        "#a40000", "#e40058", "#f83800", "#fc7460", "#fca044",
        "#f8b800", "#f8d878", "#ac7c00", "#503000",
        "#005800", "#00a800", "#b8f818", "#00a844",
        "#004058", "#008888", "#00e8d8", "#0058f8",
        "#3cbcfc", "#6844fc",
    ),
    # Beloved 32-color Endesga 32 general-purpose indie pixel-art palette
    "endesga32": (
        "#be4a2f", "#d77643", "#ead4aa", "#e4a672",
        "#b86f50", "#733e39", "#3e2731", "#a22633",
        "#e43b44", "#f77622", "#feae34", "#fee761",
        "#63c74d", "#3e8948", "#265c42", "#193c3e",
        "#124e89", "#0099db", "#2ce8f5", "#ffffff",
        "#c0cbdc", "#8b9bb4", "#5a6988", "#3a4466",
        "#262b44", "#181425", "#ff0044", "#68386c",
        "#b55088", "#f6757a", "#e8b796", "#c28569",
    ),
    # Warm 48-color 16-bit village / cozy RPG palette (Stardew-inspired)
    "stardew": (
        "#1c1412", "#2e201b", "#453027", "#5e4334",
        "#7a5238", "#9c6b49", "#bd8a5e", "#d9b084", "#edd3ad", "#f7e8cc",
        "#4e535c", "#6e7580", "#939aa6", "#b8bfc9", "#dce1e8", "#f7f8fa",
        "#7a2a24", "#a63d33", "#c95842", "#e07b5c", "#f2a483",
        "#254d2e", "#386e3b", "#529143", "#76b34b", "#a3cf62", "#cde38a",
        "#a84a6b", "#d97296", "#f29cb8", "#fcc7d9", "#ffe8f0",
        "#255680", "#3a7eb0", "#5aa8d6", "#8fd0ed", "#c9edfa",
        "#8f521a", "#c47923", "#e6a435", "#f7cf54", "#fff099",
        "#8c5a44", "#c78d6b", "#e8b490", "#f7d4b5", "#35547a", "#587ea8",
    ),
}

STARDEW_COZY_PALETTE: tuple[str, ...] = BUILTIN_PALETTES["stardew"]

PALETTE_DESCRIPTIONS: dict[str, str] = {
    "auto": "Adaptive accent-preserving CIELAB palette learned from the image itself (default)",
    "gameboy": "4-color classic DMG Game Boy green",
    "pico8": "16-color PICO-8 fantasy console",
    "cyberpunk": "16-color neon synthwave & sci-fi glow",
    "pastel": "20-color soft kawaii pastel & cozy UI",
    "nes": "24-color authentic NES / Famicom retro",
    "endesga32": "32-color versatile indie pixel-art standard (Endesga 32)",
    "stardew": "48-color warm 16-bit village / farming RPG",
}

_HEX_RE = re.compile(r"#?([0-9a-fA-F]{6})\b")
_GPL_ROW_RE = re.compile(r"^\s*(\d{1,3})\s+(\d{1,3})\s+(\d{1,3})(?:\s+.*)?$")


def load_palette_file(path: str | Path) -> tuple[str, ...]:
    """
    Load a custom palette from a Lospec `.hex` file, GIMP/Aseprite `.gpl` file,
    or JSON array of hex colors.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Palette file not found: {p}")
    text = p.read_text(encoding="utf-8-sig", errors="ignore")
    suffix = p.suffix.lower()

    colors: list[str] = []
    if suffix == ".gpl" or text.lstrip().startswith("GIMP Palette"):
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith(("GIMP", "Name:", "Columns:")):
                continue
            m = _GPL_ROW_RE.match(stripped)
            if m:
                r, g, b = (max(0, min(255, int(v))) for v in m.groups())
                colors.append(f"#{r:02x}{g:02x}{b:02x}")
    else:
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(("//", ";")):
                continue
            for m in _HEX_RE.finditer(stripped):
                colors.append(f"#{m.group(1).lower()}")

    # Deduplicate preserving order
    unique = tuple(dict.fromkeys(colors))
    if len(unique) < 2:
        raise ValueError(f"Palette file {p} must contain at least 2 valid colors (found {len(unique)})")
    return unique


def resolve_palette(
    palette_name: str | None = "auto",
    *,
    palette_file: str | Path | None = None,
    custom_colors: Sequence[str] | None = None,
) -> tuple[str, ...] | None:
    """Resolve palette name / file / inline list into a tuple of #rrggbb hex strings (None = adaptive auto)."""
    if custom_colors:
        cleaned = tuple(f"#{c.strip().lstrip('#').lower()}" for c in custom_colors if c.strip())
        if len(cleaned) >= 2:
            return cleaned
    if palette_file:
        return load_palette_file(palette_file)
    name = (palette_name or "auto").strip().lower()
    if name in ("", "auto", "none"):
        return None
    if name in BUILTIN_PALETTES:
        return BUILTIN_PALETTES[name]
    # Also allow passing a file path directly as palette_name
    maybe_path = Path(palette_name or "")
    if maybe_path.is_file():
        return load_palette_file(maybe_path)
    valid = ", ".join(["auto", *sorted(BUILTIN_PALETTES.keys())])
    raise ValueError(f"Unknown palette {palette_name!r}. Choose from: {valid} (or pass --palette-file).")
