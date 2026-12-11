"""Declarative pixel-level patching & symmetry helpers for iterative AI Visual Critic refinement."""
from __future__ import annotations

from typing import Any

from PIL import Image


def _parse_hex_rgba(color: str) -> tuple[int, int, int, int]:
    h = color.strip().lstrip("#")
    if len(h) == 6:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255
    if len(h) == 8:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16)
    raise ValueError(f"Invalid hex color: {color!r}")


def apply_pixel_patch(image: Image.Image, patch: dict[str, Any]) -> Image.Image:
    """
    Apply deterministic pixel edits to a 1px=1px RGBA true-pixel image.

    Supported patch keys (applied in order):
    - `replace_color`: {"#oldhex": "#newhex" | "transparent"}
    - `rect`: [[x0, y0, x1, y1, "#hex" | "transparent"], ...] (inclusive x1/y1)
    - `set`: [[x, y, "#hex"], ...]
    - `clear`: [[x, y], ...]
    - `mirror_left_to_right`: true (mirrors left half onto right half for perfect symmetry)
    - `flip_h`: true (horizontal flip)
    - `flip_v`: true (vertical flip)
    """
    img = image.convert("RGBA").copy()
    w, h = img.size
    px = img.load()
    assert px is not None

    # 1. Color replacements
    replacements = patch.get("replace_color") or {}
    if isinstance(replacements, dict) and replacements:
        norm_map: dict[tuple[int, int, int], tuple[int, int, int, int]] = {}
        for old_hex, new_val in replacements.items():
            old_rgba = _parse_hex_rgba(str(old_hex))
            new_rgba = (
                (0, 0, 0, 0)
                if str(new_val).strip().lower() in ("transparent", "none", "")
                else _parse_hex_rgba(str(new_val))
            )
            norm_map[old_rgba[:3]] = new_rgba
        for y in range(h):
            for x in range(w):
                cur = px[x, y]
                if cur[3] > 0 and cur[:3] in norm_map:
                    px[x, y] = norm_map[cur[:3]]

    # 2. Filled rectangles
    for item in patch.get("rect") or []:
        x0, y0, x1, y1, col = int(item[0]), int(item[1]), int(item[2]), int(item[3]), str(item[4])
        rgba = (0, 0, 0, 0) if col.strip().lower() in ("transparent", "none", "") else _parse_hex_rgba(col)
        for y in range(max(0, min(y0, y1)), min(h, max(y0, y1) + 1)):
            for x in range(max(0, min(x0, x1)), min(w, max(x0, x1) + 1)):
                px[x, y] = rgba

    # 3. Single pixel sets
    for item in patch.get("set") or []:
        x, y, col = int(item[0]), int(item[1]), str(item[2])
        if 0 <= x < w and 0 <= y < h:
            px[x, y] = _parse_hex_rgba(col)

    # 4. Single pixel clears
    for item in patch.get("clear") or []:
        x, y = int(item[0]), int(item[1])
        if 0 <= x < w and 0 <= y < h:
            px[x, y] = (0, 0, 0, 0)

    # 5. Optional geometric symmetry & flips
    if patch.get("mirror_left_to_right"):
        for y in range(h):
            for x in range(w // 2):
                px[w - 1 - x, y] = px[x, y]

    if patch.get("flip_h"):
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if patch.get("flip_v"):
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    return img
