"""Zero-distortion side-by-side Visual Critic sheet, seamless tile tester & showcase builder."""
from __future__ import annotations

from PIL import Image, ImageDraw


def _draw_checkerboard(width: int, height: int, square: int = 8) -> Image.Image:
    bg = Image.new("RGBA", (width, height), (235, 232, 224, 255))
    draw = ImageDraw.Draw(bg)
    for y in range(0, height, square):
        for x in range(0, width, square):
            if ((x // square) + (y // square)) % 2 == 1:
                draw.rectangle([x, y, x + square - 1, y + square - 1], fill=(215, 211, 200, 255))
    return bg


def build_critic_sheet(
    original: Image.Image,
    pixel_art: Image.Image,
    *,
    title: str = "PixelForge Visual Critic",
    palette_hex: list[str] | None = None,
    panel_size: int = 384,
) -> Image.Image:
    """
    Build a 3-panel inspection PNG for AI visual critique & human showcase:
    - Panel 1: Aspect-ratio-locked Original AI reference (NEVER stretches or squashes!)
    - Panel 2: Crisp Nearest-Neighbor true pixel art on clean checkerboard (game view)
    - Panel 3: Coordinate-gridded true pixel art with non-overlapping (x, y) axis ticks
    """
    pw, ph = pixel_art.size
    scale = max(2, min(panel_size // max(1, pw), panel_size // max(1, ph)))
    disp_w, disp_h = pw * scale, ph * scale

    margin = 24
    axis_pad = 24
    header_h = 40
    footer_h = 68 if palette_hex else 24

    total_w = margin * 4 + disp_w * 3 + axis_pad
    total_h = header_h + axis_pad + disp_h + footer_h + margin

    canvas = Image.new("RGBA", (total_w, total_h), (38, 33, 29, 255))
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (margin, 12),
        f"{title}  |  True Grid: {pw}x{ph} px  |  Zoom: {scale}x  |  Colors: {len(palette_hex or [])}",
        fill=(255, 240, 200, 255),
    )

    y_top = header_h + axis_pad

    # Panel 1: Strictly aspect-ratio-preserving fit (letterboxes cleanly if aspect ratios differ)
    orig_rgba = original.convert("RGBA")
    ow, oh = orig_rgba.size
    fit_ratio = min(disp_w / max(1, ow), disp_h / max(1, oh))
    fit_w = max(1, int(round(ow * fit_ratio)))
    fit_h = max(1, int(round(oh * fit_ratio)))
    orig_scaled = orig_rgba.resize((fit_w, fit_h), Image.Resampling.LANCZOS)
    orig_panel = Image.new("RGBA", (disp_w, disp_h), (28, 24, 21, 255))
    orig_panel.alpha_composite(orig_scaled, ((disp_w - fit_w) // 2, (disp_h - fit_h) // 2))
    x1 = margin
    draw.text((x1, header_h), "1. Original Reference", fill=(220, 215, 205, 255))
    canvas.alpha_composite(orig_panel, (x1, y_top))
    draw.rectangle([x1 - 1, y_top - 1, x1 + disp_w, y_top + disp_h], outline=(120, 105, 90, 255))

    # Panel 2: Clean Nearest-Neighbor True Pixel Art
    x2 = x1 + disp_w + margin
    draw.text((x2, header_h), f"2. True Pixel Art ({pw}x{ph})", fill=(170, 240, 170, 255))
    chk2 = _draw_checkerboard(disp_w, disp_h, square=max(6, scale))
    up_pixel = pixel_art.convert("RGBA").resize((disp_w, disp_h), Image.Resampling.NEAREST)
    chk2.alpha_composite(up_pixel)
    canvas.alpha_composite(chk2, (x2, y_top))
    draw.rectangle([x2 - 1, y_top - 1, x2 + disp_w, y_top + disp_h], outline=(140, 210, 140, 255))

    # Panel 3: Coordinate-gridded Pixel Art for exact (x, y) patching
    x3 = x2 + disp_w + margin + axis_pad
    draw.text((x3, header_h), "3. Pixel Grid + (x, y) Coords", fill=(255, 215, 130, 255))
    chk3 = _draw_checkerboard(disp_w, disp_h, square=max(6, scale))
    chk3.alpha_composite(up_pixel)
    gdraw = ImageDraw.Draw(chk3)
    if scale >= 5:
        for cx in range(1, pw):
            col_line = (0, 0, 0, 75) if cx % 4 == 0 else (0, 0, 0, 32)
            gdraw.line([(cx * scale, 0), (cx * scale, disp_h)], fill=col_line)
        for cy in range(1, ph):
            row_line = (0, 0, 0, 75) if cy % 4 == 0 else (0, 0, 0, 32)
            gdraw.line([(0, cy * scale), (disp_w, cy * scale)], fill=row_line)
    canvas.alpha_composite(chk3, (x3, y_top))
    draw.rectangle([x3 - 1, y_top - 1, x3 + disp_w, y_top + disp_h], outline=(245, 197, 66, 255))

    # Non-overlapping coordinate ticks
    tick_step = 16 if max(pw, ph) >= 80 else (8 if max(pw, ph) > 32 else 4)
    for cx in range(0, pw, tick_step):
        draw.text((x3 + cx * scale + 1, y_top - 12), str(cx), fill=(245, 215, 140, 255))
    for cy in range(0, ph, tick_step):
        draw.text((x3 - axis_pad + 2, y_top + cy * scale + 1), str(cy), fill=(245, 215, 140, 255))

    # Footer: Palette swatches with hex codes
    if palette_hex:
        py_top = y_top + disp_h + 14
        sx = margin
        swatch_w = 56
        swatch_h = 18
        for idx, hx in enumerate(palette_hex[:20]):
            r = int(hx[1:3], 16)
            g = int(hx[3:5], 16)
            b = int(hx[5:7], 16)
            row_off = (idx // 10) * 26
            col_off = (idx % 10) * (swatch_w + 8)
            bx = sx + col_off
            by = py_top + row_off
            if bx + swatch_w > total_w - margin:
                continue
            draw.rectangle([bx, by, bx + 14, by + swatch_h], fill=(r, g, b, 255), outline=(240, 235, 225, 255))
            draw.text((bx + 17, by + 3), hx[1:], fill=(225, 220, 210, 255))

    return canvas


def build_tile_preview(tile: Image.Image, *, repeat: int = 3, scale: int = 4) -> Image.Image:
    """Render an NxN seamless tiling check image upscaled with crisp Nearest-Neighbor."""
    tw, th = tile.size
    tiled = Image.new("RGBA", (tw * repeat, th * repeat), (0, 0, 0, 0))
    rgba = tile.convert("RGBA")
    for ry in range(repeat):
        for rx in range(repeat):
            tiled.alpha_composite(rgba, (rx * tw, ry * th))
    if scale > 1:
        return tiled.resize((tiled.width * scale, tiled.height * scale), Image.Resampling.NEAREST)
    return tiled
