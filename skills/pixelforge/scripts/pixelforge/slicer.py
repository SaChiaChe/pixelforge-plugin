"""Multi-frame sprite-sheet & tileset slicer with uniform frame sizing and baseline foot alignment."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .sampler import ConversionConfig, convert_to_true_pixel_art


@dataclass
class SliceResult:
    frames: list[Image.Image]
    packed_sheet: Image.Image
    frame_size: tuple[int, int]
    palette_hex: list[str]


def slice_sprite_sheet(
    source: Image.Image,
    *,
    cols: int,
    rows: int,
    config: ConversionConfig,
    frame_size: tuple[int, int] | None = None,
    anchor: str = "bottom-center",
    inset_px: int = 2,
) -> SliceResult:
    """
    Split a `cols x rows` sprite sheet or tileset into individual cells, convert each cell
    into crisp 1px=1px true pixel art aligned to an identical frame canvas (e.g. `32x32` with
    feet pinned to `bottom-center`), and repack into a clean aligned sprite sheet!
    """
    if cols < 1 or rows < 1:
        raise ValueError("cols and rows must be >= 1")
    src = source.convert("RGBA")
    sw, sh = src.size
    cell_w = sw / float(cols)
    cell_h = sh / float(rows)

    frames: list[Image.Image] = []
    shared_palette: list[str] | None = list(config.lock_palette) if config.lock_palette else None

    for r in range(rows):
        for c in range(cols):
            x0 = int(round(c * cell_w)) + inset_px
            y0 = int(round(r * cell_h)) + inset_px
            x1 = int(round((c + 1) * cell_w)) - inset_px
            y1 = int(round((r + 1) * cell_h)) - inset_px
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(sw, max(x0 + 1, x1)), min(sh, max(y0 + 1, y1))
            cell_img = src.crop((x0, y0, x1, y1))

            frame_cfg = ConversionConfig(
                preset=config.preset,
                target_cols=config.target_cols,
                target_rows=config.target_rows,
                fit_canvas=frame_size or config.fit_canvas,
                anchor=anchor,
                max_colors=config.max_colors,
                core_fraction=config.core_fraction,
                outline_boost=config.outline_boost,
                outline_dark_luma=config.outline_dark_luma,
                outline_ratio_threshold=config.outline_ratio_threshold,
                preserve_features=config.preserve_features,
                heal_outline=config.heal_outline,
                outline_color=config.outline_color,
                outline_max_luma=config.outline_max_luma,
                remove_background=config.remove_background,
                bg_tolerance_lab=config.bg_tolerance_lab,
                bg_color_rgb=config.bg_color_rgb,
                chroma_key_global=config.chroma_key_global,
                despill=config.despill,
                dither=config.dither,
                clean_orphans=config.clean_orphans,
                lock_palette=shared_palette,
                crop_to_content=config.crop_to_content if not (frame_size or config.fit_canvas) else False,
                content_padding=config.content_padding,
                min_cell=config.min_cell,
                max_cell=config.max_cell,
            )
            res = convert_to_true_pixel_art(cell_img, frame_cfg)
            if shared_palette is None and res.palette_hex:
                # Lock subsequent animation frames to Frame 0's exact palette so colors never flicker across frames!
                shared_palette = list(res.palette_hex)
            frames.append(res.image)

    # Ensure every frame has identical dimensions before repacking
    fw = max(f.width for f in frames)
    fh = max(f.height for f in frames)
    aligned_frames: list[Image.Image] = []
    for f in frames:
        if f.size == (fw, fh):
            aligned_frames.append(f)
        else:
            canvas = Image.new("RGBA", (fw, fh), (0, 0, 0, 0))
            dx = (fw - f.width) // 2
            dy = (fh - f.height) if "bottom" in anchor.lower() else (fh - f.height) // 2
            canvas.alpha_composite(f, (dx, dy))
            aligned_frames.append(canvas)

    packed = Image.new("RGBA", (fw * cols, fh * rows), (0, 0, 0, 0))
    for idx, f in enumerate(aligned_frames):
        r, c = divmod(idx, cols)
        packed.alpha_composite(f, (c * fw, r * fh))

    import numpy as np

    arr = np.asarray(packed)
    opaque = arr[arr[:, :, 3] > 0][:, :3]
    uniq = np.unique(opaque, axis=0) if len(opaque) else np.empty((0, 3), dtype=np.uint8)
    all_colors = sorted(f"#{int(p[0]):02x}{int(p[1]):02x}{int(p[2]):02x}" for p in uniq)
    return SliceResult(
        frames=aligned_frames,
        packed_sheet=packed,
        frame_size=(fw, fh),
        palette_hex=all_colors,
    )
