"""Universal True Pixel Art sampler: presets, exact canvas fitting, chroma despill, Bayer dithering & CIELAB palette locking."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from PIL import Image

from .grid_detect import DetectedGrid, detect_pixel_grid, optimize_grid_phase
from .palettes import STARDEW_COZY_PALETTE

_BAYER2 = (np.array([[0, 2], [3, 1]], dtype=np.float32) / 4.0) - 0.375
_BAYER4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
) - 0.46875


@dataclass(frozen=True)
class ConversionConfig:
    """Deterministic parameters for converting any image into crisp 1px=1px True Pixel Art."""

    preset: str = "sprite"
    target_cols: int | None = None
    target_rows: int | None = None
    fit_canvas: tuple[int, int] | None = None  # Exact output canvas (W, H) preserving 100% square pixels
    anchor: str = "center"  # center | bottom-center | top-center | left-center | right-center | top-left | bottom-left | bottom-right
    max_colors: int = 24
    core_fraction: float = 0.52  # Sample inner 52% of each grid cell (zero boundary blur)
    outline_boost: bool = True  # Preserve crisp 1px dark outlines (disable for lineless / tile / scene / photo)
    outline_dark_luma: float = 76.0
    outline_ratio_threshold: float = 0.18
    preserve_features: bool | None = None  # None -> True for sprite/icon, False for lineless/tile/scene/photo
    heal_outline: str | None = None  # None -> "reinforce" for sprite preset, "off" for lineless/icon/tile/scene/photo
    outline_color: str = "auto"  # "auto" (infer sprite's own contour color) or "#RRGGBB"
    outline_max_luma: float = 86.0
    remove_background: bool = True
    bg_tolerance_lab: float = 26.0
    bg_color_rgb: tuple[int, int, int] | None = None  # None -> auto-detect from corners/border
    chroma_key_global: bool = True  # Clear enclosed holes when background is saturated chroma-key or explicit bg_color_rgb
    despill: bool = True  # Neutralize chroma-key JPEG edge halos automatically
    dither: str = "none"  # none | bayer2 | bayer4
    clean_orphans: bool = True
    lock_palette: Sequence[str] | None = None
    auto_trim_source: bool = False
    crop_to_content: bool = True
    content_padding: int = 1
    min_cell: float = 3.0
    max_cell: float = 72.0

    def __post_init__(self) -> None:
        preset_norm = (self.preset or "sprite").strip().lower()
        if self.preserve_features is None:
            object.__setattr__(self, "preserve_features", preset_norm in ("sprite", "icon"))
        else:
            object.__setattr__(self, "preserve_features", bool(self.preserve_features))

        if self.heal_outline is None:
            default_heal = "reinforce" if preset_norm == "sprite" else "off"
            object.__setattr__(self, "heal_outline", default_heal)
        else:
            norm = str(self.heal_outline).strip().lower()
            if norm not in ("off", "reinforce", "wrap"):
                raise ValueError(
                    f"Invalid heal_outline mode {self.heal_outline!r}. Choose from: off, reinforce, wrap"
                )
            object.__setattr__(self, "heal_outline", norm)

        oc = (self.outline_color or "auto").strip()
        if oc.lower() == "auto":
            object.__setattr__(self, "outline_color", "auto")
        else:
            _hex_to_rgb(oc)  # Validate 6-digit hex early
            object.__setattr__(self, "outline_color", "#" + oc.lstrip("#").lower())


@dataclass
class OutlineHealStats:
    """Diagnostics returned by the post-sampling outline integrity & edge cleanup pass."""

    mode: str = "off"
    outline_hex: str | None = None
    orphans_removed: int = 0
    pixels_healed: int = 0
    fringe_fixed: int = 0
    pad_added: int = 0


@dataclass
class ConversionResult:
    """Converted true-pixel RGBA image plus grid, palette & aspect-matched reference diagnostics."""

    image: Image.Image  # True 1px=1px RGBA image
    grid: DetectedGrid
    palette_hex: list[str] = field(default_factory=list)
    opaque_pixels: int = 0
    reference_crop: Image.Image | None = None
    despilled_pixels: int = 0
    preserved_feature_pixels: int = 0
    healed_outline_pixels: int = 0
    healed_fringe_pixels: int = 0
    detected_outline_hex: str | None = None
    mixel_warning: str | None = None


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Expected 6-digit hex color (e.g. #2b211e), got: {hex_color!r}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Vectorized sRGB [0..255] -> CIELAB (D65) conversion for perceptual color matching."""
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 0.0)), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 0.0)), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 0.0)), (kappa * z + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1)


def _infer_corner_bg_rgb(arr: np.ndarray) -> tuple[int, int, int]:
    h, w, _ = arr.shape
    corners = np.array(
        [arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]],
        dtype=np.float32,
    )
    med = np.median(corners, axis=0)
    return int(round(med[0])), int(round(med[1])), int(round(med[2]))


def _is_saturated_chroma_bg(rgb: tuple[int, int, int]) -> bool:
    """Detect intentional chroma-key backgrounds like #FF00FF magenta, #00FF00 green, or #00FFFF cyan."""
    r, g, b = rgb
    return (max(r, g, b) - min(r, g, b)) >= 120


def _sample_cell_color(
    cell_rgb: np.ndarray,
    *,
    core_fraction: float,
    outline_boost: bool,
    outline_dark_luma: float,
    outline_ratio_threshold: float,
    cell_alpha: np.ndarray | None = None,
    exclude_bg_lab: np.ndarray | None = None,
    bg_tolerance_lab: float = 26.0,
) -> tuple[int, int, int]:
    """Pick ONE crisp representative RGB for a single pixel cell without blurry RGB averaging."""
    ch, cw, _ = cell_rgb.shape
    if ch == 0 or cw == 0:
        return (0, 0, 0)

    opaque_all = (cell_alpha.reshape(-1) >= 128) if cell_alpha is not None else None
    if outline_boost:
        flat_all = cell_rgb.reshape(-1, 3)
        if opaque_all is not None and np.any(opaque_all):
            flat_all = flat_all[opaque_all]
        if exclude_bg_lab is not None and len(flat_all) > 0:
            fg_m = np.linalg.norm(rgb_to_lab(flat_all.astype(np.float32)) - exclude_bg_lab, axis=-1) > max(14.0, bg_tolerance_lab)
            if np.any(fg_m):
                flat_all = flat_all[fg_m]
        flat_all_f = flat_all.astype(np.float32)
        luma_all = 0.299 * flat_all_f[:, 0] + 0.587 * flat_all_f[:, 1] + 0.114 * flat_all_f[:, 2]
        dark_mask = luma_all <= outline_dark_luma
        if float(dark_mask.mean()) >= outline_ratio_threshold:
            dark_px = flat_all_f[dark_mask]
            med = np.median(dark_px, axis=0)
            dists = np.sum((dark_px - med) ** 2, axis=1)
            chosen = dark_px[int(np.argmin(dists))]
            return int(chosen[0]), int(chosen[1]), int(chosen[2])

    pad_y = max(0, int(round(ch * (1.0 - core_fraction) * 0.5)))
    pad_x = max(0, int(round(cw * (1.0 - core_fraction) * 0.5)))
    core = cell_rgb[pad_y : max(pad_y + 1, ch - pad_y), pad_x : max(pad_x + 1, cw - pad_x)]
    flat = core.reshape(-1, 3)
    if cell_alpha is not None:
        core_a = cell_alpha[pad_y : max(pad_y + 1, ch - pad_y), pad_x : max(pad_x + 1, cw - pad_x)].reshape(-1) >= 128
        if np.any(core_a):
            flat = flat[core_a]
        elif opaque_all is not None and np.any(opaque_all):
            flat = cell_rgb.reshape(-1, 3)[opaque_all]

    binned = (flat >> 3).astype(np.int32)
    keys = (binned[:, 0] << 10) | (binned[:, 1] << 5) | binned[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    top_key = uniq[int(np.argmax(counts))]
    cluster = flat[keys == top_key].astype(np.float32)
    med = np.median(cluster, axis=0)
    dists = np.sum((cluster - med) ** 2, axis=1)
    best = cluster[int(np.argmin(dists))]
    return int(best[0]), int(best[1]), int(best[2])


def _flood_fill_remove_background(
    rgb_grid: np.ndarray,
    *,
    tolerance_lab: float,
    explicit_bg_rgb: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Border-seeded CIELAB flood-fill producing crisp 100% binary alpha (0 or 255) plus detected bg RGB."""
    rows, cols, _ = rgb_grid.shape
    lab_grid = rgb_to_lab(rgb_grid)

    if explicit_bg_rgb is not None:
        detected_bg = explicit_bg_rgb
        seed_colors = [rgb_to_lab(np.array(explicit_bg_rgb, dtype=np.float32))]
    else:
        border_pts = np.concatenate(
            [rgb_grid[0, :], rgb_grid[-1, :], rgb_grid[:, 0], rgb_grid[:, -1]],
            axis=0,
        )
        binned = (border_pts >> 4).astype(np.int32)
        keys = (binned[:, 0] << 8) | (binned[:, 1] << 4) | binned[:, 2]
        uniq, counts = np.unique(keys, return_counts=True)
        order = np.argsort(-counts)
        seed_colors = []
        primary_rgb = None
        total_border = len(border_pts)
        for idx in order[:2]:
            if counts[idx] >= max(2, int(total_border * 0.12)):
                cluster = border_pts[keys == uniq[idx]]
                med_rgb = np.median(cluster, axis=0)
                if primary_rgb is None:
                    primary_rgb = (int(round(med_rgb[0])), int(round(med_rgb[1])), int(round(med_rgb[2])))
                seed_colors.append(rgb_to_lab(med_rgb))
        if not seed_colors:
            med_rgb = np.median(border_pts, axis=0)
            primary_rgb = (int(round(med_rgb[0])), int(round(med_rgb[1])), int(round(med_rgb[2])))
            seed_colors = [rgb_to_lab(med_rgb)]
        detected_bg = primary_rgb or _infer_corner_bg_rgb(rgb_grid)

    bg_mask = np.zeros((rows, cols), dtype=bool)
    visited = np.zeros((rows, cols), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    def _matches_bg(r: int, c: int) -> bool:
        px_lab = lab_grid[r, c]
        for s_lab in seed_colors:
            if float(np.linalg.norm(px_lab - s_lab)) <= tolerance_lab:
                return True
        return False

    for c in range(cols):
        for r in (0, rows - 1):
            if not visited[r, c] and _matches_bg(r, c):
                visited[r, c] = True
                bg_mask[r, c] = True
                q.append((r, c))
    for r in range(rows):
        for c in (0, cols - 1):
            if not visited[r, c] and _matches_bg(r, c):
                visited[r, c] = True
                bg_mask[r, c] = True
                q.append((r, c))

    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                visited[nr, nc] = True
                if _matches_bg(nr, nc):
                    bg_mask[nr, nc] = True
                    q.append((nr, nc))

    return np.where(bg_mask, 0, 255).astype(np.uint8), detected_bg


def _despill_chroma_fringe(
    rgb_grid: np.ndarray,
    alpha_grid: np.ndarray,
    bg_rgb: tuple[int, int, int],
) -> tuple[np.ndarray, int]:
    """
    Automatically neutralize 1px chroma-key JPEG fringe halos on silhouette pixels
    directly adjacent to transparent space, without touching interior artwork colors!
    """
    if not _is_saturated_chroma_bg(bg_rgb):
        return rgb_grid, 0

    br, bg_g, bb = bg_rgb
    is_magenta = br >= 170 and bb >= 170 and bg_g <= 95
    is_green = bg_g >= 170 and br <= 95 and bb <= 95
    is_cyan = bg_g >= 170 and bb >= 170 and br <= 95
    if not (is_magenta or is_green or is_cyan):
        return rgb_grid, 0

    rows, cols, _ = rgb_grid.shape
    out = rgb_grid.copy()
    bg_lab = rgb_to_lab(np.array(bg_rgb, dtype=np.float32))
    lab_grid = rgb_to_lab(rgb_grid.astype(np.float32))

    # Build 1px outer-ring mask (opaque pixels touching at least one transparent 8-neighbor)
    transparent = alpha_grid == 0
    padded_t = np.pad(transparent, 1, mode="constant", constant_values=True)
    touches_bg = np.zeros((rows, cols), dtype=bool)
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            if dr == 1 and dc == 1:
                continue
            touches_bg |= padded_t[dr : dr + rows, dc : dc + cols]
    ring = (alpha_grid > 0) & touches_bg

    def _is_contaminated(r: int, c: int) -> bool:
        pr, pg, pb = int(rgb_grid[r, c, 0]), int(rgb_grid[r, c, 1]), int(rgb_grid[r, c, 2])
        luma = 0.299 * pr + 0.587 * pg + 0.114 * pb
        d_bg = float(np.linalg.norm(lab_grid[r, c] - bg_lab))
        if is_magenta:
            # Dark purple-maroon outline tint OR vivid mid-magenta spill (protects bright pastel pinks!)
            return (d_bg < 64.0 and (min(pr, pb) - pg) >= 22) or (
                luma < 96.0 and pr > pg + 14 and pb > pg + 10 and (pb - pg) >= 12
            )
        if is_green:
            return (d_bg < 64.0 and (pg - max(pr, pb)) >= 24) or (luma < 96.0 and pg > max(pr, pb) + 18)
        if is_cyan:
            return (d_bg < 64.0 and (min(pg, pb) - pr) >= 24) or (luma < 96.0 and min(pg, pb) > pr + 18)
        return False

    contaminated = np.zeros((rows, cols), dtype=bool)
    ys, xs = np.where(ring)
    for r, c in zip(ys.tolist(), xs.tolist()):
        if _is_contaminated(r, c):
            contaminated[r, c] = True

    despilled = 0
    cy, cx = np.where(contaminated)
    for r, c in zip(cy.tolist(), cx.tolist()):
        pr, pg, pb = int(rgb_grid[r, c, 0]), int(rgb_grid[r, c, 1]), int(rgb_grid[r, c, 2])
        pluma = 0.299 * pr + 0.587 * pg + 0.114 * pb
        clean_neighbors: list[tuple[float, np.ndarray]] = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and alpha_grid[nr, nc] > 0 and not contaminated[nr, nc]:
                    nbr = rgb_grid[nr, nc]
                    nluma = 0.299 * float(nbr[0]) + 0.587 * float(nbr[1]) + 0.114 * float(nbr[2])
                    clean_neighbors.append((abs(nluma - pluma), nbr))
        if clean_neighbors:
            clean_neighbors.sort(key=lambda item: item[0])
            out[r, c] = clean_neighbors[0][1]
        else:
            # Pure channel despill fallback if isolated
            if is_magenta:
                out[r, c] = (min(pr, pg + 12), pg, min(pb, pg + 8))
            elif is_green:
                out[r, c] = (pr, min(pg, max(pr, pb)), pb)
            elif is_cyan:
                out[r, c] = (pr, min(pg, pr + 10), min(pb, pr + 10))
        despilled += 1

    return out, despilled


def _build_adaptive_palette(opaque_rgb: np.ndarray, max_colors: int) -> np.ndarray:
    """Hybrid Frequency + CIELAB Farthest-Point Sampling + Weighted K-Means snapped to observed medoids."""
    uniq_rgb, uniq_counts = np.unique(opaque_rgb, axis=0, return_counts=True)
    k = max(2, int(max_colors))
    if len(uniq_rgb) <= k:
        return uniq_rgb.astype(np.float32)

    uniq_lab = rgb_to_lab(uniq_rgb.astype(np.float32))
    freq_order = np.argsort(-uniq_counts)
    chosen_indices: list[int] = [int(freq_order[0])]
    freq_budget = max(2, int(round(k * 0.40)))
    for idx in freq_order[1:]:
        if len(chosen_indices) >= freq_budget:
            break
        cand_lab = uniq_lab[int(idx)]
        min_d = min(float(np.linalg.norm(cand_lab - uniq_lab[c])) for c in chosen_indices)
        if min_d >= 8.0:
            chosen_indices.append(int(idx))

    weights = np.log1p(uniq_counts.astype(np.float32))
    min_support = 2 if int(np.sum(uniq_counts >= 2)) >= k else 1
    eligible_mask = uniq_counts >= min_support

    min_dists = np.min(
        np.linalg.norm(uniq_lab[:, None, :] - uniq_lab[chosen_indices][None, :, :], axis=-1),
        axis=1,
    )
    while len(chosen_indices) < k:
        scores = np.where(eligible_mask, min_dists * (0.65 + 0.35 * (weights / (weights.max() + 1e-6))), -1.0)
        scores[chosen_indices] = -1.0
        nxt = int(np.argmax(scores))
        if scores[nxt] <= 0:
            scores_any = min_dists.copy()
            scores_any[chosen_indices] = -1.0
            nxt = int(np.argmax(scores_any))
        chosen_indices.append(nxt)
        new_d = np.linalg.norm(uniq_lab - uniq_lab[nxt], axis=-1)
        min_dists = np.minimum(min_dists, new_d)

    centers_lab = uniq_lab[chosen_indices].copy()
    counts_f = uniq_counts.astype(np.float32)
    for _ in range(5):
        dists = np.linalg.norm(uniq_lab[:, None, :] - centers_lab[None, :, :], axis=-1)
        assign = np.argmin(dists, axis=1)
        for ci in range(len(centers_lab)):
            members = assign == ci
            if np.any(members):
                w_m = counts_f[members][:, None]
                centers_lab[ci] = (uniq_lab[members] * w_m).sum(axis=0) / w_m.sum()

    pal_rgb_list: list[np.ndarray] = []
    for ci in range(len(centers_lab)):
        d_to_c = np.linalg.norm(uniq_lab - centers_lab[ci], axis=-1)
        pal_rgb_list.append(uniq_rgb[int(np.argmin(d_to_c))])
    return np.array(pal_rgb_list, dtype=np.float32)


def _quantize_opaque_lab(
    rgb_grid: np.ndarray,
    alpha_grid: np.ndarray,
    *,
    max_colors: int,
    lock_palette: Sequence[str] | None = None,
    dither: str = "none",
) -> np.ndarray:
    """Snap all opaque pixels to either a locked palette or an accent-preserving CIELAB palette (+ optional Bayer dither)."""
    out = rgb_grid.copy()
    opaque_mask = alpha_grid > 0
    if not np.any(opaque_mask):
        return out

    if lock_palette:
        pal_rgb = np.array([_hex_to_rgb(h) for h in lock_palette], dtype=np.float32)
    else:
        pal_rgb = _build_adaptive_palette(out[opaque_mask], max_colors=max_colors)

    dither_mode = (dither or "none").strip().lower()
    work_rgb = out.astype(np.float32)
    if dither_mode in ("bayer2", "bayer4"):
        mat = _BAYER2 if dither_mode == "bayer2" else _BAYER4
        rows, cols, _ = work_rgb.shape
        tiled = np.tile(mat, (rows // mat.shape[0] + 1, cols // mat.shape[1] + 1))[:rows, :cols]
        # Stronger dither for ultra-compact palettes (e.g. 4-color Game Boy), subtler for 32+ color palettes
        strength = float(np.clip(56.0 / np.sqrt(max(2, len(pal_rgb))), 10.0, 32.0))
        work_rgb = np.clip(work_rgb + tiled[:, :, None] * strength, 0.0, 255.0)

    pal_lab = rgb_to_lab(pal_rgb)
    px_lab = rgb_to_lab(work_rgb[opaque_mask])

    # Detect monochrome / single-hue tonal ramps (e.g. 4-color DMG Game Boy green):
    # Match on normalized luminance (L*) so white/bright tones map cleanly to the lightest ramp stop!
    is_tonal_ramp = False
    if lock_palette is not None and 2 <= len(pal_rgb) <= 6:
        l_span = float(pal_lab[:, 0].max() - pal_lab[:, 0].min())
        # Check if palette colors span a wide luminance range with single tonal family (like DMG green / sepia / 1-bit)
        hue_angles = np.arctan2(pal_lab[:, 2], pal_lab[:, 1])
        chroma = np.hypot(pal_lab[:, 1], pal_lab[:, 2])
        sat_angles = hue_angles[chroma > 10.0]
        if l_span >= 35.0 and (
            len(sat_angles) <= 1
            or float(np.abs(np.angle(np.exp(1j * (sat_angles - sat_angles[0])))).max()) < 0.75
        ):
            is_tonal_ramp = True

    if is_tonal_ramp:
        # Sort palette stops dark -> light and map pixel luminance across full 0..100 L* range
        order = np.argsort(pal_lab[:, 0])
        sorted_pal = pal_rgb[order]
        stops = np.linspace(0.0, 100.0, len(sorted_pal), dtype=np.float32)
        px_l = px_lab[:, 0]
        dists = np.abs(px_l[:, None] - stops[None, :])
        nearest = np.argmin(dists, axis=1)
        out[opaque_mask] = sorted_pal[nearest].astype(np.uint8)
        return out

    dists = np.linalg.norm(px_lab[:, None, :] - pal_lab[None, :, :], axis=-1)
    nearest = np.argmin(dists, axis=1)
    out[opaque_mask] = pal_rgb[nearest].astype(np.uint8)
    return out


def _clean_orphan_pixels(rgb_grid: np.ndarray, alpha_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove 1px completely isolated floating specks in transparent space."""
    rows, cols = alpha_grid.shape
    new_alpha = alpha_grid.copy()
    for r in range(rows):
        for c in range(cols):
            if alpha_grid[r, c] == 0:
                continue
            neighbors = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and alpha_grid[nr, nc] > 0:
                        neighbors += 1
            if neighbors == 0:
                new_alpha[r, c] = 0
    return rgb_grid, new_alpha


def _rgb_luma(rgb_arr: np.ndarray) -> np.ndarray:
    """Compute Rec.601 luma for an RGB array of shape (..., 3)."""
    f = rgb_arr.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _exterior_silhouette_mask(opaque_mask: np.ndarray) -> np.ndarray:
    """Return 4-connected exterior silhouette pixels (opaque with >= 1 transparent 4-neighbor)."""
    pad = np.pad(opaque_mask, 1, mode="constant", constant_values=False)
    return opaque_mask & ((~pad[:-2, 1:-1]) | (~pad[2:, 1:-1]) | (~pad[1:-1, :-2]) | (~pad[1:-1, 2:]))


def _chroma_fringe_mask(
    rgb_grid: np.ndarray,
    bg_rgb: tuple[int, int, int],
    *,
    max_luma: float = 114.0,
) -> np.ndarray:
    """
    Generalized residual chroma-key fringe detector along dark exterior edges for ANY saturated
    chroma-key background (magenta #FF00FF, green #00FF00, cyan #00FFFF, blue #0000FF, etc.).
    """
    h, w, _ = rgb_grid.shape
    if not _is_saturated_chroma_bg(bg_rgb):
        return np.zeros((h, w), dtype=bool)

    bg = np.array(bg_rgb, dtype=np.float32)
    bg_mid = 0.5 * (float(bg.max()) + float(bg.min()))
    hi_chs = [i for i in range(3) if float(bg[i]) >= bg_mid]
    lo_chs = [i for i in range(3) if float(bg[i]) < bg_mid]
    if not hi_chs or not lo_chs:
        return np.zeros((h, w), dtype=bool)

    f = rgb_grid.astype(np.float32)
    luma = _rgb_luma(f)
    hi_vals = f[..., hi_chs]
    lo_vals = f[..., lo_chs]
    min_hi = np.min(hi_vals, axis=-1)
    max_hi = np.max(hi_vals, axis=-1)
    max_lo = np.max(lo_vals, axis=-1)

    return (
        (luma <= max_luma)
        & (max_hi < 165.0)
        & ((max_hi - max_lo) >= 22.0)
        & ((min_hi - max_lo) >= 14.0)
    )


def _medoid_rgb(pixels: np.ndarray) -> tuple[int, int, int]:
    """Pick the dominant 5-bit bin medoid from an array of RGB pixels without blurry averaging."""
    if len(pixels) == 0:
        return (0, 0, 0)
    binned = (pixels >> 3).astype(np.int32)
    keys = (binned[:, 0] << 10) | (binned[:, 1] << 5) | binned[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    top_key = uniq[int(np.argmax(counts))]
    cluster = pixels[keys == top_key].astype(np.float32)
    med = np.median(cluster, axis=0)
    dists = np.sum((cluster - med) ** 2, axis=1)
    best = cluster[int(np.argmin(dists))]
    return int(best[0]), int(best[1]), int(best[2])


def _preserve_interior_features(
    src_rgb_arr: np.ndarray,
    src_alpha_arr: np.ndarray,
    *,
    has_existing_alpha: bool,
    grid: DetectedGrid,
    out_rgb: np.ndarray,
    out_alpha: np.ndarray,
    detected_bg: tuple[int, int, int] | None,
    bg_tolerance_lab: float,
    despill: bool,
) -> tuple[np.ndarray, int]:
    """
    Feature-Preserving Sampling for strictly interior sprite cells (general, palette-agnostic):
    Rescues compact high-contrast interior micro-features (eyes, pupils, thin glasses frames,
    smiles, bright eye glints, tiny pink noses/blushes, buttons) that would otherwise be erased
    by majority voting during non-integer downsampling, while using sub-cell center-of-mass bleed
    rejection + directional ridge NMS + 2x2 solid blob guard so 1x1/1x2 details stay razor-sharp
    and outer outlines never thicken into 2px blocks!
    """
    rows, cols, _ = out_rgb.shape
    h, w, _ = src_rgb_arr.shape
    opaque = out_alpha > 128
    if not np.any(opaque):
        return out_rgb, 0

    is_ext = _exterior_silhouette_mask(opaque)
    strict_int = opaque & (~is_ext)
    if not np.any(strict_int):
        return out_rgb, 0

    out = out_rgb.copy()
    maj_luma = _rgb_luma(out_rgb)
    maj_lab = rgb_to_lab(out_rgb.astype(np.float32))
    bg_lab = rgb_to_lab(np.array(detected_bg, dtype=np.float32)) if (detected_bg is not None and not has_existing_alpha) else None
    bg_thr = max(14.0, float(bg_tolerance_lab))
    check_fringe = bool(despill and detected_bg is not None and _is_saturated_chroma_bg(detected_bg))

    # Track 1 (Dark micro-features) energy & metadata across all cells
    dark_energy = np.zeros((rows, cols), dtype=np.float32)
    dark_cand = np.zeros((rows, cols), dtype=bool)
    dark_com = np.full((rows, cols, 2), 0.5, dtype=np.float32)
    dark_rgb = np.zeros((rows, cols, 3), dtype=np.uint8)

    # Track 2 (High-contrast chromatic / bright micro-features) metadata
    acc_energy = np.zeros((rows, cols), dtype=np.float32)
    acc_cand = np.zeros((rows, cols), dtype=bool)
    acc_com = np.full((rows, cols, 2), 0.5, dtype=np.float32)
    acc_rgb = np.zeros((rows, cols, 3), dtype=np.uint8)
    acc_lab = np.zeros((rows, cols, 3), dtype=np.float32)

    # Keep dark_energy[is_ext] == 0.0 so interior eyes near curved cheek outlines aren't outranked by
    # exterior contours during ridge NMS; outer-outline bleed is explicitly rejected via COM lean toward is_ext!
    for r in range(rows):
        y0 = max(0, int(round(grid.offset_y + r * grid.cell_h)))
        y1 = min(h, max(y0 + 1, int(round(grid.offset_y + (r + 1) * grid.cell_h))))
        for c in range(cols):
            if not strict_int[r, c]:
                continue
            x0 = max(0, int(round(grid.offset_x + c * grid.cell_w)))
            x1 = min(w, max(x0 + 1, int(round(grid.offset_x + (c + 1) * grid.cell_w))))
            cell_rgb = src_rgb_arr[y0:y1, x0:x1]
            ch, cw, _ = cell_rgb.shape
            if ch == 0 or cw == 0:
                continue

            fg_2d = np.ones((ch, cw), dtype=bool)
            if has_existing_alpha:
                fg_2d &= src_alpha_arr[y0:y1, x0:x1] >= 128
            if bg_lab is not None:
                c_lab = rgb_to_lab(cell_rgb.astype(np.float32))
                fg_2d &= np.linalg.norm(c_lab - bg_lab, axis=-1) > bg_thr
            else:
                c_lab = None

            fg_count = int(fg_2d.sum())
            if fg_count == 0:
                continue

            c_luma = _rgb_luma(cell_rgb)
            m_l = float(maj_luma[r, c])

            # Already-dark interior cell (e.g. captured eye or dark hair): record its true dark energy
            if m_l <= 95.0:
                d_frac = float((fg_2d & (c_luma <= 95.0)).sum()) / float(fg_count)
                dark_energy[r, c] = max(0.55, d_frac)
            else:
                # Bright interior cell: check for compact dark high-contrast micro-feature
                dark_m = fg_2d & (c_luma <= 95.0) & ((m_l - c_luma) >= 52.0)
                if check_fringe and detected_bg is not None and np.any(dark_m):
                    dark_m &= ~_chroma_fringe_mask(cell_rgb, detected_bg, max_luma=114.0)
                d_cnt = int(dark_m.sum())
                d_ratio = float(d_cnt) / float(fg_count)
                if d_ratio >= 0.12:
                    ys, xs = np.where(dark_m)
                    cx = float(xs.mean()) / float(max(1, cw - 1)) if cw > 1 else 0.5
                    cy = float(ys.mean()) / float(max(1, ch - 1)) if ch > 1 else 0.5
                    dark_energy[r, c] = d_ratio
                    dark_cand[r, c] = True
                    dark_com[r, c] = (cx, cy)
                    dark_rgb[r, c] = _medoid_rgb(cell_rgb[dark_m])
                    continue

            # Track 2: High-contrast chromatic / bright micro-feature (e.g. eye glint, pink nose, bright accent on dark face)
            if c_lab is None:
                c_lab = rgb_to_lab(cell_rgb.astype(np.float32))
            delta_e = np.linalg.norm(c_lab - maj_lab[r, c], axis=-1)
            hi_m = fg_2d & (delta_e >= 34.0)
            if check_fringe and detected_bg is not None and np.any(hi_m):
                hi_m &= ~_chroma_fringe_mask(cell_rgb, detected_bg, max_luma=114.0)
            hi_cnt = int(hi_m.sum())
            if hi_cnt == 0 or (float(hi_cnt) / float(fg_count)) < 0.18:
                continue

            hi_px = cell_rgb[hi_m]
            binned = (hi_px >> 3).astype(np.int32)
            keys = (binned[:, 0] << 10) | (binned[:, 1] << 5) | binned[:, 2]
            uniq, counts = np.unique(keys, return_counts=True)
            top_idx = int(np.argmax(counts))
            top_key = int(uniq[top_idx])
            top_cnt = int(counts[top_idx])
            a_ratio = float(top_cnt) / float(fg_count)
            if not (0.18 <= a_ratio <= 0.55):
                continue

            cluster = hi_px[keys == top_key].astype(np.float32)
            med = np.median(cluster, axis=0)
            best = cluster[int(np.argmin(np.sum((cluster - med) ** 2, axis=1)))]
            f_rgb = (int(best[0]), int(best[1]), int(best[2]))
            f_lab = rgb_to_lab(np.array(f_rgb, dtype=np.float32))
            if float(np.linalg.norm(f_lab - maj_lab[r, c])) < 34.0:
                continue

            # Locate center-of-mass of this specific dominant cluster inside the cell
            cell_keys = ((cell_rgb[:, :, 0].astype(np.int32) >> 3) << 10) | ((cell_rgb[:, :, 1].astype(np.int32) >> 3) << 5) | (cell_rgb[:, :, 2].astype(np.int32) >> 3)
            cl_2d = hi_m & (cell_keys == top_key)
            ys, xs = np.where(cl_2d)
            if len(xs) == 0:
                continue
            cx = float(xs.mean()) / float(max(1, cw - 1)) if cw > 1 else 0.5
            cy = float(ys.mean()) / float(max(1, ch - 1)) if ch > 1 else 0.5

            # Reject region-boundary bleed: if an adjacent opaque cell ALREADY has majority color ~F,
            # especially in the direction COM leans, this is just an edge between two regions, not a micro-feature!
            is_region_bleed = False
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and opaque[nr, nc]:
                    if float(np.linalg.norm(maj_lab[nr, nc] - f_lab)) < 24.0:
                        is_region_bleed = True
                        break
            if is_region_bleed:
                continue

            acc_energy[r, c] = a_ratio
            acc_cand[r, c] = True
            acc_com[r, c] = (cx, cy)
            acc_rgb[r, c] = f_rgb
            acc_lab[r, c] = f_lab

    def _creates_solid_2x2(mask: np.ndarray, rr: int, cc: int, require_interior_peer: bool = True) -> bool:
        for r0 in (rr - 1, rr):
            for c0 in (cc - 1, cc):
                if r0 < 0 or c0 < 0 or r0 + 1 >= rows or c0 + 1 >= cols:
                    continue
                ok = True
                has_int_peer = False
                for y in (r0, r0 + 1):
                    for x in (c0, c0 + 1):
                        if y == rr and x == cc:
                            continue
                        if not mask[y, x]:
                            ok = False
                            break
                        if not is_ext[y, x]:
                            has_int_peer = True
                    if not ok:
                        break
                if ok and (not require_interior_peer or has_int_peer):
                    return True
        return False

    preserved = 0

    # --- Promote Track 1 (Dark micro-features) with COM bleed rejection + directional ridge NMS + 2x2 blob guard ---
    surviving_dark: list[tuple[float, int, int]] = []
    dy_idx, dx_idx = np.where(dark_cand)
    for r, c in zip(dy_idx.tolist(), dx_idx.tolist()):
        e = float(dark_energy[r, c])
        cx, cy = float(dark_com[r, c, 0]), float(dark_com[r, c, 1])

        # 1) Sub-cell COM bleed rejection against stronger cardinal neighbors & exterior outline
        suppressed = False
        lean_dirs: list[tuple[int, int]] = []
        if cx < 0.36:
            lean_dirs.append((0, -1))
        elif cx > 0.64:
            lean_dirs.append((0, 1))
        if cy < 0.36:
            lean_dirs.append((-1, 0))
        elif cy > 0.64:
            lean_dirs.append((1, 0))
        for dr, dc in lean_dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                ne = float(dark_energy[nr, nc])
                if is_ext[nr, nc] or ne > e + 1e-4 or (abs(ne - e) <= 1e-4 and (nr, nc) < (r, c)):
                    suppressed = True
                    break
        if suppressed:
            continue

        # Diagonal exterior corner bleed rejection
        for dr, cond_y in ((-1, cy < 0.30), (1, cy > 0.70)):
            if not cond_y:
                continue
            for dc, cond_x in ((-1, cx < 0.30), (1, cx > 0.70)):
                if not cond_x:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and is_ext[nr, nc]:
                    suppressed = True
                    break
            if suppressed:
                break
        if suppressed:
            continue

        # 2) Directional ridge NMS: cannot be strictly outranked on BOTH horizontal and vertical axes
        e_l = float(dark_energy[r, c - 1]) if c > 0 else 0.0
        e_r = float(dark_energy[r, c + 1]) if c + 1 < cols else 0.0
        e_u = float(dark_energy[r - 1, c]) if r > 0 else 0.0
        e_d = float(dark_energy[r + 1, c]) if r + 1 < rows else 0.0
        beaten_x = (e_l > e + 1e-4) or (e_r > e + 1e-4)
        beaten_y = (e_u > e + 1e-4) or (e_d > e + 1e-4)
        if beaten_x and beaten_y:
            continue

        surviving_dark.append((e, r, c))

    # Promote strongest peaks first while preventing 2x2 solid dark interior blobs!
    surviving_dark.sort(key=lambda item: (-item[0], item[1], item[2]))
    is_dark_now = opaque & ((maj_luma <= 95.0) | is_ext)
    for _e, r, c in surviving_dark:
        if _creates_solid_2x2(is_dark_now, r, c, require_interior_peer=True):
            continue
        out[r, c] = dark_rgb[r, c]
        is_dark_now[r, c] = True
        preserved += 1

    # --- Promote Track 2 (High-contrast chromatic / bright micro-features) with local peak NMS ---
    surviving_acc: list[tuple[float, int, int]] = []
    ay_idx, ax_idx = np.where(acc_cand)
    for r, c in zip(ay_idx.tolist(), ax_idx.tolist()):
        e = float(acc_energy[r, c])
        f_lab = acc_lab[r, c]
        cx, cy = float(acc_com[r, c, 0]), float(acc_com[r, c, 1])

        suppressed = False
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and acc_cand[nr, nc]:
                if float(np.linalg.norm(acc_lab[nr, nc] - f_lab)) < 24.0:
                    ne = float(acc_energy[nr, nc])
                    leaning = (dc == -1 and cx < 0.36) or (dc == 1 and cx > 0.64) or (dr == -1 and cy < 0.36) or (dr == 1 and cy > 0.64)
                    if ne > e + 1e-4 or (abs(ne - e) <= 1e-4 and (nr, nc) < (r, c)) or (leaning and ne >= e - 1e-4):
                        suppressed = True
                        break
        if suppressed:
            continue
        surviving_acc.append((e, r, c))

    surviving_acc.sort(key=lambda item: (-item[0], item[1], item[2]))
    acc_promoted = np.zeros((rows, cols), dtype=bool)
    for _e, r, c in surviving_acc:
        if _creates_solid_2x2(acc_promoted, r, c, require_interior_peer=False):
            continue
        out[r, c] = acc_rgb[r, c]
        acc_promoted[r, c] = True
        preserved += 1

    return out, preserved


def _bright_run_len(bright_mask: np.ndarray, r: int, c: int, dr: int, dc: int, cap: int = 3) -> int:
    """Measure contiguous bright pixel cross-section thickness along axis (dr, dc) through (r, c)."""
    rows, cols = bright_mask.shape
    if not bright_mask[r, c]:
        return 0
    total = 1
    for sign in (-1, 1):
        rr, cc = r + sign * dr, c + sign * dc
        while 0 <= rr < rows and 0 <= cc < cols and bright_mask[rr, cc]:
            total += 1
            if total >= cap:
                return cap
            rr += sign * dr
            cc += sign * dc
    return total


def _is_thin_structure_pixel(r: int, c: int, opaque_mask: np.ndarray, bright_mask: np.ndarray) -> bool:
    """
    Detect whether an exposed bright exterior pixel belongs to a thin <=2px structure (legs, feet,
    arms, hands, ears, paws, thin ropes) so `reinforce` never eats narrow limbs into dark blocks!
    """
    rows, cols = opaque_mask.shape
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        is_exposed = (nr < 0 or nr >= rows or nc < 0 or nc >= cols) or (not opaque_mask[nr, nc])
        if not is_exposed:
            continue
        # 1) Cross-section along the exposed normal axis <= 2px (e.g., 2px-wide vertical leg exposed on left/right)
        if _bright_run_len(bright_mask, r, c, abs(dr), abs(dc), cap=3) <= 2:
            return True
        # 2) Tip of a thin <=2px limb (inward neighbor has narrow perpendicular bright cross-section <= 2px)
        ir, ic = r - dr, c - dc
        if 0 <= ir < rows and 0 <= ic < cols and bright_mask[ir, ic]:
            if _bright_run_len(bright_mask, ir, ic, abs(dc), abs(dr), cap=3) <= 2:
                return True
    return False
def _select_dark_medoid(pixels: np.ndarray, *, outline_max_luma: float) -> tuple[int, int, int]:
    """Pick the darkness-weighted dominant observed dark RGB without introducing interpolated colors."""
    binned = (pixels >> 3).astype(np.int32)
    keys = (binned[:, 0] << 10) | (binned[:, 1] << 5) | binned[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)

    best_score = -1.0
    best_key = int(uniq[0])
    denom = max(float(outline_max_luma), 1.0)
    for k, cnt in zip(uniq.tolist(), counts.tolist()):
        cluster = pixels[keys == k].astype(np.float32)
        mean_luma = float(_rgb_luma(cluster).mean())
        darkness_weight = 1.0 + 0.8 * max(0.0, (denom - mean_luma) / denom)
        score = float(cnt) * darkness_weight
        if score > best_score:
            best_score = score
            best_key = k

    cluster = pixels[keys == best_key].astype(np.float32)
    med = np.median(cluster, axis=0)
    dists = np.sum((cluster - med) ** 2, axis=1)
    chosen = cluster[int(np.argmin(dists))]
    return int(chosen[0]), int(chosen[1]), int(chosen[2])


def _infer_outline_rgb(
    rgb_grid: np.ndarray,
    alpha_grid: np.ndarray,
    is_ext: np.ndarray,
    *,
    outline_max_luma: float,
    bg_rgb: tuple[int, int, int] | None = None,
    despill: bool = True,
    lock_palette: Sequence[str] | None = None,
) -> tuple[int, int, int]:
    """
    Dynamically infer the sprite's own darkest exterior contour color from existing dark exterior
    silhouette pixels, falling back cleanly to darkest interior/palette color or neutral #2b211e.
    """
    luma = _rgb_luma(rgb_grid)
    fringe = (
        _chroma_fringe_mask(rgb_grid, bg_rgb, max_luma=max(outline_max_luma + 28.0, 114.0))
        if (despill and bg_rgb is not None)
        else np.zeros(alpha_grid.shape, dtype=bool)
    )

    # 1) Primary: clean dark exterior silhouette pixels (preserves black, navy, warm brown, plum, etc.)
    dark_ext = is_ext & (luma <= outline_max_luma) & (~fringe)
    if np.any(dark_ext):
        return _select_dark_medoid(rgb_grid[dark_ext], outline_max_luma=outline_max_luma)

    # 2) Fallback A: any clean dark opaque pixels inside the sprite
    dark_any = (alpha_grid > 128) & (luma <= outline_max_luma) & (~fringe)
    if np.any(dark_any):
        return _select_dark_medoid(rgb_grid[dark_any], outline_max_luma=outline_max_luma)

    # 3) Fallback B: darkest color in an explicitly locked palette (never breaks --palette!)
    if lock_palette:
        pal_rgbs = np.array([_hex_to_rgb(h) for h in lock_palette], dtype=np.uint8)
        pal_lumas = _rgb_luma(pal_rgbs)
        darkest = pal_rgbs[int(np.argmin(pal_lumas))]
        return int(darkest[0]), int(darkest[1]), int(darkest[2])

    # 4) Fallback C: darkest sprite pixel if reasonably dark, else neutral dark contour #2b211e
    opaque = alpha_grid > 128
    if np.any(opaque):
        op_px = rgb_grid[opaque]
        op_luma = _rgb_luma(op_px)
        idx = int(np.argmin(op_luma))
        if float(op_luma[idx]) <= 110.0:
            p = op_px[idx]
            return int(p[0]), int(p[1]), int(p[2])

    return (0x2B, 0x21, 0x1E)


def heal_sprite_outline(
    rgb_grid: np.ndarray,
    alpha_grid: np.ndarray,
    *,
    mode: str = "reinforce",
    outline_color: str = "auto",
    outline_max_luma: float = 86.0,
    bg_rgb: tuple[int, int, int] | None = None,
    despill: bool = True,
    clean_orphans: bool = True,
    lock_palette: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, OutlineHealStats]:
    """
    General, palette-agnostic post-sampling outline integrity & edge cleanup pass for transparent sprites:
    - Step A: Remove isolated 1px floating orphan crumbs.
    - Step B: Repair broken 1px exterior contours (`reinforce` in-place OR `wrap` outward without shrinking thin shapes).
    - Step C: Neutralize residual chroma-key fringe tint along dark exterior edges (for any active chroma bg).
    - Guarantee strict binary alpha (0 or 255).
    """
    norm_mode = (mode or "off").strip().lower()
    if norm_mode not in ("off", "reinforce", "wrap"):
        raise ValueError(f"Invalid heal_outline mode {mode!r}. Choose from: off, reinforce, wrap")

    if norm_mode == "off" or not np.any(alpha_grid > 128) or not np.any(alpha_grid <= 128):
        return rgb_grid, alpha_grid, OutlineHealStats(mode=norm_mode)

    rgb_work = rgb_grid.copy()
    alpha_work = np.where(alpha_grid > 128, 255, 0).astype(np.uint8)
    a = alpha_work > 128

    # Step A: Remove isolated 1px floating orphan crumbs
    orphans_removed = 0
    if clean_orphans:
        pad = np.pad(a, 1, mode="constant", constant_values=False)
        n4 = (
            pad[:-2, 1:-1].astype(np.int32)
            + pad[2:, 1:-1].astype(np.int32)
            + pad[1:-1, :-2].astype(np.int32)
            + pad[1:-1, 2:].astype(np.int32)
        )
        if norm_mode == "wrap":
            # In wrap mode, keep 1px diagonal lines intact (only remove completely isolated n8 == 0 crumbs)
            n8 = (
                n4
                + pad[:-2, :-2].astype(np.int32)
                + pad[:-2, 2:].astype(np.int32)
                + pad[2:, :-2].astype(np.int32)
                + pad[2:, 2:].astype(np.int32)
            )
            orphans = a & (n8 == 0)
        else:
            orphans = a & (n4 == 0)
        orphans_removed = int(orphans.sum())
        if orphans_removed > 0:
            alpha_work[orphans] = 0
            rgb_work[orphans] = 0
            a = alpha_work > 128

    if not np.any(a):
        return rgb_work, alpha_work, OutlineHealStats(mode=norm_mode, orphans_removed=orphans_removed)

    is_ext = _exterior_silhouette_mask(a)

    # Resolve outline color dynamically or from explicit #RRGGBB
    oc_norm = (outline_color or "auto").strip()
    if oc_norm.lower() == "auto":
        outline_rgb = _infer_outline_rgb(
            rgb_work,
            alpha_work,
            is_ext,
            outline_max_luma=outline_max_luma,
            bg_rgb=bg_rgb,
            despill=despill,
            lock_palette=lock_palette,
        )
    else:
        outline_rgb = _hex_to_rgb(oc_norm)

    outline_hex = _rgb_to_hex(outline_rgb)
    luma = _rgb_luma(rgb_work)
    bright_ext = is_ext & (luma > outline_max_luma)

    # Step B: Heal broken 1px exterior contours
    pixels_healed = 0
    pad_added = 0
    if norm_mode == "wrap":
        if np.any(bright_ext):
            touches_edge = bool(
                np.any(bright_ext[0, :])
                or np.any(bright_ext[-1, :])
                or np.any(bright_ext[:, 0])
                or np.any(bright_ext[:, -1])
            )
            if touches_edge:
                rgb_work = np.pad(rgb_work, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0)
                alpha_work = np.pad(alpha_work, ((1, 1), (1, 1)), mode="constant", constant_values=0)
                bright_ext = np.pad(bright_ext, ((1, 1), (1, 1)), mode="constant", constant_values=False)
                a = alpha_work > 128
                pad_added = 1

            be_pad = np.pad(bright_ext, 1, mode="constant", constant_values=False)
            be_dil = (
                be_pad[:-2, 1:-1]
                | be_pad[2:, 1:-1]
                | be_pad[1:-1, :-2]
                | be_pad[1:-1, 2:]
            )
            add_mask = (~a) & be_dil
            pixels_healed = int(add_mask.sum())
            if pixels_healed > 0:
                rgb_work[add_mask] = outline_rgb
                alpha_work[add_mask] = 255
    else:
        # "reinforce": heal thick-body outline gaps in-place, while protecting thin <=2px structures
        # (legs, feet, arms, hands, ears, paws) from being eaten solid dark — wrapping them outward 1px when room exists!
        bright_mask = a & (luma > outline_max_luma)
        thick_mask = np.zeros_like(bright_ext)
        thin_mask = np.zeros_like(bright_ext)
        by, bx = np.where(bright_ext)
        for r, c in zip(by.tolist(), bx.tolist()):
            if _is_thin_structure_pixel(r, c, a, bright_mask):
                thin_mask[r, c] = True
            else:
                thick_mask[r, c] = True

        in_place_healed = int(thick_mask.sum())
        if in_place_healed > 0:
            rgb_work[thick_mask] = outline_rgb

        # Locally wrap 1px outward around protected thin structures into existing in-bounds transparent 4-neighbors,
        # while NEVER bridging narrow 1-2px transparent gaps between separate limbs (e.g., legs) into thick dark blocks!
        outward_healed = 0
        if np.any(thin_mask):
            tm_pad = np.pad(thin_mask, 1, mode="constant", constant_values=False)
            tm_dil = (
                tm_pad[:-2, 1:-1]
                | tm_pad[2:, 1:-1]
                | tm_pad[1:-1, :-2]
                | tm_pad[1:-1, 2:]
            )
            add_mask = (~a) & tm_dil
            if np.any(add_mask):
                h_cur, w_cur = a.shape
                dark_orig = a & (luma <= outline_max_luma)
                # Pass 1: Keep 1px transparent slits open whenever an adjacent opposite limb already has a dark edge
                ay, ax = np.where(add_mask)
                for r, c in zip(ay.tolist(), ax.tolist()):
                    if (
                        0 < c < w_cur - 1
                        and a[r, c - 1]
                        and a[r, c + 1]
                        and (dark_orig[r, c - 1] or dark_orig[r, c + 1])
                    ):
                        add_mask[r, c] = False
                        continue
                    if (
                        0 < r < h_cur - 1
                        and a[r - 1, c]
                        and a[r + 1, c]
                        and (dark_orig[r - 1, c] or dark_orig[r + 1, c])
                    ):
                        add_mask[r, c] = False
                        continue
                # Pass 2: Prevent 2px solid dark bridges gluing two separate limbs across a 2px transparent gap
                if np.any(add_mask):
                    bridge_drop = np.zeros_like(add_mask)
                    ay2, ax2 = np.where(add_mask)
                    for r, c in zip(ay2.tolist(), ax2.tolist()):
                        if c + 1 < w_cur and add_mask[r, c + 1]:
                            if c > 0 and a[r, c - 1] and (c + 2 < w_cur and a[r, c + 2]):
                                bridge_drop[r, c] = True
                                bridge_drop[r, c + 1] = True
                        if r + 1 < h_cur and add_mask[r + 1, c]:
                            if r > 0 and a[r - 1, c] and (r + 2 < h_cur and a[r + 2, c]):
                                bridge_drop[r, c] = True
                                bridge_drop[r + 1, c] = True
                    add_mask &= ~bridge_drop

            outward_healed = int(add_mask.sum())
            if outward_healed > 0:
                rgb_work[add_mask] = outline_rgb
                alpha_work[add_mask] = 255
                a = alpha_work > 128

        pixels_healed = in_place_healed + outward_healed

    # Step C: Neutralize residual chroma-key fringe tint along dark exterior edges
    fringe_fixed = 0
    if despill and bg_rgb is not None and _is_saturated_chroma_bg(bg_rgb):
        a2 = alpha_work > 128
        is_ext2 = _exterior_silhouette_mask(a2)
        outline_sample = np.array([[outline_rgb]], dtype=np.uint8)
        outline_is_chroma_like = bool(
            _chroma_fringe_mask(
                outline_sample,
                bg_rgb,
                max_luma=max(outline_max_luma + 28.0, 114.0),
            )[0, 0]
        )
        if not outline_is_chroma_like:
            fringe_mask = is_ext2 & _chroma_fringe_mask(
                rgb_work,
                bg_rgb,
                max_luma=max(outline_max_luma + 28.0, 114.0),
            )
            fringe_fixed = int(fringe_mask.sum())
            if fringe_fixed > 0:
                rgb_work[fringe_mask] = outline_rgb

    # Guarantee strict binary alpha (0 or 255)
    alpha_work = np.where(alpha_work > 128, 255, 0).astype(np.uint8)
    rgb_work[alpha_work == 0] = 0

    return (
        rgb_work,
        alpha_work,
        OutlineHealStats(
            mode=norm_mode,
            outline_hex=outline_hex,
            orphans_removed=orphans_removed,
            pixels_healed=pixels_healed,
            fringe_fixed=fringe_fixed,
            pad_added=pad_added,
        ),
    )


def _trim_source_margins(
    src_rgb_arr: np.ndarray,
    *,
    tolerance_lab: float,
    explicit_bg_rgb: tuple[int, int, int] | None = None,
    pad_px: int | None = None,
) -> tuple[int, int, int, int]:
    """
    Detect tight foreground bounding box (x0, y0, x1, y1) on high-res source before grid sampling.
    Uses coarse scan + exact 1px-accurate refinement so symmetrical sprites never get asymmetric crop drift!
    """
    h, w, _ = src_rgb_arr.shape
    if h < 8 or w < 8:
        return (0, 0, w, h)
    bg_rgb = np.array(explicit_bg_rgb if explicit_bg_rgb is not None else _infer_corner_bg_rgb(src_rgb_arr), dtype=np.float32)
    bg_lab = rgb_to_lab(bg_rgb)
    thr = max(12.0, tolerance_lab)
    step = max(1, min(h, w) // 256)
    coarse = src_rgb_arr[::step, ::step]
    dists = np.linalg.norm(rgb_to_lab(coarse) - bg_lab, axis=-1)
    fg = dists > thr
    if not np.any(fg):
        return (0, 0, w, h)
    ys, xs = np.where(fg)
    margin = max(2, step * 2)
    wx0 = max(0, int(xs.min()) * step - margin)
    wy0 = max(0, int(ys.min()) * step - margin)
    wx1 = min(w, (int(xs.max()) + 1) * step + margin)
    wy1 = min(h, (int(ys.max()) + 1) * step + margin)

    # Exact 1px refinement on the tight window so left/right & top/bottom bounds have zero stride drift!
    win = src_rgb_arr[wy0:wy1, wx0:wx1]
    win_fg = np.linalg.norm(rgb_to_lab(win) - bg_lab, axis=-1) > thr
    if np.any(win_fg):
        fys, fxs = np.where(win_fg)
        ex0 = wx0 + int(fxs.min())
        ey0 = wy0 + int(fys.min())
        ex1 = wx0 + int(fxs.max()) + 1
        ey1 = wy0 + int(fys.max()) + 1
    else:
        ex0, ey0, ex1, ey1 = wx0, wy0, wx1, wy1

    pad = max(0, int(pad_px)) if pad_px is not None else margin
    x0 = max(0, ex0 - pad)
    y0 = max(0, ey0 - pad)
    x1 = min(w, ex1 + pad)
    y1 = min(h, ey1 + pad)
    return (x0, y0, x1, y1)


def _center_crop_aspect(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Center-crop a full-bleed source image to match target aspect ratio without stretching."""
    w, h = img.size
    target_ratio = target_w / float(max(1, target_h))
    src_ratio = w / float(max(1, h))
    if abs(src_ratio - target_ratio) < 1e-3:
        return img
    if src_ratio > target_ratio:
        new_w = max(1, int(round(h * target_ratio)))
        x0 = (w - new_w) // 2
        return img.crop((x0, 0, x0 + new_w, h))
    new_h = max(1, int(round(w / target_ratio)))
    y0 = (h - new_h) // 2
    return img.crop((0, y0, w, y0 + new_h))


def _place_on_canvas(sprite: Image.Image, canvas_w: int, canvas_h: int, *, anchor: str, pad: int) -> Image.Image:
    """Place a square-pixel sprite onto an exact (canvas_w, canvas_h) transparent RGBA canvas using `anchor`."""
    sw, sh = sprite.size
    if sw > canvas_w or sh > canvas_h:
        crop_w = min(sw, canvas_w)
        crop_h = min(sh, canvas_h)
        cx0 = (sw - crop_w) // 2
        cy0 = (sh - crop_h) // 2
        sprite = sprite.crop((cx0, cy0, cx0 + crop_w, cy0 + crop_h))
        sw, sh = sprite.size
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    anc = (anchor or "center").strip().lower()

    if "left" in anc:
        dx = min(pad, max(0, canvas_w - sw))
    elif "right" in anc:
        dx = max(0, canvas_w - sw - pad)
    else:
        dx = (canvas_w - sw) // 2

    if "top" in anc:
        dy = min(pad, max(0, canvas_h - sh))
    elif "bottom" in anc:
        dy = max(0, canvas_h - sh - pad)
    else:
        dy = (canvas_h - sh) // 2

    canvas.alpha_composite(sprite, (dx, dy))
    return canvas


def _detect_mixel_warning(
    src_rgba: Image.Image,
    target_cols: int,
    target_rows: int,
    *,
    min_cell: float,
    max_cell: float,
) -> str | None:
    """
    Warn when an explicit target grid (`--fit` / `-W` / `-H`) applies a non-integer fractional
    resampling ratio (e.g. 0.72x or 1.27x) to a source image that already has a high-confidence
    native pixel-art grid, which inherently causes mixels (warped eyes / asymmetric limb widths).
    """
    bw, bh = src_rgba.size
    if min(bw, bh) < 24 or target_cols < 4 or target_rows < 4:
        return None
    native = detect_pixel_grid(src_rgba, min_cell=min_cell, max_cell=max_cell)
    if native.confidence < 0.70 or native.cell_w < min_cell or native.cell_h < min_cell:
        return None

    nw = max(1, int(round(bw / native.cell_w)))
    nh = max(1, int(round(bh / native.cell_h)))
    if nw < 6 or nh < 6:
        return None

    sx = float(target_cols) / float(nw)
    sy = float(target_rows) / float(nh)
    scale = 0.5 * (sx + sy)

    def _is_clean_ratio(s: float) -> bool:
        return (
            abs(s - 1.0) <= 0.06
            or abs(s - 0.5) <= 0.05
            or s <= 0.45
            or (s >= 1.88 and abs(s - round(s)) <= 0.08)
        )

    if _is_clean_ratio(sx) and _is_clean_ratio(sy):
        return None

    return (
        f"Fractional resample ({scale:.2f}x) from native {nw}x{nh} to {target_cols}x{target_rows} "
        f"may distort 1px eyes/limbs (mixels); prefer native 1:1 grid (omit --fit) or generate source at target resolution."
    )


def convert_to_true_pixel_art(
    source: Image.Image,
    config: ConversionConfig | None = None,
) -> ConversionResult:
    """
    Convert any image (AI pixel art, lineless art, seamless tiles, landscapes, or photos)
    into a razor-sharp 1px=1px True Pixel Art RGBA PNG.
    """
    cfg = config or ConversionConfig()
    src_rgba = source.convert("RGBA")
    src_rgb_arr = np.asarray(src_rgba.convert("RGB"), dtype=np.uint8)
    src_alpha_arr = np.asarray(src_rgba.getchannel("A"), dtype=np.uint8)
    has_existing_alpha = bool(np.any(src_alpha_arr < 250))

    fit_canvas = cfg.fit_canvas
    target_cols = cfg.target_cols
    target_rows = cfg.target_rows

    fit_tight_cropped = False
    # Handle exact `--fit WxH` mode cleanly BEFORE sampling
    if fit_canvas is not None:
        cw, ch = int(fit_canvas[0]), int(fit_canvas[1])
        if cfg.remove_background and not has_existing_alpha:
            box = _trim_source_margins(
                src_rgb_arr,
                tolerance_lab=cfg.bg_tolerance_lab,
                explicit_bg_rgb=cfg.bg_color_rgb,
                pad_px=0,
            )
            src_rgba = src_rgba.crop(box)
            src_rgb_arr = np.asarray(src_rgba.convert("RGB"), dtype=np.uint8)
            src_alpha_arr = np.asarray(src_rgba.getchannel("A"), dtype=np.uint8)
            fit_tight_cropped = True
            pad = cfg.content_padding if min(cw, ch) >= 2 * cfg.content_padding + 6 else 0
            wrap_reserve = 1 if (cfg.heal_outline == "wrap" and min(cw, ch) >= 2 * (pad + 1) + 4) else 0
            avail_w = max(1, cw - 2 * (pad + wrap_reserve))
            avail_h = max(1, ch - 2 * (pad + wrap_reserve))
            bw, bh = src_rgba.size
            scale = min(avail_w / float(max(1, bw)), avail_h / float(max(1, bh)))
            target_cols = max(1, min(avail_w, int(round(bw * scale))))
            target_rows = max(1, min(avail_h, int(round(bh * scale))))
        elif cfg.remove_background and has_existing_alpha:
            ys, xs = np.where(src_alpha_arr >= 128)
            if len(xs) > 0:
                src_rgba = src_rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
                src_rgb_arr = np.asarray(src_rgba.convert("RGB"), dtype=np.uint8)
                src_alpha_arr = np.asarray(src_rgba.getchannel("A"), dtype=np.uint8)
                fit_tight_cropped = True
            pad = cfg.content_padding if min(cw, ch) >= 2 * cfg.content_padding + 6 else 0
            wrap_reserve = 1 if (cfg.heal_outline == "wrap" and min(cw, ch) >= 2 * (pad + 1) + 4) else 0
            avail_w = max(1, cw - 2 * (pad + wrap_reserve))
            avail_h = max(1, ch - 2 * (pad + wrap_reserve))
            bw, bh = src_rgba.size
            scale = min(avail_w / float(max(1, bw)), avail_h / float(max(1, bh)))
            target_cols = max(1, min(avail_w, int(round(bw * scale))))
            target_rows = max(1, min(avail_h, int(round(bh * scale))))
        else:
            # Full-bleed (tile / scene / photo): center-crop to exact target aspect ratio so pixels stay 100% square!
            src_rgba = _center_crop_aspect(src_rgba, cw, ch)
            src_rgb_arr = np.asarray(src_rgba.convert("RGB"), dtype=np.uint8)
            src_alpha_arr = np.asarray(src_rgba.getchannel("A"), dtype=np.uint8)
            target_cols, target_rows = cw, ch
    elif cfg.auto_trim_source and not has_existing_alpha:
        box = _trim_source_margins(
            src_rgb_arr,
            tolerance_lab=cfg.bg_tolerance_lab,
            explicit_bg_rgb=cfg.bg_color_rgb,
        )
        src_rgba = src_rgba.crop(box)
        src_rgb_arr = np.asarray(src_rgba.convert("RGB"), dtype=np.uint8)
        src_alpha_arr = np.asarray(src_rgba.getchannel("A"), dtype=np.uint8)

    h, w, _ = src_rgb_arr.shape

    # Single-side proportional sizing support (-W alone or -H alone never silently ignored!)
    if target_cols and not target_rows:
        target_rows = max(1, int(round(target_cols * h / float(max(1, w)))))
    elif target_rows and not target_cols:
        target_cols = max(1, int(round(target_rows * w / float(max(1, h)))))

    mixel_warning: str | None = None
    if target_cols and target_rows:
        if (cfg.preset or "sprite").strip().lower() != "photo":
            mixel_warning = _detect_mixel_warning(
                src_rgba,
                int(target_cols),
                int(target_rows),
                min_cell=cfg.min_cell,
                max_cell=cfg.max_cell,
            )
        if fit_tight_cropped:
            # Symmetric center-aligned grid mapping on exact tight bbox prevents asymmetric left/right foot clipping!
            grid = DetectedGrid(
                cell_w=w / float(target_cols),
                cell_h=h / float(target_rows),
                offset_x=0.0,
                offset_y=0.0,
                cols=int(target_cols),
                rows=int(target_rows),
                confidence=1.0,
            )
        else:
            grid = optimize_grid_phase(
                src_rgba,
                target_cols=target_cols,
                target_rows=target_rows,
            )
    else:
        grid = detect_pixel_grid(src_rgba, min_cell=cfg.min_cell, max_cell=cfg.max_cell)

    out_rgb = np.zeros((grid.rows, grid.cols, 3), dtype=np.uint8)
    out_alpha = np.full((grid.rows, grid.cols), 255, dtype=np.uint8)

    # Separate 1px exterior contour preservation from interior micro-feature preservation when preserve_features=True!
    separate_outline_and_features = bool(cfg.preserve_features and cfg.remove_background)
    stage1_outline_boost = bool(cfg.outline_boost and not separate_outline_and_features)

    for r in range(grid.rows):
        y0 = max(0, int(round(grid.offset_y + r * grid.cell_h)))
        y1 = min(h, max(y0 + 1, int(round(grid.offset_y + (r + 1) * grid.cell_h))))
        for c in range(grid.cols):
            x0 = max(0, int(round(grid.offset_x + c * grid.cell_w)))
            x1 = min(w, max(x0 + 1, int(round(grid.offset_x + (c + 1) * grid.cell_w))))
            cell_a = None
            if has_existing_alpha:
                cell_a = src_alpha_arr[y0:y1, x0:x1]
                if float((cell_a >= 128).mean()) < 0.45:
                    out_alpha[r, c] = 0
                    continue
            out_rgb[r, c] = _sample_cell_color(
                src_rgb_arr[y0:y1, x0:x1],
                core_fraction=cfg.core_fraction,
                outline_boost=stage1_outline_boost,
                outline_dark_luma=cfg.outline_dark_luma,
                outline_ratio_threshold=cfg.outline_ratio_threshold,
                cell_alpha=cell_a,
            )

    detected_bg: tuple[int, int, int] | None = cfg.bg_color_rgb
    despilled_count = 0
    preserved_features_count = 0
    if cfg.remove_background and not has_existing_alpha:
        out_alpha, detected_bg = _flood_fill_remove_background(
            out_rgb,
            tolerance_lab=cfg.bg_tolerance_lab,
            explicit_bg_rgb=cfg.bg_color_rgb,
        )
        # Global enclosed-hole chroma cutout whenever chroma_key_global=True and bg is explicit OR saturated chroma!
        if cfg.chroma_key_global and detected_bg is not None and (
            cfg.bg_color_rgb is not None or _is_saturated_chroma_bg(detected_bg)
        ):
            key_lab = rgb_to_lab(np.array(detected_bg, dtype=np.float32))
            dists_key = np.linalg.norm(rgb_to_lab(out_rgb) - key_lab, axis=-1)
            out_alpha = np.where(dists_key <= cfg.bg_tolerance_lab, 0, out_alpha).astype(np.uint8)

    if separate_outline_and_features and np.any(out_alpha > 128):
        opaque_now = out_alpha > 128
        # Stage 1b: Apply outline_boost strictly on the 1px exterior silhouette ring (never thickens ring-2;
        # skipped on bright exterior pixels in `wrap` mode so thin 1px ropes/fences never shrink inward!)
        if cfg.outline_boost and np.any(out_alpha == 0):
            is_ext_s1 = _exterior_silhouette_mask(opaque_now)
            ext_bg_lab = rgb_to_lab(np.array(detected_bg, dtype=np.float32)) if (detected_bg is not None and not has_existing_alpha) else None
            bright_s1 = opaque_now & (_rgb_luma(out_rgb) > cfg.outline_max_luma) if cfg.heal_outline == "wrap" else None
            ey, ex = np.where(is_ext_s1)
            for r, c in zip(ey.tolist(), ex.tolist()):
                if bright_s1 is not None and bright_s1[r, c]:
                    continue
                y0 = max(0, int(round(grid.offset_y + r * grid.cell_h)))
                y1 = min(h, max(y0 + 1, int(round(grid.offset_y + (r + 1) * grid.cell_h))))
                x0 = max(0, int(round(grid.offset_x + c * grid.cell_w)))
                x1 = min(w, max(x0 + 1, int(round(grid.offset_x + (c + 1) * grid.cell_w))))
                cell_a = src_alpha_arr[y0:y1, x0:x1] if has_existing_alpha else None
                out_rgb[r, c] = _sample_cell_color(
                    src_rgb_arr[y0:y1, x0:x1],
                    core_fraction=cfg.core_fraction,
                    outline_boost=True,
                    outline_dark_luma=cfg.outline_dark_luma,
                    outline_ratio_threshold=cfg.outline_ratio_threshold,
                    cell_alpha=cell_a,
                    exclude_bg_lab=ext_bg_lab,
                    bg_tolerance_lab=cfg.bg_tolerance_lab,
                )

        # Stage 1c: Rescue strictly interior compact high-contrast micro-features (eyes, glasses, smiles, sparkles)
        out_rgb, preserved_features_count = _preserve_interior_features(
            src_rgb_arr,
            src_alpha_arr,
            has_existing_alpha=has_existing_alpha,
            grid=grid,
            out_rgb=out_rgb,
            out_alpha=out_alpha,
            detected_bg=detected_bg,
            bg_tolerance_lab=cfg.bg_tolerance_lab,
            despill=cfg.despill,
        )

    if cfg.remove_background and not has_existing_alpha and cfg.despill and detected_bg is not None:
        out_rgb, despilled_count = _despill_chroma_fringe(out_rgb, out_alpha, detected_bg)

    if cfg.clean_orphans and cfg.remove_background:
        out_rgb, out_alpha = _clean_orphan_pixels(out_rgb, out_alpha)

    out_rgb = _quantize_opaque_lab(
        out_rgb,
        out_alpha,
        max_colors=cfg.max_colors,
        lock_palette=cfg.lock_palette,
        dither=cfg.dither,
    )

    heal_stats = OutlineHealStats(mode=str(cfg.heal_outline or "off"))
    if cfg.remove_background and cfg.heal_outline != "off" and np.any(out_alpha == 0) and np.any(out_alpha > 0):
        out_rgb, out_alpha, heal_stats = heal_sprite_outline(
            out_rgb,
            out_alpha,
            mode=str(cfg.heal_outline),
            outline_color=cfg.outline_color,
            outline_max_luma=cfg.outline_max_luma,
            bg_rgb=detected_bg,
            despill=cfg.despill,
            clean_orphans=cfg.clean_orphans,
            lock_palette=cfg.lock_palette,
        )

    rgba = np.dstack([out_rgb, out_alpha])
    rgba[out_alpha == 0] = (0, 0, 0, 0)

    ref_crop = src_rgba
    if fit_canvas is not None and cfg.remove_background:
        cw, ch = int(fit_canvas[0]), int(fit_canvas[1])
        # Trim any leftover empty rows/cols before placing cleanly onto exact (cw, ch) canvas
        if np.any(out_alpha > 0):
            ys, xs = np.where(out_alpha > 0)
            r0, r1 = int(ys.min()), int(ys.max()) + 1
            c0, c1 = int(xs.min()), int(xs.max()) + 1
            trimmed_sprite = Image.fromarray(rgba[r0:r1, c0:c1], mode="RGBA")
        else:
            trimmed_sprite = Image.fromarray(rgba, mode="RGBA")
        pad = cfg.content_padding if min(cw, ch) >= 2 * cfg.content_padding + 6 else 0
        final_img = _place_on_canvas(trimmed_sprite, cw, ch, anchor=cfg.anchor, pad=pad)
    else:
        if cfg.crop_to_content and cfg.remove_background and np.any(out_alpha > 0):
            ys, xs = np.where(out_alpha > 0)
            pad = max(0, int(cfg.content_padding))
            cur_rows, cur_cols = out_alpha.shape
            r0 = max(0, int(ys.min()) - pad)
            r1 = min(cur_rows, int(ys.max()) + 1 + pad)
            c0 = max(0, int(xs.min()) - pad)
            c1 = min(cur_cols, int(xs.max()) + 1 + pad)
            rgba = rgba[r0:r1, c0:c1]
            off = heal_stats.pad_added
            rx0 = max(0, int(round(grid.offset_x + (c0 - off) * grid.cell_w)))
            ry0 = max(0, int(round(grid.offset_y + (r0 - off) * grid.cell_h)))
            rx1 = min(w, max(rx0 + 1, int(round(grid.offset_x + (c1 - off) * grid.cell_w))))
            ry1 = min(h, max(ry0 + 1, int(round(grid.offset_y + (r1 - off) * grid.cell_h))))
            ref_crop = src_rgba.crop((rx0, ry0, rx1, ry1))
        final_img = Image.fromarray(rgba, mode="RGBA")

    final_arr = np.asarray(final_img)
    opaque_px = final_arr[final_arr[:, :, 3] > 0][:, :3]
    uniq = np.unique(opaque_px, axis=0) if len(opaque_px) else np.empty((0, 3), dtype=np.uint8)
    palette_hex = sorted(_rgb_to_hex((int(p[0]), int(p[1]), int(p[2]))) for p in uniq)

    return ConversionResult(
        image=final_img,
        grid=grid,
        palette_hex=palette_hex,
        opaque_pixels=int(len(opaque_px)),
        reference_crop=ref_crop,
        despilled_pixels=despilled_count + heal_stats.fringe_fixed,
        preserved_feature_pixels=preserved_features_count,
        healed_outline_pixels=heal_stats.pixels_healed,
        healed_fringe_pixels=heal_stats.fringe_fixed,
        detected_outline_hex=heal_stats.outline_hex,
        mixel_warning=mixel_warning,
    )
