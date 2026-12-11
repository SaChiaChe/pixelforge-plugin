"""First-principles Excess-Edge-Capture pseudo-pixel grid detector (zero harmonic hacks, 16x16 to 256x256)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DetectedGrid:
    """Detected (or target-optimized) pixel cell size and starting phase offset."""

    cell_w: float
    cell_h: float
    offset_x: float
    offset_y: float
    cols: int
    rows: int
    confidence: float


def _edge_profile_1d(gray: np.ndarray, axis: int) -> np.ndarray:
    """Compute 1D absolute difference energy perpendicular to `axis` (axis=1 -> x boundaries)."""
    if axis == 1:
        diff = np.abs(np.diff(gray, axis=1))
        return diff.mean(axis=0)
    diff = np.abs(np.diff(gray, axis=0))
    return diff.mean(axis=1)


def _sharpen_edge_peaks(profile: np.ndarray) -> np.ndarray:
    """
    Keep sharp local edge energy while suppressing flat baseline noise so JPEG-blurred
    transitions peak cleanly at the exact 1px boundary between pixel blocks.
    """
    p = np.maximum(0.0, profile.astype(np.float32))
    if len(p) < 5:
        return p
    # Subtract local baseline floor (25th percentile) and emphasize sharp peaks mildly
    floor = float(np.percentile(p, 25))
    cleaned = np.maximum(0.0, p - floor)
    # Mild local-peak weighting: boost pixels higher than their immediate left/right neighbors
    left = np.concatenate([[0.0], cleaned[:-1]])
    right = np.concatenate([cleaned[1:], [0.0]])
    is_peak = (cleaned >= left) & (cleaned >= right)
    # Keep peaks full strength, dampen blurred shoulders slightly so 1px comb locks tightly
    return np.where(is_peak, cleaned, cleaned * 0.35)


def _excess_capture_1d(energy: np.ndarray, total_energy: float, p: float) -> tuple[float, float]:
    """
    First-principles Excess Edge Capture score for period `p`:
        ExcessCapture(p, off) = (Sum of edge energy on grid lines / Total edge energy) - (len(grid) / N)

    Why this works universally WITHOUT fragile magic thresholds:
    - Too small (p/2): pays 2x coverage penalty without capturing extra edges -> LOSES to true p.
    - Too large (2p, 3p, or macro window spacing): misses >=50% of real pixel edges -> LOSES to true p.
    - True fundamental pixel size p: uniquely maximizes captured edge fraction minus grid density!
    """
    n = len(energy)
    if total_energy <= 1e-8 or n < 8:
        return 0.0, 0.0

    # For larger cells (p >= 10), allow tiny +/-0.5px drift tolerance using a 3-tap kernel (effective width ~1.6)
    use_wide = p >= 10.0
    n_phases = max(8, min(40, int(round(p * 3))))
    phases = np.linspace(0.0, p, n_phases, endpoint=False)

    best_s = -1e9
    best_o = 0.0
    for off in phases:
        idxs = np.round(np.arange(off, n - 1, p)).astype(int)
        if len(idxs) < 4:
            continue
        if use_wide:
            left = np.clip(idxs - 1, 0, n - 1)
            right = np.clip(idxs + 1, 0, n - 1)
            captured = float(energy[idxs].sum() + 0.35 * (energy[left].sum() + energy[right].sum()))
            # Cap captured at total_energy in case adjacent taps overlap
            frac_captured = min(1.0, captured / total_energy)
            expected_random = min(1.0, (len(idxs) * 1.70) / float(n))
        else:
            frac_captured = min(1.0, float(energy[idxs].sum()) / total_energy)
            expected_random = min(1.0, float(len(idxs)) / float(n))

        score = frac_captured - expected_random
        if score > best_s:
            best_s = score
            best_o = float(off)
    return best_s, best_o


def _find_best_period_and_phase(
    profile: np.ndarray,
    *,
    min_cell: float = 3.0,
    max_cell: float = 72.0,
) -> tuple[float, float, float]:
    n = len(profile)
    if n < 12:
        return 1.0, 0.0, 0.0

    energy = _sharpen_edge_peaks(profile)
    total_e = float(energy.sum())
    if total_e <= 1e-8:
        return max(1.0, min_cell), 0.0, 0.0

    hi = min(max_cell, n / 6.0)
    if hi <= min_cell:
        return max(1.0, min_cell), 0.0, 0.0

    grid_lo = np.arange(min_cell, min(hi, 24.0) + 0.01, 0.25)
    grid_hi = np.arange(24.5, hi + 0.01, 0.50) if hi > 24.0 else np.empty(0)
    candidates = np.concatenate([grid_lo, grid_hi])

    best_score, best_p, best_off = -1e9, min_cell, 0.0
    for p in candidates:
        s, o = _excess_capture_1d(energy, total_e, float(p))
        if s > best_score:
            best_score, best_p, best_off = s, float(p), o

    # Fine refinement (+/- 0.35px at 0.05px step)
    for p in np.arange(max(min_cell, best_p - 0.35), min(hi, best_p + 0.35) + 0.001, 0.05):
        s, o = _excess_capture_1d(energy, total_e, float(p))
        if s > best_score:
            best_score, best_p, best_off = s, float(p), o

    confidence = max(0.0, min(1.0, best_score / 0.55))
    return best_p, best_off, confidence


def detect_pixel_grid(
    image: Image.Image,
    *,
    min_cell: float = 3.0,
    max_cell: float = 72.0,
    square_pixels: bool = True,
) -> DetectedGrid:
    """
    Auto-detect the native pseudo-pixel block size (square pixels by default) and phase offset.
    Supports everything from tiny 16x16 sprites (~48-64px cells on 1024px) up to 256x256 sprites (~4px cells).
    """
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape

    px = _edge_profile_1d(gray, axis=1)
    py = _edge_profile_1d(gray, axis=0)

    if square_pixels and min(h, w) >= 24:
        ex = _sharpen_edge_peaks(px)
        ey = _sharpen_edge_peaks(py)
        tx_sum = float(ex.sum())
        ty_sum = float(ey.sum())
        if tx_sum <= 1e-8 or ty_sum <= 1e-8:
            return DetectedGrid(min_cell, min_cell, 0.0, 0.0, max(1, int(w / min_cell)), max(1, int(h / min_cell)), 0.0)

        hi = min(max_cell, min(w, h) / 6.0)
        grid_lo = np.arange(min_cell, min(max(min_cell, hi), 24.0) + 0.01, 0.25)
        grid_hi = np.arange(24.5, hi + 0.01, 0.50) if hi > 24.0 else np.empty(0)
        candidates = np.concatenate([grid_lo, grid_hi])

        best_score, best_p, ox, oy = -1e9, min_cell, 0.0, 0.0
        for p in candidates:
            sx, tx = _excess_capture_1d(ex, tx_sum, float(p))
            sy, ty = _excess_capture_1d(ey, ty_sum, float(p))
            joint = 0.5 * (sx + sy)
            if joint > best_score:
                best_score, best_p, ox, oy = joint, float(p), tx, ty

        # Fine refine (+/- 0.30px at 0.05px step)
        for p in np.arange(max(min_cell, best_p - 0.30), min(max(min_cell, hi), best_p + 0.30) + 0.001, 0.05):
            sx, tx = _excess_capture_1d(ex, tx_sum, float(p))
            sy, ty = _excess_capture_1d(ey, ty_sum, float(p))
            joint = 0.5 * (sx + sy)
            if joint > best_score:
                best_score, best_p, ox, oy = joint, float(p), tx, ty

        cols = max(1, int(round((w - ox) / best_p)))
        rows = max(1, int(round((h - oy) / best_p)))
        return DetectedGrid(
            cell_w=best_p,
            cell_h=best_p,
            offset_x=ox,
            offset_y=oy,
            cols=cols,
            rows=rows,
            confidence=round(max(0.0, min(1.0, best_score / 0.55)), 3),
        )

    cw, ox, conf_x = _find_best_period_and_phase(px, min_cell=min_cell, max_cell=max_cell)
    ch, oy, conf_y = _find_best_period_and_phase(py, min_cell=min_cell, max_cell=max_cell)

    cols = max(1, int(round((w - ox) / cw)))
    rows = max(1, int(round((h - oy) / ch)))
    return DetectedGrid(
        cell_w=cw,
        cell_h=ch,
        offset_x=ox,
        offset_y=oy,
        cols=cols,
        rows=rows,
        confidence=round((conf_x + conf_y) * 0.5, 3),
    )


def optimize_grid_phase(
    image: Image.Image,
    *,
    target_cols: int,
    target_rows: int,
) -> DetectedGrid:
    """
    Lock to an exact requested `(target_cols, target_rows)` grid while choosing
    the sub-pixel phase offset `(offset_x, offset_y)` that best aligns with drawn pixel edges!
    """
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = gray.shape
    cw = w / float(target_cols)
    ch = h / float(target_rows)

    px = _edge_profile_1d(gray, axis=1)
    py = _edge_profile_1d(gray, axis=0)

    def _best_offset(profile: np.ndarray, step: float, count: int) -> float:
        n = len(profile)
        if step < 2.0 or n < 4:
            return 0.0
        best_o = 0.0
        best_s = -1e9
        for off in np.linspace(0.0, step, max(8, min(36, int(round(step * 4)))), endpoint=False):
            idxs = np.round(off + np.arange(1, count) * step).astype(int)
            idxs = idxs[(idxs >= 0) & (idxs < n)]
            if len(idxs) == 0:
                continue
            s = float(profile[idxs].mean())
            if s > best_s:
                best_s = s
                best_o = float(off)
        if best_o > step * 0.5:
            best_o -= step
        return best_o

    ox = _best_offset(px, cw, target_cols)
    oy = _best_offset(py, ch, target_rows)
    return DetectedGrid(
        cell_w=cw,
        cell_h=ch,
        offset_x=ox,
        offset_y=oy,
        cols=target_cols,
        rows=target_rows,
        confidence=1.0,
    )
