"""Stage 2 synthetic domain randomization engine for overhead piano-key staff name tags.

Generates zero-leakage synthetic 90-degree top-down person ROIs with procedurally
rendered piano-key fiducial badges, 3D perspective warps, full 0-360 degree rotations,
realistic shirt contrast blending, imaging degradations, and hard-negative distractors.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def load_reference_tag_template(path: str | Path) -> np.ndarray:
    """Load and tightly crop the monochrome piano-key badge face from a reference image.

    Supports both tightly cropped badge templates and full photos where the monochrome badge
    is worn on a colored shirt, using camera- and path-agnostic achromatic contrast + comb
    transition detection.

    Args:
        path: Filesystem path to the reference tag image.

    Returns:
        Clean 3-channel monochrome BGR ``uint8`` template of the extracted badge face.
    """
    img_path = Path(path)
    if not img_path.exists():
        raise FileNotFoundError(f"Reference tag image not found: {img_path}")

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Failed to read valid BGR reference tag image: {img_path}")

    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    # Absolute RGB chroma (max - min) stays small on dark JPEG-noisy black ink where HSV S spikes.
    chroma = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)

    def _finalize_crop(crop_bgr: np.ndarray) -> np.ndarray:
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        p02, p98 = np.percentile(crop_gray, [2, 98])
        if p98 > p02 + 20.0:
            crop_gray = (crop_gray - p02) / (p98 - p02) * 234.0 + 12.0
        crop_u8 = np.clip(crop_gray, 0.0, 255.0).astype(np.uint8)
        ch, cw = crop_u8.shape[:2]
        target_w = 160
        target_h = max(32, round(target_w * (ch / max(1.0, float(cw)))))
        interp = cv2.INTER_AREA if cw > target_w else cv2.INTER_CUBIC
        resized = cv2.resize(crop_u8, (target_w, target_h), interpolation=interp)
        return cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

    # Fast path: image is already a tightly cropped monochrome badge.
    img_aspect = w / max(1.0, float(h))
    p10_all, p90_all = np.percentile(gray, [10, 90])
    bright_achrom = ((sat <= 65) & (val >= 155)).astype(np.uint8) * 255
    ys_b, xs_b = np.where(bright_achrom > 0)
    if (
        1.05 <= img_aspect <= 2.45
        and float(sat.mean()) < 35.0
        and p10_all < 75.0
        and p90_all > 175.0
        and len(xs_b) > 0
        and (xs_b.max() - xs_b.min()) >= 0.65 * w
        and (ys_b.max() - ys_b.min()) >= 0.55 * h
    ):
        return _finalize_crop(bgr)

    # General extraction path: locate the bright achromatic comb interior and expand
    # outward to include its surrounding dark outer border and thick black top bar.
    contours, _ = cv2.findContours(bright_achrom, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(h * w)
    best_score = -1.0
    best_box: tuple[int, int, int, int] | None = None

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        box_area = float(bw * bh)
        if bw < 12 or bh < 8 or box_area < 0.004 * img_area or box_area > 0.65 * img_area:
            continue
        inner_aspect = bw / max(1.0, float(bh))
        if not (0.75 <= inner_aspect <= 3.60):
            continue

        # Expand outward across dark achromatic border pixels (top bar + side/bottom frame).
        x1, y1, x2, y2 = x, y, x + bw, y + bh
        max_top = max(2, round(bh * 0.48))
        max_bot = max(1, round(bh * 0.20))
        max_side = max(1, round(bw * 0.18))

        for _ in range(max_top):
            if y1 <= 0:
                break
            row_g = gray[y1 - 1, x:x2]
            row_c = chroma[y1 - 1, x:x2]
            if float(np.median(row_g)) < 75.0 and float(np.median(row_c)) < 28.0:
                y1 -= 1
            else:
                break
        for _ in range(max_bot):
            if y2 >= h:
                break
            row_g = gray[y2, x:x2]
            row_c = chroma[y2, x:x2]
            if float(np.median(row_g)) < 75.0 and float(np.median(row_c)) < 28.0:
                y2 += 1
            else:
                break
        for _ in range(max_side):
            if x1 <= 0:
                break
            col_g = gray[y1:y2, x1 - 1]
            col_c = chroma[y1:y2, x1 - 1]
            if float(np.median(col_g)) < 75.0 and float(np.median(col_c)) < 28.0:
                x1 -= 1
            else:
                break
        for _ in range(max_side):
            if x2 >= w:
                break
            col_g = gray[y1:y2, x2]
            col_c = chroma[y1:y2, x2]
            if float(np.median(col_g)) < 75.0 and float(np.median(col_c)) < 28.0:
                x2 += 1
            else:
                break

        ew, eh = x2 - x1, y2 - y1
        if ew < 14 or eh < 10:
            continue
        exp_aspect = ew / max(1.0, float(eh))
        if not (1.05 <= exp_aspect <= 2.45):
            continue

        patch_g = gray[y1:y2, x1:x2]
        patch_s = sat[y1:y2, x1:x2]
        p08, p92 = np.percentile(patch_g, [8, 92])
        contrast = float(p92 - p08) / 255.0
        if contrast < 0.35:
            continue

        achrom = max(0.0, 1.0 - float(patch_s.mean()) / 85.0)
        # Check piano-key comb signature: dark upper bar + ~6 dark/light transitions across teeth.
        top_band = patch_g[: max(1, round(eh * 0.22)), :]
        bot_band = patch_g[round(eh * 0.62) : max(round(eh * 0.62) + 1, round(eh * 0.90)), :]
        top_dark_bonus = 1.0 if float(top_band.mean()) + 25.0 < float(bot_band.mean()) else 0.35

        mid_y1 = round(eh * 0.26)
        mid_y2 = max(mid_y1 + 1, round(eh * 0.56))
        mid_x1 = max(1, round(ew * 0.06))
        mid_x2 = min(ew - 1, round(ew * 0.94))
        teeth_profile = patch_g[mid_y1:mid_y2, mid_x1:mid_x2].mean(axis=0)
        mid_thr = 0.5 * (float(p08) + float(p92))
        transitions = int(np.sum(np.abs(np.diff((teeth_profile < mid_thr).astype(np.int8)))))
        comb_score = 1.0 / (1.0 + abs(transitions - 6) * 0.45)

        aspect_score = 1.0 / (1.0 + abs(exp_aspect - 1.60))
        score = contrast * (0.4 + 0.6 * achrom) * top_dark_bonus * (0.4 + 0.6 * comb_score) * aspect_score
        if score > best_score:
            best_score = score
            best_box = (x1, y1, x2, y2)

    if best_box is not None:
        bx1, by1, bx2, by2 = best_box
        # Trim at most 1px colored border bleed if edge rows/cols are strongly chromatic.
        if (bx2 - bx1) > 16 and (by2 - by1) > 12:
            if float(np.median(chroma[by1, bx1:bx2])) > 36.0:
                by1 += 1
            if float(np.median(chroma[by2 - 1, bx1:bx2])) > 36.0:
                by2 -= 1
            if float(np.median(chroma[by1:by2, bx1])) > 36.0:
                bx1 += 1
            if float(np.median(chroma[by1:by2, bx2 - 1])) > 36.0:
                bx2 -= 1
        return _finalize_crop(bgr[by1:by2, bx1:bx2])

    # Fallback if no discrete badge contour was found: treat the whole image as the template.
    return _finalize_crop(bgr)


def render_piano_key_tag(width: int = 160, height: int = 100) -> np.ndarray:
    """Procedurally render the monochrome piano-key staff name tag fiducial.

    Geometry matches the real staff badge (~1.6:1 aspect ratio):
    - White rectangular badge background
    - Thin black outer border (~5% of dimensions)
    - Thick black top bar (~18% of height)
    - 3 evenly spaced vertical black teeth hanging down ~55% of total height,
      forming 4 bright vertical white slots
    - White lower strip with subtle low-contrast placeholder text strokes

    Args:
        width: Tag canvas width in pixels (must be >= 24).
        height: Tag canvas height in pixels (must be >= 16).

    Returns:
        BGR ``uint8`` image of shape ``(height, width, 3)``.
    """
    if width < 24 or height < 16:
        raise ValueError(f"Tag dimensions must be at least 24x16, got {width}x{height}")

    bg_val = 246
    ink_val = 14
    canvas = np.full((height, width, 3), bg_val, dtype=np.uint8)

    border_x = max(2, round(width * 0.045))
    border_y = max(2, round(height * 0.05))
    top_bar_h = max(border_y + 2, round(height * 0.18))
    teeth_bottom = max(top_bar_h + 4, round(height * 0.57))

    # Outer black border on all four sides
    canvas[:border_y, :] = ink_val
    canvas[height - border_y :, :] = ink_val
    canvas[:, :border_x] = ink_val
    canvas[:, width - border_x :] = ink_val

    # Thick black top bar
    canvas[:top_bar_h, :] = ink_val

    # 3 evenly spaced vertical black teeth -> 4 bright white slots inside borders
    inner_left = border_x
    inner_right = width - border_x
    inner_w = inner_right - inner_left

    # 7 alternating columns (4 slots + 3 teeth), teeth slightly bolder for visibility
    tooth_frac = 0.145
    slot_frac = (1.0 - 3.0 * tooth_frac) / 4.0
    cursor = float(inner_left)
    for idx in range(3):
        cursor += slot_frac * inner_w
        tx1 = round(cursor)
        cursor += tooth_frac * inner_w
        tx2 = max(tx1 + 1, round(cursor))
        canvas[top_bar_h:teeth_bottom, tx1:tx2] = ink_val
        _ = idx

    # Subtle low-contrast placeholder text strokes in the white lower strip
    strip_top = teeth_bottom + max(2, round(height * 0.05))
    strip_bottom = height - border_y - max(2, round(height * 0.05))
    if strip_bottom > strip_top + 4:
        text_y_mid = (strip_top + strip_bottom) // 2
        stroke_h = max(1, (strip_bottom - strip_top) // 5)
        text_left = inner_left + round(inner_w * 0.24)
        text_right = inner_right - round(inner_w * 0.24)
        text_color = (182, 182, 182)
        if text_right > text_left + 8:
            num_glyphs = 5
            glyph_span = (text_right - text_left) / num_glyphs
            for g in range(num_glyphs):
                gx1 = round(text_left + g * glyph_span + glyph_span * 0.15)
                gx2 = round(text_left + (g + 1) * glyph_span - glyph_span * 0.15)
                gy1 = max(strip_top, text_y_mid - stroke_h)
                gy2 = min(strip_bottom, text_y_mid + stroke_h)
                if gx2 > gx1 and gy2 > gy1:
                    cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), text_color, -1)

    return canvas


def _sample_floor_background(
    height: int,
    width: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a realistic overhead corridor floor background (tiled, wood, or matte grey)."""
    style = rng.choice(["tile", "wood", "matte_grey", "warm_corridor"])

    if style == "tile":
        base = rng.integers(105, 195, size=3, dtype=np.int32)
        base = np.clip(base + rng.integers(-10, 11, size=3), 70, 220)
        bg = np.full((height, width, 3), base, dtype=np.float32)
        tile_step = int(rng.integers(24, 56))
        x_off = int(rng.integers(0, tile_step))
        y_off = int(rng.integers(0, tile_step))
        grout = np.clip(base - rng.integers(18, 42), 20, 200).astype(np.float32)
        for x in range(x_off, width, tile_step):
            bg[:, max(0, x - 1) : min(width, x + 1)] = grout
        for y in range(y_off, height, tile_step):
            bg[max(0, y - 1) : min(height, y + 1), :] = grout
    elif style == "wood":
        # Warm tan/brown BGR
        b = int(rng.integers(55, 120))
        g = int(rng.integers(95, 165))
        r = int(rng.integers(130, 205))
        bg = np.full((height, width, 3), (b, g, r), dtype=np.float32)
        plank_step = int(rng.integers(12, 26))
        horizontal = bool(rng.random() < 0.5)
        for p in range(0, height if horizontal else width, plank_step):
            delta = float(rng.uniform(-16.0, 16.0))
            if horizontal:
                bg[p : p + plank_step, :] += delta
                bg[p : p + 1, :] -= 22.0
            else:
                bg[:, p : p + plank_step] += delta
                bg[:, p : p + 1] -= 22.0
    elif style == "warm_corridor":
        b = int(rng.integers(85, 155))
        g = int(rng.integers(105, 175))
        r = int(rng.integers(110, 185))
        bg = np.full((height, width, 3), (b, g, r), dtype=np.float32)
    else:
        val = int(rng.integers(75, 175))
        bg = np.full(
            (height, width, 3),
            (
                val + int(rng.integers(-10, 11)),
                val + int(rng.integers(-8, 9)),
                val + int(rng.integers(-10, 11)),
            ),
            dtype=np.float32,
        )

    # Smooth directional corridor lighting gradient
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    ang = float(rng.uniform(0.0, 2.0 * math.pi))
    grad = (xx / max(1, width) - 0.5) * math.cos(ang) + (yy / max(1, height) - 0.5) * math.sin(ang)
    bg += grad[..., None] * float(rng.uniform(-28.0, 28.0))

    # Occasional desk/wall edge intruding near ROI corner
    if rng.random() < 0.35:
        edge_color = (
            float(rng.integers(50, 210)),
            float(rng.integers(80, 215)),
            float(rng.integers(90, 225)),
        )
        corner_x = int(rng.choice([0, width - 1]))
        corner_y = int(rng.choice([0, height - 1]))
        pts = np.array(
            [
                [corner_x, corner_y],
                [
                    corner_x + (-1 if corner_x > 0 else 1) * int(rng.integers(width // 5, width // 2)),
                    corner_y,
                ],
                [
                    corner_x,
                    corner_y
                    + (-1 if corner_y > 0 else 1) * int(rng.integers(height // 5, height // 2)),
                ],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(bg, pts, edge_color)

    bg += rng.normal(0.0, float(rng.uniform(2.0, 7.0)), size=bg.shape).astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _draw_margin_clutter(
    canvas: np.ndarray,
    rng: np.random.Generator,
    intensity: float = 1.0,
) -> None:
    """Render realistic overhead office/retail furniture clutter in the outer 18-28% margins.

    Includes wooden/grey desk edges, white sheets of paper, dark keyboards with key-grid
    texture, monitor bezels, and chair armrests so Stage 2 learns to ignore background clutter.
    """
    h, w = canvas.shape[:2]
    if h < 48 or w < 48:
        return

    sides = ["top", "bottom", "left", "right"]
    rng.shuffle(sides)
    n_sides = int(rng.choice([1, 2, 3], p=[0.42, 0.43, 0.15]))
    if intensity > 1.0:
        n_sides = min(3, max(2, n_sides))

    for side in sides[:n_sides]:
        depth_frac = float(rng.uniform(0.18, 0.28))
        if side in ("top", "bottom"):
            depth = max(10, round(h * depth_frac))
            y1 = 0 if side == "top" else h - depth
            y2 = depth if side == "top" else h
            x1, x2 = 0, w
        else:
            depth = max(10, round(w * depth_frac))
            x1 = 0 if side == "left" else w - depth
            x2 = depth if side == "left" else w
            y1, y2 = 0, h

        # 1. Wooden or matte grey desk surface along the margin strip
        desk_style = str(rng.choice(["wood_desk", "grey_desk", "white_desk", "dark_counter"]))
        if desk_style == "wood_desk":
            desk_bgr = (
                int(rng.integers(55, 115)),
                int(rng.integers(100, 165)),
                int(rng.integers(145, 210)),
            )
        elif desk_style == "white_desk":
            val = int(rng.integers(200, 238))
            desk_bgr = (val, val, val)
        elif desk_style == "dark_counter":
            val = int(rng.integers(32, 72))
            desk_bgr = (val, val + 3, val + 5)
        else:
            val = int(rng.integers(125, 185))
            desk_bgr = (val, val, val)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), desk_bgr, -1)
        # Subtle bevel shadow on inner desk edge
        bevel_col = tuple(max(0, c - 35) for c in desk_bgr)
        if side == "top":
            cv2.line(canvas, (x1, y2 - 1), (x2, y2 - 1), bevel_col, 2)
        elif side == "bottom":
            cv2.line(canvas, (x1, y1), (x2, y1), bevel_col, 2)
        elif side == "left":
            cv2.line(canvas, (x2 - 1, y1), (x2 - 1, y2), bevel_col, 2)
        else:
            cv2.line(canvas, (x1, y1), (x1, y2), bevel_col, 2)

        # 2. Populate margin with 1-2 realistic office/retail clutter objects
        n_items = int(rng.choice([1, 2], p=[0.45, 0.55]))
        for _ in range(n_items):
            item = str(
                rng.choice(
                    ["paper_sheet", "keyboard", "monitor_bezel", "chair_armrest"],
                    p=[0.35, 0.30, 0.20, 0.15],
                )
            )
            strip_w = max(8, x2 - x1)
            strip_h = max(8, y2 - y1)
            cx_i = float(rng.uniform(x1 + strip_w * 0.18, x2 - strip_w * 0.18))
            cy_i = float(rng.uniform(y1 + strip_h * 0.18, y2 - strip_h * 0.18))
            base_ang = 0.0 if side in ("top", "bottom") else 90.0
            ang_rad = math.radians(base_ang + float(rng.uniform(-18.0, 18.0)))

            if item == "paper_sheet":
                pw = float(rng.uniform(16.0, max(20.0, min(w, h) * 0.36)))
                ph = float(rng.uniform(12.0, max(15.0, min(w, h) * 0.26)))
                rect = np.array(
                    [[-pw / 2, -ph / 2], [pw / 2, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]],
                    dtype=np.float32,
                )
                pts = _rotate_points(rect, (0.0, 0.0), ang_rad) + np.array([cx_i, cy_i])
                paper_v = int(rng.integers(212, 252))
                cv2.fillConvexPoly(canvas, np.round(pts).astype(np.int32), (paper_v, paper_v, paper_v))
                cv2.polylines(canvas, [np.round(pts).astype(np.int32)], True, (150, 150, 150), 1)
                # Subtle printed text/header lines on the paper
                fwd_p = np.array([math.cos(ang_rad), math.sin(ang_rad)], dtype=np.float32)
                nrm_p = np.array([-math.sin(ang_rad), math.cos(ang_rad)], dtype=np.float32)
                for row_f in (-0.28, -0.05, 0.18):
                    p_a = np.array([cx_i, cy_i]) + nrm_p * (row_f * ph) - fwd_p * (pw * 0.34)
                    p_b = np.array([cx_i, cy_i]) + nrm_p * (row_f * ph) + fwd_p * (pw * 0.34)
                    line_v = int(rng.integers(85, 165))
                    cv2.line(
                        canvas,
                        (round(p_a[0]), round(p_a[1])),
                        (round(p_b[0]), round(p_b[1])),
                        (line_v, line_v, line_v),
                        1,
                    )

            elif item == "keyboard":
                kw = float(rng.uniform(26.0, max(30.0, min(w, h) * 0.45)))
                kh = float(rng.uniform(10.0, max(13.0, min(w, h) * 0.18)))
                rect = np.array(
                    [[-kw / 2, -kh / 2], [kw / 2, -kh / 2], [kw / 2, kh / 2], [-kw / 2, kh / 2]],
                    dtype=np.float32,
                )
                pts = _rotate_points(rect, (0.0, 0.0), ang_rad) + np.array([cx_i, cy_i])
                kb_base = int(rng.integers(22, 58))
                cv2.fillConvexPoly(canvas, np.round(pts).astype(np.int32), (kb_base, kb_base, kb_base))
                # High-frequency periodic key-grid texture inside keyboard
                fwd_k = np.array([math.cos(ang_rad), math.sin(ang_rad)], dtype=np.float32)
                nrm_k = np.array([-math.sin(ang_rad), math.cos(ang_rad)], dtype=np.float32)
                key_col = int(rng.integers(70, 145))
                n_cols = int(rng.integers(6, 12))
                n_rows = int(rng.integers(3, 5))
                for r_idx in range(n_rows):
                    rf = -0.36 + 0.72 * (r_idx / max(1, n_rows - 1))
                    for c_idx in range(n_cols):
                        cf = -0.42 + 0.84 * (c_idx / max(1, n_cols - 1))
                        kp = np.array([cx_i, cy_i]) + fwd_k * (cf * kw) + nrm_k * (rf * kh)
                        kx, ky = round(float(kp[0])), round(float(kp[1]))
                        if 1 <= kx < w - 1 and 1 <= ky < h - 1:
                            canvas[ky - 1 : ky + 1, kx - 1 : kx + 1] = (key_col, key_col, key_col)

            elif item == "monitor_bezel":
                bezel_d = max(5, round(depth * float(rng.uniform(0.32, 0.62))))
                bezel_col = int(rng.integers(14, 42))
                if side == "top":
                    bx1 = int(rng.integers(0, max(1, w // 3)))
                    bx2 = min(w, bx1 + int(rng.integers(w // 3, max(w // 3 + 1, w))))
                    cv2.rectangle(canvas, (bx1, 0), (bx2, bezel_d), (bezel_col, bezel_col, bezel_col), -1)
                    if rng.random() < 0.6:
                        cv2.line(canvas, (bx1 + 3, bezel_d - 2), (bx2 - 3, bezel_d - 2), (165, 175, 185), 1)
                elif side == "bottom":
                    bx1 = int(rng.integers(0, max(1, w // 3)))
                    bx2 = min(w, bx1 + int(rng.integers(w // 3, max(w // 3 + 1, w))))
                    cv2.rectangle(canvas, (bx1, h - bezel_d), (bx2, h), (bezel_col, bezel_col, bezel_col), -1)
                elif side == "left":
                    by1 = int(rng.integers(0, max(1, h // 3)))
                    by2 = min(h, by1 + int(rng.integers(h // 3, max(h // 3 + 1, h))))
                    cv2.rectangle(canvas, (0, by1), (bezel_d, by2), (bezel_col, bezel_col, bezel_col), -1)
                else:
                    by1 = int(rng.integers(0, max(1, h // 3)))
                    by2 = min(h, by1 + int(rng.integers(h // 3, max(h // 3 + 1, h))))
                    cv2.rectangle(canvas, (w - bezel_d, by1), (w, by2), (bezel_col, bezel_col, bezel_col), -1)

            else:
                # Curved dark chair armrest or backrest rim near ROI border
                arm_col = int(rng.integers(18, 60))
                rx = max(6, round(min(w, h) * float(rng.uniform(0.14, 0.28))))
                ry = max(3, round(min(w, h) * float(rng.uniform(0.05, 0.10))))
                cv2.ellipse(
                    canvas,
                    (round(cx_i), round(cy_i)),
                    (rx, ry),
                    math.degrees(ang_rad),
                    0,
                    360,
                    (arm_col, arm_col, arm_col),
                    -1,
                )


def _sample_shirt_color(
    rng: np.random.Generator,
    has_tag: bool = True,
) -> tuple[np.ndarray, str]:
    """Sample realistic overhead shirt BGR color.

    For positive samples, samples 50% bright/overexposed white shirts (CIE LAB L in [185, 245])
    so the detector learns white-shirt contrast inversion where only the dark 3-tooth comb shows.
    """
    roll = float(rng.random())
    light_prob = 0.50 if has_tag else 0.42
    dark_prob = 0.30 if has_tag else 0.32

    if roll < light_prob:
        # White / overexposed white / off-white / light cool grey (LAB L ~ [185, 245])
        if rng.random() < 0.58:
            # Bright / overexposed white shirt (L ~ [215, 245])
            base = int(rng.integers(212, 247))
        else:
            # Shaded white / light cream / cool light grey (L ~ [185, 215])
            base = int(rng.integers(180, 215))
        color = np.array(
            [
                base + int(rng.integers(-8, 7)),
                base + int(rng.integers(-6, 7)),
                base + int(rng.integers(-8, 7)),
            ],
            dtype=np.float32,
        )
        tone = "light"
    elif roll < light_prob + dark_prob:
        # Black / charcoal / very dark navy
        base = int(rng.integers(10, 44))
        color = np.array(
            [
                base + int(rng.integers(-4, 10)),
                base + int(rng.integers(-4, 6)),
                base + int(rng.integers(-4, 6)),
            ],
            dtype=np.float32,
        )
        tone = "dark"
    else:
        palette = [
            (115, 118, 122),  # medium grey
            (150, 95, 45),    # blue / denim
            (65, 125, 45),    # polo green
            (45, 52, 155),    # red / burgundy
            (175, 150, 125),  # pale blue-grey
            (60, 85, 125),    # warm brown
            (130, 80, 95),    # muted purple
        ]
        b, g, r = palette[int(rng.integers(0, len(palette)))]
        color = np.array(
            [
                b + int(rng.integers(-22, 23)),
                g + int(rng.integers(-22, 23)),
                r + int(rng.integers(-22, 23)),
            ],
            dtype=np.float32,
        )
        tone = "mid"
    return np.clip(color, 6.0, 250.0), tone


def _rotate_points(
    pts: np.ndarray,
    center: tuple[float, float],
    angle_rad: float,
) -> np.ndarray:
    """Rotate 2D points around ``center`` by ``angle_rad``."""
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    dx = pts[:, 0] - center[0]
    dy = pts[:, 1] - center[1]
    rx = center[0] + dx * cos_a - dy * sin_a
    ry = center[1] + dx * sin_a + dy * cos_a
    return np.stack([rx, ry], axis=-1)


def _draw_overhead_person(
    canvas: np.ndarray,
    rng: np.random.Generator,
    has_tag: bool = True,
) -> dict[str, object]:
    """Draw a realistic 90-degree overhead person silhouette onto ``canvas`` in-place.

    Supports both centered nadir silhouettes and oblique off-center corridor layouts (~45% of
    white-shirt positives) where the bright shirt occupies an upper, lower, or side third of
    the crop while dark trousers and corridor floor fill the center and opposite region.

    Returns geometry metadata (torso mask, chest center, body angle, shirt color/tone,
    torso width/height) for placing either a staff tag or hard-negative distractors.
    """
    h, w = canvas.shape[:2]
    shirt_color, shirt_tone = _sample_shirt_color(rng, has_tag=has_tag)

    # Off-center oblique perspective layout: ~45% of white-shirt positives, ~38% of white-shirt
    # negatives, and ~20% of dark/mid shirts for realistic upper/lower corridor skew.
    if shirt_tone == "light":
        off_center_prob = 0.45 if has_tag else 0.38
    else:
        off_center_prob = 0.20
    off_center_layout = bool(rng.random() < off_center_prob)

    min_dim = float(min(w, h))
    if off_center_layout:
        side = str(rng.choice(["top", "bottom", "left", "right"], p=[0.35, 0.35, 0.15, 0.15]))
        if side == "top":
            cx = w * float(rng.uniform(0.38, 0.62))
            cy = h * float(rng.uniform(0.24, 0.36))
            trouser_cx = w * float(rng.uniform(0.38, 0.62))
            trouser_cy = h * float(rng.uniform(0.56, 0.74))
            # Forward chest points roughly downward toward trousers/center with wide jitter
            body_angle_deg = (90.0 + float(rng.uniform(-65.0, 65.0))) % 360.0
        elif side == "bottom":
            cx = w * float(rng.uniform(0.38, 0.62))
            cy = h * float(rng.uniform(0.64, 0.76))
            trouser_cx = w * float(rng.uniform(0.38, 0.62))
            trouser_cy = h * float(rng.uniform(0.26, 0.44))
            body_angle_deg = (270.0 + float(rng.uniform(-65.0, 65.0))) % 360.0
        elif side == "left":
            cx = w * float(rng.uniform(0.25, 0.37))
            cy = h * float(rng.uniform(0.38, 0.62))
            trouser_cx = w * float(rng.uniform(0.56, 0.74))
            trouser_cy = h * float(rng.uniform(0.38, 0.62))
            body_angle_deg = (0.0 + float(rng.uniform(-65.0, 65.0))) % 360.0
        else:
            cx = w * float(rng.uniform(0.63, 0.75))
            cy = h * float(rng.uniform(0.38, 0.62))
            trouser_cx = w * float(rng.uniform(0.26, 0.44))
            trouser_cy = h * float(rng.uniform(0.38, 0.62))
            body_angle_deg = (180.0 + float(rng.uniform(-65.0, 65.0))) % 360.0

        shoulder_half_w = min_dim * float(rng.uniform(0.24, 0.34))
        torso_half_len = min_dim * float(rng.uniform(0.20, 0.29))

        # Draw dark trousers / lower legs occupying the center/opposite region
        trouser_base = int(rng.integers(14, 58))
        trouser_bgr = np.array(
            [
                trouser_base + int(rng.integers(-4, 14)),
                trouser_base + int(rng.integers(-4, 8)),
                trouser_base + int(rng.integers(-4, 6)),
            ],
            dtype=np.float32,
        )
        trouser_bgr = np.clip(trouser_bgr, 8.0, 82.0)
        trouser_mask = np.zeros((h, w), dtype=np.uint8)
        pelvis_rx = max(4, round(min_dim * float(rng.uniform(0.18, 0.28))))
        pelvis_ry = max(4, round(min_dim * float(rng.uniform(0.20, 0.30))))
        cv2.ellipse(
            trouser_mask,
            (round(trouser_cx), round(trouser_cy)),
            (pelvis_rx, pelvis_ry),
            body_angle_deg,
            0,
            360,
            255,
            -1,
        )
        # Add two striding leg ellipses extending slightly further from torso
        leg_dir = np.array([trouser_cx - cx, trouser_cy - cy], dtype=np.float32)
        leg_norm = float(np.linalg.norm(leg_dir))
        if leg_norm > 1e-4:
            leg_dir /= leg_norm
            leg_perp = np.array([-leg_dir[1], leg_dir[0]], dtype=np.float32)
            for l_side in (-1.0, 1.0):
                stride_f = float(rng.uniform(0.05, 0.28)) * min_dim
                lat_f = l_side * float(rng.uniform(0.08, 0.16)) * min_dim
                lcx = round(trouser_cx + leg_dir[0] * stride_f + leg_perp[0] * lat_f)
                lcy = round(trouser_cy + leg_dir[1] * stride_f + leg_perp[1] * lat_f)
                cv2.ellipse(
                    trouser_mask,
                    (lcx, lcy),
                    (max(3, round(min_dim * 0.14)), max(3, round(min_dim * 0.08))),
                    math.degrees(math.atan2(float(leg_dir[1]), float(leg_dir[0]))),
                    0,
                    360,
                    255,
                    -1,
                )
        trouser_noise = rng.normal(0.0, 3.0, size=(h, w, 3)).astype(np.float32)
        trouser_img = np.clip(trouser_bgr[None, None, :] + trouser_noise, 0.0, 255.0)
        trouser_soft = cv2.GaussianBlur(trouser_mask, (3, 3), 0.8).astype(np.float32) / 255.0
        canvas[:] = np.clip(
            canvas.astype(np.float32) * (1.0 - trouser_soft[..., None])
            + trouser_img * trouser_soft[..., None],
            0,
            255,
        ).astype(np.uint8)
    else:
        cx = w * float(rng.uniform(0.44, 0.56))
        cy = h * float(rng.uniform(0.44, 0.56))
        body_angle_deg = float(rng.uniform(0.0, 360.0))
        shoulder_half_w = min_dim * float(rng.uniform(0.27, 0.38))
        torso_half_len = min_dim * float(rng.uniform(0.24, 0.35))

    body_angle_rad = math.radians(body_angle_deg)

    # Unit vectors: forward (from head toward chest/front) and right (shoulder axis)
    fwd = np.array([math.cos(body_angle_rad), math.sin(body_angle_rad)], dtype=np.float32)
    right = np.array([-math.sin(body_angle_rad), math.cos(body_angle_rad)], dtype=np.float32)

    # Soft floor drop-shadow under person
    shadow_mask = np.zeros((h, w), dtype=np.uint8)
    shadow_center = (
        round(cx + float(rng.uniform(-4.0, 4.0))),
        round(cy + float(rng.uniform(-4.0, 4.0))),
    )
    cv2.ellipse(
        shadow_mask,
        shadow_center,
        (max(4, round(torso_half_len * 1.15)), max(4, round(shoulder_half_w * 1.12))),
        body_angle_deg,
        0,
        360,
        255,
        -1,
    )
    shadow_blur = cv2.GaussianBlur(shadow_mask, (0, 0), sigmaX=max(2.0, min_dim * 0.05))
    shadow_alpha = (shadow_blur.astype(np.float32) / 255.0) * float(rng.uniform(0.18, 0.38))
    canvas[:] = np.clip(
        canvas.astype(np.float32) * (1.0 - shadow_alpha[..., None]),
        0,
        255,
    ).astype(np.uint8)

    # Build torso + sleeve mask
    torso_mask = np.zeros((h, w), dtype=np.uint8)

    # Main torso rounded trapezoid + ellipse
    poly_local = np.array(
        [
            [-torso_half_len * 0.85, -shoulder_half_w * 0.92],
            [-torso_half_len * 0.85, shoulder_half_w * 0.92],
            [torso_half_len * 0.95, shoulder_half_w * 0.78],
            [torso_half_len * 0.95, -shoulder_half_w * 0.78],
        ],
        dtype=np.float32,
    )
    poly_world = np.stack(
        [
            cx + poly_local[:, 0] * fwd[0] + poly_local[:, 1] * right[0],
            cy + poly_local[:, 0] * fwd[1] + poly_local[:, 1] * right[1],
        ],
        axis=-1,
    )
    cv2.fillConvexPoly(torso_mask, np.round(poly_world).astype(np.int32), 255)
    cv2.ellipse(
        torso_mask,
        (round(cx), round(cy)),
        (max(4, round(torso_half_len)), max(4, round(shoulder_half_w))),
        body_angle_deg,
        0,
        360,
        255,
        -1,
    )

    # Arms / shoulders extending slightly along torso flanks
    skin_bgr = np.array(
        [
            float(rng.integers(95, 160)),
            float(rng.integers(125, 185)),
            float(rng.integers(155, 220)),
        ],
        dtype=np.float32,
    )
    long_sleeve = bool(rng.random() < 0.65)
    arm_mask = np.zeros((h, w), dtype=np.uint8)
    for side in (-1.0, 1.0):
        arm_offset = (
            fwd * (torso_half_len * float(rng.uniform(-0.1, 0.35)))
            + right * (side * shoulder_half_w * float(rng.uniform(0.82, 0.98)))
        )
        arm_center = (round(cx + arm_offset[0]), round(cy + arm_offset[1]))
        arm_len = max(3, round(torso_half_len * float(rng.uniform(0.45, 0.75))))
        arm_rad = max(2, round(shoulder_half_w * float(rng.uniform(0.22, 0.34))))
        arm_angle = body_angle_deg + float(rng.uniform(-18.0, 18.0))
        if long_sleeve:
            cv2.ellipse(torso_mask, arm_center, (arm_len, arm_rad), arm_angle, 0, 360, 255, -1)
        else:
            cv2.ellipse(arm_mask, arm_center, (arm_len, arm_rad), arm_angle, 0, 360, 255, -1)

    if not long_sleeve:
        arm_soft = cv2.GaussianBlur(arm_mask, (3, 3), 0.7).astype(np.float32) / 255.0
        canvas[:] = np.clip(
            canvas.astype(np.float32) * (1.0 - arm_soft[..., None])
            + skin_bgr[None, None, :] * arm_soft[..., None],
            0,
            255,
        ).astype(np.uint8)

    # Render shirt texture with realistic shading and soft fabric folds
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rel_x = (xx - cx) / max(1.0, torso_half_len)
    rel_y = (yy - cy) / max(1.0, shoulder_half_w)
    # Project onto body axes for body-aligned shading/folds
    proj_fwd = (xx - cx) * fwd[0] + (yy - cy) * fwd[1]
    proj_right = (xx - cx) * right[0] + (yy - cy) * right[1]

    radial = np.clip(1.0 - 0.25 * (rel_x**2 + rel_y**2), 0.65, 1.05)
    light_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    light_grad = (
        (proj_fwd / max(1.0, torso_half_len)) * math.cos(light_ang)
        + (proj_right / max(1.0, shoulder_half_w)) * math.sin(light_ang)
    )
    fold_freq = float(rng.uniform(0.18, 0.45))
    fold_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    folds = np.sin(proj_right * fold_freq + proj_fwd * 0.1 + fold_phase) * float(
        rng.uniform(2.5, 9.0)
    )

    shirt_img = np.broadcast_to(shirt_color[None, None, :], (h, w, 3)).copy()
    shirt_img *= radial[..., None]
    shirt_img += (light_grad * float(rng.uniform(8.0, 22.0)) + folds)[..., None]
    shirt_img += rng.normal(0.0, float(rng.uniform(1.5, 4.5)), size=(h, w, 3)).astype(np.float32)
    shirt_img = np.clip(shirt_img, 0.0, 255.0)

    torso_soft = cv2.GaussianBlur(torso_mask, (3, 3), 0.8).astype(np.float32) / 255.0
    canvas[:] = np.clip(
        canvas.astype(np.float32) * (1.0 - torso_soft[..., None])
        + shirt_img * torso_soft[..., None],
        0,
        255,
    ).astype(np.uint8)

    # Head & hair blob near the back/neck edge of torso, plus subtle face/neck crescent
    head_offset = -fwd * (torso_half_len * float(rng.uniform(0.35, 0.65)))
    head_cx = cx + float(head_offset[0])
    head_cy = cy + float(head_offset[1])
    head_rx = max(4, round(min_dim * float(rng.uniform(0.13, 0.19))))
    head_ry = max(4, round(min_dim * float(rng.uniform(0.12, 0.17))))

    # Subtle face / forehead peeking out on front side of head
    face_center = (
        round(head_cx + fwd[0] * head_rx * 0.48),
        round(head_cy + fwd[1] * head_rx * 0.48),
    )
    face_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        face_mask,
        face_center,
        (max(3, round(head_rx * 0.72)), max(3, round(head_ry * 0.72))),
        body_angle_deg,
        0,
        360,
        255,
        -1,
    )
    face_soft = cv2.GaussianBlur(face_mask, (3, 3), 0.7).astype(np.float32) / 255.0
    canvas[:] = np.clip(
        canvas.astype(np.float32) * (1.0 - face_soft[..., None])
        + skin_bgr[None, None, :] * face_soft[..., None],
        0,
        255,
    ).astype(np.uint8)

    # Dark hair crown covering most of the head
    hair_color = np.array(
        [
            float(rng.integers(10, 42)),
            float(rng.integers(12, 46)),
            float(rng.integers(15, 55)),
        ],
        dtype=np.float32,
    )
    hair_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        hair_mask,
        (round(head_cx), round(head_cy)),
        (head_rx, head_ry),
        body_angle_deg,
        0,
        360,
        255,
        -1,
    )
    hair_soft = cv2.GaussianBlur(hair_mask, (3, 3), 0.8).astype(np.float32) / 255.0
    canvas[:] = np.clip(
        canvas.astype(np.float32) * (1.0 - hair_soft[..., None])
        + hair_color[None, None, :] * hair_soft[..., None],
        0,
        255,
    ).astype(np.uint8)

    # Subtle specular hair glint or collar highlight (common overhead distractor on both classes)
    if rng.random() < 0.40:
        glint_center = (
            round(head_cx + float(rng.uniform(-head_rx * 0.35, head_rx * 0.35))),
            round(head_cy + float(rng.uniform(-head_ry * 0.35, head_ry * 0.35))),
        )
        glint_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            glint_mask,
            glint_center,
            (max(2, round(head_rx * 0.38)), max(1, round(head_ry * 0.16))),
            body_angle_deg + float(rng.uniform(-35.0, 35.0)),
            0,
            360,
            255,
            -1,
        )
        glint_soft = cv2.GaussianBlur(glint_mask, (3, 3), 0.9).astype(np.float32) / 255.0
        glint_boost = float(rng.uniform(45.0, 115.0))
        canvas[:] = np.clip(
            canvas.astype(np.float32) + glint_soft[..., None] * glint_boost,
            0,
            255,
        ).astype(np.uint8)

    # Chest placement center: in front of head on the torso
    chest_fwd = torso_half_len * float(rng.uniform(0.06, 0.42))
    chest_lat = shoulder_half_w * float(rng.uniform(-0.32, 0.32))
    chest_center = (
        cx + float(fwd[0] * chest_fwd + right[0] * chest_lat),
        cy + float(fwd[1] * chest_fwd + right[1] * chest_lat),
    )

    return {
        "torso_mask": torso_mask,
        "chest_center": chest_center,
        "head_center": (head_cx, head_cy),
        "head_rx": head_rx,
        "head_ry": head_ry,
        "body_angle_deg": body_angle_deg,
        "fwd": fwd,
        "right": right,
        "shirt_color": shirt_color,
        "shirt_tone": shirt_tone,
        "shoulder_half_w": shoulder_half_w,
        "torso_half_len": torso_half_len,
        "off_center_layout": off_center_layout,
    }


def _composite_piano_key_tag(
    canvas: np.ndarray,
    person: dict[str, object],
    rng: np.random.Generator,
    ref_tag_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """Warp and composite a tightly scaled piano-key tag onto the native-scale person crop.

    When ``ref_tag_bgr`` is supplied, blends 50% procedural tags and 50% perspective-warped
    reference badge crops. Tag spans 11-24 px at native resolution (7%-18% of the final
    256x256 square letterboxed ROI), using multiplicative darken-only compositing on white
    shirts so the white badge card merges seamlessly into bright fabric (Delta L in [25, 85]).

    Returns the 4 warped corner points ``(4, 2)`` in ``canvas`` pixel coordinates.
    """
    h, w = canvas.shape[:2]
    max_dim = float(max(w, h))

    use_ref = (
        ref_tag_bgr is not None
        and ref_tag_bgr.ndim == 3
        and ref_tag_bgr.shape[2] == 3
        and ref_tag_bgr.shape[0] >= 12
        and ref_tag_bgr.shape[1] >= 16
        and bool(rng.random() < 0.50)
    )
    if use_ref:
        assert ref_tag_bgr is not None
        tag_img = ref_tag_bgr.astype(np.float32).copy()
        tag_src_h, tag_src_w = tag_img.shape[:2]
        base_aspect = tag_src_w / max(1.0, float(tag_src_h))
        aspect = float(np.clip(base_aspect * float(rng.uniform(0.92, 1.08)), 1.35, 1.85))
    else:
        aspect = float(rng.uniform(1.48, 1.74))
        tag_src_w = 160
        tag_src_h = max(48, round(tag_src_w / aspect))
        tag_img = render_piano_key_tag(width=tag_src_w, height=tag_src_h).astype(np.float32)

    shirt_tone = str(person["shirt_tone"])
    # On white/light shirts, overexposure often washes out the thin side/bottom outer border,
    # leaving primarily the thick top bar and 3 dark comb teeth.
    if shirt_tone == "light" and rng.random() < 0.72:
        dilate_k = int(rng.choice([3, 5]))
        kernel = np.ones((dilate_k, dilate_k), dtype=np.uint8)
        tag_img = cv2.dilate(tag_img, kernel)
        border_fade = float(rng.uniform(0.45, 0.92))
        teeth_cut = round(tag_src_h * 0.58)
        tag_img[teeth_cut:, :] = tag_img[teeth_cut:, :] * (1.0 - border_fade) + 246.0 * border_fade

    # Subtle tag print & exposure variation before warping
    tag_img *= float(rng.uniform(0.88, 1.06))
    tag_img += float(rng.uniform(-10.0, 12.0))
    tag_img = np.clip(tag_img, 0.0, 255.0)

    # Native physical overhead scale: 11-24 px wide on native canvas, matching 7%-18% of 256x256 ROI.
    min_native_w = max(11.0, max_dim * 0.082)
    max_native_w = min(24.5, max_dim * 0.165)
    if max_native_w <= min_native_w:
        target_w = min_native_w
    else:
        target_w = float(rng.uniform(min_native_w, max_native_w))
    # Foreshortening from overhead chest slope (vertical compression)
    foreshorten_y = float(rng.uniform(0.80, 1.04))
    target_h = (target_w / aspect) * foreshorten_y

    # Full 0-360 degree rotation (body_angle + chest yaw jitter, or completely arbitrary)
    body_angle_deg = float(person["body_angle_deg"])  # type: ignore[arg-type]
    if rng.random() < 0.78:
        tag_angle_deg = (body_angle_deg + 90.0 + float(rng.uniform(-42.0, 42.0))) % 360.0
    else:
        tag_angle_deg = float(rng.uniform(0.0, 360.0))
    tag_angle_rad = math.radians(tag_angle_deg)

    # Local corners around origin with 3D perspective keystone jitter
    hw = target_w * 0.5
    hh = target_h * 0.5
    base_corners = np.array(
        [
            [-hw, -hh],
            [hw, -hh],
            [hw, hh],
            [-hw, hh],
        ],
        dtype=np.float32,
    )
    persp_jitter_x = rng.uniform(-0.12, 0.12, size=4).astype(np.float32) * hw
    persp_jitter_y = rng.uniform(-0.12, 0.12, size=4).astype(np.float32) * hh
    warped_local = base_corners + np.stack([persp_jitter_x, persp_jitter_y], axis=-1)

    # Rotate into full 0-360 orientation and enforce exact 7%-18% ROI span bounds
    rot_corners = _rotate_points(warped_local, (0.0, 0.0), tag_angle_rad)
    rot_w = float(rot_corners[:, 0].max() - rot_corners[:, 0].min())
    rot_h = float(rot_corners[:, 1].max() - rot_corners[:, 1].min())
    max_span_ratio = max(rot_w, rot_h) / max(1.0, max_dim)
    if max_span_ratio > 0.176:
        rot_corners *= 0.172 / max_span_ratio
    elif max_span_ratio < 0.072:
        rot_corners *= 0.076 / max(1e-6, max_span_ratio)

    min_rx, min_ry = float(rot_corners[:, 0].min()), float(rot_corners[:, 1].min())
    max_rx, max_ry = float(rot_corners[:, 0].max()), float(rot_corners[:, 1].max())

    # Keep tag safely inside the interior person region (consistent with 12% ROI pad + 5% inset)
    margin_x = max(4.0, w * 0.10)
    margin_y = max(4.0, h * 0.10)
    chest_x, chest_y = person["chest_center"]  # type: ignore[misc]
    low_x = margin_x - min_rx
    high_x = (w - 1.0 - margin_x) - max_rx
    low_y = margin_y - min_ry
    high_y = (h - 1.0 - margin_y) - max_ry

    if high_x < low_x:
        place_x = w * 0.5
    else:
        place_x = float(np.clip(chest_x, low_x, high_x))

    if high_y < low_y:
        place_y = h * 0.5
    else:
        place_y = float(np.clip(chest_y, low_y, high_y))

    dst_corners = rot_corners + np.array([place_x, place_y], dtype=np.float32)
    dst_corners[:, 0] = np.clip(dst_corners[:, 0], 2.0, w - 3.0)
    dst_corners[:, 1] = np.clip(dst_corners[:, 1], 2.0, h - 3.0)

    # Pre-filter high-res tag before downsampling perspective warp to avoid aliasing
    eff_target_w = max(6.0, float(np.linalg.norm(dst_corners[1] - dst_corners[0])))
    downsample_ratio = max(1.0, tag_src_w / eff_target_w)
    pre_sigma = max(0.35, 0.36 * downsample_ratio)
    tag_filtered = cv2.GaussianBlur(tag_img, (0, 0), sigmaX=pre_sigma)

    src_corners = np.array(
        [
            [0.0, 0.0],
            [tag_src_w - 1.0, 0.0],
            [tag_src_w - 1.0, tag_src_h - 1.0],
            [0.0, tag_src_h - 1.0],
        ],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(src_corners, dst_corners)

    warped_tag = cv2.warpPerspective(
        tag_filtered,
        homography,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0),
    )
    src_mask = np.full((tag_src_h, tag_src_w), 255.0, dtype=np.float32)
    warped_mask = cv2.warpPerspective(
        src_mask,
        homography,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    alpha = np.clip(warped_mask / 255.0, 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.50)

    # Realistic shirt-dependent contrast blending
    canvas_f = canvas.astype(np.float32)
    mask_bool = alpha > 0.15
    local_bg_lum = (
        float(np.mean(canvas_f[mask_bool])) if np.any(mask_bool) else float(np.mean(canvas_f))
    )

    if shirt_tone == "light" or local_bg_lum > 175.0:
        # Multiplicative / darken-only compositing on bright white shirts:
        # White badge card (tag_norm ~ 1.0) merges seamlessly into the white shirt fabric,
        # leaving only the compact dark top bar + 3 dark comb teeth with realistic Delta L in [25, 85].
        tag_norm = np.clip(warped_tag / 245.0, 0.0, 1.0)
        target_delta_l = float(rng.uniform(25.0, 85.0))
        dark_frac = np.clip(1.0 - tag_norm, 0.0, 1.0)
        darken_gain = np.clip(
            1.0 - (target_delta_l / max(100.0, local_bg_lum)) * dark_frac,
            0.08,
            1.0,
        )
        effective_tag = np.minimum(canvas_f, canvas_f * darken_gain)
        out = canvas_f * (1.0 - alpha[..., None]) + effective_tag * alpha[..., None]
    elif shirt_tone == "dark" or local_bg_lum < 70.0:
        # On black/dark shirts, bright white slots dominate with subtle highlight bloom.
        bright_only = np.clip((warped_tag - 140.0) / 115.0, 0.0, 1.0) * alpha[..., None]
        bloom = cv2.GaussianBlur(bright_only, (0, 0), sigmaX=float(rng.uniform(0.6, 1.4)))
        bloom_strength = float(rng.uniform(16.0, 48.0))
        out = canvas_f * (1.0 - alpha[..., None]) + warped_tag * alpha[..., None]
        out += bloom * bloom_strength
    else:
        # Colored shirts: match local lighting & slight fabric integration
        ambient_gain = float(rng.uniform(0.85, 1.05))
        out = canvas_f * (1.0 - alpha[..., None]) + (warped_tag * ambient_gain) * alpha[..., None]

    canvas[:] = np.clip(out, 0.0, 255.0).astype(np.uint8)
    return dst_corners


def _draw_hard_negative_distractor(
    canvas: np.ndarray,
    person: dict[str, object],
    rng: np.random.Generator,
) -> None:
    """Draw realistic non-staff chest/shirt distractors for hard-negative training.

    Includes dedicated white-shirt hard negatives (dark fabric folds, plain chest shadow
    smudges, collar seams, backpack straps, and lanyards without the 3-tooth comb) so
    non-staff white-shirt customers do not trigger false positives.
    """
    shirt_tone = str(person["shirt_tone"])
    if shirt_tone == "light":
        kind = str(
            rng.choice(
                [
                    "white_shirt_folds",
                    "white_shirt_shadow",
                    "backpack_straps",
                    "shirt_collar",
                    "lanyard",
                    "wrong_bar_count",
                    "plain",
                    "chest_logo",
                    "collar_stripes",
                    "pocket_or_zipper",
                ],
                p=[0.22, 0.18, 0.14, 0.11, 0.10, 0.09, 0.06, 0.04, 0.03, 0.03],
            )
        )
    else:
        kind = str(
            rng.choice(
                [
                    "plain",
                    "plain_white_patch",
                    "wrong_bar_count",
                    "collar_stripes",
                    "shirt_collar",
                    "headset_glint",
                    "chest_logo",
                    "lanyard",
                    "backpack_straps",
                    "pocket_or_zipper",
                ],
                p=[0.11, 0.15, 0.17, 0.10, 0.11, 0.09, 0.08, 0.06, 0.07, 0.06],
            )
        )
    if kind == "plain":
        return

    h, w = canvas.shape[:2]
    max_dim = float(max(w, h))
    min_dim = float(min(w, h))
    chest_x, chest_y = person["chest_center"]  # type: ignore[misc]
    body_angle_deg = float(person["body_angle_deg"])  # type: ignore[arg-type]
    angle_rad = math.radians(body_angle_deg + 90.0 + float(rng.uniform(-25.0, 25.0)))
    fwd = np.asarray(person["fwd"], dtype=np.float32)
    right = np.asarray(person["right"], dtype=np.float32)
    torso_mask = np.asarray(person["torso_mask"], dtype=np.uint8)

    if kind == "white_shirt_folds":
        # Dark fabric creases/folds on white shirts (smooth darkened bands without 3-tooth comb)
        crease_layer = np.zeros((h, w), dtype=np.float32)
        n_creases = int(rng.integers(2, 6))
        for _ in range(n_creases):
            base_pt = np.array([chest_x, chest_y], dtype=np.float32) + (
                fwd * float(rng.uniform(-min_dim * 0.20, min_dim * 0.22))
                + right * float(rng.uniform(-min_dim * 0.22, min_dim * 0.22))
            )
            c_ang = math.radians(float(rng.uniform(0.0, 180.0)))
            c_dir = np.array([math.cos(c_ang), math.sin(c_ang)], dtype=np.float32)
            c_len = float(rng.uniform(min_dim * 0.12, min_dim * 0.34))
            p1 = base_pt - c_dir * (c_len * 0.5)
            p2 = base_pt + c_dir * (c_len * 0.5)
            cv2.line(
                crease_layer,
                (round(float(p1[0])), round(float(p1[1]))),
                (round(float(p2[0])), round(float(p2[1]))),
                float(rng.uniform(0.5, 1.0)),
                int(rng.integers(1, 4)),
            )
        crease_blur = cv2.GaussianBlur(crease_layer, (0, 0), sigmaX=float(rng.uniform(1.0, 2.5)))
        crease_mask = crease_blur * (torso_mask.astype(np.float32) / 255.0)
        drop_l = float(rng.uniform(22.0, 75.0))
        canvas[:] = np.clip(
            canvas.astype(np.float32) - crease_mask[..., None] * drop_l,
            0.0,
            255.0,
        ).astype(np.uint8)

    elif kind == "white_shirt_shadow":
        # Compact dark chest shadow or bar smudge on white shirt (no 3-tooth comb structure)
        shadow_layer = np.zeros((h, w), dtype=np.float32)
        sw = max_dim * float(rng.uniform(0.07, 0.18))
        sh = sw / float(rng.uniform(1.1, 2.8))
        if rng.random() < 0.55:
            cv2.ellipse(
                shadow_layer,
                (round(chest_x), round(chest_y)),
                (max(2, round(sw * 0.5)), max(2, round(sh * 0.5))),
                math.degrees(angle_rad),
                0,
                360,
                1.0,
                -1,
            )
        else:
            rect = np.array(
                [[-sw / 2, -sh / 2], [sw / 2, -sh / 2], [sw / 2, sh / 2], [-sw / 2, sh / 2]],
                dtype=np.float32,
            )
            pts = _rotate_points(rect, (0.0, 0.0), angle_rad) + np.array([chest_x, chest_y])
            cv2.fillConvexPoly(shadow_layer, np.round(pts).astype(np.int32), 1.0)
        shadow_blur = cv2.GaussianBlur(shadow_layer, (0, 0), sigmaX=float(rng.uniform(0.8, 2.0)))
        shadow_mask = shadow_blur * (torso_mask.astype(np.float32) / 255.0)
        drop_l = float(rng.uniform(28.0, 88.0))
        canvas[:] = np.clip(
            canvas.astype(np.float32) - shadow_mask[..., None] * drop_l,
            0.0,
            255.0,
        ).astype(np.uint8)

    elif kind == "backpack_straps":
        # 1 or 2 dark backpack/bag straps running across shoulders/torso
        strap_val = int(rng.integers(14, 58))
        strap_col = (strap_val, strap_val + int(rng.integers(0, 8)), strap_val + int(rng.integers(0, 8)))
        shoulder_hw = float(person["shoulder_half_w"])  # type: ignore[arg-type]
        torso_hl = float(person["torso_half_len"])  # type: ignore[arg-type]
        overlay = canvas.copy()
        n_straps = int(rng.choice([1, 2], p=[0.35, 0.65]))
        sides = [-1.0, 1.0] if n_straps == 2 else [float(rng.choice([-1.0, 1.0]))]
        thickness = max(2, round(min_dim * float(rng.uniform(0.035, 0.065))))
        for s_side in sides:
            lat_off = right * (s_side * shoulder_hw * float(rng.uniform(0.32, 0.58)))
            p1 = np.array([chest_x, chest_y]) - fwd * (torso_hl * 1.1) + lat_off
            p2 = np.array([chest_x, chest_y]) + fwd * (torso_hl * 0.9) + lat_off * 0.85
            cv2.line(
                overlay,
                (round(float(p1[0])), round(float(p1[1]))),
                (round(float(p2[0])), round(float(p2[1]))),
                strap_col,
                thickness,
            )
        blend = (torso_mask.astype(np.float32) / 255.0) * float(rng.uniform(0.75, 0.98))
        canvas[:] = np.clip(
            canvas.astype(np.float32) * (1.0 - blend[..., None])
            + overlay.astype(np.float32) * blend[..., None],
            0,
            255,
        ).astype(np.uint8)

    elif kind == "plain_white_patch":
        # Blank white/light chest card (no black piano-key teeth)
        pw = max_dim * float(rng.uniform(0.08, 0.22))
        ph = pw / float(rng.uniform(1.2, 2.0))
        rect = np.array(
            [[-pw / 2, -ph / 2], [pw / 2, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]],
            dtype=np.float32,
        )
        pts = _rotate_points(rect, (0.0, 0.0), angle_rad) + np.array([chest_x, chest_y])
        val = int(rng.integers(205, 250))
        cv2.fillConvexPoly(canvas, np.round(pts).astype(np.int32), (val, val, val))
        if rng.random() < 0.45:
            cv2.polylines(canvas, [np.round(pts).astype(np.int32)], True, (40, 40, 40), 1)

    elif kind == "wrong_bar_count":
        # 2-stripe or 6-stripe / 7-stripe graphic (explicitly distinct from 3-tooth comb)
        patch_w = 120
        patch_h = 72
        patch = np.full((patch_h, patch_w, 3), 238, dtype=np.uint8)
        n_bars = int(rng.choice([2, 6, 7]))
        bar_step = patch_w / (2 * n_bars + 1)
        for i in range(n_bars):
            x1 = round((2 * i + 1) * bar_step)
            x2 = max(x1 + 2, round((2 * i + 2) * bar_step))
            patch[8 : patch_h - 8, x1:x2] = int(rng.integers(15, 45))

        tw = max_dim * float(rng.uniform(0.09, 0.24))
        th = tw * (patch_h / patch_w)
        rect = np.array(
            [[-tw / 2, -th / 2], [tw / 2, -th / 2], [tw / 2, th / 2], [-tw / 2, th / 2]],
            dtype=np.float32,
        )
        dst = (_rotate_points(rect, (0.0, 0.0), angle_rad) + np.array([chest_x, chest_y])).astype(
            np.float32
        )
        src = np.array(
            [[0, 0], [patch_w - 1, 0], [patch_w - 1, patch_h - 1], [0, patch_h - 1]],
            dtype=np.float32,
        )
        h_mat = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(patch, h_mat, (w, h), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(
            np.full((patch_h, patch_w), 255, dtype=np.uint8),
            h_mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
        )
        alpha = (mask.astype(np.float32) / 255.0) * float(rng.uniform(0.65, 0.95))
        canvas[:] = np.clip(
            canvas.astype(np.float32) * (1.0 - alpha[..., None])
            + warped.astype(np.float32) * alpha[..., None],
            0,
            255,
        ).astype(np.uint8)

    elif kind == "shirt_collar":
        # High-contrast V-neck / polo shirt collar flaps near neck/upper chest
        head_x, head_y = person["head_center"]  # type: ignore[misc]
        neck = np.array([head_x, head_y], dtype=np.float32) + fwd * float(person["head_rx"]) * 0.85  # type: ignore[arg-type]
        collar_col = (
            tuple(int(v) for v in rng.integers(205, 250, size=3))
            if str(person["shirt_tone"]) != "light"
            else tuple(int(v) for v in rng.integers(35, 115, size=3))
        )
        for side_s in (-1.0, 1.0):
            p1 = neck + right * (side_s * float(rng.uniform(4.0, 9.0)))
            p2 = neck + right * (side_s * float(rng.uniform(12.0, 20.0))) + fwd * float(rng.uniform(4.0, 11.0))
            p3 = neck + fwd * float(rng.uniform(11.0, 18.0)) + right * (side_s * 3.0)
            tri = np.round(np.stack([p1, p2, p3], axis=0)).astype(np.int32)
            cv2.fillConvexPoly(canvas, tri, collar_col)
            cv2.polylines(canvas, [tri], True, (30, 30, 30), 1)

    elif kind == "headset_glint":
        # Overhead headset band + metallic earcup / shoulder specular glint
        head_x, head_y = person["head_center"]  # type: ignore[misc]
        head_rx = float(person["head_rx"])  # type: ignore[arg-type]
        p_l = np.array([head_x, head_y]) - right * (head_rx * 0.95)
        p_r = np.array([head_x, head_y]) + right * (head_rx * 0.95)
        cv2.line(
            canvas,
            (round(p_l[0]), round(p_l[1])),
            (round(p_r[0]), round(p_r[1])),
            (40, 40, 45),
            2,
        )
        for ep in (p_l, p_r):
            cv2.circle(canvas, (round(ep[0]), round(ep[1])), int(rng.integers(3, 6)), (225, 230, 235), -1)
            cv2.circle(canvas, (round(ep[0]), round(ep[1])), int(rng.integers(2, 4)), (30, 30, 35), 1)

    elif kind == "collar_stripes":
        # Parallel stripes across torso/collar (like striped polo or plaid shirt)
        torso_mask = np.asarray(person["torso_mask"], dtype=np.uint8)
        overlay = canvas.copy()
        stripe_color = tuple(int(v) for v in rng.integers(180, 248, size=3))
        if str(person["shirt_tone"]) == "light":
            stripe_color = tuple(int(v) for v in rng.integers(25, 95, size=3))
        step = int(rng.integers(7, 15))
        for offset in range(-w, w, step):
            p1 = np.array([chest_x, chest_y]) + fwd * offset - right * w
            p2 = np.array([chest_x, chest_y]) + fwd * offset + right * w
            cv2.line(
                overlay,
                (round(p1[0]), round(p1[1])),
                (round(p2[0]), round(p2[1])),
                stripe_color,
                int(rng.integers(1, 3)),
            )
        blend = (torso_mask.astype(np.float32) / 255.0) * float(rng.uniform(0.35, 0.75))
        canvas[:] = np.clip(
            canvas.astype(np.float32) * (1.0 - blend[..., None])
            + overlay.astype(np.float32) * blend[..., None],
            0,
            255,
        ).astype(np.uint8)

    elif kind == "chest_logo":
        # Small graphic emblem or text strokes on chest
        color = (
            tuple(int(v) for v in rng.integers(185, 250, size=3))
            if str(person["shirt_tone"]) != "light"
            else tuple(int(v) for v in rng.integers(20, 110, size=3))
        )
        if rng.random() < 0.5:
            cv2.circle(
                canvas,
                (round(chest_x), round(chest_y)),
                int(rng.integers(4, 11)),
                color,
                int(rng.choice([-1, 1, 2])),
            )
        else:
            for row in (-3.0, 0.0, 3.0):
                span = float(rng.uniform(7.0, 18.0))
                p1 = np.array([chest_x, chest_y]) + fwd * row - right * (span * 0.5)
                p2 = np.array([chest_x, chest_y]) + fwd * row + right * (span * 0.5)
                cv2.line(
                    canvas,
                    (round(p1[0]), round(p1[1])),
                    (round(p2[0]), round(p2[1])),
                    color,
                    int(rng.integers(1, 3)),
                )

    elif kind == "lanyard":
        # V-shaped lanyard strap without a piano-key comb badge
        strap_color = tuple(int(v) for v in rng.integers(30, 230, size=3))
        neck = np.array([chest_x, chest_y]) - fwd * float(rng.uniform(12.0, 24.0))
        apex = np.array([chest_x, chest_y]) + fwd * float(rng.uniform(8.0, 18.0))
        left_neck = neck - right * float(rng.uniform(7.0, 14.0))
        right_neck = neck + right * float(rng.uniform(7.0, 14.0))
        cv2.line(
            canvas,
            (round(left_neck[0]), round(left_neck[1])),
            (round(apex[0]), round(apex[1])),
            strap_color,
            2,
        )
        cv2.line(
            canvas,
            (round(right_neck[0]), round(right_neck[1])),
            (round(apex[0]), round(apex[1])),
            strap_color,
            2,
        )

    else:
        # Pocket outline or button placket line
        line_color = (
            tuple(int(v) for v in rng.integers(150, 220, size=3))
            if str(person["shirt_tone"]) == "dark"
            else tuple(int(v) for v in rng.integers(35, 110, size=3))
        )
        p1 = np.array([chest_x, chest_y]) - fwd * 14.0
        p2 = np.array([chest_x, chest_y]) + fwd * 14.0
        cv2.line(
            canvas,
            (round(p1[0]), round(p1[1])),
            (round(p2[0]), round(p2[1])),
            line_color,
            1,
        )
        for k in (-8.0, 0.0, 8.0):
            pt = np.array([chest_x, chest_y]) + fwd * k
            cv2.circle(canvas, (round(pt[0]), round(pt[1])), 2, line_color, -1)


def _apply_motion_blur(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply directional linear motion blur kernel (3-9 px at native sensor scale)."""
    ksize = int(rng.choice([3, 5, 7, 9], p=[0.35, 0.35, 0.20, 0.10]))
    angle_deg = float(rng.uniform(0.0, 180.0))
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
    k_sum = float(kernel.sum())
    if k_sum > 1e-6:
        kernel /= k_sum
    return cv2.filter2D(img, -1, kernel)


def _apply_imaging_degradations(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply native-resolution CCTV motion blur, defocus, noise, and low-bitrate block compression."""
    out = img.copy()

    # Directional linear motion blur at native sensor resolution (3-9 px along random walking angle)
    if rng.random() < 0.65:
        out = _apply_motion_blur(out, rng)

    # Mild optical defocus at native sensor resolution
    if rng.random() < 0.55:
        sigma = float(rng.uniform(0.30, 0.95))
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)

    # Photometric jitter: contrast, brightness, and gamma
    out_f = out.astype(np.float32)
    contrast = float(rng.uniform(0.82, 1.22))
    brightness = float(rng.uniform(-20.0, 20.0))
    out_f = np.clip(out_f * contrast + brightness, 0.0, 255.0)

    gamma = float(rng.uniform(0.80, 1.25))
    out_f = np.power(out_f / 255.0, gamma) * 255.0

    # Sensor luminance + mild chroma noise at native scale
    luma_std = float(rng.uniform(1.5, 8.5))
    luma_noise = rng.normal(0.0, luma_std, size=(out_f.shape[0], out_f.shape[1], 1)).astype(np.float32)
    chroma_noise = rng.normal(0.0, luma_std * 0.35, size=out_f.shape).astype(np.float32)
    out_f += luma_noise + chroma_noise
    out = np.clip(out_f, 0.0, 255.0).astype(np.uint8)

    # Low-bitrate H.264/JPEG block compression at native scale (predominantly quality 25-58)
    if rng.random() < 0.85:
        jpeg_quality = int(rng.integers(25, 59))
    else:
        jpeg_quality = int(rng.integers(59, 83))
    ok, encoded = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if ok:
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is not None:
            out = decoded

    return out


def generate_overhead_person_roi(
    roi_size: int = 256,
    has_tag: bool = True,
    rng: np.random.Generator | None = None,
    ref_tag_bgr: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Synthesize a realistic 90-degree overhead person ROI and normalized YOLO tag boxes.

    Simulates the exact native overhead imaging chain: renders the person and badge onto a
    native-resolution canvas (w in [72, 145], h in [85, 185]), applies motion blur, defocus,
    sensor noise, and JPEG block compression at native scale, and then square-letterbox upscales
    via ``cv2.INTER_LINEAR`` to ``roi_size x roi_size`` matching ``crop_person_roi``.

    Args:
        roi_size: Output square ROI width/height in pixels (default 256).
        has_tag: If ``True``, composites a perspective-warped, 0-360° rotated piano-key
            staff name tag and returns ``[(cx, cy, w, h)]`` normalized to ``[0, 1]``.
            If ``False``, renders hard-negative distractors and returns ``[]``.
        rng: Optional NumPy random generator for deterministic reproducibility.
        ref_tag_bgr: Optional tightly cropped monochrome reference badge BGR image blended
            50/50 alongside procedural tags on positive samples.

    Returns:
        Tuple of ``(roi_bgr_uint8, boxes_xywh_norm)`` where ``roi_bgr_uint8`` has shape
        ``(roi_size, roi_size, 3)``.
    """
    if roi_size <= 0:
        raise ValueError(f"roi_size must be positive, got {roi_size}")

    gen = rng if rng is not None else np.random.default_rng()

    # Native overhead person bounding-box resolution (w in [72, 145], h in [85, 185])
    native_w = int(gen.integers(72, 146))
    native_h = int(gen.integers(85, 186))

    native_canvas = _sample_floor_background(native_h, native_w, gen)
    # Render cluttered office/retail margin furniture on BOTH positives and hard negatives
    margin_clutter_prob = 0.78 if has_tag else 0.90
    if gen.random() < margin_clutter_prob:
        _draw_margin_clutter(native_canvas, gen, intensity=1.0 if has_tag else 1.25)
    person = _draw_overhead_person(native_canvas, gen, has_tag=has_tag)

    tag_corners_native: np.ndarray | None = None
    if has_tag:
        tag_corners_native = _composite_piano_key_tag(
            native_canvas,
            person,
            gen,
            ref_tag_bgr=ref_tag_bgr,
        )
    else:
        _draw_hard_negative_distractor(native_canvas, person, gen)

    # Apply CCTV motion blur, defocus, noise, and JPEG block artifacts AT NATIVE SCALE first
    native_degraded = _apply_imaging_degradations(native_canvas, gen)

    # Exact crop_person_roi square-letterbox upscaling via cv2.INTER_LINEAR (INTER_AREA if downscaling)
    scale = roi_size / float(max(native_h, native_w))
    scaled_w = max(1, min(roi_size, round(native_w * scale)))
    scaled_h = max(1, min(roi_size, round(native_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(native_degraded, (scaled_w, scaled_h), interpolation=interp)

    # Match crop_person_roi zero padding (80%) plus standard letterbox gray (20%) for border invariance
    pad_val = 0 if gen.random() < 0.80 else 114
    roi = np.full((roi_size, roi_size, 3), pad_val, dtype=np.uint8)
    x_off = (roi_size - scaled_w) // 2
    y_off = (roi_size - scaled_h) // 2
    roi[y_off : y_off + scaled_h, x_off : x_off + scaled_w] = resized

    if not has_tag or tag_corners_native is None:
        return roi, []

    # Map native corner points through exact letterbox resize to tight normalized YOLO box
    scale_x = scaled_w / float(native_w)
    scale_y = scaled_h / float(native_h)
    corners_roi_x = tag_corners_native[:, 0] * scale_x + x_off
    corners_roi_y = tag_corners_native[:, 1] * scale_y + y_off

    x1 = float(np.clip(corners_roi_x.min(), 0.0, roi_size - 1.0))
    y1 = float(np.clip(corners_roi_y.min(), 0.0, roi_size - 1.0))
    x2 = float(np.clip(corners_roi_x.max(), x1 + 1.0, float(roi_size)))
    y2 = float(np.clip(corners_roi_y.max(), y1 + 1.0, float(roi_size)))

    cx = float(np.clip(((x1 + x2) * 0.5) / roi_size, 0.0, 1.0))
    cy = float(np.clip(((y1 + y2) * 0.5) / roi_size, 0.0, 1.0))
    bw = float(np.clip((x2 - x1) / roi_size, 1e-4, 1.0))
    bh = float(np.clip((y2 - y1) / roi_size, 1e-4, 1.0))

    # Clamp center so box corners stay strictly inside [0, 1]
    cx = float(np.clip(cx, bw * 0.5, 1.0 - bw * 0.5))
    cy = float(np.clip(cy, bh * 0.5, 1.0 - bh * 0.5))

    return roi, [(cx, cy, bw, bh)]
