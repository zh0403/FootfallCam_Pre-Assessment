"""Stage 2 synthetic domain randomization engine for overhead piano-key staff name tags.

Generates zero-leakage synthetic 90-degree top-down person ROIs with procedurally
rendered piano-key fiducial badges, 3D perspective warps, full 0-360 degree rotations,
realistic shirt contrast blending, imaging degradations, and hard-negative distractors.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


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


def _sample_shirt_color(rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Sample realistic overhead shirt BGR color heavily weighting dark/black and white/light."""
    roll = float(rng.random())
    if roll < 0.32:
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
    elif roll < 0.64:
        # Pure white / off-white / light cool grey
        base = int(rng.integers(198, 248))
        color = np.array(
            [
                base + int(rng.integers(-10, 10)),
                base + int(rng.integers(-8, 8)),
                base + int(rng.integers(-10, 8)),
            ],
            dtype=np.float32,
        )
        tone = "light"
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
    return np.clip(color, 6.0, 252.0), tone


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
) -> dict[str, object]:
    """Draw a realistic 90-degree overhead person silhouette onto ``canvas`` in-place.

    Returns geometry metadata (torso mask, chest center, body angle, shirt color/tone,
    torso width/height) for placing either a staff tag or hard-negative distractors.
    """
    h, w = canvas.shape[:2]
    cx = w * float(rng.uniform(0.45, 0.55))
    cy = h * float(rng.uniform(0.45, 0.55))
    body_angle_deg = float(rng.uniform(0.0, 360.0))
    body_angle_rad = math.radians(body_angle_deg)

    # Unit vectors: forward (from head toward chest/front) and right (shoulder axis)
    fwd = np.array([math.cos(body_angle_rad), math.sin(body_angle_rad)], dtype=np.float32)
    right = np.array([-math.sin(body_angle_rad), math.cos(body_angle_rad)], dtype=np.float32)

    min_dim = float(min(w, h))
    shoulder_half_w = min_dim * float(rng.uniform(0.27, 0.38))
    torso_half_len = min_dim * float(rng.uniform(0.24, 0.35))
    shirt_color, shirt_tone = _sample_shirt_color(rng)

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

    # Chest placement center: in front of head on the torso
    chest_fwd = torso_half_len * float(rng.uniform(0.08, 0.48))
    chest_lat = shoulder_half_w * float(rng.uniform(-0.36, 0.36))
    chest_center = (
        cx + float(fwd[0] * chest_fwd + right[0] * chest_lat),
        cy + float(fwd[1] * chest_fwd + right[1] * chest_lat),
    )

    return {
        "torso_mask": torso_mask,
        "chest_center": chest_center,
        "body_angle_deg": body_angle_deg,
        "fwd": fwd,
        "right": right,
        "shirt_color": shirt_color,
        "shirt_tone": shirt_tone,
        "shoulder_half_w": shoulder_half_w,
        "torso_half_len": torso_half_len,
    }


def _composite_piano_key_tag(
    canvas: np.ndarray,
    person: dict[str, object],
    rng: np.random.Generator,
) -> np.ndarray:
    """Warp and composite a piano-key tag onto the overhead person's chest.

    Returns the 4 warped corner points ``(4, 2)`` in ``canvas`` pixel coordinates.
    """
    h, w = canvas.shape[:2]
    aspect = float(rng.uniform(1.48, 1.74))
    tag_src_w = 160
    tag_src_h = max(48, round(tag_src_w / aspect))
    tag_img = render_piano_key_tag(width=tag_src_w, height=tag_src_h).astype(np.float32)

    # Subtle tag print & exposure variation before warping
    tag_img *= float(rng.uniform(0.88, 1.06))
    tag_img += float(rng.uniform(-10.0, 12.0))
    tag_img = np.clip(tag_img, 0.0, 255.0)

    # Realistic overhead scale: 14-44 px width on the ~90-150 px native canvas
    max_feasible_w = min(44.0, float(min(w, h)) * 0.40)
    min_feasible_w = min(14.0, max_feasible_w * 0.65)
    target_w = float(rng.uniform(min_feasible_w, max(min_feasible_w + 1.0, max_feasible_w)))
    # Foreshortening from overhead chest slope (vertical compression)
    foreshorten_y = float(rng.uniform(0.68, 1.06))
    target_h = (target_w / aspect) * foreshorten_y

    # Full 0-360 degree rotation (body_angle is uniform [0, 360) + chest yaw jitter)
    body_angle_deg = float(person["body_angle_deg"])  # type: ignore[arg-type]
    if rng.random() < 0.80:
        # Tag horizontal axis roughly perpendicular to body heading (across chest)
        tag_angle_deg = (body_angle_deg + 90.0 + float(rng.uniform(-40.0, 40.0))) % 360.0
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
    persp_jitter_x = rng.uniform(-0.14, 0.14, size=4).astype(np.float32) * hw
    persp_jitter_y = rng.uniform(-0.14, 0.14, size=4).astype(np.float32) * hh
    warped_local = base_corners + np.stack([persp_jitter_x, persp_jitter_y], axis=-1)

    # Rotate into full 0-360 orientation and place at chest center clamped safely inside frame
    rot_corners = _rotate_points(warped_local, (0.0, 0.0), tag_angle_rad)
    min_rx, min_ry = float(rot_corners[:, 0].min()), float(rot_corners[:, 1].min())
    max_rx, max_ry = float(rot_corners[:, 0].max()), float(rot_corners[:, 1].max())

    margin = 3.0
    chest_x, chest_y = person["chest_center"]  # type: ignore[misc]
    low_x = margin - min_rx
    high_x = (w - 1.0 - margin) - max_rx
    low_y = margin - min_ry
    high_y = (h - 1.0 - margin) - max_ry

    if high_x < low_x:
        place_x = w * 0.5
    else:
        place_x = float(np.clip(chest_x, low_x, high_x))

    if high_y < low_y:
        place_y = h * 0.5
    else:
        place_y = float(np.clip(chest_y, low_y, high_y))

    dst_corners = rot_corners + np.array([place_x, place_y], dtype=np.float32)
    dst_corners[:, 0] = np.clip(dst_corners[:, 0], 1.0, w - 2.0)
    dst_corners[:, 1] = np.clip(dst_corners[:, 1], 1.0, h - 2.0)

    # Pre-filter high-res tag before downsampling perspective warp to avoid aliasing
    downsample_ratio = max(1.0, tag_src_w / max(1.0, target_w))
    pre_sigma = max(0.3, 0.35 * downsample_ratio)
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
    # Soft feather edges slightly
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.55)

    # Realistic shirt-dependent contrast blending
    canvas_f = canvas.astype(np.float32)
    shirt_tone = str(person["shirt_tone"])
    mask_bool = alpha > 0.15
    local_bg_lum = (
        float(np.mean(canvas_f[mask_bool])) if np.any(mask_bool) else float(np.mean(canvas_f))
    )

    if shirt_tone == "light" or local_bg_lum > 175.0:
        # On white/light shirts, white tag background blends into shirt color so dark top bar
        # and 3 vertical teeth dominate (multiply-like blending with slight ambient lift).
        tag_norm = np.clip(warped_tag / 245.0, 0.0, 1.0)
        blended_tag = canvas_f * (0.18 + 0.82 * tag_norm)
        # Keep slight paper contrast near bright white slots
        paper_mix = float(rng.uniform(0.15, 0.45))
        effective_tag = blended_tag * (1.0 - paper_mix) + warped_tag * paper_mix
        out = canvas_f * (1.0 - alpha[..., None]) + effective_tag * alpha[..., None]
    elif shirt_tone == "dark" or local_bg_lum < 70.0:
        # On black/dark shirts, bright white slots dominate with subtle highlight bloom.
        bright_only = np.clip((warped_tag - 140.0) / 115.0, 0.0, 1.0) * alpha[..., None]
        bloom = cv2.GaussianBlur(bright_only, (0, 0), sigmaX=float(rng.uniform(0.8, 1.8)))
        bloom_strength = float(rng.uniform(18.0, 52.0))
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
    """Draw realistic non-staff chest/shirt distractors for hard-negative training."""
    kind = rng.choice(
        [
            "plain",
            "plain_white_patch",
            "wrong_bar_count",
            "collar_stripes",
            "chest_logo",
            "lanyard",
            "pocket_or_zipper",
        ],
        p=[0.18, 0.16, 0.20, 0.14, 0.12, 0.10, 0.10],
    )
    if kind == "plain":
        return

    h, w = canvas.shape[:2]
    chest_x, chest_y = person["chest_center"]  # type: ignore[misc]
    body_angle_deg = float(person["body_angle_deg"])  # type: ignore[arg-type]
    angle_rad = math.radians(body_angle_deg + 90.0 + float(rng.uniform(-25.0, 25.0)))
    fwd = np.asarray(person["fwd"], dtype=np.float32)
    right = np.asarray(person["right"], dtype=np.float32)

    if kind == "plain_white_patch":
        # Blank white/light rectangle (no black piano-key teeth)
        pw = float(rng.uniform(14.0, 36.0))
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
        # 2-bar or 6-bar / 7-bar stripe patch (explicitly distinct from 3-tooth piano-key)
        patch_w = 120
        patch_h = 72
        patch = np.full((patch_h, patch_w, 3), 238, dtype=np.uint8)
        n_bars = int(rng.choice([2, 6, 7]))
        bar_step = patch_w / (2 * n_bars + 1)
        for i in range(n_bars):
            x1 = round((2 * i + 1) * bar_step)
            x2 = max(x1 + 2, round((2 * i + 2) * bar_step))
            patch[8 : patch_h - 8, x1:x2] = int(rng.integers(15, 45))

        tw = float(rng.uniform(16.0, 38.0))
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
    """Apply directional linear motion blur kernel."""
    ksize = int(rng.choice([3, 5, 7]))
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
    """Apply realistic CCTV motion blur, defocus, photometric jitter, noise, and JPEG artifacts."""
    out = img.copy()

    if rng.random() < 0.45:
        out = _apply_motion_blur(out, rng)

    if rng.random() < 0.60:
        sigma = float(rng.uniform(0.35, 1.35))
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)

    # Photometric jitter: contrast, brightness, and gamma
    out_f = out.astype(np.float32)
    contrast = float(rng.uniform(0.80, 1.24))
    brightness = float(rng.uniform(-22.0, 22.0))
    out_f = np.clip(out_f * contrast + brightness, 0.0, 255.0)

    gamma = float(rng.uniform(0.78, 1.28))
    out_f = np.power(out_f / 255.0, gamma) * 255.0

    # Sensor noise
    noise_std = float(rng.uniform(1.5, 9.5))
    out_f += rng.normal(0.0, noise_std, size=out_f.shape).astype(np.float32)
    out = np.clip(out_f, 0.0, 255.0).astype(np.uint8)

    # JPEG compression artifacts (quality 30-80)
    jpeg_quality = int(rng.integers(30, 81))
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
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Synthesize a realistic 90-degree overhead person ROI and normalized YOLO tag boxes.

    Args:
        roi_size: Output square ROI width/height in pixels (default 256).
        has_tag: If ``True``, composites a perspective-warped, 0-360° rotated piano-key
            staff name tag and returns ``[(cx, cy, w, h)]`` normalized to ``[0, 1]``.
            If ``False``, renders hard-negative distractors and returns ``[]``.
        rng: Optional NumPy random generator for deterministic reproducibility.

    Returns:
        Tuple of ``(roi_bgr_uint8, boxes_xywh_norm)`` where ``roi_bgr_uint8`` has shape
        ``(roi_size, roi_size, 3)``.
    """
    if roi_size <= 0:
        raise ValueError(f"roi_size must be positive, got {roi_size}")

    gen = rng if rng is not None else np.random.default_rng()

    # Native overhead person bounding-box resolution (~90-150 px) before Stage 1 upscaling
    long_side = int(gen.integers(90, 151))
    if gen.random() < 0.65:
        aspect_ratio = float(gen.uniform(0.72, 1.32))
    else:
        aspect_ratio = 1.0

    if aspect_ratio >= 1.0:
        native_w = long_side
        native_h = max(64, round(long_side / aspect_ratio))
    else:
        native_h = long_side
        native_w = max(64, round(long_side * aspect_ratio))

    native_canvas = _sample_floor_background(native_h, native_w, gen)
    person = _draw_overhead_person(native_canvas, gen)

    tag_corners_native: np.ndarray | None = None
    if has_tag:
        tag_corners_native = _composite_piano_key_tag(native_canvas, person, gen)
    else:
        _draw_hard_negative_distractor(native_canvas, person, gen)

    # Replicate Stage 1 square letterbox upscaling (bilinear or bicubic)
    scale = roi_size / float(max(native_h, native_w))
    scaled_w = max(1, min(roi_size, round(native_w * scale)))
    scaled_h = max(1, min(roi_size, round(native_h * scale)))
    interp = int(gen.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    resized = cv2.resize(native_canvas, (scaled_w, scaled_h), interpolation=interp)

    roi = np.zeros((roi_size, roi_size, 3), dtype=np.uint8)
    x_off = (roi_size - scaled_w) // 2
    y_off = (roi_size - scaled_h) // 2
    roi[y_off : y_off + scaled_h, x_off : x_off + scaled_w] = resized

    # Apply degradations to the active region first, then JPEG-encode the full letterboxed ROI
    active = roi[y_off : y_off + scaled_h, x_off : x_off + scaled_w]
    roi[y_off : y_off + scaled_h, x_off : x_off + scaled_w] = _apply_imaging_degradations(
        active, gen
    )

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
