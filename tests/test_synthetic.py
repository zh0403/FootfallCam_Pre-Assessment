"""Fast unit tests for Stage 2 synthetic piano-key tag rendering and ROI generation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.synthetic import (
    generate_overhead_person_roi,
    load_reference_tag_template,
    render_piano_key_tag,
)


def test_render_piano_key_tag_shape_and_contrast() -> None:
    tag = render_piano_key_tag(width=160, height=100)
    assert tag.shape == (100, 160, 3)
    assert tag.dtype == np.uint8

    gray = tag[:, :, 0]
    # High monochrome contrast between dark bars and bright white badge background
    assert int(gray.max()) - int(gray.min()) > 200

    # Top bar (~18% height) should be dark across the width
    assert float(gray[:15, :].mean()) < 40.0

    # Mid-teeth row (~35% height) should contain exactly 3 dark interior teeth and 4 bright slots
    row = gray[35, 10:-10] < 100
    transitions = np.diff(row.astype(np.int8))
    dark_starts = np.where(transitions == 1)[0]
    dark_ends = np.where(transitions == -1)[0]
    assert len(dark_starts) == 3
    assert len(dark_ends) == 3

    # Lower white strip (~78% height) should be predominantly bright
    assert float(gray[70:88, 12:-12].mean()) > 190.0

    with pytest.raises(ValueError):
        render_piano_key_tag(width=12, height=12)


def test_load_reference_tag_template_cropped_and_shirt_embedded(tmp_path: Path) -> None:
    tag = render_piano_key_tag(width=80, height=50)

    # Case 1: already tightly cropped monochrome badge
    cropped_path = tmp_path / "cropped_badge.png"
    cv2.imwrite(str(cropped_path), tag)
    loaded_crop = load_reference_tag_template(cropped_path)
    assert loaded_crop.ndim == 3 and loaded_crop.shape[2] == 3
    assert loaded_crop.dtype == np.uint8
    assert 1.2 <= (loaded_crop.shape[1] / float(loaded_crop.shape[0])) <= 2.1

    # Case 2: monochrome badge worn on a colored polo shirt photo
    shirt_photo = np.full((260, 240, 3), (42, 118, 28), dtype=np.uint8)
    shirt_photo[95:145, 115:195] = tag
    photo_path = tmp_path / "shirt_photo.jpg"
    cv2.imwrite(str(photo_path), shirt_photo, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    extracted = load_reference_tag_template(photo_path)
    assert extracted.ndim == 3 and extracted.shape[2] == 3
    assert extracted.dtype == np.uint8
    assert 1.2 <= (extracted.shape[1] / float(extracted.shape[0])) <= 2.1
    # Monochrome output with dark top bar and bright lower strip
    assert float(extracted[:14, :, 0].mean()) < 75.0
    assert float(extracted[int(extracted.shape[0] * 0.68) :, 12:-12, 0].mean()) > 160.0

    with pytest.raises(FileNotFoundError):
        load_reference_tag_template(tmp_path / "missing_tag.png")


def test_generate_overhead_person_roi_positive_labels_and_360_containment() -> None:
    rng = np.random.default_rng(12345)
    for _ in range(60):
        roi, boxes = generate_overhead_person_roi(roi_size=256, has_tag=True, rng=rng)
        assert roi.shape == (256, 256, 3)
        assert roi.dtype == np.uint8
        assert len(boxes) == 1

        cx, cy, bw, bh = boxes[0]
        assert 0.0 <= cx <= 1.0
        assert 0.0 <= cy <= 1.0
        assert 0.0 < bw <= 1.0
        assert 0.0 < bh <= 1.0

        # Tight axis-aligned box after arbitrary 0-360° rotation + homography must stay in bounds
        x1 = cx - bw * 0.5
        x2 = cx + bw * 0.5
        y1 = cy - bh * 0.5
        y2 = cy + bh * 0.5
        assert x1 >= -1e-6
        assert y1 >= -1e-6
        assert x2 <= 1.0 + 1e-6
        assert y2 <= 1.0 + 1e-6
        assert bw >= 0.03 and bh >= 0.03
        # Native-scale synthesis keeps tight box scale strictly inside [0.06, 0.22]
        max_span = max(bw, bh)
        assert 0.06 <= max_span <= 0.22


def test_generate_overhead_person_roi_with_ref_tag_blending() -> None:
    ref_tag = render_piano_key_tag(width=160, height=100)
    rng = np.random.default_rng(2026)
    for _ in range(30):
        roi, boxes = generate_overhead_person_roi(
            roi_size=256,
            has_tag=True,
            rng=rng,
            ref_tag_bgr=ref_tag,
        )
        assert roi.shape == (256, 256, 3)
        assert roi.dtype == np.uint8
        assert len(boxes) == 1
        cx, cy, bw, bh = boxes[0]
        assert 0.06 <= max(bw, bh) <= 0.22
        assert 0.0 <= cx - bw * 0.5 and cx + bw * 0.5 <= 1.0 + 1e-6
        assert 0.0 <= cy - bh * 0.5 and cy + bh * 0.5 <= 1.0 + 1e-6


def test_generate_overhead_person_roi_hard_negatives_empty_labels() -> None:
    rng = np.random.default_rng(67890)
    for _ in range(30):
        roi, boxes = generate_overhead_person_roi(roi_size=256, has_tag=False, rng=rng)
        assert roi.shape == (256, 256, 3)
        assert roi.dtype == np.uint8
        assert boxes == []


def test_generate_overhead_person_roi_deterministic_with_seed() -> None:
    ref_tag = render_piano_key_tag(width=160, height=100)
    roi_a, boxes_a = generate_overhead_person_roi(
        roi_size=256, has_tag=True, rng=np.random.default_rng(77), ref_tag_bgr=ref_tag
    )
    roi_b, boxes_b = generate_overhead_person_roi(
        roi_size=256, has_tag=True, rng=np.random.default_rng(77), ref_tag_bgr=ref_tag
    )
    assert np.array_equal(roi_a, roi_b)
    assert boxes_a == boxes_b
