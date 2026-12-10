"""Unit tests for Stage 2 pure ONNX Runtime tag verifier and ROI coordinate inversion."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.tag_verifier import (
    OnnxTagVerifier,
    TagDetection,
    enhance_light_roi,
    is_light_ring_around_box,
    is_light_torso_roi,
    map_roi_box_to_frame,
    passes_geometric_sanity,
    select_ort_providers,
)
from src.tracker import crop_person_roi


class _MockOrtSession:
    """Minimal mock mimicking onnxruntime.InferenceSession."""

    def __init__(self, output_tensor: np.ndarray, providers: list[str] | None = None) -> None:
        self._output = output_tensor
        self._providers = providers or ["CPUExecutionProvider"]
        self.last_input: np.ndarray | None = None

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="images")]

    def run(self, _output_names, feed_dict: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.last_input = feed_dict["images"]
        return [self._output]


def test_select_ort_providers_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cuda = SimpleNamespace(
        get_available_providers=lambda: [
            "AzureExecutionProvider",
            "CPUExecutionProvider",
            "CUDAExecutionProvider",
        ]
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_cuda)
    assert select_ort_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    fake_macos = SimpleNamespace(
        get_available_providers=lambda: [
            "CPUExecutionProvider",
            "CoreMLExecutionProvider",
        ]
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_macos)
    assert select_ort_providers() == ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    fake_cpu_only = SimpleNamespace(
        get_available_providers=lambda: ["AzureExecutionProvider"]
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_cpu_only)
    assert select_ort_providers() == ["CPUExecutionProvider"]


def test_parse_outputs_standard_and_transposed_with_nms() -> None:
    # 6 candidate boxes: two overlapping high-score boxes around (100, 120),
    # one separate lower-score box, and three below-threshold candidates.
    candidates_n5 = np.array(
        [
            [100.0, 120.0, 40.0, 20.0, 0.91],  # Top detection: xyxy = (80, 110, 120, 130)
            [102.0, 121.0, 38.0, 20.0, 0.78],  # Overlapping duplicate (suppressed by NMS)
            [200.0, 60.0, 30.0, 16.0, 0.62],   # Secondary non-overlapping detection
            [50.0, 50.0, 20.0, 20.0, 0.20],    # Below threshold
            [150.0, 150.0, 24.0, 18.0, 0.10],  # Below threshold
            [10.0, 10.0, 12.0, 12.0, 0.05],    # Below threshold
        ],
        dtype=np.float32,
    )
    tensor_1_5_n = candidates_n5.T[None, :, :]  # [1, 5, 6]
    tensor_1_n_5 = candidates_n5[None, :, :]    # [1, 6, 5]

    verifier = OnnxTagVerifier(
        model_path="unused.onnx",
        input_size=256,
        conf_threshold=0.35,
        iou_threshold=0.45,
        session=_MockOrtSession(tensor_1_5_n),
    )

    det_std = verifier.parse_outputs(tensor_1_5_n)
    det_trans = verifier.parse_outputs(tensor_1_n_5)

    for det in (det_std, det_trans):
        assert isinstance(det, TagDetection)
        assert det.prob == pytest.approx(0.91, abs=1e-5)
        assert det.roi_bbox_xyxy is not None
        assert det.roi_bbox_xyxy == pytest.approx((80.0, 110.0, 120.0, 130.0), abs=1e-4)
        assert det.frame_bbox_xyxy is None


def test_parse_outputs_below_threshold_returns_no_box() -> None:
    candidates_n5 = np.array(
        [
            [100.0, 100.0, 30.0, 15.0, 0.12],
            [140.0, 120.0, 25.0, 15.0, 0.28],
            [60.0, 80.0, 20.0, 10.0, 0.04],
            [180.0, 190.0, 20.0, 10.0, 0.19],
            [40.0, 40.0, 18.0, 10.0, 0.01],
            [200.0, 50.0, 20.0, 12.0, 0.09],
        ],
        dtype=np.float32,
    )
    verifier = OnnxTagVerifier(
        model_path="unused.onnx",
        input_size=256,
        conf_threshold=0.35,
        iou_threshold=0.45,
        session=_MockOrtSession(candidates_n5.T[None, :, :]),
    )
    det = verifier.parse_outputs(candidates_n5.T[None, :, :])
    assert det.roi_bbox_xyxy is None
    assert det.frame_bbox_xyxy is None
    assert det.prob == pytest.approx(0.28, abs=1e-5)


def test_map_roi_box_to_frame_inverse_letterbox_accuracy() -> None:
    # Paint a distinct white rectangle (the "tag") inside a wide person bbox, crop via crop_person_roi,
    # locate the white rectangle in ROI space, and verify map_roi_box_to_frame recovers the exact frame coords.
    frame = np.zeros((720, 960, 3), dtype=np.uint8)
    person_bbox = (220.0, 160.0, 420.0, 260.0)  # 200x100 wide person box
    tag_gt = (280, 190, 330, 215)               # Known tag location in full-frame coords
    frame[tag_gt[1] : tag_gt[3], tag_gt[0] : tag_gt[2]] = 255

    pad_ratio = 0.12
    roi_size = 256
    roi = crop_person_roi(frame, person_bbox, pad_ratio=pad_ratio, out_size=roi_size)

    ys, xs = np.where(roi[:, :, 0] > 200)
    assert len(xs) > 0 and len(ys) > 0
    roi_box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))

    recovered = map_roi_box_to_frame(
        roi_bbox_xyxy=roi_box,
        person_bbox_xyxy=person_bbox,
        frame_shape=frame.shape,
        pad_ratio=pad_ratio,
        roi_size=roi_size,
    )
    for rec_v, gt_v in zip(recovered, tag_gt):
        assert abs(rec_v - gt_v) <= 2.0


def test_predict_roi_preprocessing_and_frame_mapping() -> None:
    # Create BGR image where B=0, G=128, R=255 to verify BGR->RGB channel swap and /255 scaling.
    roi_bgr = np.zeros((256, 256, 3), dtype=np.uint8)
    roi_bgr[:, :, 1] = 128
    roi_bgr[:, :, 2] = 255

    raw = np.zeros((1, 5, 8), dtype=np.float32)
    raw[0, :, 3] = np.array([128.0, 128.0, 64.0, 32.0, 0.87], dtype=np.float32)

    mock_session = _MockOrtSession(raw, providers=["CPUExecutionProvider"])
    verifier = OnnxTagVerifier(
        model_path="unused.onnx",
        input_size=256,
        conf_threshold=0.35,
        iou_threshold=0.45,
        session=mock_session,
    )

    det = verifier.predict_roi(
        roi_bgr=roi_bgr,
        person_bbox_xyxy=(100.0, 100.0, 300.0, 300.0),
        frame_shape=(720, 960, 3),
        pad_ratio=0.0,
    )
    assert mock_session.last_input is not None
    assert mock_session.last_input.shape == (1, 3, 256, 256)
    assert mock_session.last_input.dtype == np.float32
    # RGB order: R=1.0, G=128/255, B=0.0
    assert mock_session.last_input[0, 0, 0, 0] == pytest.approx(1.0, abs=1e-5)
    assert mock_session.last_input[0, 1, 0, 0] == pytest.approx(128.0 / 255.0, abs=1e-4)
    assert mock_session.last_input[0, 2, 0, 0] == pytest.approx(0.0, abs=1e-5)

    assert det.prob == pytest.approx(0.87, abs=1e-5)
    assert det.roi_bbox_xyxy == pytest.approx((96.0, 112.0, 160.0, 144.0), abs=1e-4)
    # Center of a 200x200 box at (100,100)..(300,300) is (200,200); half-size (25, 12.5).
    assert det.frame_bbox_xyxy == pytest.approx((175.0, 187.5, 225.0, 212.5), abs=1e-3)


def test_passes_geometric_sanity_filters_clutter_slivers_and_margins() -> None:
    person_bbox = (200.0, 100.0, 320.0, 220.0)  # 120x120 person box; 5% inset -> [206..314, 106..214]
    valid_frame_box = (248.0, 150.0, 272.0, 166.0)  # Center (260, 158) well inside person

    # Valid overhead chest badge: 32x20 px in 256 ROI (ratios 0.125, 0.078; aspect 1.6)
    assert passes_geometric_sanity(
        roi_bbox_xyxy=(112.0, 118.0, 144.0, 138.0),
        frame_bbox_xyxy=valid_frame_box,
        person_bbox_xyxy=person_bbox,
        roi_size=256,
    )

    # Oversized desk/keyboard clutter: 100x80 px in 256 ROI (ratios 0.39, 0.31 > 0.25)
    assert not passes_geometric_sanity(
        roi_bbox_xyxy=(80.0, 80.0, 180.0, 160.0),
        frame_bbox_xyxy=valid_frame_box,
        person_bbox_xyxy=person_bbox,
        roi_size=256,
    )

    # Tiny noise speck: 6x6 px in 256 ROI (ratio 0.023 < 0.04)
    assert not passes_geometric_sanity(
        roi_bbox_xyxy=(125.0, 125.0, 131.0, 131.0),
        frame_bbox_xyxy=valid_frame_box,
        person_bbox_xyxy=person_bbox,
        roi_size=256,
    )

    # Extreme top-edge sliver: 34x10 px in 256 ROI (h_ratio 0.039 < 0.04 & aspect 3.4 > 2.30)
    assert not passes_geometric_sanity(
        roi_bbox_xyxy=(110.0, 2.0, 144.0, 12.0),
        frame_bbox_xyxy=valid_frame_box,
        person_bbox_xyxy=person_bbox,
        roi_size=256,
    )

    # Margin clutter: valid size/aspect in ROI, but frame center sits outside 5% inset of person_bbox
    margin_frame_box = (195.0, 150.0, 211.0, 166.0)  # Center x=203 < 206 inset bound
    assert not passes_geometric_sanity(
        roi_bbox_xyxy=(112.0, 118.0, 144.0, 138.0),
        frame_bbox_xyxy=margin_frame_box,
        person_bbox_xyxy=person_bbox,
        roi_size=256,
    )


def test_predict_roi_promotes_next_valid_chest_candidate() -> None:
    roi_bgr = np.full((256, 256, 3), 120, dtype=np.uint8)
    person_bbox = (200.0, 100.0, 320.0, 220.0)
    frame_shape = (720, 960, 3)

    # Candidate 0 (score 0.96): oversized desk clutter (90x80) -> MUST be rejected
    # Candidate 1 (score 0.91): outer-margin box at top-left edge (cx=12, cy=12) -> MUST be rejected
    # Candidate 2 (score 0.85): extreme top sliver (40x12, aspect 3.33) -> MUST be rejected
    # Candidate 3 (score 0.68): valid chest badge at ROI center (cx=128, cy=128, w=32, h=20) -> MUST be promoted!
    candidates_n5 = np.array(
        [
            [128.0, 128.0, 90.0, 80.0, 0.96],
            [12.0, 12.0, 22.0, 16.0, 0.91],
            [128.0, 10.0, 40.0, 12.0, 0.85],
            [128.0, 128.0, 32.0, 20.0, 0.68],
        ],
        dtype=np.float32,
    )
    raw = candidates_n5.T[None, :, :]  # [1, 5, 4]

    verifier = OnnxTagVerifier(
        model_path="unused.onnx",
        input_size=256,
        conf_threshold=0.45,
        iou_threshold=0.45,
        session=_MockOrtSession(raw),
    )
    det = verifier.predict_roi(
        roi_bgr=roi_bgr,
        person_bbox_xyxy=person_bbox,
        frame_shape=frame_shape,
        pad_ratio=0.12,
    )
    assert det.prob == pytest.approx(0.68, abs=1e-5)
    assert det.roi_bbox_xyxy == pytest.approx((112.0, 118.0, 144.0, 138.0), abs=1e-4)
    assert det.frame_bbox_xyxy is not None

    # When ONLY invalid candidates exist above threshold, return prob=0.0 and None boxes
    invalid_only = candidates_n5[:3].T[None, :, :]
    verifier_invalid = OnnxTagVerifier(
        model_path="unused.onnx",
        input_size=256,
        conf_threshold=0.45,
        iou_threshold=0.45,
        session=_MockOrtSession(invalid_only),
    )
    det_none = verifier_invalid.predict_roi(
        roi_bgr=roi_bgr,
        person_bbox_xyxy=person_bbox,
        frame_shape=frame_shape,
        pad_ratio=0.12,
    )
    assert det_none.prob == 0.0
    assert det_none.roi_bbox_xyxy is None
    assert det_none.frame_bbox_xyxy is None


def test_is_light_torso_roi_and_enhance_light_roi() -> None:
    # Dark shirt -> False
    dark_roi = np.full((256, 256, 3), 40, dtype=np.uint8)
    assert is_light_torso_roi(dark_roi, luma_threshold=140.0) is False

    # Bright central white torso surrounded by pitch-black corridor floor -> True
    light_center_roi = np.zeros((256, 256, 3), dtype=np.uint8)
    light_center_roi[64:192, 64:192] = 225
    assert is_light_torso_roi(light_center_roi, luma_threshold=140.0) is True

    # Bright outer margin (outside [15%:85%]) with dark torso occupying interior -> False
    dark_interior_roi = np.full((256, 256, 3), 230, dtype=np.uint8)
    dark_interior_roi[38:218, 38:218] = 35
    assert is_light_torso_roi(dark_interior_roi, luma_threshold=140.0) is False

    # Off-center white shirt in top third with dark trousers filling the ROI center -> True!
    off_center_top = np.full((256, 256, 3), 85, dtype=np.uint8)
    off_center_top[96:218, 50:206] = 30   # Dark trousers in center/lower region
    off_center_top[38:96, 56:200] = 225   # White shirt in upper third only
    assert is_light_torso_roi(off_center_top, luma_threshold=140.0) is True

    # Off-center white shirt in bottom third with dark center trousers -> True!
    off_center_bottom = np.full((256, 256, 3), 85, dtype=np.uint8)
    off_center_bottom[38:160, 50:206] = 30
    off_center_bottom[160:218, 56:200] = 225
    assert is_light_torso_roi(off_center_bottom, luma_threshold=140.0) is True

    # Enhance a washed-out white shirt with faint dark piano-key stripes
    washed_white = np.full((256, 256, 3), 240, dtype=np.uint8)
    washed_white[110:140, 110:116] = 205
    washed_white[110:140, 122:128] = 205
    washed_white[110:140, 134:140] = 205
    enhanced = enhance_light_roi(washed_white, clip_limit=3.5, tile_grid_size=8, gamma=1.35)
    assert enhanced.shape == (256, 256, 3)
    assert enhanced.dtype == np.uint8
    raw_gap = float(washed_white[120, 118, 0]) - float(washed_white[120, 112, 0])
    enh_gap = float(enhanced[120, 118, 0]) - float(enhanced[120, 112, 0])
    assert enh_gap > raw_gap


def test_is_light_ring_around_box_distinguishes_white_vs_dark_shirt() -> None:
    # Dark-shirt person standing on a bright white floor: local ring around chest tag is DARK -> False
    frame_dark_shirt = np.full((300, 300, 3), 235, dtype=np.uint8)
    frame_dark_shirt[80:220, 90:210] = 35  # Dark shirt torso
    tag_box = (135.0, 135.0, 165.0, 155.0)
    frame_dark_shirt[135:155, 135:165] = 240  # Bright white badge on dark shirt
    assert is_light_ring_around_box(frame_dark_shirt, tag_box, luma_threshold=140.0) is False

    # White-shirt person over dark corridor floor & dark trousers: local ring around chest tag is WHITE -> True
    frame_white_shirt = np.full((300, 300, 3), 30, dtype=np.uint8)
    frame_white_shirt[100:185, 105:195] = 225  # Bright white shirt
    frame_white_shirt[135:155, 135:165] = 45   # Dark comb pixels inside tag box
    assert is_light_ring_around_box(frame_white_shirt, tag_box, luma_threshold=140.0) is True


def test_dual_view_light_shirt_fallback_triggers_only_on_bright_rois_and_enforces_sanity() -> None:
    class _SequentialMockOrtSession:
        def __init__(self, outputs: list[np.ndarray]) -> None:
            self._outputs = outputs
            self.call_count = 0

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="images")]

        def run(self, _output_names, _feed_dict: dict[str, np.ndarray]) -> list[np.ndarray]:
            idx = min(self.call_count, len(self._outputs) - 1)
            self.call_count += 1
            return [self._outputs[idx]]

    person_bbox = (200.0, 100.0, 320.0, 220.0)
    frame_shape = (720, 960, 3)

    raw_miss = np.array([[128.0, 128.0, 32.0, 20.0, 0.18]], dtype=np.float32).T[None, :, :]
    enh_valid = np.array([[128.0, 128.0, 32.0, 20.0, 0.40]], dtype=np.float32).T[None, :, :]
    enh_invalid_clutter = np.array([[128.0, 128.0, 110.0, 90.0, 0.92]], dtype=np.float32).T[None, :, :]

    dark_roi = np.full((256, 256, 3), 40, dtype=np.uint8)
    bright_roi = np.full((256, 256, 3), 230, dtype=np.uint8)

    # 1. Dark ROI: must NOT trigger CLAHE fallback (only 1 inference call).
    sess_dark = _SequentialMockOrtSession([raw_miss, enh_valid])
    verifier_dark = OnnxTagVerifier(
        model_path="unused.onnx",
        conf_threshold=0.45,
        light_shirt_tag_conf_threshold=0.35,
        enable_light_shirt_clahe=True,
        session=sess_dark,
    )
    det_dark = verifier_dark.detect(dark_roi, person_bbox, frame_shape, pad_ratio=0.12)
    assert sess_dark.call_count == 1
    assert det_dark.roi_bbox_xyxy is None

    # 2. Bright ROI with CLAHE disabled: must NOT trigger fallback.
    sess_disabled = _SequentialMockOrtSession([raw_miss, enh_valid])
    verifier_disabled = OnnxTagVerifier(
        model_path="unused.onnx",
        conf_threshold=0.45,
        light_shirt_tag_conf_threshold=0.35,
        enable_light_shirt_clahe=False,
        session=sess_disabled,
    )
    det_disabled = verifier_disabled.detect(bright_roi, person_bbox, frame_shape, pad_ratio=0.12)
    assert sess_disabled.call_count == 1
    assert det_disabled.roi_bbox_xyxy is None

    # 3. Bright ROI with CLAHE enabled: triggers 2nd pass and recovers valid 0.40 tag (>= 0.35).
    sess_bright = _SequentialMockOrtSession([raw_miss, enh_valid])
    verifier_bright = OnnxTagVerifier(
        model_path="unused.onnx",
        conf_threshold=0.45,
        light_shirt_tag_conf_threshold=0.35,
        enable_light_shirt_clahe=True,
        session=sess_bright,
    )
    det_bright = verifier_bright.detect(bright_roi, person_bbox, frame_shape, pad_ratio=0.12)
    assert sess_bright.call_count == 2
    assert det_bright.prob == pytest.approx(0.40, abs=1e-5)
    assert det_bright.roi_bbox_xyxy is not None
    assert det_bright.frame_bbox_xyxy is not None

    # 4. Bright ROI where enhanced pass outputs oversized clutter -> rejected by geometric sanity!
    sess_clutter = _SequentialMockOrtSession([raw_miss, enh_invalid_clutter])
    verifier_clutter = OnnxTagVerifier(
        model_path="unused.onnx",
        conf_threshold=0.45,
        light_shirt_tag_conf_threshold=0.35,
        enable_light_shirt_clahe=True,
        session=sess_clutter,
    )
    det_clutter = verifier_clutter.detect(bright_roi, person_bbox, frame_shape, pad_ratio=0.12)
    assert sess_clutter.call_count == 2
    assert det_clutter.roi_bbox_xyxy is None
    assert det_clutter.frame_bbox_xyxy is None
