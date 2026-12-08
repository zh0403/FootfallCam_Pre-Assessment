"""Fast unit tests for Stage 1 configuration, ROI cropping, and ByteTrack tracking."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import supervision as sv

from src.config import PipelineConfig, select_device
from src.tracker import (
    OverheadPersonTracker,
    TrackObservation,
    crop_person_roi,
    inverse_rotate_boxes_xyxy,
)


class _MockUltralyticsDetector:
    """Mock detector returning scripted detections per frame without loading model weights."""

    def __init__(self, frame_boxes: list[list[tuple[float, float, float, float, float, int]]]) -> None:
        self._frame_boxes = frame_boxes
        self.calls: list[dict] = []
        self._step = 0

    def predict(self, **kwargs) -> list[dict]:
        self.calls.append(kwargs)
        boxes = self._frame_boxes[self._step] if self._step < len(self._frame_boxes) else []
        self._step += 1
        return [{"boxes": boxes}]


def _fake_from_ultralytics(result: dict) -> sv.Detections:
    """Convert mocked detector payload into supervision.Detections."""
    rows = result["boxes"]
    if not rows:
        return sv.Detections.empty()

    xyxy = np.array([r[:4] for r in rows], dtype=np.float32)
    confidence = np.array([r[4] for r in rows], dtype=np.float32)
    class_id = np.array([r[5] for r in rows], dtype=int)
    return sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)


def test_select_device_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cuda = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_cuda)
    assert select_device() == "cuda"

    fake_mps = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_mps)
    assert select_device() == "mps"

    fake_cpu = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_cpu)
    assert select_device() == "cpu"


def test_pipeline_config_defaults() -> None:
    cfg = PipelineConfig()
    assert cfg.person_model == "yolo11s.pt"
    assert cfg.person_imgsz == 640
    assert cfg.person_conf == 0.20
    assert cfg.person_iou == 0.50
    assert cfg.enable_rotation_tta is True
    assert cfg.tta_nms_iou == 0.50
    assert cfg.track_activation_threshold == 0.20
    assert cfg.lost_track_buffer == 45
    assert cfg.minimum_matching_threshold == 0.80
    assert cfg.minimum_consecutive_frames == 1
    assert cfg.roi_size == 256
    assert cfg.roi_pad_ratio == 0.12
    assert cfg.tag_model_path == "models/tag_verifier.onnx"
    assert cfg.tag_conf_threshold == 0.45
    assert cfg.tag_iou_threshold == 0.45
    assert cfg.enable_light_shirt_clahe is True
    assert cfg.light_shirt_luma_threshold == 140.0
    assert cfg.clahe_clip_limit == 3.5
    assert cfg.clahe_tile_grid_size == 8
    assert cfg.clahe_gamma == 1.35
    assert cfg.light_shirt_tag_conf_threshold == 0.35
    assert cfg.person_inner_margin_ratio == 0.05
    assert cfg.tag_min_roi_ratio == 0.04
    assert cfg.tag_max_roi_ratio == 0.25
    assert cfg.tag_min_aspect == 0.45
    assert cfg.tag_max_aspect == 2.30
    assert cfg.tag_eval_stride == 2
    assert cfg.tag_prior_prob == 0.08
    assert cfg.log_odds_threshold == 4.0
    assert cfg.min_peak_tag_prob == 0.60
    assert cfg.min_track_travel_px == 40.0
    assert cfg.min_positive_frames == 3
    assert cfg.fusion_window_frames == 45
    assert cfg.max_gap_interp_frames == 10
    assert cfg.max_stitch_gap_frames == 18
    assert cfg.max_stitch_speed_px_per_frame == 35.0
    assert cfg.min_staff_track_frames == 5


def test_crop_person_roi_shape_and_letterbox_aspect_ratio() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Paint a wide horizontal rectangle (200x50) white to verify letterbox padding on top/bottom.
    frame[100:150, 200:400] = 255

    roi = crop_person_roi(frame, (200.0, 100.0, 400.0, 150.0), pad_ratio=0.0, out_size=256)
    assert roi.shape == (256, 256, 3)
    assert roi.dtype == np.uint8

    # Top and bottom letterbox bars should remain black, while center horizontal band is white.
    assert np.all(roi[:90, :, :] == 0)
    assert np.all(roi[-90:, :, :] == 0)
    assert np.all(roi[120:136, 10:246, :] == 255)


def test_crop_person_roi_boundary_clamping() -> None:
    frame = np.full((200, 300, 3), 180, dtype=np.uint8)

    # Box extends outside both negative and positive frame boundaries.
    roi_tl = crop_person_roi(frame, (-40.0, -25.0, 60.0, 55.0), pad_ratio=0.25, out_size=256)
    assert roi_tl.shape == (256, 256, 3)
    assert roi_tl.max() == 180

    roi_br = crop_person_roi(frame, (250.0, 160.0, 380.0, 260.0), pad_ratio=0.25, out_size=256)
    assert roi_br.shape == (256, 256, 3)
    assert roi_br.max() == 180

    # Completely out-of-bounds box returns a valid zero-filled square crop.
    roi_oob = crop_person_roi(frame, (400.0, 300.0, 450.0, 350.0), pad_ratio=0.12, out_size=256)
    assert roi_oob.shape == (256, 256, 3)
    assert np.all(roi_oob == 0)


def test_tracker_centroid_math_and_persistent_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sv.Detections, "from_ultralytics", staticmethod(_fake_from_ultralytics))

    # Two moving people across 7 consecutive frames plus one non-person distraction (class 2).
    num_frames = 7
    scripted_frames = [
        [
            (100.0 + i * 4.0, 100.0 + i * 2.0, 160.0 + i * 4.0, 180.0 + i * 2.0, 0.92, 0),
            (400.0 - i * 3.0, 220.0 + i * 3.0, 470.0 - i * 3.0, 300.0 + i * 3.0, 0.88, 0),
            (10.0, 10.0, 50.0, 50.0, 0.95, 2),  # Non-person class should be filtered out.
        ]
        for i in range(num_frames)
    ]

    detector = _MockUltralyticsDetector(scripted_frames)
    tracker = OverheadPersonTracker(
        config=PipelineConfig(person_conf=0.20, enable_rotation_tta=False),
        device="cpu",
        fps=25.0,
        detector=detector,
    )

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    ids_per_frame: list[list[int]] = []
    obs_per_frame: list[list[TrackObservation]] = []

    for frame_idx in range(num_frames):
        observations = tracker.process_frame(frame, frame_idx=frame_idx, fps=25.0)
        obs_per_frame.append(observations)
        ids_per_frame.append([obs.track_id for obs in observations])

    # Confirm detector was called with COCO person class [0] only.
    assert all(call["classes"] == [0] for call in detector.calls)

    # Confirm 2 persistent track IDs are maintained once activated (minimum_consecutive_frames=3).
    active_frames = [i for i, obs in enumerate(obs_per_frame) if len(obs) == 2]
    assert len(active_frames) >= 4
    baseline_ids = ids_per_frame[active_frames[0]]
    assert len(set(baseline_ids)) == 2
    for idx in active_frames[1:]:
        assert ids_per_frame[idx] == baseline_ids

    # Verify centroid and timestamp math on the last frame.
    last_frame_idx = num_frames - 1
    expected_centroids = {
        (130.0 + last_frame_idx * 4.0, 140.0 + last_frame_idx * 2.0),
        (435.0 - last_frame_idx * 3.0, 260.0 + last_frame_idx * 3.0),
    }
    actual_centroids = {
        (round(obs.centroid_xy[0], 1), round(obs.centroid_xy[1], 1))
        for obs in obs_per_frame[last_frame_idx]
    }
    assert actual_centroids == expected_centroids
    for obs in obs_per_frame[last_frame_idx]:
        assert obs.frame_idx == last_frame_idx
        assert obs.timestamp_sec == pytest.approx(last_frame_idx / 25.0)
        assert obs.conf > 0.8


def test_tracker_bytetrack_init_and_reset_tracker(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded_kwargs: list[dict] = []
    real_bytetrack = sv.ByteTrack

    def _spy_bytetrack(**kwargs):
        recorded_kwargs.append(kwargs)
        return real_bytetrack(**kwargs)

    monkeypatch.setattr(sv, "ByteTrack", _spy_bytetrack)

    cfg = PipelineConfig(
        track_activation_threshold=0.30,
        lost_track_buffer=60,
        minimum_matching_threshold=0.82,
        minimum_consecutive_frames=4,
    )
    detector = _MockUltralyticsDetector([])
    tracker = OverheadPersonTracker(config=cfg, device="cpu", fps=29.97, detector=detector)

    assert tracker.fps == pytest.approx(29.97)
    assert len(recorded_kwargs) == 1
    assert recorded_kwargs[0] == {
        "track_activation_threshold": 0.30,
        "lost_track_buffer": 60,
        "minimum_matching_threshold": 0.82,
        "frame_rate": 30,
        "minimum_consecutive_frames": 4,
    }

    first_instance = tracker.tracker
    tracker.reset_tracker(fps=15.0)
    assert tracker.fps == pytest.approx(15.0)
    assert tracker.tracker is not first_instance
    assert len(recorded_kwargs) == 2
    assert recorded_kwargs[1]["frame_rate"] == 15
    assert recorded_kwargs[1]["lost_track_buffer"] == 60
    assert recorded_kwargs[1]["minimum_consecutive_frames"] == 4


def test_inverse_rotate_boxes_xyxy_exact_roundtrip() -> None:
    orig_w, orig_h = 960, 720
    gt_box = (180, 460, 310, 620)  # Lower-left region on non-square frame
    canvas = np.zeros((orig_h, orig_w), dtype=np.uint8)
    canvas[gt_box[1] : gt_box[3], gt_box[0] : gt_box[2]] = 255

    rotations = [
        (0, None),
        (90, cv2.ROTATE_90_CLOCKWISE),
        (180, cv2.ROTATE_180),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
    ]
    for angle_cw, rot_code in rotations:
        rotated = canvas if rot_code is None else cv2.rotate(canvas, rot_code)
        ys, xs = np.where(rotated == 255)
        rot_box = np.array(
            [[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]],
            dtype=np.float32,
        )
        recovered = inverse_rotate_boxes_xyxy(rot_box, angle_cw=angle_cw, orig_w=orig_w, orig_h=orig_h)
        assert recovered.shape == (1, 4)
        assert recovered[0] == pytest.approx(gt_box, abs=1e-4)
        assert 0.0 <= recovered[0, 0] < recovered[0, 2] <= orig_w
        assert 0.0 <= recovered[0, 1] < recovered[0, 3] <= orig_h

    # Empty input and invalid angle handling
    empty = inverse_rotate_boxes_xyxy(np.empty((0, 4), dtype=np.float32), 90, orig_w, orig_h)
    assert empty.shape == (0, 4)
    with pytest.raises(ValueError):
        inverse_rotate_boxes_xyxy(np.array([[10, 10, 50, 50]], dtype=np.float32), 45, orig_w, orig_h)


def test_tracker_batched_4way_tta_nms_fusion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sv.Detections, "from_ultralytics", staticmethod(_fake_from_ultralytics))

    orig_w, orig_h = 960, 720
    # Person A in upper half: detected in 0 deg (conf 0.90) AND 90 deg CW (conf 0.72, should be NMS-merged).
    # Person B in lower half (upside down): missed in 0 deg, detected ONLY in 180 deg (conf 0.86) and 270 deg (conf 0.65).
    box_a = (200.0, 100.0, 300.0, 220.0)
    box_b = (500.0, 480.0, 620.0, 620.0)

    # Forward rotate box_a by 90 CW: x' = orig_h - y, y' = x
    box_a_90 = (orig_h - box_a[3], box_a[0], orig_h - box_a[1], box_a[2])
    # Forward rotate box_b by 180: x' = orig_w - x, y' = orig_h - y
    box_b_180 = (orig_w - box_b[2], orig_h - box_b[3], orig_w - box_b[0], orig_h - box_b[1])
    # Forward rotate box_b by 270 CW (90 CCW): x' = y, y' = orig_w - x
    box_b_270 = (box_b[1], orig_w - box_b[2], box_b[3], orig_w - box_b[0])

    class _MockBatchedTTADetector:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def predict(self, **kwargs) -> list[dict]:
            self.calls.append(kwargs)
            assert isinstance(kwargs["source"], list)
            assert len(kwargs["source"]) == 4
            return [
                {"boxes": [(*box_a, 0.90, 0), (10.0, 10.0, 40.0, 40.0, 0.99, 2)]},  # 0 deg
                {"boxes": [(*box_a_90, 0.72, 0)]},                                   # 90 deg CW
                {"boxes": [(*box_b_180, 0.86, 0)]},                                  # 180 deg
                {"boxes": [(*box_b_270, 0.65, 0)]},                                  # 270 deg CW
            ]

    detector = _MockBatchedTTADetector()
    tracker = OverheadPersonTracker(
        config=PipelineConfig(enable_rotation_tta=True, tta_nms_iou=0.50),
        device="cpu",
        fps=25.0,
        detector=detector,
    )

    frame = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
    obs = tracker.process_frame(frame, frame_idx=0, fps=25.0)

    # Single batched call per frame with 4 views, FP32 on CPU, and COCO person class [0] only
    assert len(detector.calls) == 1
    assert detector.calls[0]["classes"] == [0]
    assert detector.calls[0]["half"] is False
    assert detector.calls[0]["source"][0].shape == (orig_h, orig_w, 3)
    assert detector.calls[0]["source"][1].shape == (orig_w, orig_h, 3)
    assert detector.calls[0]["source"][2].shape == (orig_h, orig_w, 3)
    assert detector.calls[0]["source"][3].shape == (orig_w, orig_h, 3)

    # Exactly 2 fused detections (duplicates merged by NMS, non-person filtered out)
    assert len(obs) == 2
    boxes_out = sorted(obs, key=lambda o: o.centroid_xy[1])
    assert boxes_out[0].bbox_xyxy == pytest.approx(box_a, abs=1e-3)
    assert boxes_out[0].conf == pytest.approx(0.90, abs=1e-4)
    assert boxes_out[1].bbox_xyxy == pytest.approx(box_b, abs=1e-3)
    assert boxes_out[1].conf == pytest.approx(0.86, abs=1e-4)
