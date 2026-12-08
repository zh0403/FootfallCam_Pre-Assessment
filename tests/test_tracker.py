"""Fast unit tests for Stage 1 configuration, ROI cropping, and ByteTrack tracking."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import supervision as sv

from src.config import PipelineConfig, select_device
from src.tracker import OverheadPersonTracker, TrackObservation, crop_person_roi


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
    assert cfg.person_model == "yolo11m.pt"
    assert cfg.person_imgsz == 960
    assert cfg.person_conf == 0.20
    assert cfg.person_iou == 0.50
    assert cfg.track_activation_threshold == 0.25
    assert cfg.lost_track_buffer == 45
    assert cfg.minimum_matching_threshold == 0.80
    assert cfg.minimum_consecutive_frames == 3
    assert cfg.roi_size == 256
    assert cfg.roi_pad_ratio == 0.12
    assert cfg.tag_model_path == "models/tag_verifier.onnx"
    assert cfg.log_odds_threshold == 2.5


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
        config=PipelineConfig(person_conf=0.20),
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
