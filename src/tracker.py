"""Stage 1: Overhead person detection, ByteTrack MOT, and square-padded ROI crop extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import supervision as sv

from src.config import PipelineConfig, select_device


@dataclass(frozen=True)
class TrackObservation:
    """Single tracked person observation on one video frame."""

    frame_idx: int
    timestamp_sec: float
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    centroid_xy: tuple[float, float]
    conf: float


def crop_person_roi(
    frame: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    pad_ratio: float,
    out_size: int,
) -> np.ndarray:
    """Extract a padded person ROI and resize via square letterboxing to preserve aspect ratio.

    Args:
        frame: Source image array in HxWxC (or HxW) format.
        bbox_xyxy: Bounding box coordinates ``(x1, y1, x2, y2)`` in pixel space.
        pad_ratio: Fractional padding applied to each side relative to box width and height.
        out_size: Output square edge length in pixels.

    Returns:
        Square ``(out_size, out_size, C)`` (or ``(out_size, out_size)``) image array with
        zero-padded letterboxing.
    """
    if out_size <= 0:
        raise ValueError(f"out_size must be positive, got {out_size}")
    if frame.ndim not in (2, 3) or frame.size == 0:
        raise ValueError(f"Expected non-empty 2D or 3D frame, got shape {frame.shape}")

    img_h, img_w = frame.shape[:2]
    out_shape = (out_size, out_size, frame.shape[2]) if frame.ndim == 3 else (out_size, out_size)
    canvas = np.zeros(out_shape, dtype=frame.dtype)

    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    box_w = x2 - x1
    box_h = y2 - y1
    if box_w <= 0.0 or box_h <= 0.0:
        return canvas

    pad_ratio = max(0.0, float(pad_ratio))
    pad_x = box_w * pad_ratio
    pad_y = box_h * pad_ratio

    ix1 = max(0, min(img_w, math.floor(x1 - pad_x)))
    iy1 = max(0, min(img_h, math.floor(y1 - pad_y)))
    ix2 = max(0, min(img_w, math.ceil(x2 + pad_x)))
    iy2 = max(0, min(img_h, math.ceil(y2 + pad_y)))

    if ix2 <= ix1 or iy2 <= iy1:
        return canvas

    crop = frame[iy1:iy2, ix1:ix2]
    crop_h, crop_w = crop.shape[:2]
    scale = out_size / float(max(crop_h, crop_w))
    new_w = max(1, min(out_size, round(crop_w * scale)))
    new_h = max(1, min(out_size, round(crop_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    y_off = (out_size - new_h) // 2
    x_off = (out_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


class OverheadPersonTracker:
    """Top-down person detector and multi-object tracker using YOLO + ByteTrack."""

    PERSON_CLASS_ID = 0

    def __init__(
        self,
        config: PipelineConfig | None = None,
        device: str | None = None,
        fps: float = 25.0,
        detector: Any | None = None,
    ) -> None:
        self.config = config if config is not None else PipelineConfig()
        self.device = device if device is not None else select_device()
        self.fps = float(fps) if fps > 0 else 25.0

        if detector is not None:
            self.detector = detector
        else:
            from ultralytics import YOLO

            self.detector = YOLO(self.config.person_model)

        self.tracker: sv.ByteTrack
        self.reset_tracker(self.fps)

    def reset_tracker(self, fps: float = 25.0) -> None:
        """Reset ByteTrack state with configured parameters and dynamic video FPS."""
        self.fps = float(fps) if fps > 0 else 25.0
        self.tracker = sv.ByteTrack(
            track_activation_threshold=self.config.track_activation_threshold,
            lost_track_buffer=self.config.lost_track_buffer,
            minimum_matching_threshold=self.config.minimum_matching_threshold,
            frame_rate=max(1, round(self.fps)),
            minimum_consecutive_frames=self.config.minimum_consecutive_frames,
        )

    def _detect_persons(self, frame: np.ndarray) -> sv.Detections:
        """Run YOLO person detection (COCO class 0 only) and convert to supervision Detections."""
        results = self.detector.predict(
            source=frame,
            imgsz=self.config.person_imgsz,
            conf=self.config.person_conf,
            iou=self.config.person_iou,
            classes=[self.PERSON_CLASS_ID],
            device=self.device,
            verbose=False,
        )
        if not results:
            return sv.Detections.empty()

        detections = sv.Detections.from_ultralytics(results[0])
        if len(detections) == 0:
            return detections

        if detections.class_id is not None:
            person_mask = detections.class_id == self.PERSON_CLASS_ID
            detections = detections[person_mask]
        return detections

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        fps: float,
    ) -> list[TrackObservation]:
        """Detect and track overhead people in a single BGR video frame."""
        detections = self._detect_persons(frame)
        tracked = self.tracker.update_with_detections(detections)

        if len(tracked) == 0 or tracked.tracker_id is None:
            return []

        timestamp_sec = frame_idx / fps if fps > 0 else 0.0
        observations: list[TrackObservation] = []

        for idx in range(len(tracked)):
            raw_tid = tracked.tracker_id[idx]
            if raw_tid is None:
                continue

            x1, y1, x2, y2 = (float(coord) for coord in tracked.xyxy[idx])
            centroid_xy = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            conf = (
                float(tracked.confidence[idx])
                if tracked.confidence is not None
                else 0.0
            )
            observations.append(
                TrackObservation(
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    track_id=int(raw_tid),
                    bbox_xyxy=(x1, y1, x2, y2),
                    centroid_xy=centroid_xy,
                    conf=conf,
                )
            )

        observations.sort(key=lambda obs: obs.track_id)
        return observations
