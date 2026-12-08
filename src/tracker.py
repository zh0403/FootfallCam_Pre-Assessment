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


def inverse_rotate_boxes_xyxy(
    boxes: np.ndarray,
    angle_cw: int,
    orig_w: int,
    orig_h: int,
) -> np.ndarray:
    """Map ``xyxy`` boxes from a clockwise-rotated view back into original image coordinates.

    Supports ``angle_cw`` in ``{0, 90, 180, 270}`` matching ``cv2.ROTATE_90_CLOCKWISE``,
    ``cv2.ROTATE_180``, and ``cv2.ROTATE_90_COUNTERCLOCKWISE``. Outputs are strictly clamped
    to ``[0, orig_w]`` and ``[0, orig_h]`` with ``x1 < x2`` and ``y1 < y2`` for valid boxes.
    """
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"orig_w and orig_h must be positive, got ({orig_w}, {orig_h})")
    if angle_cw not in (0, 90, 180, 270):
        raise ValueError(f"angle_cw must be one of (0, 90, 180, 270), got {angle_cw}")

    arr = np.asarray(boxes, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected boxes of shape (N, 4), got {arr.shape}")

    x1 = arr[:, 0]
    y1 = arr[:, 1]
    x2 = arr[:, 2]
    y2 = arr[:, 3]

    w_f = float(orig_w)
    h_f = float(orig_h)

    if angle_cw == 0:
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
    elif angle_cw == 90:
        # Forward 90 CW: x' = orig_h - y, y' = x  =>  x = y', y = orig_h - x'
        nx1 = y1
        nx2 = y2
        ny1 = h_f - x2
        ny2 = h_f - x1
    elif angle_cw == 180:
        # Forward 180: x' = orig_w - x, y' = orig_h - y
        nx1 = w_f - x2
        nx2 = w_f - x1
        ny1 = h_f - y2
        ny2 = h_f - y1
    else:  # 270 CW == 90 CCW
        # Forward 90 CCW: x' = y, y' = orig_w - x  =>  x = orig_w - y', y = x'
        nx1 = w_f - y2
        nx2 = w_f - y1
        ny1 = x1
        ny2 = x2

    ox1 = np.clip(np.minimum(nx1, nx2), 0.0, w_f)
    ox2 = np.clip(np.maximum(nx1, nx2), 0.0, w_f)
    oy1 = np.clip(np.minimum(ny1, ny2), 0.0, h_f)
    oy2 = np.clip(np.maximum(ny1, ny2), 0.0, h_f)
    return np.stack([ox1, oy1, ox2, oy2], axis=-1).astype(np.float32, copy=False)


def _class_agnostic_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> np.ndarray:
    """Apply greedy class-agnostic NMS to ``xyxy`` boxes and return kept indices."""
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = np.argsort(-scores, kind="mergesort")
    keep: list[int] = []

    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[idx], x1[rest])
        yy1 = np.maximum(y1[idx], y1[rest])
        xx2 = np.minimum(x2[idx], x2[rest])
        yy2 = np.minimum(y2[idx], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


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
        self.model = self.detector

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

    def _extract_person_detections(self, result: Any) -> sv.Detections:
        """Convert one Ultralytics result into COCO person-only supervision Detections."""
        detections = sv.Detections.from_ultralytics(result)
        if len(detections) == 0:
            return detections
        if detections.class_id is not None:
            person_mask = detections.class_id == self.PERSON_CLASS_ID
            detections = detections[person_mask]
        return detections

    def _detect_persons(self, frame: np.ndarray) -> sv.Detections:
        """Run YOLO person detection (single-view or batched 4-way rotational TTA)."""
        use_half = self.device == "cuda"
        if not self.config.enable_rotation_tta:
            results = self.model.predict(
                source=frame,
                imgsz=self.config.person_imgsz,
                conf=self.config.person_conf,
                iou=self.config.person_iou,
                classes=[self.PERSON_CLASS_ID],
                device=self.device,
                half=use_half,
                verbose=False,
            )
            if not results:
                return sv.Detections.empty()
            return self._extract_person_detections(results[0])

        orig_h, orig_w = frame.shape[:2]
        img_0 = frame
        img_90 = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        img_180 = cv2.rotate(frame, cv2.ROTATE_180)
        img_270 = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        angles_cw = (0, 90, 180, 270)

        results = self.model.predict(
            source=[img_0, img_90, img_180, img_270],
            classes=[self.PERSON_CLASS_ID],
            imgsz=self.config.person_imgsz,
            conf=self.config.person_conf,
            iou=self.config.person_iou,
            device=self.device,
            half=use_half,
            verbose=False,
        )
        if not results:
            return sv.Detections.empty()

        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []

        for result, angle_cw in zip(results, angles_cw):
            det = self._extract_person_detections(result)
            if len(det) == 0:
                continue

            mapped_boxes = inverse_rotate_boxes_xyxy(
                det.xyxy,
                angle_cw=angle_cw,
                orig_w=orig_w,
                orig_h=orig_h,
            )
            scores = (
                np.asarray(det.confidence, dtype=np.float32)
                if det.confidence is not None
                else np.ones(len(det), dtype=np.float32)
            )
            valid_mask = (mapped_boxes[:, 2] > mapped_boxes[:, 0]) & (
                mapped_boxes[:, 3] > mapped_boxes[:, 1]
            )
            if np.any(valid_mask):
                all_boxes.append(mapped_boxes[valid_mask])
                all_scores.append(scores[valid_mask])

        if not all_boxes:
            return sv.Detections.empty()

        merged_boxes = np.concatenate(all_boxes, axis=0)
        merged_scores = np.concatenate(all_scores, axis=0)
        keep = _class_agnostic_nms(
            merged_boxes,
            merged_scores,
            iou_threshold=self.config.tta_nms_iou,
        )
        if keep.size == 0:
            return sv.Detections.empty()

        return sv.Detections(
            xyxy=merged_boxes[keep],
            confidence=merged_scores[keep],
            class_id=np.full(keep.size, self.PERSON_CLASS_ID, dtype=int),
        )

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
