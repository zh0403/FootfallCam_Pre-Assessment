"""Configuration and cross-platform compute device selection."""

from __future__ import annotations

from dataclasses import dataclass


def select_device() -> str:
    """Select the best available compute device: cuda -> mps -> cpu."""
    try:
        import torch
    except ImportError:
        return "cpu"

    if hasattr(torch, "cuda") and torch.cuda.is_available():
        return "cuda"

    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"

    return "cpu"


@dataclass
class PipelineConfig:
    """Shared configuration for the 3-stage top-down staff identification pipeline."""

    person_model: str = "yolo11s.pt"
    person_imgsz: int = 640
    person_conf: float = 0.20
    person_iou: float = 0.50
    enable_rotation_tta: bool = True
    tta_nms_iou: float = 0.50
    track_activation_threshold: float = 0.20
    lost_track_buffer: int = 45
    minimum_matching_threshold: float = 0.80
    minimum_consecutive_frames: int = 1
    roi_size: int = 256
    roi_pad_ratio: float = 0.12
    tag_model_path: str = "models/tag_verifier.onnx"
    tag_conf_threshold: float = 0.45
    tag_iou_threshold: float = 0.45
    enable_light_shirt_clahe: bool = True
    light_shirt_luma_threshold: float = 140.0
    clahe_clip_limit: float = 3.5
    clahe_tile_grid_size: int = 8
    clahe_gamma: float = 1.35
    light_shirt_tag_conf_threshold: float = 0.35
    person_inner_margin_ratio: float = 0.05
    tag_min_roi_ratio: float = 0.04
    tag_max_roi_ratio: float = 0.25
    tag_min_aspect: float = 0.45
    tag_max_aspect: float = 2.30
    tag_eval_stride: int = 2
    tag_prior_prob: float = 0.08
    log_odds_threshold: float = 4.0
    min_peak_tag_prob: float = 0.60
    min_track_travel_px: float = 40.0
    min_positive_frames: int = 3
    fusion_window_frames: int = 45
    max_gap_interp_frames: int = 10
    max_stitch_gap_frames: int = 18
    max_stitch_speed_px_per_frame: float = 35.0
    min_staff_track_frames: int = 5
