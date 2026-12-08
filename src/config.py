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

    person_model: str = "yolo11m.pt"
    person_imgsz: int = 960
    person_conf: float = 0.20
    person_iou: float = 0.50
    track_activation_threshold: float = 0.25
    lost_track_buffer: int = 45
    minimum_matching_threshold: float = 0.80
    minimum_consecutive_frames: int = 3
    roi_size: int = 256
    roi_pad_ratio: float = 0.12
    tag_model_path: str = "models/tag_verifier.onnx"
    log_odds_threshold: float = 2.5
