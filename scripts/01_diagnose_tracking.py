"""Stage 1 diagnostic CLI: run overhead person detection, ByteTrack MOT, and ROI crop export."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PipelineConfig, select_device
from src.tracker import OverheadPersonTracker, TrackObservation, crop_person_roi


def _track_color(track_id: int) -> tuple[int, int, int]:
    """Generate a deterministic, high-contrast BGR color for a track ID."""
    hue = (track_id * 47) % 180
    hsv = np.array([[[hue, 220, 235]]], dtype=np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _annotate_frame(
    frame: np.ndarray,
    observations: list[TrackObservation],
    frame_idx: int,
) -> np.ndarray:
    """Draw bounding boxes, track IDs, and centroid dots on a copy of the frame."""
    annotated = frame.copy()
    for obs in observations:
        color = _track_color(obs.track_id)
        x1, y1, x2, y2 = (round(v) for v in obs.bbox_xyxy)
        cx, cy = (round(v) for v in obs.centroid_xy)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.circle(annotated, (cx, cy), 4, color, -1)

        label = f"ID {obs.track_id} ({obs.conf:.2f})"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(th + 4, y1 - 4)
        cv2.rectangle(
            annotated,
            (x1, label_y - th - 4),
            (x1 + tw + 6, label_y + baseline),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 3, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        annotated,
        f"Frame {frame_idx} | Active: {len(observations)}",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for Stage 1 tracking diagnostics."""
    parser = argparse.ArgumentParser(
        description="Stage 1 diagnostic: overhead person detection, ByteTrack MOT, and ROI crops."
    )
    defaults = PipelineConfig()
    parser.add_argument("--video", type=str, required=True, help="Input video path.")
    parser.add_argument(
        "--model",
        type=str,
        default=defaults.person_model,
        help="Ultralytics YOLO model.",
    )
    parser.add_argument("--imgsz", type=int, default=defaults.person_imgsz, help="Inference image size.")
    parser.add_argument(
        "--conf",
        type=float,
        default=defaults.person_conf,
        help="Detection confidence threshold.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/diagnostics",
        help="Directory for annotated video and JSON summary.",
    )
    parser.add_argument(
        "--crops-dir",
        type=str,
        default="outputs/crops",
        help="Directory for exported square letterboxed ROI crops.",
    )
    parser.add_argument(
        "--export-crops",
        action="store_true",
        help="Export square letterboxed ROI crops to <crops-dir>/track_{id:03d}/.",
    )
    parser.add_argument(
        "--crop-stride",
        type=int,
        default=3,
        help="Export ROI crops every N frames when --export-crops is enabled.",
    )
    return parser.parse_args(argv)


def run_diagnostic(args: argparse.Namespace) -> dict:
    """Run Stage 1 tracking diagnostic over the input video and persist artifacts."""
    if args.crop_stride <= 0:
        raise ValueError(f"--crop-stride must be positive, got {args.crop_stride}")

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    effective_fps = fps if fps > 0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video_path = out_dir / "stage1_tracks.mp4"
    summary_path = out_dir / "stage1_summary.json"
    crops_root = Path(args.crops_dir)

    if args.export_crops:
        if crops_root.exists():
            for child in crops_root.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        crops_root.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, effective_fps, (width, height))
    if not writer.isOpened() and out_video_path.exists():
        fallback_name = f"stage1_tracks_{int(time.time())}.mp4"
        fallback_path = out_dir / fallback_name
        writer = cv2.VideoWriter(str(fallback_path), fourcc, effective_fps, (width, height))
        if writer.isOpened():
            print(
                f"WARNING: '{out_video_path}' is locked by another process; "
                f"writing annotated video to '{fallback_path}' instead."
            )
            out_video_path = fallback_path
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to create output video writer: {out_video_path}")

    config = PipelineConfig(
        person_model=args.model,
        person_imgsz=args.imgsz,
        person_conf=args.conf,
    )
    device = select_device()
    tracker = OverheadPersonTracker(
        config=config,
        device=device,
        fps=effective_fps,
    )

    total_frames = 0
    frames_with_detections = 0
    exported_crops = 0
    track_frames: dict[int, list[int]] = defaultdict(list)
    track_confs: dict[int, list[float]] = defaultdict(list)
    track_sizes: dict[int, list[tuple[float, float]]] = defaultdict(list)
    t_start = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx = total_frames
            observations = tracker.process_frame(frame, frame_idx=frame_idx, fps=effective_fps)
            if observations:
                frames_with_detections += 1

            for obs in observations:
                track_frames[obs.track_id].append(frame_idx)
                track_confs[obs.track_id].append(obs.conf)
                x1, y1, x2, y2 = obs.bbox_xyxy
                track_sizes[obs.track_id].append((x2 - x1, y2 - y1))

                if args.export_crops and (frame_idx % args.crop_stride == 0):
                    roi = crop_person_roi(
                        frame,
                        obs.bbox_xyxy,
                        pad_ratio=config.roi_pad_ratio,
                        out_size=config.roi_size,
                    )
                    track_dir = crops_root / f"track_{obs.track_id:03d}"
                    track_dir.mkdir(parents=True, exist_ok=True)
                    crop_path = track_dir / f"frame_{frame_idx:05d}.jpg"
                    cv2.imwrite(str(crop_path), roi)
                    exported_crops += 1

            annotated = _annotate_frame(frame, observations, frame_idx=frame_idx)
            writer.write(annotated)
            total_frames += 1
    finally:
        cap.release()
        writer.release()

    elapsed_sec = max(1e-6, time.perf_counter() - t_start)
    processing_fps = round(total_frames / elapsed_sec, 2) if total_frames > 0 else 0.0

    detection_frame_pct = (
        round((frames_with_detections / total_frames) * 100.0, 2) if total_frames > 0 else 0.0
    )

    tracks_summary = []
    for tid in sorted(track_frames.keys()):
        frames = track_frames[tid]
        confs = track_confs[tid]
        sizes = track_sizes[tid]
        median_w = float(np.median([s[0] for s in sizes]))
        median_h = float(np.median([s[1] for s in sizes]))
        tracks_summary.append(
            {
                "track_id": tid,
                "start_frame": frames[0],
                "end_frame": frames[-1],
                "frame_count": len(frames),
                "start_time_sec": round(frames[0] / effective_fps, 3),
                "end_time_sec": round(frames[-1] / effective_fps, 3),
                "mean_conf": round(float(np.mean(confs)), 4),
                "median_bbox_wh": [round(median_w, 1), round(median_h, 1)],
            }
        )

    summary = {
        "video": str(video_path),
        "device": device,
        "model": config.person_model,
        "imgsz": config.person_imgsz,
        "conf": config.person_conf,
        "iou": config.person_iou,
        "total_frames": total_frames,
        "fps": round(effective_fps, 3),
        "elapsed_sec": round(elapsed_sec, 2),
        "processing_fps": processing_fps,
        "resolution": [width, height],
        "frames_with_detections": frames_with_detections,
        "detection_frame_pct": detection_frame_pct,
        "unique_track_count": len(tracks_summary),
        "crops_dir": str(crops_root),
        "exported_crops": exported_crops,
        "tracks": tracks_summary,
    }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _print_summary_table(summary, out_video_path=out_video_path, summary_path=summary_path)
    return summary


def _print_summary_table(
    summary: dict,
    out_video_path: Path,
    summary_path: Path,
) -> None:
    """Print a concise diagnostic summary table to stdout."""
    width, height = summary["resolution"]
    print("\n=== Stage 1 Tracking Diagnostic Summary ===")
    print(f"Video          : {summary['video']}")
    print(f"Device / Model : {summary['device']} / {summary['model']} (imgsz={summary['imgsz']}, conf={summary['conf']})")
    print(f"Resolution     : {width}x{height} @ {summary['fps']:.2f} FPS")
    print(f"Total Frames   : {summary['total_frames']}")
    print(
        f"Throughput     : {summary['processing_fps']:.2f} FPS "
        f"({summary['elapsed_sec']:.2f}s elapsed)"
    )
    print(
        f"Detections     : {summary['frames_with_detections']}/{summary['total_frames']} "
        f"frames ({summary['detection_frame_pct']:.2f}%)"
    )
    print(f"Unique Tracks  : {summary['unique_track_count']}")
    print(f"Exported Crops : {summary['exported_crops']}")
    print(f"Outputs        : {out_video_path} | {summary_path}\n")

    header = f"{'Track ID':>8} | {'Frame Span':>15} | {'Frames':>6} | {'Mean Conf':>9} | {'Med BxH':>11}"
    print(header)
    print("-" * len(header))
    for t in summary["tracks"]:
        span = f"{t['start_frame']}..{t['end_frame']}"
        med_wh = f"{t['median_bbox_wh'][0]:.0f}x{t['median_bbox_wh'][1]:.0f}"
        print(
            f"{t['track_id']:>8} | {span:>15} | {t['frame_count']:>6} | "
            f"{t['mean_conf']:>9.3f} | {med_wh:>11}"
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_diagnostic(args)


if __name__ == "__main__":
    main()
