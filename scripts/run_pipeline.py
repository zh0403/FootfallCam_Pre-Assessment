"""End-to-end single-command live-demo CLI for top-down staff identification."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict, deque
from dataclasses import asdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PipelineConfig, select_device
from src.tag_verifier import OnnxTagVerifier, TagDetection, is_light_ring_around_box
from src.temporal_fusion import (
    FrameStaffRecord,
    TrackDecision,
    extract_staff_intervals,
    fuse_tracks,
)
from src.tracker import OverheadPersonTracker, TrackObservation, crop_person_roi


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the full 3-stage top-down staff pipeline."""
    defaults = PipelineConfig()
    parser = argparse.ArgumentParser(
        description="Run end-to-end 3-stage overhead staff detection, verification, and fusion."
    )
    parser.add_argument("--video", type=str, required=True, help="Input top-down video (.mp4).")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/final",
        help="Output directory for CSV, JSON, annotated video, and charts.",
    )
    parser.add_argument(
        "--tag-model",
        type=str,
        default=defaults.tag_model_path,
        help="Path to Stage 2 ONNX staff name-tag verifier.",
    )
    parser.add_argument(
        "--person-model",
        type=str,
        default=defaults.person_model,
        help="Ultralytics YOLO person detector weights.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=defaults.person_imgsz,
        help="Stage 1 person detector inference image size.",
    )
    parser.add_argument(
        "--person-conf",
        type=float,
        default=defaults.person_conf,
        help="Stage 1 person detector confidence threshold.",
    )
    parser.add_argument(
        "--tag-conf",
        type=float,
        default=defaults.tag_conf_threshold,
        help="Stage 2 tag verifier positive confidence threshold.",
    )
    parser.add_argument(
        "--log-odds-threshold",
        type=float,
        default=defaults.log_odds_threshold,
        help="Stage 3 sliding-window peak log-odds threshold for confirming staff tracks.",
    )
    parser.add_argument(
        "--min-peak-prob",
        type=float,
        default=defaults.min_peak_tag_prob,
        help="Stage 3 minimum peak Stage 2 tag confidence required to confirm a staff track.",
    )
    parser.add_argument(
        "--min-travel-px",
        type=float,
        default=defaults.min_track_travel_px,
        help="Stage 3 minimum centroid displacement in pixels (set to 0 for stationary-staff cameras).",
    )
    parser.add_argument(
        "--min-positive-frames",
        type=int,
        default=defaults.min_positive_frames,
        help="Minimum positive tag detections within a fusion window to confirm staff.",
    )
    parser.add_argument(
        "--fusion-window-frames",
        type=int,
        default=defaults.fusion_window_frames,
        help="Sliding-window width in frames for Stage 3 temporal evidence fusion.",
    )
    parser.add_argument(
        "--tag-stride",
        type=int,
        default=defaults.tag_eval_stride,
        help="Adaptive Stage 2 stride before a track's first positive tag hit (switches to 1 after hit).",
    )
    parser.add_argument(
        "--no-light-clahe",
        action="store_true",
        help="Disable Stage 2 dual-view LAB-CLAHE contrast enhancement fallback for light shirts.",
    )
    parser.add_argument(
        "--max-stitch-gap",
        type=int,
        default=defaults.max_stitch_gap_frames,
        help="Maximum frame gap for cross-track nadir trajectory stitching (0 disables).",
    )
    parser.add_argument(
        "--no-tta",
        action="store_true",
        help="Disable Stage 1 batched 4-way rotational TTA (use single-orientation inference).",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip Pass 2 annotated MP4 rendering for fast headless runs.",
    )
    return parser.parse_args(argv)


def _open_lock_safe_writer(
    target_path: Path,
    fps: float,
    width: int,
    height: int,
) -> tuple[cv2.VideoWriter, Path]:
    """Create an MP4 VideoWriter with a timestamp fallback if the target file is locked."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(target_path), fourcc, fps, (width, height))
    if writer.isOpened():
        return writer, target_path

    if target_path.exists():
        fallback_path = target_path.with_name(f"{target_path.stem}_{int(time.time())}{target_path.suffix}")
        writer = cv2.VideoWriter(str(fallback_path), fourcc, fps, (width, height))
        if writer.isOpened():
            print(
                f"WARNING: '{target_path}' is locked by another process; "
                f"writing annotated video to '{fallback_path}' instead."
            )
            return writer, fallback_path

    raise RuntimeError(f"Failed to create output video writer: {target_path}")


def _draw_hud(
    frame: np.ndarray,
    record: FrameStaffRecord,
    total_frames: int,
) -> None:
    """Draw a clean top-left HUD banner with frame index, timestamp, staff state, and XY."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (410, 92), (18, 20, 26), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0, dst=frame)
    cv2.rectangle(frame, (10, 10), (410, 92), (90, 96, 110), 1)

    header = f"Frame: {record.frame_idx:04d}/{total_frames}  |  Time: {record.timestamp_sec:05.2f}s"
    cv2.putText(
        frame,
        header,
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 238, 245),
        1,
        cv2.LINE_AA,
    )

    status_text = "STAFF PRESENT: YES" if record.staff_present else "STAFF PRESENT: NO"
    status_color = (60, 235, 95) if record.staff_present else (180, 185, 195)
    cv2.putText(
        frame,
        status_text,
        (20, 59),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        status_color,
        2,
        cv2.LINE_AA,
    )

    if record.staff_present and record.x is not None and record.y is not None:
        interp_tag = " [INTERP]" if record.interpolated else ""
        xy_text = f"XY: ({record.x:.1f}, {record.y:.1f})  ID:{record.track_id}{interp_tag}"
        xy_color = (225, 255, 230)
    else:
        xy_text = "XY: N/A"
        xy_color = (165, 170, 180)

    cv2.putText(
        frame,
        xy_text,
        (20, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        xy_color,
        1,
        cv2.LINE_AA,
    )


def _render_annotated_frame(
    frame: np.ndarray,
    frame_observations: list[TrackObservation],
    record: FrameStaffRecord,
    staff_track_ids: set[int],
    trail: deque[tuple[float, float]],
    total_frames: int,
) -> np.ndarray:
    """Annotate one frame with non-staff grey boxes, confirmed staff green box, tag box, and trail."""
    annotated = frame.copy()

    # Draw non-staff tracks in subtle grey.
    for obs in frame_observations:
        if obs.track_id in staff_track_ids:
            continue
        x1, y1, x2, y2 = (round(v) for v in obs.bbox_xyxy)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (145, 145, 145), 1, cv2.LINE_AA)
        cv2.putText(
            annotated,
            f"ID:{obs.track_id}",
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (175, 175, 175),
            1,
            cv2.LINE_AA,
        )

    # Draw fading staff centroid trail.
    if len(trail) >= 2:
        pts = list(trail)
        n_segs = len(pts) - 1
        for i in range(n_segs):
            frac = (i + 1) / float(n_segs)
            color = (int(40 * frac), int(140 + 115 * frac), int(40 * frac))
            thickness = 1 if frac < 0.45 else (2 if frac < 0.8 else 3)
            p1 = (round(pts[i][0]), round(pts[i][1]))
            p2 = (round(pts[i + 1][0]), round(pts[i + 1][1]))
            cv2.line(annotated, p1, p2, color, thickness, cv2.LINE_AA)

    # Draw confirmed staff track (observed or interpolated).
    if record.staff_present and record.bbox_xyxy is not None:
        sx1, sy1, sx2, sy2 = (round(v) for v in record.bbox_xyxy)
        staff_color = (0, 220, 0) if not record.interpolated else (0, 210, 140)
        cv2.rectangle(annotated, (sx1, sy1), (sx2, sy2), staff_color, 2, cv2.LINE_AA)

        if record.x is not None and record.y is not None:
            cx, cy = round(record.x), round(record.y)
            cv2.circle(annotated, (cx, cy), 5, staff_color, -1, cv2.LINE_AA)
            cv2.circle(annotated, (cx, cy), 7, (255, 255, 255), 1, cv2.LINE_AA)

        label = f"STAFF ID:{record.track_id}"
        if record.interpolated:
            label += " [INTERP]"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ly = max(th + 6, sy1 - 4)
        cv2.rectangle(annotated, (sx1, ly - th - 5), (sx1 + tw + 8, ly + baseline), staff_color, -1)
        cv2.putText(
            annotated,
            label,
            (sx1 + 4, ly - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

        # Draw inner cyan/yellow box around the detected piano-key tag when visible.
        if record.tag_bbox_xyxy is not None:
            tx1, ty1, tx2, ty2 = (round(v) for v in record.tag_bbox_xyxy)
            tag_color = (0, 255, 255)
            cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), tag_color, 2, cv2.LINE_AA)
            cv2.putText(
                annotated,
                f"TAG {record.tag_prob:.2f}",
                (tx1, max(16, ty1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                tag_color,
                1,
                cv2.LINE_AA,
            )

    _draw_hud(annotated, record=record, total_frames=total_frames)
    return annotated


def _write_staff_csv(csv_path: Path, records: list[FrameStaffRecord]) -> None:
    """Export per-frame staff presence and coordinates to CSV."""
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "frame_idx",
                "timestamp_sec",
                "staff_present",
                "track_id",
                "x",
                "y",
                "tag_prob",
                "interpolated",
            ]
        )
        for rec in records:
            writer.writerow(
                [
                    rec.frame_idx,
                    f"{rec.timestamp_sec:.4f}",
                    int(rec.staff_present),
                    "" if rec.track_id is None else rec.track_id,
                    "" if rec.x is None else f"{rec.x:.2f}",
                    "" if rec.y is None else f"{rec.y:.2f}",
                    f"{rec.tag_prob:.4f}",
                    int(rec.interpolated),
                ]
            )


def _plot_presence_timeline(
    out_path: Path,
    records: list[FrameStaffRecord],
    frame_max_tag_probs: list[float],
    intervals: list[dict[str, int | float]],
    fps: float,
    tag_conf_threshold: float,
) -> None:
    """Save 300 DPI publication chart comparing raw frame tag confidence vs. Stage 3 fused presence."""
    frames = np.arange(len(records))
    times = frames / (fps if fps > 0 else 30.0)
    raw_probs = np.array(frame_max_tag_probs, dtype=np.float32)
    staff_probs = np.array(
        [rec.tag_prob if rec.staff_present else 0.0 for rec in records],
        dtype=np.float32,
    )
    fused_mask = np.array([1.0 if rec.staff_present else 0.0 for rec in records], dtype=np.float32)
    interp_frames = [rec.frame_idx for rec in records if rec.staff_present and rec.interpolated]

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(13, 5.6),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.12},
    )

    # Shaded Stage 3 confirmed staff intervals on top axis.
    for iv in intervals:
        s_t = float(iv["start_frame"]) / (fps if fps > 0 else 30.0)
        e_t = float(iv["end_frame"]) / (fps if fps > 0 else 30.0)
        ax_top.axvspan(s_t, e_t, color="#2ecc71", alpha=0.18, zorder=1)
        ax_bot.axvspan(s_t, e_t, color="#2ecc71", alpha=0.35, zorder=1)

    ax_top.plot(
        times,
        raw_probs,
        color="#7f8c8d",
        linewidth=0.9,
        alpha=0.75,
        label="Max Raw Tag Confidence (All Tracks)",
        zorder=2,
    )
    pos_mask = np.array(
        [rec.staff_present and rec.tag_bbox_xyxy is not None for rec in records],
        dtype=bool,
    )
    if np.any(pos_mask):
        ax_top.scatter(
            times[pos_mask],
            staff_probs[pos_mask],
            s=14,
            color="#0b875b",
            alpha=0.9,
            label="Positive Tag Detections (Confirmed Staff)",
            zorder=4,
        )
    if interp_frames:
        interp_times = np.array(interp_frames, dtype=np.float32) / (fps if fps > 0 else 30.0)
        ax_top.scatter(
            interp_times,
            np.full_like(interp_times, 0.03),
            marker="^",
            s=22,
            color="#e67e22",
            label="Interpolated Gap Frames",
            zorder=5,
        )

    ax_top.axhline(
        tag_conf_threshold,
        color="#c0392b",
        linestyle="--",
        linewidth=1.2,
        label=f"Stage 2 Tag Threshold ({tag_conf_threshold:.2f})",
        zorder=3,
    )
    ax_top.set_ylim(-0.02, 1.05)
    ax_top.set_ylabel("Stage 2 Tag Confidence", fontsize=10, fontweight="bold")
    ax_top.set_title(
        "Stage 2 Raw Tag Confidence vs. Stage 3 Temporally Fused Staff Presence",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax_top.grid(True, linestyle=":", alpha=0.45)

    handles, _ = ax_top.get_legend_handles_labels()
    handles.append(Patch(facecolor="#2ecc71", alpha=0.25, label="Stage 3 Confirmed Staff Interval"))
    ax_top.legend(handles=handles, loc="upper right", fontsize=8.5, framealpha=0.92)

    ax_bot.fill_between(times, 0.0, fused_mask, step="mid", color="#27ae60", alpha=0.75, zorder=2)
    ax_bot.set_ylim(-0.1, 1.25)
    ax_bot.set_yticks([0, 1])
    ax_bot.set_yticklabels(["Absent", "Staff"], fontsize=9, fontweight="bold")
    ax_bot.set_xlabel("Video Time (seconds)", fontsize=10, fontweight="bold")
    ax_bot.grid(True, axis="x", linestyle=":", alpha=0.45)

    for idx, iv in enumerate(intervals, start=1):
        mid_t = 0.5 * (float(iv["start_frame"]) + float(iv["end_frame"])) / (fps if fps > 0 else 30.0)
        ax_bot.text(
            mid_t,
            1.06,
            f"P{idx}: F{iv['start_frame']}-{iv['end_frame']}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#145a32",
        )

    ax_bot.set_xlim(0.0, max(0.1, float(times[-1]) if len(times) else 0.1))
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_trajectory_2d(
    out_path: Path,
    records: list[FrameStaffRecord],
    intervals: list[dict[str, int | float]],
    ref_frame_bgr: np.ndarray | None,
    width: int,
    height: int,
) -> None:
    """Save 300 DPI 2D overhead corridor trajectory plot overlaid on a faded reference frame."""
    fig, ax = plt.subplots(figsize=(10.5, 7.8))

    if ref_frame_bgr is not None and ref_frame_bgr.size > 0:
        ref_rgb = cv2.cvtColor(ref_frame_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(ref_rgb, extent=[0, width, height, 0], alpha=0.42, zorder=1)
    else:
        ax.set_facecolor("#f4f6f8")

    record_by_frame = {rec.frame_idx: rec for rec in records}
    all_times = [rec.timestamp_sec for rec in records if rec.staff_present]
    t_min = min(all_times) if all_times else 0.0
    t_max = max(all_times) if all_times else 1.0
    if t_max <= t_min:
        t_max = t_min + 1.0

    norm = plt.Normalize(vmin=t_min, vmax=t_max)
    cmap = plt.get_cmap("plasma")
    cbar_mappable = None

    for pass_idx, iv in enumerate(intervals, start=1):
        s_f = int(iv["start_frame"])
        e_f = int(iv["end_frame"])
        pass_recs = [
            record_by_frame[f]
            for f in range(s_f, e_f + 1)
            if f in record_by_frame
            and record_by_frame[f].staff_present
            and record_by_frame[f].x is not None
            and record_by_frame[f].y is not None
        ]
        if not pass_recs:
            continue

        xs = np.array([float(r.x) for r in pass_recs], dtype=np.float32)
        ys = np.array([float(r.y) for r in pass_recs], dtype=np.float32)
        ts = np.array([float(r.timestamp_sec) for r in pass_recs], dtype=np.float32)
        interps = np.array([r.interpolated for r in pass_recs], dtype=bool)

        if len(pass_recs) >= 2:
            points = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=2.6, alpha=0.92, zorder=3)
            lc.set_array(0.5 * (ts[:-1] + ts[1:]))
            cbar_mappable = ax.add_collection(lc)

        obs_mask = ~interps
        if np.any(obs_mask):
            sc = ax.scatter(
                xs[obs_mask],
                ys[obs_mask],
                c=ts[obs_mask],
                cmap=cmap,
                norm=norm,
                s=22,
                edgecolors="white",
                linewidths=0.4,
                zorder=4,
            )
            if cbar_mappable is None:
                cbar_mappable = sc

        if np.any(interps):
            ax.scatter(
                xs[interps],
                ys[interps],
                facecolors="none",
                edgecolors="#ff9f1c",
                s=34,
                linewidths=1.2,
                zorder=5,
                label="Interpolated Gap" if pass_idx == 1 else None,
            )

        # Start (circle) and End (square) markers for each pass.
        ax.scatter(
            [xs[0]],
            [ys[0]],
            marker="o",
            s=70,
            color="#2ecc71",
            edgecolors="black",
            linewidths=1.0,
            zorder=6,
            label="Pass Start" if pass_idx == 1 else None,
        )
        ax.scatter(
            [xs[-1]],
            [ys[-1]],
            marker="s",
            s=65,
            color="#e74c3c",
            edgecolors="black",
            linewidths=1.0,
            zorder=6,
            label="Pass End" if pass_idx == 1 else None,
        )
        ax.annotate(
            f"Pass {pass_idx} ({iv['start_sec']:.1f}s)",
            xy=(xs[0], ys[0]),
            xytext=(8, -8),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="white",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#1c2833", "alpha": 0.78, "edgecolor": "none"},
            zorder=7,
        )

    if cbar_mappable is not None:
        cbar = fig.colorbar(cbar_mappable, ax=ax, fraction=0.042, pad=0.02)
        cbar.set_label("Timestamp (seconds)", fontsize=10, fontweight="bold")

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Image X (pixels)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Image Y (pixels, top-down inverted)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"2D Overhead Staff Trajectory ({width}x{height} px)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, linestyle=":", alpha=0.35, color="#bdc3c7")
    if intervals:
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.88)

    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _select_report_keyframes(
    records: list[FrameStaffRecord],
    height: int,
    video_path: Path | None = None,
    luma_threshold: float = 140.0,
    frames_by_idx: dict[int, np.ndarray] | None = None,
) -> dict[str, int]:
    """Select up to 4 representative frame indices for technical report keyframe export."""
    half_h = float(height) / 2.0
    selected: dict[str, int] = {}

    upper_candidates = [
        rec
        for rec in records
        if rec.staff_present
        and not rec.interpolated
        and rec.tag_bbox_xyxy is not None
        and rec.y is not None
        and rec.y < half_h
    ]
    if upper_candidates:
        best_upper = max(upper_candidates, key=lambda r: (r.tag_prob, -r.frame_idx))
        selected["keyframe_upper_staff.png"] = best_upper.frame_idx

    lower_candidates = [
        rec
        for rec in records
        if rec.staff_present
        and not rec.interpolated
        and rec.tag_bbox_xyxy is not None
        and rec.y is not None
        and rec.y >= half_h
    ]
    if lower_candidates:
        best_lower = max(lower_candidates, key=lambda r: (r.tag_prob, -r.frame_idx))
        selected["keyframe_lower_staff.png"] = best_lower.frame_idx

    tag_records = [
        rec
        for rec in records
        if rec.staff_present
        and not rec.interpolated
        and rec.tag_bbox_xyxy is not None
    ]
    light_candidates: list[FrameStaffRecord] = []
    if tag_records:
        if frames_by_idx is not None:
            for rec in tag_records:
                frame_bgr = frames_by_idx.get(rec.frame_idx)
                if (
                    frame_bgr is not None
                    and rec.tag_bbox_xyxy is not None
                    and is_light_ring_around_box(
                        frame_bgr,
                        rec.tag_bbox_xyxy,
                        luma_threshold=luma_threshold,
                    )
                ):
                    light_candidates.append(rec)
        elif video_path is not None and video_path.exists():
            rec_by_frame = {rec.frame_idx: rec for rec in tag_records}
            max_frame = max(rec_by_frame)
            cap_kf = cv2.VideoCapture(str(video_path))
            if cap_kf.isOpened():
                try:
                    for f_idx in range(max_frame + 1):
                        if f_idx in rec_by_frame:
                            ret, frame_bgr = cap_kf.read()
                            if not ret:
                                break
                            rec = rec_by_frame[f_idx]
                            if rec.tag_bbox_xyxy is not None and is_light_ring_around_box(
                                frame_bgr,
                                rec.tag_bbox_xyxy,
                                luma_threshold=luma_threshold,
                            ):
                                light_candidates.append(rec)
                        else:
                            if not cap_kf.grab():
                                break
                finally:
                    cap_kf.release()

    if light_candidates:
        best_light = max(light_candidates, key=lambda r: (r.tag_prob, -r.frame_idx))
        selected["keyframe_light_shirt.png"] = best_light.frame_idx

    nadir_candidates = [
        rec
        for rec in records
        if rec.staff_present and rec.interpolated and rec.y is not None
    ]
    if nadir_candidates:
        best_nadir = min(nadir_candidates, key=lambda r: (abs(float(r.y) - half_h), r.frame_idx))
        selected["keyframe_nadir_bridged.png"] = best_nadir.frame_idx

    return selected


def run_pipeline(args: argparse.Namespace) -> dict:
    """Execute the full 3-stage pipeline (Pass 1 inference -> Stage 3 fusion -> Pass 2 export)."""
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    tag_model_path = Path(args.tag_model)
    if not tag_model_path.exists():
        raise FileNotFoundError(f"Stage 2 ONNX tag model not found: {tag_model_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    effective_fps = raw_fps if raw_fps > 0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    est_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    bg_sample_stride = max(1, est_frames // 15)

    config = PipelineConfig(
        person_model=args.person_model,
        person_imgsz=args.imgsz,
        person_conf=args.person_conf,
        enable_rotation_tta=not args.no_tta,
        tag_model_path=str(tag_model_path),
        tag_conf_threshold=args.tag_conf,
        enable_light_shirt_clahe=not args.no_light_clahe,
        tag_eval_stride=max(1, int(args.tag_stride)),
        log_odds_threshold=args.log_odds_threshold,
        min_peak_tag_prob=args.min_peak_prob,
        min_track_travel_px=max(0.0, float(args.min_travel_px)),
        min_positive_frames=args.min_positive_frames,
        fusion_window_frames=args.fusion_window_frames,
        max_stitch_gap_frames=max(0, int(args.max_stitch_gap)),
    )
    device = select_device()
    tracker = OverheadPersonTracker(config=config, device=device, fps=effective_fps)
    verifier = OnnxTagVerifier(
        model_path=tag_model_path,
        input_size=config.roi_size,
        conf_threshold=config.tag_conf_threshold,
        iou_threshold=config.tag_iou_threshold,
        person_inner_margin_ratio=config.person_inner_margin_ratio,
        tag_min_roi_ratio=config.tag_min_roi_ratio,
        tag_max_roi_ratio=config.tag_max_roi_ratio,
        tag_min_aspect=config.tag_min_aspect,
        tag_max_aspect=config.tag_max_aspect,
        enable_light_shirt_clahe=config.enable_light_shirt_clahe,
        light_shirt_luma_threshold=config.light_shirt_luma_threshold,
        clahe_clip_limit=config.clahe_clip_limit,
        clahe_tile_grid_size=config.clahe_tile_grid_size,
        clahe_gamma=config.clahe_gamma,
        light_shirt_tag_conf_threshold=config.light_shirt_tag_conf_threshold,
    )

    observations_by_frame: dict[int, list[TrackObservation]] = {}
    observations_by_track: dict[int, list[TrackObservation]] = defaultdict(list)
    tag_results_by_key: dict[tuple[int, int], TagDetection] = {}
    track_eval_count: dict[int, int] = defaultdict(int)
    track_has_hit: set[int] = set()
    frame_max_tag_probs: list[float] = []
    bg_samples: list[np.ndarray] = []

    t_total_start = time.perf_counter()
    t_infer_start = t_total_start
    total_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx = total_frames
            if len(bg_samples) < 15 and (frame_idx % bg_sample_stride == 0):
                bg_samples.append(frame.copy())

            observations = tracker.process_frame(frame, frame_idx=frame_idx, fps=effective_fps)
            observations_by_frame[frame_idx] = observations

            frame_max_prob = 0.0
            for obs in observations:
                observations_by_track[obs.track_id].append(obs)
                eval_idx = track_eval_count[obs.track_id]
                track_eval_count[obs.track_id] = eval_idx + 1
                should_eval = (
                    (eval_idx % config.tag_eval_stride == 0)
                    or (obs.track_id in track_has_hit)
                )
                if not should_eval:
                    continue

                roi = crop_person_roi(
                    frame,
                    obs.bbox_xyxy,
                    pad_ratio=config.roi_pad_ratio,
                    out_size=config.roi_size,
                )

                tag_det = verifier.detect(
                    roi_bgr=roi,
                    person_bbox_xyxy=obs.bbox_xyxy,
                    frame_shape=frame.shape,
                    pad_ratio=config.roi_pad_ratio,
                )
                tag_results_by_key[(frame_idx, obs.track_id)] = tag_det
                if tag_det.roi_bbox_xyxy is not None:
                    track_has_hit.add(obs.track_id)
                frame_max_prob = max(frame_max_prob, tag_det.prob)

            frame_max_tag_probs.append(frame_max_prob)
            total_frames += 1
    finally:
        cap.release()

    frame_records, track_decisions = fuse_tracks(
        observations_by_track=dict(observations_by_track),
        tag_results_by_key=tag_results_by_key,
        total_frames=total_frames,
        fps=effective_fps,
        config=config,
    )
    intervals = extract_staff_intervals(frame_records, fps=effective_fps)
    inference_elapsed_sec = max(1e-6, time.perf_counter() - t_infer_start)
    inference_fps = round(total_frames / inference_elapsed_sec, 2) if total_frames > 0 else 0.0

    staff_decisions: list[TrackDecision] = [d for d in track_decisions if d.is_staff]
    staff_track_ids = {d.track_id for d in staff_decisions}

    # Compute a clean background reference frame via temporal median for 2D trajectory visualization.
    ref_frame_bgr: np.ndarray | None = None
    if bg_samples:
        ref_frame_bgr = np.median(np.stack(bg_samples, axis=0), axis=0).astype(np.uint8)

    # Pass 2: Render annotated video and export up to 4 report keyframes unless --no-video is specified.
    video_out_path: Path | None = None
    saved_keyframes: dict[str, dict[str, int | str]] = {}
    if not args.no_video and total_frames > 0:
        keyframes_dir = out_dir / "keyframes"
        if keyframes_dir.exists():
            for stale_file in keyframes_dir.iterdir():
                if stale_file.is_file():
                    stale_file.unlink()

        keyframe_targets = _select_report_keyframes(
            records=frame_records,
            height=height,
            video_path=video_path,
            luma_threshold=config.light_shirt_luma_threshold,
        )
        keyframes_by_frame: dict[int, list[str]] = defaultdict(list)
        for kf_name, kf_frame in keyframe_targets.items():
            keyframes_by_frame[kf_frame].append(kf_name)
        if keyframe_targets:
            keyframes_dir.mkdir(parents=True, exist_ok=True)

        cap2 = cv2.VideoCapture(str(video_path))
        if not cap2.isOpened():
            raise RuntimeError(f"Failed to re-open video for Pass 2 rendering: {video_path}")
        writer, video_out_path = _open_lock_safe_writer(
            target_path=out_dir / "annotated_output.mp4",
            fps=effective_fps,
            width=width,
            height=height,
        )
        trail: deque[tuple[float, float]] = deque(maxlen=60)
        last_staff_frame: int | None = None

        try:
            for frame_idx in range(total_frames):
                ret, frame = cap2.read()
                if not ret:
                    break
                rec = frame_records[frame_idx]
                if rec.staff_present and rec.x is not None and rec.y is not None:
                    if (
                        last_staff_frame is not None
                        and (frame_idx - last_staff_frame)
                        > (max(config.max_gap_interp_frames, config.max_stitch_gap_frames) + 2)
                    ):
                        trail.clear()
                    trail.append((rec.x, rec.y))
                    last_staff_frame = frame_idx
                elif last_staff_frame is not None and (frame_idx - last_staff_frame) > 15:
                    trail.clear()

                annotated = _render_annotated_frame(
                    frame=frame,
                    frame_observations=observations_by_frame.get(frame_idx, []),
                    record=rec,
                    staff_track_ids=staff_track_ids,
                    trail=trail,
                    total_frames=total_frames,
                )
                writer.write(annotated)

                if frame_idx in keyframes_by_frame:
                    for kf_name in keyframes_by_frame[frame_idx]:
                        kf_path = keyframes_dir / kf_name
                        cv2.imwrite(str(kf_path), annotated)
                        saved_keyframes[kf_name] = {
                            "frame_idx": frame_idx,
                            "path": str(kf_path),
                        }
        finally:
            cap2.release()
            writer.release()

    # Export CSV, publication charts, and summary JSON.
    csv_path = out_dir / "staff_frames.csv"
    summary_path = out_dir / "staff_summary.json"
    timeline_path = out_dir / "staff_presence_timeline.png"
    trajectory_path = out_dir / "staff_trajectory_2d.png"

    _write_staff_csv(csv_path, frame_records)
    _plot_presence_timeline(
        out_path=timeline_path,
        records=frame_records,
        frame_max_tag_probs=frame_max_tag_probs,
        intervals=intervals,
        fps=effective_fps,
        tag_conf_threshold=config.tag_conf_threshold,
    )
    _plot_trajectory_2d(
        out_path=trajectory_path,
        records=frame_records,
        intervals=intervals,
        ref_frame_bgr=ref_frame_bgr,
        width=width,
        height=height,
    )

    total_elapsed_sec = max(1e-6, time.perf_counter() - t_total_start)
    staff_detections = [
        {
            "frame_idx": rec.frame_idx,
            "timestamp_sec": round(rec.timestamp_sec, 4),
            "track_id": rec.track_id,
            "x": round(float(rec.x), 2) if rec.x is not None else None,
            "y": round(float(rec.y), 2) if rec.y is not None else None,
            "bbox_xyxy": (
                [round(float(v), 2) for v in rec.bbox_xyxy]
                if rec.bbox_xyxy is not None
                else None
            ),
            "tag_bbox_xyxy": (
                [round(float(v), 2) for v in rec.tag_bbox_xyxy]
                if rec.tag_bbox_xyxy is not None
                else None
            ),
            "tag_prob": round(rec.tag_prob, 4),
            "interpolated": rec.interpolated,
        }
        for rec in frame_records
        if rec.staff_present
    ]
    interpolated_count = sum(1 for rec in frame_records if rec.staff_present and rec.interpolated)

    def _serialize_track_decision(dec: TrackDecision) -> dict:
        entry = asdict(dec)
        obs_list = observations_by_track.get(dec.track_id, [])
        if obs_list:
            ys = [float(obs.centroid_xy[1]) for obs in obs_list]
            entry["y_min"] = round(min(ys), 2)
            entry["y_max"] = round(max(ys), 2)
        else:
            entry["y_min"] = None
            entry["y_max"] = None
        return entry

    summary = {
        "video": str(video_path),
        "resolution": [width, height],
        "fps": round(effective_fps, 3),
        "total_frames": total_frames,
        "duration_sec": round(total_frames / effective_fps, 3) if total_frames > 0 else 0.0,
        "runtime": {
            "device": device,
            "ort_providers": verifier.providers,
            "inference_elapsed_sec": round(inference_elapsed_sec, 2),
            "inference_fps": inference_fps,
            "total_elapsed_sec": round(total_elapsed_sec, 2),
        },
        "config": {
            "person_model": config.person_model,
            "person_imgsz": config.person_imgsz,
            "person_conf": config.person_conf,
            "enable_rotation_tta": config.enable_rotation_tta,
            "tta_nms_iou": config.tta_nms_iou,
            "tag_model_path": config.tag_model_path,
            "tag_conf_threshold": config.tag_conf_threshold,
            "enable_light_shirt_clahe": config.enable_light_shirt_clahe,
            "light_shirt_luma_threshold": config.light_shirt_luma_threshold,
            "clahe_clip_limit": config.clahe_clip_limit,
            "clahe_tile_grid_size": config.clahe_tile_grid_size,
            "clahe_gamma": config.clahe_gamma,
            "light_shirt_tag_conf_threshold": config.light_shirt_tag_conf_threshold,
            "person_inner_margin_ratio": config.person_inner_margin_ratio,
            "tag_min_roi_ratio": config.tag_min_roi_ratio,
            "tag_max_roi_ratio": config.tag_max_roi_ratio,
            "tag_min_aspect": config.tag_min_aspect,
            "tag_max_aspect": config.tag_max_aspect,
            "tag_eval_stride": config.tag_eval_stride,
            "tag_prior_prob": config.tag_prior_prob,
            "log_odds_threshold": config.log_odds_threshold,
            "min_peak_tag_prob": config.min_peak_tag_prob,
            "min_track_travel_px": config.min_track_travel_px,
            "min_positive_frames": config.min_positive_frames,
            "fusion_window_frames": config.fusion_window_frames,
            "max_gap_interp_frames": config.max_gap_interp_frames,
            "max_stitch_gap_frames": config.max_stitch_gap_frames,
            "max_stitch_speed_px_per_frame": config.max_stitch_speed_px_per_frame,
            "min_staff_track_frames": config.min_staff_track_frames,
        },
        "unique_tracks_evaluated": len(track_decisions),
        "staff_tracks": [_serialize_track_decision(d) for d in staff_decisions],
        "all_track_decisions": [_serialize_track_decision(d) for d in track_decisions],
        "staff_frame_intervals": intervals,
        "total_staff_frames": len(staff_detections),
        "interpolated_staff_frames": interpolated_count,
        "outputs": {
            "staff_frames_csv": str(csv_path),
            "staff_summary_json": str(summary_path),
            "annotated_output_mp4": str(video_out_path) if video_out_path is not None else None,
            "staff_presence_timeline_png": str(timeline_path),
            "staff_trajectory_2d_png": str(trajectory_path),
            "keyframes": saved_keyframes,
        },
        "staff_detections": staff_detections,
    }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _print_pipeline_summary(summary)
    return summary


def _print_pipeline_summary(summary: dict) -> None:
    """Print concise run summary to stdout."""
    w, h = summary["resolution"]
    rt = summary["runtime"]
    print("\n=== Top-Down Staff Identification Pipeline Summary ===")
    print(f"Video                : {summary['video']} ({w}x{h} @ {summary['fps']:.2f} FPS, {summary['total_frames']} frames)")
    print(f"Device / ORT         : {rt['device']} | {rt['ort_providers']}")
    print(
        f"Throughput           : {rt['inference_fps']:.2f} FPS "
        f"(inference+fusion {rt['inference_elapsed_sec']:.2f}s, total {rt['total_elapsed_sec']:.2f}s)"
    )
    print(
        f"Confirmed Staff      : {len(summary['staff_tracks'])} track(s) "
        f"out of {summary['unique_tracks_evaluated']} tracked"
    )
    print(
        f"Staff-Present Frames : {summary['total_staff_frames']} / {summary['total_frames']} "
        f"(interpolated: {summary['interpolated_staff_frames']})"
    )
    if summary["staff_tracks"]:
        print("\nConfirmed Staff Tracks:")
        header = (
            f"  {'Track':>5} | {'Frames':>13} | {'y_min..y_max':>15} | {'Travel':>8} | "
            f"{'Pos':>5} | {'WinPos':>6} | {'MaxProb':>7} | {'PeakLL':>7}"
        )
        print(header)
        print("  " + "-" * (len(header) - 2))
        for st in summary["staff_tracks"]:
            span = f"{st['start_frame']}..{st['end_frame']}"
            y_span = (
                f"{st['y_min']:.1f}..{st['y_max']:.1f}"
                if st.get("y_min") is not None and st.get("y_max") is not None
                else "N/A"
            )
            travel = float(st.get("travel_px", 0.0))
            print(
                f"  {st['track_id']:>5} | {span:>13} | {y_span:>15} | {travel:>8.1f} | "
                f"{st['positive_tag_frames']:>5} | {st['peak_window_positive_frames']:>6} | "
                f"{st['max_tag_prob']:>7.3f} | {st['peak_window_log_odds']:>7.2f}"
            )
    if summary["staff_frame_intervals"]:
        print("\nStaff Frame Intervals:")
        for idx, iv in enumerate(summary["staff_frame_intervals"], start=1):
            print(
                f"  Pass {idx}: frames {iv['start_frame']}..{iv['end_frame']} "
                f"({iv['start_sec']:.2f}s..{iv['end_sec']:.2f}s, {iv['frame_count']} frames)"
            )
    else:
        print("\nStaff Frame Intervals: None detected.")
    keyframes = summary.get("outputs", {}).get("keyframes") or {}
    if keyframes:
        print("\nExported Report Keyframes:")
        for kf_name, kf_meta in sorted(keyframes.items()):
            print(f"  {kf_name} (frame {kf_meta['frame_idx']}) -> {kf_meta['path']}")
    print(f"\nOutputs saved to     : {Path(summary['outputs']['staff_summary_json']).parent}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_pipeline(args)


if __name__ == "__main__":
    main()
