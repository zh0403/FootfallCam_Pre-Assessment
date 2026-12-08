"""Stage 3: Track-level Bayesian log-odds evidence fusion and short-gap centroid interpolation."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from src.config import PipelineConfig
from src.tag_verifier import TagDetection
from src.tracker import TrackObservation

_PROB_EPS = 1e-4
_POSITIVE_LLR_WEIGHT = 0.60
_NEGATIVE_DRIFT_WEIGHT = 0.03


@dataclass(frozen=True)
class FrameStaffRecord:
    """Fused per-frame staff presence and coordinate record."""

    frame_idx: int
    timestamp_sec: float
    staff_present: bool
    track_id: int | None
    x: float | None
    y: float | None
    bbox_xyxy: tuple[float, float, float, float] | None
    tag_bbox_xyxy: tuple[float, float, float, float] | None
    tag_prob: float
    interpolated: bool


@dataclass(frozen=True)
class TrackDecision:
    """Track-level staff classification decision after sliding-window evidence fusion."""

    track_id: int
    is_staff: bool
    start_frame: int
    end_frame: int
    observed_frames: int
    positive_tag_frames: int
    max_tag_prob: float
    cumulative_log_odds: float
    peak_window_positive_frames: int = 0
    peak_window_log_odds: float = 0.0
    travel_px: float = 0.0


def _logit(prob: float) -> float:
    p = float(np.clip(prob, _PROB_EPS, 1.0 - _PROB_EPS))
    return math.log(p / (1.0 - p))


def _evaluate_track_evidence(
    track_id: int,
    observations: list[TrackObservation],
    tag_results_by_key: dict[tuple[int, int], TagDetection],
    config: PipelineConfig,
) -> TrackDecision:
    """Evaluate a single track using a sliding-window Bayesian log-odds detector.

    Computes per-frame log-odds increments using ``config.tag_conf_threshold`` and
    ``config.tag_prior_prob``, then slides a frame-indexed window of width
    ``W = config.fusion_window_frames`` across the track's timeline to find the peak window
    log-odds and positive count.

    This naturally rejects sparse false-positive noise accumulated over long stationary
    non-staff tracks while confirming both brief walking staff passes (12-35 frames) and
    stationary staff wearing a visible tag.
    """
    ordered_raw = sorted(observations, key=lambda obs: obs.frame_idx)
    ordered: list[TrackObservation] = []
    seen_frames: set[int] = set()
    for obs in ordered_raw:
        if obs.frame_idx not in seen_frames:
            ordered.append(obs)
            seen_frames.add(obs.frame_idx)

    if not ordered:
        return TrackDecision(
            track_id=track_id,
            is_staff=False,
            start_frame=0,
            end_frame=0,
            observed_frames=0,
            positive_tag_frames=0,
            max_tag_prob=0.0,
            cumulative_log_odds=0.0,
            peak_window_positive_frames=0,
            peak_window_log_odds=0.0,
            travel_px=0.0,
        )

    start_frame = ordered[0].frame_idx
    end_frame = ordered[-1].frame_idx
    observed_frames = len(ordered)
    xs = [float(obs.centroid_xy[0]) for obs in ordered]
    ys = [float(obs.centroid_xy[1]) for obs in ordered]
    travel_px = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    rounded_travel_px = round(float(travel_px), 2)

    p_prior = float(np.clip(config.tag_prior_prob, _PROB_EPS, 1.0 - _PROB_EPS))
    prior_logit = _logit(p_prior)
    neg_step = _NEGATIVE_DRIFT_WEIGHT * prior_logit  # Strictly negative when p_prior < 0.5

    frames: list[int] = []
    deltas: list[float] = []
    pos_flags: list[int] = []
    total_positive_frames = 0
    max_tag_prob = 0.0

    for obs in ordered:
        det = tag_results_by_key.get((obs.frame_idx, track_id))
        if det is None:
            # Frame skipped by strided Stage 2 evaluation; do not inject false negative decay.
            continue

        raw_prob = float(det.prob)
        max_tag_prob = max(max_tag_prob, raw_prob)

        # Positive whenever Stage 2 accepted a geometrically valid tag box (raw or CLAHE view).
        is_positive = det.roi_bbox_xyxy is not None
        if is_positive:
            total_positive_frames += 1
            p = float(np.clip(raw_prob, _PROB_EPS, 1.0 - _PROB_EPS))
            delta_ll = _POSITIVE_LLR_WEIGHT * max(0.0, _logit(p) - prior_logit)
            pos_flag = 1
        else:
            delta_ll = neg_step
            pos_flag = 0

        frames.append(obs.frame_idx)
        deltas.append(delta_ll)
        pos_flags.append(pos_flag)

    if not frames:
        return TrackDecision(
            track_id=track_id,
            is_staff=False,
            start_frame=start_frame,
            end_frame=end_frame,
            observed_frames=observed_frames,
            positive_tag_frames=0,
            max_tag_prob=0.0,
            cumulative_log_odds=0.0,
            peak_window_positive_frames=0,
            peak_window_log_odds=0.0,
            travel_px=rounded_travel_px,
        )

    eval_start = frames[0]
    eval_end = frames[-1]
    window_w = max(1, int(config.fusion_window_frames))
    max_start = max(eval_start, eval_end - window_w + 1)

    if eval_end - eval_start + 1 <= window_w:
        candidate_starts = [eval_start]
    else:
        start_set = {eval_start, max_start}
        for f in frames:
            if eval_start <= f <= max_start:
                start_set.add(f)
            aligned = f - window_w + 1
            if eval_start <= aligned <= max_start:
                start_set.add(aligned)
        candidate_starts = sorted(start_set)

    n_obs = len(frames)
    left = 0
    right = 0
    win_ll = 0.0
    win_pos = 0

    best_qualifying: tuple[float, int] | None = None
    best_overall: tuple[float, int] | None = None

    for w_start in candidate_starts:
        w_end = w_start + window_w - 1
        while right < n_obs and frames[right] <= w_end:
            win_ll += deltas[right]
            win_pos += pos_flags[right]
            right += 1
        while left < right and frames[left] < w_start:
            win_ll -= deltas[left]
            win_pos -= pos_flags[left]
            left += 1

        if best_overall is None or (win_ll, win_pos) > best_overall:
            best_overall = (win_ll, win_pos)

        if (
            win_pos >= config.min_positive_frames
            and win_ll >= config.log_odds_threshold
            and (best_qualifying is None or (win_ll, win_pos) > best_qualifying)
        ):
            best_qualifying = (win_ll, win_pos)

    if best_qualifying is not None:
        peak_window_ll, peak_window_pos = best_qualifying
    elif best_overall is not None:
        peak_window_ll, peak_window_pos = best_overall
    else:
        peak_window_ll, peak_window_pos = 0.0, 0

    is_staff = (
        observed_frames >= config.min_staff_track_frames
        and peak_window_pos >= config.min_positive_frames
        and peak_window_ll >= config.log_odds_threshold
        and max_tag_prob >= config.min_peak_tag_prob
        and travel_px >= config.min_track_travel_px
    )

    rounded_peak_ll = round(float(peak_window_ll), 4)
    return TrackDecision(
        track_id=track_id,
        is_staff=is_staff,
        start_frame=start_frame,
        end_frame=end_frame,
        observed_frames=observed_frames,
        positive_tag_frames=total_positive_frames,
        max_tag_prob=round(max_tag_prob, 4),
        cumulative_log_odds=rounded_peak_ll,
        peak_window_positive_frames=int(peak_window_pos),
        peak_window_log_odds=rounded_peak_ll,
        travel_px=rounded_travel_px,
    )


def extract_staff_intervals(
    records: list[FrameStaffRecord],
    fps: float,
) -> list[dict[str, int | float]]:
    """Collapse contiguous ``staff_present`` frame records into summary intervals."""
    effective_fps = float(fps) if fps > 0 else 30.0
    intervals: list[dict[str, int | float]] = []

    start_frame: int | None = None
    prev_frame: int | None = None

    for rec in sorted(records, key=lambda r: r.frame_idx):
        if rec.staff_present:
            if start_frame is None:
                start_frame = rec.frame_idx
            elif prev_frame is not None and rec.frame_idx != prev_frame + 1:
                intervals.append(
                    {
                        "start_frame": start_frame,
                        "end_frame": prev_frame,
                        "start_sec": round(start_frame / effective_fps, 3),
                        "end_sec": round(prev_frame / effective_fps, 3),
                        "frame_count": prev_frame - start_frame + 1,
                    }
                )
                start_frame = rec.frame_idx
            prev_frame = rec.frame_idx
        elif start_frame is not None and prev_frame is not None:
            intervals.append(
                {
                    "start_frame": start_frame,
                    "end_frame": prev_frame,
                    "start_sec": round(start_frame / effective_fps, 3),
                    "end_sec": round(prev_frame / effective_fps, 3),
                    "frame_count": prev_frame - start_frame + 1,
                }
            )
            start_frame = None
            prev_frame = None

    if start_frame is not None and prev_frame is not None:
        intervals.append(
            {
                "start_frame": start_frame,
                "end_frame": prev_frame,
                "start_sec": round(start_frame / effective_fps, 3),
                "end_sec": round(prev_frame / effective_fps, 3),
                "frame_count": prev_frame - start_frame + 1,
            }
        )

    return intervals


def stitch_staff_tracks(
    records: list[FrameStaffRecord],
    fps: float,
    max_gap_frames: int,
    max_speed_px_per_frame: float,
) -> list[FrameStaffRecord]:
    """Bridge short spatial-temporal gaps between consecutive confirmed staff tracks.

    Handles brief detection losses directly under the 90-degree camera nadir by linearly
    interpolating ``(x, y)`` and ``bbox_xyxy`` whenever the gap is within ``max_gap_frames``
    and the implied pixel velocity does not exceed ``max_speed_px_per_frame``.
    """
    if not records or max_gap_frames <= 0 or max_speed_px_per_frame < 0.0:
        return list(records)

    effective_fps = float(fps) if fps > 0 else 30.0
    stitched = list(records)
    staff_indices = [idx for idx, rec in enumerate(stitched) if rec.staff_present]

    for prev_idx, next_idx in itertools.pairwise(staff_indices):
        gap = next_idx - prev_idx - 1
        if not (1 <= gap <= max_gap_frames):
            continue

        prev_rec = stitched[prev_idx]
        next_rec = stitched[next_idx]
        if (
            prev_rec.x is None
            or prev_rec.y is None
            or next_rec.x is None
            or next_rec.y is None
            or prev_rec.bbox_xyxy is None
            or next_rec.bbox_xyxy is None
        ):
            continue

        span = float(next_idx - prev_idx)
        distance = math.hypot(next_rec.x - prev_rec.x, next_rec.y - prev_rec.y)
        if (distance / span) > max_speed_px_per_frame:
            continue

        for interp_idx in range(prev_idx + 1, next_idx):
            alpha = (interp_idx - prev_idx) / span
            interp_bbox = (
                prev_rec.bbox_xyxy[0] + alpha * (next_rec.bbox_xyxy[0] - prev_rec.bbox_xyxy[0]),
                prev_rec.bbox_xyxy[1] + alpha * (next_rec.bbox_xyxy[1] - prev_rec.bbox_xyxy[1]),
                prev_rec.bbox_xyxy[2] + alpha * (next_rec.bbox_xyxy[2] - prev_rec.bbox_xyxy[2]),
                prev_rec.bbox_xyxy[3] + alpha * (next_rec.bbox_xyxy[3] - prev_rec.bbox_xyxy[3]),
            )
            interp_x = prev_rec.x + alpha * (next_rec.x - prev_rec.x)
            interp_y = prev_rec.y + alpha * (next_rec.y - prev_rec.y)
            f_idx = stitched[interp_idx].frame_idx
            stitched[interp_idx] = FrameStaffRecord(
                frame_idx=f_idx,
                timestamp_sec=f_idx / effective_fps,
                staff_present=True,
                track_id=prev_rec.track_id,
                x=float(interp_x),
                y=float(interp_y),
                bbox_xyxy=interp_bbox,
                tag_bbox_xyxy=None,
                tag_prob=0.0,
                interpolated=True,
            )

    return stitched


def fuse_tracks(
    observations_by_track: dict[int, list[TrackObservation]],
    tag_results_by_key: dict[tuple[int, int], TagDetection],
    total_frames: int,
    fps: float,
    config: PipelineConfig | None = None,
) -> tuple[list[FrameStaffRecord], list[TrackDecision]]:
    """Fuse Stage 1 tracks with Stage 2 tag probabilities and interpolate short internal gaps.

    Args:
        observations_by_track: Mapping from ``track_id`` to its ``TrackObservation`` list.
        tag_results_by_key: Mapping from ``(frame_idx, track_id)`` to ``TagDetection``.
        total_frames: Total number of frames in the source video.
        fps: Video frame rate in frames per second.
        config: Pipeline configuration containing fusion and interpolation parameters.

    Returns:
        Tuple of ``(frame_records, track_decisions)`` covering ``0 .. total_frames - 1``.
    """
    cfg = config if config is not None else PipelineConfig()
    effective_fps = float(fps) if fps > 0 else 30.0

    decisions: list[TrackDecision] = []
    decision_by_id: dict[int, TrackDecision] = {}

    for track_id in sorted(observations_by_track.keys()):
        decision = _evaluate_track_evidence(
            track_id=track_id,
            observations=observations_by_track[track_id],
            tag_results_by_key=tag_results_by_key,
            config=cfg,
        )
        decisions.append(decision)
        decision_by_id[track_id] = decision

    # Candidate staff records per frame (supports rare multi-staff overlap deterministically).
    candidates_by_frame: dict[int, list[tuple[FrameStaffRecord, float]]] = {}

    for decision in decisions:
        if not decision.is_staff:
            continue

        track_id = decision.track_id
        ordered_obs = sorted(observations_by_track[track_id], key=lambda obs: obs.frame_idx)

        # Deduplicate by frame_idx if any duplicate frame exists.
        unique_obs: list[TrackObservation] = []
        seen_frames: set[int] = set()
        for obs in ordered_obs:
            if 0 <= obs.frame_idx < total_frames and obs.frame_idx not in seen_frames:
                unique_obs.append(obs)
                seen_frames.add(obs.frame_idx)

        for obs in unique_obs:
            det = tag_results_by_key.get((obs.frame_idx, track_id))
            tag_prob = float(det.prob) if det is not None else 0.0
            tag_bbox = (
                det.frame_bbox_xyxy
                if (det is not None and det.roi_bbox_xyxy is not None)
                else None
            )
            record = FrameStaffRecord(
                frame_idx=obs.frame_idx,
                timestamp_sec=obs.frame_idx / effective_fps,
                staff_present=True,
                track_id=track_id,
                x=float(obs.centroid_xy[0]),
                y=float(obs.centroid_xy[1]),
                bbox_xyxy=obs.bbox_xyxy,
                tag_bbox_xyxy=tag_bbox,
                tag_prob=tag_prob,
                interpolated=False,
            )
            candidates_by_frame.setdefault(obs.frame_idx, []).append(
                (record, decision.cumulative_log_odds)
            )

        # Linearly interpolate short internal detection drops within this confirmed staff track.
        for prev_obs, next_obs in itertools.pairwise(unique_obs):
            gap = next_obs.frame_idx - prev_obs.frame_idx - 1
            if 1 <= gap <= cfg.max_gap_interp_frames:
                span = float(next_obs.frame_idx - prev_obs.frame_idx)
                for interp_frame in range(prev_obs.frame_idx + 1, next_obs.frame_idx):
                    alpha = (interp_frame - prev_obs.frame_idx) / span
                    interp_bbox = (
                        prev_obs.bbox_xyxy[0] + alpha * (next_obs.bbox_xyxy[0] - prev_obs.bbox_xyxy[0]),
                        prev_obs.bbox_xyxy[1] + alpha * (next_obs.bbox_xyxy[1] - prev_obs.bbox_xyxy[1]),
                        prev_obs.bbox_xyxy[2] + alpha * (next_obs.bbox_xyxy[2] - prev_obs.bbox_xyxy[2]),
                        prev_obs.bbox_xyxy[3] + alpha * (next_obs.bbox_xyxy[3] - prev_obs.bbox_xyxy[3]),
                    )
                    interp_x = prev_obs.centroid_xy[0] + alpha * (
                        next_obs.centroid_xy[0] - prev_obs.centroid_xy[0]
                    )
                    interp_y = prev_obs.centroid_xy[1] + alpha * (
                        next_obs.centroid_xy[1] - prev_obs.centroid_xy[1]
                    )
                    interp_record = FrameStaffRecord(
                        frame_idx=interp_frame,
                        timestamp_sec=interp_frame / effective_fps,
                        staff_present=True,
                        track_id=track_id,
                        x=float(interp_x),
                        y=float(interp_y),
                        bbox_xyxy=interp_bbox,
                        tag_bbox_xyxy=None,
                        tag_prob=0.0,
                        interpolated=True,
                    )
                    candidates_by_frame.setdefault(interp_frame, []).append(
                        (interp_record, decision.cumulative_log_odds)
                    )

    frame_records: list[FrameStaffRecord] = []
    for frame_idx in range(total_frames):
        candidates = candidates_by_frame.get(frame_idx)
        if not candidates:
            frame_records.append(
                FrameStaffRecord(
                    frame_idx=frame_idx,
                    timestamp_sec=frame_idx / effective_fps,
                    staff_present=False,
                    track_id=None,
                    x=None,
                    y=None,
                    bbox_xyxy=None,
                    tag_bbox_xyxy=None,
                    tag_prob=0.0,
                    interpolated=False,
                )
            )
            continue

        # Deterministic tie-breaking: observed > interpolated, higher tag_prob, higher log-odds, lower track_id.
        best_record, _ = max(
            candidates,
            key=lambda item: (
                0 if item[0].interpolated else 1,
                item[0].tag_prob,
                item[1],
                -(item[0].track_id or 0),
            ),
        )
        frame_records.append(best_record)

    frame_records = stitch_staff_tracks(
        records=frame_records,
        fps=effective_fps,
        max_gap_frames=cfg.max_stitch_gap_frames,
        max_speed_px_per_frame=cfg.max_stitch_speed_px_per_frame,
    )

    return frame_records, decisions
