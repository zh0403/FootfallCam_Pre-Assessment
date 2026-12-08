"""Unit tests for Stage 3 track-level Bayesian log-odds fusion and gap interpolation."""

from __future__ import annotations

import pytest

from src.config import PipelineConfig
from src.tag_verifier import TagDetection
from src.temporal_fusion import (
    FrameStaffRecord,
    extract_staff_intervals,
    fuse_tracks,
    stitch_staff_tracks,
)
from src.tracker import TrackObservation


def _make_obs(
    frame_idx: int,
    track_id: int,
    cx: float = 200.0,
    cy: float = 300.0,
    fps: float = 25.0,
) -> TrackObservation:
    half_w, half_h = 30.0, 40.0
    return TrackObservation(
        frame_idx=frame_idx,
        timestamp_sec=frame_idx / fps,
        track_id=track_id,
        bbox_xyxy=(cx - half_w, cy - half_h, cx + half_w, cy + half_h),
        centroid_xy=(cx, cy),
        conf=0.85,
    )


def test_short_staff_pass_confirmed_and_backpropagated() -> None:
    cfg = PipelineConfig()
    # 12-frame staff pass where the tag is only visible on 3 of 12 frames (25% visibility).
    obs_list = [_make_obs(f, track_id=7, cx=100.0 + f * 5.0, cy=250.0) for f in range(10, 22)]
    tag_results = {
        (13, 7): TagDetection(prob=0.82, roi_bbox_xyxy=(80.0, 80.0, 110.0, 100.0), frame_bbox_xyxy=(160.0, 240.0, 175.0, 250.0)),
        (15, 7): TagDetection(prob=0.76, roi_bbox_xyxy=(80.0, 80.0, 110.0, 100.0), frame_bbox_xyxy=(170.0, 240.0, 185.0, 250.0)),
        (17, 7): TagDetection(prob=0.88, roi_bbox_xyxy=(80.0, 80.0, 110.0, 100.0), frame_bbox_xyxy=(180.0, 240.0, 195.0, 250.0)),
    }

    records, decisions = fuse_tracks(
        observations_by_track={7: obs_list},
        tag_results_by_key=tag_results,
        total_frames=30,
        fps=25.0,
        config=cfg,
    )

    assert len(decisions) == 1
    dec = decisions[0]
    assert dec.track_id == 7
    assert dec.is_staff is True
    assert dec.positive_tag_frames == 3
    assert dec.cumulative_log_odds >= cfg.log_odds_threshold

    # Full-track back-propagation: all 12 frames [10..21] must have staff_present=True.
    assert len(records) == 30
    staff_frames = [r.frame_idx for r in records if r.staff_present]
    assert staff_frames == list(range(10, 22))
    # Frame 10 had no raw tag detection but is still marked staff_present via back-propagation.
    assert records[10].staff_present is True
    assert records[10].tag_bbox_xyxy is None
    assert records[13].tag_bbox_xyxy == (160.0, 240.0, 175.0, 250.0)


def test_long_non_staff_stationary_track_rejects_glitches() -> None:
    cfg = PipelineConfig()
    # Track 1: 550 frames, zero positive detections.
    t1_obs = [_make_obs(f, track_id=1, cx=400.0, cy=400.0) for f in range(550)]
    # Track 2: 550 frames, 1 strong spurious false positive (must be rejected by min_positive_frames).
    t2_obs = [_make_obs(f, track_id=2, cx=500.0, cy=400.0) for f in range(550)]
    # Track 3: 550 frames, 2 widely separated isolated glitches (must decay back and fail threshold).
    t3_obs = [_make_obs(f, track_id=3, cx=600.0, cy=400.0) for f in range(550)]

    neg_det = TagDetection(prob=0.05, roi_bbox_xyxy=None, frame_bbox_xyxy=None)
    tag_results = {
        (f, tid): neg_det
        for tid in (1, 2, 3)
        for f in range(550)
    }
    tag_results[(250, 2)] = TagDetection(prob=0.95, roi_bbox_xyxy=(50.0, 50.0, 70.0, 65.0), frame_bbox_xyxy=(490.0, 390.0, 505.0, 400.0))
    tag_results[(100, 3)] = TagDetection(prob=0.65, roi_bbox_xyxy=(50.0, 50.0, 70.0, 65.0), frame_bbox_xyxy=(590.0, 390.0, 605.0, 400.0))
    tag_results[(420, 3)] = TagDetection(prob=0.65, roi_bbox_xyxy=(50.0, 50.0, 70.0, 65.0), frame_bbox_xyxy=(590.0, 390.0, 605.0, 400.0))

    records, decisions = fuse_tracks(
        observations_by_track={1: t1_obs, 2: t2_obs, 3: t3_obs},
        tag_results_by_key=tag_results,
        total_frames=550,
        fps=25.0,
        config=cfg,
    )

    by_id = {d.track_id: d for d in decisions}
    assert by_id[1].is_staff is False
    assert by_id[1].cumulative_log_odds < 0.0
    assert by_id[2].is_staff is False
    assert by_id[2].positive_tag_frames == 1
    assert by_id[3].is_staff is False
    assert all(not r.staff_present for r in records)


def test_short_noise_track_below_min_staff_frames_rejected() -> None:
    cfg = PipelineConfig(min_staff_track_frames=5)
    # Only 3 observed frames (< 5), even with 3 high-confidence tag hits.
    obs_list = [_make_obs(f, track_id=9) for f in (5, 6, 7)]
    tag_results = {
        (f, 9): TagDetection(prob=0.92, roi_bbox_xyxy=(10.0, 10.0, 30.0, 20.0), frame_bbox_xyxy=(190.0, 290.0, 210.0, 305.0))
        for f in (5, 6, 7)
    }

    records, decisions = fuse_tracks(
        observations_by_track={9: obs_list},
        tag_results_by_key=tag_results,
        total_frames=20,
        fps=25.0,
        config=cfg,
    )
    assert decisions[0].is_staff is False
    assert all(not r.staff_present for r in records)


def test_internal_gap_linear_interpolation_and_large_gap_split() -> None:
    cfg = PipelineConfig(max_gap_interp_frames=10, max_stitch_gap_frames=0)
    # Observed frames: [10, 11, 12], then 4-frame gap (13, 14, 15, 16), then [17, 18, 19],
    # then 15-frame gap (20..34, exceeds max_gap_interp_frames=10), then [35, 36].
    obs_frames = [10, 11, 12, 17, 18, 19, 35, 36]
    obs_list = [
        _make_obs(f, track_id=4, cx=100.0 + f * 10.0, cy=200.0 + f * 2.0)
        for f in obs_frames
    ]
    tag_results = {
        (10, 4): TagDetection(prob=0.85, roi_bbox_xyxy=(50.0, 50.0, 80.0, 70.0), frame_bbox_xyxy=(190.0, 215.0, 210.0, 225.0)),
        (11, 4): TagDetection(prob=0.86, roi_bbox_xyxy=(50.0, 50.0, 80.0, 70.0), frame_bbox_xyxy=(200.0, 217.0, 220.0, 227.0)),
        (18, 4): TagDetection(prob=0.84, roi_bbox_xyxy=(50.0, 50.0, 80.0, 70.0), frame_bbox_xyxy=(270.0, 231.0, 290.0, 241.0)),
    }

    records, decisions = fuse_tracks(
        observations_by_track={4: obs_list},
        tag_results_by_key=tag_results,
        total_frames=45,
        fps=25.0,
        config=cfg,
    )

    assert decisions[0].is_staff is True

    # Frames 13..16 should be linearly interpolated.
    for f in range(13, 17):
        rec = records[f]
        assert rec.staff_present is True
        assert rec.interpolated is True
        assert rec.track_id == 4
        assert rec.x == pytest.approx(100.0 + f * 10.0, abs=1e-4)
        assert rec.y == pytest.approx(200.0 + f * 2.0, abs=1e-4)
        assert rec.bbox_xyxy is not None

    # Frames 20..34 (gap=15 > 10) must NOT be interpolated.
    for f in range(20, 35):
        assert records[f].staff_present is False
        assert records[f].interpolated is False

    intervals = extract_staff_intervals(records, fps=25.0)
    assert len(intervals) == 2
    assert intervals[0]["start_frame"] == 10
    assert intervals[0]["end_frame"] == 19
    assert intervals[0]["frame_count"] == 10
    assert intervals[1]["start_frame"] == 35
    assert intervals[1]["end_frame"] == 36
    assert intervals[1]["frame_count"] == 2


def test_sliding_window_rejects_sparse_noise_on_800_frame_stationary_track() -> None:
    cfg = PipelineConfig()
    # 800-frame stationary seated customer with 6 high-confidence isolated glitches spaced
    # every 120 frames (never >= 3 within any 45-frame window) PLUS another 800-frame customer
    # with 3 weak borderline detections inside a 45-frame window (insufficient peak log-odds).
    t1_obs = [_make_obs(f, track_id=11, cx=250.0, cy=350.0) for f in range(800)]
    t2_obs = [_make_obs(f, track_id=12, cx=650.0, cy=350.0) for f in range(800)]

    neg_det = TagDetection(prob=0.05, roi_bbox_xyxy=None, frame_bbox_xyxy=None)
    tag_results = {
        (f, tid): neg_det
        for tid in (11, 12)
        for f in range(800)
    }
    for f in (60, 180, 300, 420, 540, 660):
        tag_results[(f, 11)] = TagDetection(
            prob=0.92,
            roi_bbox_xyxy=(110.0, 110.0, 138.0, 128.0),
            frame_bbox_xyxy=(240.0, 340.0, 258.0, 352.0),
        )
    for f in (200, 215, 230):
        tag_results[(f, 12)] = TagDetection(
            prob=0.47,
            roi_bbox_xyxy=(110.0, 110.0, 138.0, 128.0),
            frame_bbox_xyxy=(640.0, 340.0, 658.0, 352.0),
        )

    records, decisions = fuse_tracks(
        observations_by_track={11: t1_obs, 12: t2_obs},
        tag_results_by_key=tag_results,
        total_frames=800,
        fps=25.0,
        config=cfg,
    )
    by_id = {d.track_id: d for d in decisions}
    assert by_id[11].is_staff is False
    assert by_id[11].positive_tag_frames == 6
    assert by_id[11].peak_window_positive_frames == 1
    assert by_id[12].is_staff is False
    assert by_id[12].peak_window_positive_frames == 3
    assert by_id[12].peak_window_log_odds < cfg.log_odds_threshold
    assert all(not r.staff_present for r in records)


def test_sliding_window_confirms_short_walker_and_stationary_staff() -> None:
    cfg = PipelineConfig(min_track_travel_px=0.0)
    # Track 21: 30-frame walking staff pass with 3 moderate-high chest hits
    walker_obs = [_make_obs(f, track_id=21, cx=450.0, cy=80.0 + f * 18.0) for f in range(10, 40)]
    # Track 22: 600-frame stationary staff member whose tag is clearly visible over a 35-frame span
    stationary_obs = [_make_obs(f, track_id=22, cx=320.0, cy=280.0) for f in range(600)]

    tag_results = {
        (16, 21): TagDetection(prob=0.72, roi_bbox_xyxy=(110.0, 110.0, 138.0, 128.0), frame_bbox_xyxy=(442.0, 360.0, 458.0, 372.0)),
        (22, 21): TagDetection(prob=0.78, roi_bbox_xyxy=(110.0, 110.0, 138.0, 128.0), frame_bbox_xyxy=(442.0, 468.0, 458.0, 480.0)),
        (29, 21): TagDetection(prob=0.81, roi_bbox_xyxy=(110.0, 110.0, 138.0, 128.0), frame_bbox_xyxy=(442.0, 594.0, 458.0, 606.0)),
    }
    for f in (250, 256, 263, 270, 278):
        tag_results[(f, 22)] = TagDetection(
            prob=0.68,
            roi_bbox_xyxy=(110.0, 110.0, 138.0, 128.0),
            frame_bbox_xyxy=(312.0, 274.0, 328.0, 286.0),
        )

    records, decisions = fuse_tracks(
        observations_by_track={21: walker_obs, 22: stationary_obs},
        tag_results_by_key=tag_results,
        total_frames=600,
        fps=25.0,
        config=cfg,
    )
    by_id = {d.track_id: d for d in decisions}
    assert by_id[21].is_staff is True
    assert by_id[21].peak_window_positive_frames == 3
    assert by_id[21].peak_window_log_odds >= cfg.log_odds_threshold

    assert by_id[22].is_staff is True
    assert by_id[22].peak_window_positive_frames == 5
    assert by_id[22].peak_window_log_odds >= cfg.log_odds_threshold
    assert sum(1 for r in records if r.staff_present) == 600


def test_strided_unevaluated_frames_do_not_penalize_log_odds() -> None:
    cfg = PipelineConfig(tag_conf_threshold=0.45, light_shirt_tag_conf_threshold=0.35)
    # 20-frame walking pass evaluated only on even frames (stride=2); odd frames omitted.
    obs_list = [_make_obs(f, track_id=31, cx=300.0, cy=100.0 + f * 12.0) for f in range(20)]
    neg_det = TagDetection(prob=0.08, roi_bbox_xyxy=None, frame_bbox_xyxy=None)

    strided_tags: dict[tuple[int, int], TagDetection] = {
        (f, 31): neg_det for f in range(0, 20, 2)
    }
    # 3 valid light-shirt CLAHE hits including prob=0.38 (< 0.45 raw threshold, roi_bbox_xyxy set)
    for f, prob in ((4, 0.38), (8, 0.65), (12, 0.70)):
        strided_tags[(f, 31)] = TagDetection(
            prob=prob,
            roi_bbox_xyxy=(110.0, 110.0, 138.0, 128.0),
            frame_bbox_xyxy=(292.0, 100.0 + f * 12.0, 308.0, 112.0 + f * 12.0),
        )

    records, decisions = fuse_tracks(
        observations_by_track={31: obs_list},
        tag_results_by_key=strided_tags,
        total_frames=25,
        fps=25.0,
        config=cfg,
    )
    assert len(decisions) == 1
    dec_strided = decisions[0]
    assert dec_strided.is_staff is True
    assert dec_strided.positive_tag_frames == 3
    assert dec_strided.peak_window_log_odds >= cfg.log_odds_threshold
    # Valid light-shirt frame_bbox_xyxy must be preserved even when prob < 0.45
    assert records[4].tag_bbox_xyxy is not None

    # Compare against dense negative evaluation on the odd frames: strided must have higher log-odds.
    dense_tags = dict(strided_tags)
    for f in range(1, 20, 2):
        dense_tags[(f, 31)] = neg_det
    _, dense_decisions = fuse_tracks(
        observations_by_track={31: obs_list},
        tag_results_by_key=dense_tags,
        total_frames=25,
        fps=25.0,
        config=cfg,
    )
    assert dec_strided.peak_window_log_odds > dense_decisions[0].peak_window_log_odds


def test_stitch_staff_tracks_bridges_nadir_gap_and_rejects_cross_room_jump() -> None:
    cfg = PipelineConfig(max_stitch_gap_frames=18, max_stitch_speed_px_per_frame=35.0)
    # Track 10 approaches nadir (frames 10..19, y=200..290), drops for 14 frames (20..33),
    # then Track 15 emerges on the other side of nadir (frames 34..43, y=440..530).
    # Distance across 15-frame span (19 -> 34) is 150 px -> 10 px/frame <= 35 px/frame -> STITCH!
    t10_obs = [_make_obs(f, track_id=10, cx=450.0, cy=100.0 + f * 10.0) for f in range(10, 20)]
    t15_obs = [_make_obs(f, track_id=15, cx=450.0, cy=100.0 + f * 10.0) for f in range(34, 44)]

    # Track 20 appears 8 frames later (frame 52) on the opposite side of the room (cx=900, cy=100..190).
    # Distance from (450, 530) to (900, 100) is ~622 px over 9 frames = 69.1 px/frame > 35 -> REJECT!
    t20_obs = [_make_obs(f, track_id=20, cx=900.0, cy=100.0 + (f - 52) * 10.0) for f in range(52, 62)]

    tag_results: dict[tuple[int, int], TagDetection] = {}
    for tid, start_f in ((10, 10), (15, 34), (20, 52)):
        for f in (start_f + 1, start_f + 3, start_f + 5):
            tag_results[(f, tid)] = TagDetection(
                prob=0.85,
                roi_bbox_xyxy=(110.0, 110.0, 138.0, 128.0),
                frame_bbox_xyxy=(440.0, 200.0, 460.0, 215.0),
            )

    records, decisions = fuse_tracks(
        observations_by_track={10: t10_obs, 15: t15_obs, 20: t20_obs},
        tag_results_by_key=tag_results,
        total_frames=70,
        fps=25.0,
        config=cfg,
    )
    assert all(d.is_staff for d in decisions)

    # Gap frames 20..33 must be stitched seamlessly with linear (x, y) & bbox interpolation.
    for f in range(20, 34):
        rec = records[f]
        assert rec.staff_present is True
        assert rec.interpolated is True
        assert rec.track_id == 10
        assert rec.tag_prob == 0.0
        assert rec.tag_bbox_xyxy is None
        assert rec.x == pytest.approx(450.0, abs=1e-4)
        assert rec.y == pytest.approx(100.0 + f * 10.0, abs=1e-4)
        assert rec.bbox_xyxy is not None

    # Cross-room jump frames 44..51 must NOT be stitched.
    for f in range(44, 52):
        assert records[f].staff_present is False
        assert records[f].interpolated is False

    intervals = extract_staff_intervals(records, fps=25.0)
    assert len(intervals) == 2
    assert intervals[0]["start_frame"] == 10
    assert intervals[0]["end_frame"] == 43
    assert intervals[1]["start_frame"] == 52
    assert intervals[1]["end_frame"] == 61

    # Direct stitch_staff_tracks check: gap > max_gap_frames (20 > 18) must NOT be bridged.
    sparse_records = [
        FrameStaffRecord(
            frame_idx=f,
            timestamp_sec=f / 25.0,
            staff_present=(f in (0, 21)),
            track_id=1 if f == 0 else (2 if f == 21 else None),
            x=400.0 if f in (0, 21) else None,
            y=(300.0 if f == 0 else (340.0 if f == 21 else None)),
            bbox_xyxy=(370.0, 260.0, 430.0, 340.0) if f in (0, 21) else None,
            tag_bbox_xyxy=None,
            tag_prob=0.0,
            interpolated=False,
        )
        for f in range(22)
    ]
    unstitched = stitch_staff_tracks(
        sparse_records,
        fps=25.0,
        max_gap_frames=18,
        max_speed_px_per_frame=35.0,
    )
    assert sum(1 for r in unstitched if r.staff_present) == 2


def test_default_config_rejects_low_confidence_drift_track() -> None:
    cfg = PipelineConfig()
    # Moving seated/desk drift track with max_tag_prob=0.56 (< 0.60) and peak_window_log_odds ~ 3.4 (< 4.0).
    obs_list = [_make_obs(f, track_id=41, cx=200.0 + f * 5.0, cy=300.0) for f in range(20)]
    neg_det = TagDetection(prob=0.05, roi_bbox_xyxy=None, frame_bbox_xyxy=None)
    tag_results = {(f, 41): neg_det for f in range(16)}
    for f, prob in ((3, 0.56), (7, 0.48), (11, 0.45)):
        tag_results[(f, 41)] = TagDetection(
            prob=prob,
            roi_bbox_xyxy=(110.0, 110.0, 138.0, 128.0),
            frame_bbox_xyxy=(210.0, 290.0, 226.0, 302.0),
        )

    records, decisions = fuse_tracks(
        observations_by_track={41: obs_list},
        tag_results_by_key=tag_results,
        total_frames=25,
        fps=25.0,
        config=cfg,
    )
    dec = decisions[0]
    assert dec.travel_px >= cfg.min_track_travel_px
    assert dec.max_tag_prob == pytest.approx(0.56, abs=1e-4)
    assert 3.0 <= dec.peak_window_log_odds <= 3.6
    assert dec.is_staff is False
    assert all(not r.staff_present for r in records)


def test_default_config_rejects_stationary_edge_ghost_even_with_high_scores() -> None:
    cfg = PipelineConfig()
    # Edge-of-frame ghost track with tiny jitter (travel_px = 5.0 < 10 px) and very high raw tag scores.
    obs_list = [
        _make_obs(f, track_id=42, cx=12.0 + (f % 3) * 2.0, cy=18.0 + (f % 2) * 3.0)
        for f in range(30)
    ]
    tag_results = {
        (f, 42): TagDetection(
            prob=0.92,
            roi_bbox_xyxy=(110.0, 110.0, 138.0, 128.0),
            frame_bbox_xyxy=(8.0, 12.0, 24.0, 24.0),
        )
        for f in (5, 9, 13, 17, 21)
    }

    records, decisions = fuse_tracks(
        observations_by_track={42: obs_list},
        tag_results_by_key=tag_results,
        total_frames=35,
        fps=25.0,
        config=cfg,
    )
    dec = decisions[0]
    assert dec.travel_px == pytest.approx(5.0, abs=1e-2)
    assert dec.travel_px < 10.0
    assert dec.max_tag_prob == pytest.approx(0.92, abs=1e-4)
    assert dec.peak_window_log_odds >= cfg.log_odds_threshold
    assert dec.is_staff is False
    assert all(not r.staff_present for r in records)


def test_default_config_confirms_moving_white_shirt_staff_track() -> None:
    cfg = PipelineConfig()
    # Moving white-shirt staff pass: travel_px = 240 px (>= 100), max_tag_prob = 0.72, peak_log_odds ~ 4.9.
    obs_list = [_make_obs(f, track_id=43, cx=460.0, cy=100.0 + f * 10.0) for f in range(25)]
    neg_det = TagDetection(prob=0.05, roi_bbox_xyxy=None, frame_bbox_xyxy=None)
    tag_results = {(f, 43): neg_det for f in range(0, 20, 2)}
    for f, prob in ((6, 0.72), (10, 0.66), (14, 0.52)):
        tag_results[(f, 43)] = TagDetection(
            prob=prob,
            roi_bbox_xyxy=(110.0, 110.0, 138.0, 128.0),
            frame_bbox_xyxy=(452.0, 100.0 + f * 10.0, 468.0, 112.0 + f * 10.0),
        )

    records, decisions = fuse_tracks(
        observations_by_track={43: obs_list},
        tag_results_by_key=tag_results,
        total_frames=30,
        fps=25.0,
        config=cfg,
    )
    dec = decisions[0]
    assert dec.travel_px >= 100.0
    assert dec.max_tag_prob == pytest.approx(0.72, abs=1e-4)
    assert 4.7 <= dec.peak_window_log_odds <= 5.1
    assert dec.is_staff is True
    assert sum(1 for r in records if r.staff_present) == 25
