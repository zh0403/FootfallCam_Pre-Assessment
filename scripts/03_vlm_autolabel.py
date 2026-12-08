"""Stage 2 Teacher Auto-Labeler: Gemini Vision VLM assessment + HITL QC audit grid."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class CropTagAssessment(BaseModel):
    """Structured VLM assessment for a single overhead person ROI crop."""

    crop_id: str = Field(
        description="Exact crop_id string provided immediately before this candidate crop image."
    )
    has_staff_tag: bool = Field(
        description="True if the piano-key staff name tag fiducial is visible on the person."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Estimated probability in [0.0, 1.0] that the piano-key staff name tag "
            "is visible on this person (near 1.0 = clearly visible, near 0.0 = absent)."
        ),
    )
    shirt_tone: str = Field(
        description="Short description of torso shirt tone, e.g. 'black/dark', 'white/light', 'grey', 'colored'."
    )
    notes: str = Field(
        description="Concise visual justification (<= 16 words) referencing chest cues or distractors."
    )


class BatchCropAssessment(BaseModel):
    """Structured VLM response containing one assessment per candidate crop in the batch."""

    assessments: list[CropTagAssessment]


VLM_BATCH_PROMPT = """You are a precision computer-vision quality auditor for a 90-degree top-down overhead retail camera.

The FIRST image is the REFERENCE STAFF NAME TAG:
- A rectangular monochrome badge (~1.6:1 aspect ratio) with a solid black top bar and 3 evenly spaced vertical black teeth hanging down (creating 4 bright white vertical slots — a "piano-key" comb pattern) above a white lower strip.

Following the reference image are one or more numbered CANDIDATE OVERHEAD PERSON ROI CROPS, each preceded by its exact `crop_id` label.
Evaluate EACH candidate crop INDEPENDENTLY and determine whether that person is wearing this exact piano-key staff name tag on their chest/torso.

Important overhead visual rules:
1. Orientation & scale: The person and badge can be rotated at ANY angle (0-360 degrees), foreshortened by chest slope, small, or slightly motion-blurred.
2. On DARK / BLACK shirts: The badge appears as a bright white rectangular/trapezoidal patch with dark vertical piano-key teeth/notches along one edge (4 bright slots).
3. On WHITE / LIGHT shirts: The white badge background blends into the white shirt, so ONLY the dark top bar and 3 dark comb teeth stand out as a compact dark piano-key/comb mark on the chest.
4. Reject distractors: Do NOT mark True for plain collars, shoulder seams, straps/lanyards without a comb badge, plain white patches without teeth, specular highlights, floor tiles, or background objects.

Return ONLY valid JSON matching the requested schema with an assessment entry for EVERY `crop_id` provided in this batch:
- crop_id: exact matching crop_id string
- has_staff_tag: boolean
- confidence: float in [0.0, 1.0] representing the probability that the staff name tag IS present
- shirt_tone: concise shirt tone string
- notes: brief visual explanation (max 16 words)
"""

FALLBACK_VISION_MODELS = ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite")

_FRAME_RE = re.compile(r"frame_(\d+)", re.IGNORECASE)
_TRACK_DIR_RE = re.compile(r"track_(\d+)", re.IGNORECASE)
_RETRY_SEC_RE = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for VLM auto-labeling and HITL QC grid generation."""
    parser = argparse.ArgumentParser(
        description="Auto-label Stage 1 person ROI crops using Gemini Vision VLM and render a HITL QC grid."
    )
    parser.add_argument(
        "--crops-dir",
        type=str,
        default="outputs/crops",
        help="Root directory containing track_XXX/ crop folders.",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default="outputs/diagnostics/stage1_summary.json",
        help="Stage 1 summary JSON used to filter tracks by frame count.",
    )
    parser.add_argument(
        "--ref-tag",
        type=str,
        required=True,
        help="Path to the reference staff name tag image.",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default="outputs/vlm_labels/vlm_labels.json",
        help="Output path for aggregated track-level VLM labels JSON.",
    )
    parser.add_argument(
        "--qc-grid",
        type=str,
        default="outputs/qc/vlm_audit_grid.jpg",
        help="Output path for labeled HITL QC contact sheet.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-4-hydrogen",
        help="Gemini Vision model name.",
    )
    parser.add_argument(
        "--min-track-frames",
        type=int,
        default=10,
        help="Minimum Stage 1 track frame count required to query VLM.",
    )
    parser.add_argument(
        "--samples-per-track",
        type=int,
        default=3,
        help="Maximum evenly spaced crop samples evaluated per eligible track.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=15,
        help="Number of candidate crops evaluated per Gemini Vision API request.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Select crops and build outputs without calling Gemini API (no API key required).",
    )
    return parser.parse_args(argv)


def _extract_frame_idx(crop_path: Path) -> int:
    match = _FRAME_RE.search(crop_path.stem)
    return int(match.group(1)) if match else -1


def _extract_track_id(track_dir: Path) -> int | None:
    match = _TRACK_DIR_RE.fullmatch(track_dir.name)
    return int(match.group(1)) if match else None


def _select_evenly_spaced_crops(crop_files: list[Path], samples_per_track: int) -> list[Path]:
    """Select up to ``samples_per_track`` evenly spaced interior crops from sorted paths."""
    n = len(crop_files)
    if n == 0 or samples_per_track <= 0:
        return []
    if n <= samples_per_track:
        return list(crop_files)

    indices: list[int] = []
    for i in range(samples_per_track):
        idx = math.floor(((i + 0.5) / samples_per_track) * n)
        idx = max(0, min(n - 1, idx))
        if idx not in indices:
            indices.append(idx)
    return [crop_files[idx] for idx in sorted(indices)]


def _discover_eligible_tracks(
    crops_dir: Path,
    summary_json: Path,
    min_track_frames: int,
    samples_per_track: int,
) -> list[dict[str, Any]]:
    """Match Stage 1 summary metadata with exported crop folders and sample candidate frames."""
    summary_by_tid: dict[int, dict[str, Any]] = {}
    if summary_json.exists():
        data = json.loads(summary_json.read_text(encoding="utf-8"))
        for entry in data.get("tracks", []):
            tid = int(entry["track_id"])
            summary_by_tid[tid] = entry

    eligible: list[dict[str, Any]] = []
    if not crops_dir.exists():
        raise FileNotFoundError(f"Crops directory not found: {crops_dir}")

    track_dirs = sorted(
        (p for p in crops_dir.iterdir() if p.is_dir() and _extract_track_id(p) is not None),
        key=lambda p: _extract_track_id(p) or 0,
    )

    for tdir in track_dirs:
        tid = _extract_track_id(tdir)
        if tid is None:
            continue
        crops = sorted(
            (p for p in tdir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
            key=lambda p: (_extract_frame_idx(p), p.name),
        )
        if not crops:
            continue

        track_meta = summary_by_tid.get(tid)
        frame_count = int(track_meta["frame_count"]) if track_meta else len(crops)
        if frame_count < min_track_frames:
            continue

        sampled = _select_evenly_spaced_crops(crops, samples_per_track)
        eligible.append(
            {
                "track_id": tid,
                "frame_count": frame_count,
                "start_frame": (
                    int(track_meta["start_frame"]) if track_meta else _extract_frame_idx(crops[0])
                ),
                "end_frame": (
                    int(track_meta["end_frame"]) if track_meta else _extract_frame_idx(crops[-1])
                ),
                "sampled_crops": sampled,
            }
        )

    return eligible


def _mime_type_for_path(path: Path) -> str:
    return "image/png" if path.suffix.lower() == ".png" else "image/jpeg"


def _parse_retry_delay_seconds(error_text: str) -> float | None:
    match = _RETRY_SEC_RE.search(error_text)
    return float(match.group(1)) if match else None


def _query_gemini_batch(
    client: Any,
    model_candidates: list[str],
    ref_bytes: bytes,
    ref_mime: str,
    batch_items: list[tuple[str, Path]],
    max_retries: int = 6,
) -> tuple[dict[str, CropTagAssessment], str]:
    """Query Gemini Vision on a batch of candidate crops with 404 fallback & rate-limit backoff."""
    from google.genai import types

    contents: list[Any] = [
        VLM_BATCH_PROMPT,
        "REFERENCE STAFF NAME TAG:",
        types.Part.from_bytes(data=ref_bytes, mime_type=ref_mime),
    ]
    for crop_id, crop_path in batch_items:
        contents.append(f"CANDIDATE CROP crop_id={crop_id}:")
        contents.append(
            types.Part.from_bytes(
                data=crop_path.read_bytes(),
                mime_type=_mime_type_for_path(crop_path),
            )
        )

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=BatchCropAssessment,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.LOW,
        ),
    )

    model_idx = 0
    last_exc: Exception | None = None
    attempt = 0

    while attempt < max_retries:
        active_model = model_candidates[model_idx]
        try:
            response = client.models.generate_content(
                model=active_model,
                contents=contents,
                config=config,
            )
            parsed = getattr(response, "parsed", None)
            if not isinstance(parsed, BatchCropAssessment):
                raw_text = (response.text or "").strip()
                if not raw_text:
                    raise RuntimeError("Empty response text from Gemini API.")
                parsed = BatchCropAssessment.model_validate_json(raw_text)

            by_id = {item.crop_id.strip(): item for item in parsed.assessments}
            return by_id, active_model
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            lower_msg = msg.lower()

            # Switch to next fallback model if current model is deprecated / unavailable (404)
            if (
                "404" in lower_msg or "not_found" in lower_msg or "no longer available" in lower_msg
            ) and model_idx + 1 < len(model_candidates):
                next_model = model_candidates[model_idx + 1]
                print(
                    f"WARNING: Model '{active_model}' unavailable (404); "
                    f"switching to '{next_model}'."
                )
                model_idx += 1
                continue

            # If daily free-tier quota is exhausted on this model, try fallback model
            if (
                ("perday" in lower_msg or "limit: 0" in lower_msg)
                and model_idx + 1 < len(model_candidates)
            ):
                next_model = model_candidates[model_idx + 1]
                print(
                    f"WARNING: Quota exhausted for '{active_model}'; "
                    f"switching to '{next_model}'."
                )
                model_idx += 1
                continue

            is_retryable = any(
                token in lower_msg
                for token in (
                    "429",
                    "rate",
                    "resource_exhausted",
                    "quota",
                    "503",
                    "500",
                    "unavailable",
                    "timeout",
                )
            )
            if not is_retryable or attempt == max_retries - 1:
                raise

            server_hint = _parse_retry_delay_seconds(msg)
            exp_delay = (2.0**attempt) * 2.0 + random.uniform(0.5, 1.5)
            delay = max(exp_delay, (server_hint + 1.5) if server_hint is not None else 0.0)
            print(
                f"  [retry {attempt + 1}/{max_retries - 1}] Rate limit / transient error on "
                f"{active_model}; backing off {delay:.1f}s..."
            )
            time.sleep(delay)
            attempt += 1

    raise RuntimeError(f"Failed to query Gemini batch after {max_retries} attempts: {last_exc}")


def _render_qc_tile(
    crop_path: Path,
    track_id: int,
    frame_idx: int,
    has_staff_tag: bool,
    confidence: float,
    vlm_is_staff: bool,
    dry_run: bool,
    tile_size: int = 256,
) -> np.ndarray:
    """Render one labeled tile for the Human-in-the-Loop QC contact sheet."""
    img = cv2.imread(str(crop_path))
    if img is None:
        tile = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
    else:
        tile = cv2.resize(img, (tile_size, tile_size), interpolation=cv2.INTER_AREA)

    if dry_run:
        border_color = (180, 180, 180)
        status = "DRY"
    elif has_staff_tag:
        border_color = (40, 220, 40)  # Green: VLM positive
        status = "POS"
    elif vlm_is_staff or confidence >= 0.25:
        border_color = (0, 165, 255)  # Orange: borderline / mixed track
        status = "CHK"
    else:
        border_color = (130, 130, 130)  # Grey: negative
        status = "NEG"

    cv2.rectangle(tile, (0, 0), (tile_size - 1, tile_size - 1), border_color, 5)
    cv2.rectangle(tile, (5, 5), (tile_size - 6, 48), (18, 18, 18), -1)
    line1 = f"T{track_id:03d} | F{frame_idx:05d} | {status}"
    line2 = (
        "dry-run"
        if dry_run
        else f"conf={confidence:.2f} | trk={'STAFF' if vlm_is_staff else 'CUST'}"
    )
    cv2.putText(
        tile,
        line1,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        border_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        tile,
        line2,
        (10, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return tile


def _save_qc_grid(
    tile_entries: list[dict[str, Any]],
    qc_grid_path: Path,
    dry_run: bool,
    cols: int = 6,
    tile_size: int = 256,
) -> None:
    """Assemble and write the HITL QC audit grid sorted by positive -> borderline -> negative."""
    qc_grid_path.parent.mkdir(parents=True, exist_ok=True)
    if not tile_entries:
        placeholder = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
        cv2.putText(
            placeholder,
            "No eligible crops",
            (24, tile_size // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (220, 220, 220),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(qc_grid_path), placeholder)
        return

    def _sort_key(item: dict[str, Any]) -> tuple[int, float, int, int]:
        if item["has_staff_tag"]:
            group = 0
        elif item["vlm_is_staff"] or item["confidence"] >= 0.25:
            group = 1
        else:
            group = 2
        return (group, -float(item["confidence"]), int(item["track_id"]), int(item["frame_idx"]))

    ordered = sorted(tile_entries, key=_sort_key)
    tiles = [
        _render_qc_tile(
            crop_path=Path(item["crop_path"]),
            track_id=int(item["track_id"]),
            frame_idx=int(item["frame_idx"]),
            has_staff_tag=bool(item["has_staff_tag"]),
            confidence=float(item["confidence"]),
            vlm_is_staff=bool(item["vlm_is_staff"]),
            dry_run=dry_run,
            tile_size=tile_size,
        )
        for item in ordered
    ]

    eff_cols = min(cols, len(tiles))
    rows_count = math.ceil(len(tiles) / eff_cols)
    while len(tiles) < rows_count * eff_cols:
        tiles.append(np.full((tile_size, tile_size, 3), 24, dtype=np.uint8))

    grid_rows = [
        np.hstack(tiles[r * eff_cols : (r + 1) * eff_cols]) for r in range(rows_count)
    ]
    grid = np.vstack(grid_rows)
    cv2.imwrite(str(qc_grid_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def _print_track_summary(results: dict[str, Any]) -> None:
    """Print a clean track-level VLM consensus summary table to stdout."""
    print("\n=== Gemini Vision VLM Teacher Auto-Label Summary ===")
    print(f"Model         : {results['model']} (dry_run={results['dry_run']})")
    print(f"Reference Tag : {results['ref_tag']}")
    print(
        f"Tracks Scored : {results['eligible_track_count']} "
        f"(min_frames={results['min_track_frames']})"
    )
    print(f"Staff Flagged : {results['staff_track_ids']}")
    print(f"Outputs       : {results['out_json']} | {results['qc_grid']}\n")

    header = (
        f"{'Track ID':>8} | {'Frames':>6} | {'Votes':>7} | {'Mean Conf':>9} | "
        f"{'VLM Staff':>9} | {'Shirt Tone':<14}"
    )
    print(header)
    print("-" * len(header))
    for trk in results["tracks"]:
        votes = f"{trk['positive_votes']}/{trk['total_samples']}"
        staff_str = "YES" if trk["vlm_is_staff"] else "no"
        tone = str(trk.get("dominant_shirt_tone", ""))[:14]
        print(
            f"{trk['track_id']:>8} | {trk['frame_count']:>6} | {votes:>7} | "
            f"{trk['mean_confidence']:>9.3f} | {staff_str:>9} | {tone:<14}"
        )


def run_autolabel(args: argparse.Namespace) -> dict[str, Any]:
    """Execute VLM auto-labeling over eligible tracks and generate JSON + HITL QC grid."""
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")

    load_dotenv(REPO_ROOT / ".env")

    ref_tag_path = Path(args.ref_tag)
    if not ref_tag_path.exists():
        raise FileNotFoundError(f"Reference tag image not found: {ref_tag_path}")

    client: Any = None
    model_candidates = [args.model] + [
        m for m in FALLBACK_VISION_MODELS if m != args.model
    ]
    active_model = args.model

    if not args.dry_run:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            print(
                "ERROR: GEMINI_API_KEY is not set. Add GEMINI_API_KEY=<your-key> to .env "
                "or export it in your environment, or pass --dry-run to test without API calls.",
                file=sys.stderr,
            )
            sys.exit(1)
        from google import genai

        client = genai.Client(api_key=api_key)

    eligible_tracks = _discover_eligible_tracks(
        crops_dir=Path(args.crops_dir),
        summary_json=Path(args.summary_json),
        min_track_frames=args.min_track_frames,
        samples_per_track=args.samples_per_track,
    )

    ref_bytes = ref_tag_path.read_bytes()
    ref_mime = _mime_type_for_path(ref_tag_path)

    all_items: list[tuple[str, Path]] = []
    for trk in eligible_tracks:
        tid = int(trk["track_id"])
        for crop_path in trk["sampled_crops"]:
            fidx = _extract_frame_idx(crop_path)
            crop_id = f"T{tid:03d}_F{fidx:05d}"
            all_items.append((crop_id, crop_path))

    assessments_by_id: dict[str, CropTagAssessment] = {}
    if args.dry_run:
        for crop_id, _ in all_items:
            assessments_by_id[crop_id] = CropTagAssessment(
                crop_id=crop_id,
                has_staff_tag=False,
                confidence=0.0,
                shirt_tone="dry_run",
                notes="dry-run placeholder",
            )
    elif all_items:
        num_batches = math.ceil(len(all_items) / args.batch_size)
        print(
            f"Evaluating {len(all_items)} crops across {len(eligible_tracks)} eligible tracks "
            f"in {num_batches} batched Gemini Vision calls (batch_size={args.batch_size})..."
        )
        for b_idx in range(num_batches):
            batch = all_items[b_idx * args.batch_size : (b_idx + 1) * args.batch_size]
            batch_results, used_model = _query_gemini_batch(
                client=client,
                model_candidates=model_candidates,
                ref_bytes=ref_bytes,
                ref_mime=ref_mime,
                batch_items=batch,
            )
            active_model = used_model
            # Keep active model first for subsequent batches to avoid repeated 404 probes
            if model_candidates[0] != used_model and used_model in model_candidates:
                model_candidates = [used_model] + [
                    m for m in model_candidates if m != used_model
                ]

            assessments_by_id.update(batch_results)

            # Retry any crops omitted by the batch response individually in a small follow-up batch
            missing = [(cid, p) for cid, p in batch if cid not in assessments_by_id]
            if missing:
                retry_results, used_model = _query_gemini_batch(
                    client=client,
                    model_candidates=model_candidates,
                    ref_bytes=ref_bytes,
                    ref_mime=ref_mime,
                    batch_items=missing,
                )
                active_model = used_model
                assessments_by_id.update(retry_results)

            print(
                f"  Completed batch {b_idx + 1}/{num_batches} "
                f"({len(assessments_by_id)}/{len(all_items)} crops scored via {active_model})"
            )

    track_results: list[dict[str, Any]] = []
    qc_tiles: list[dict[str, Any]] = []

    for trk in eligible_tracks:
        tid = int(trk["track_id"])
        sample_records: list[dict[str, Any]] = []
        tones: list[str] = []

        for crop_path in trk["sampled_crops"]:
            frame_idx = _extract_frame_idx(crop_path)
            crop_id = f"T{tid:03d}_F{frame_idx:05d}"
            assessment = assessments_by_id.get(
                crop_id,
                CropTagAssessment(
                    crop_id=crop_id,
                    has_staff_tag=False,
                    confidence=0.0,
                    shirt_tone="unknown",
                    notes="unreturned by VLM batch",
                ),
            )
            tones.append(assessment.shirt_tone)
            sample_records.append(
                {
                    "crop_id": crop_id,
                    "crop_path": str(crop_path),
                    "frame_idx": frame_idx,
                    "has_staff_tag": bool(assessment.has_staff_tag),
                    "confidence": round(float(assessment.confidence), 4),
                    "shirt_tone": assessment.shirt_tone,
                    "notes": assessment.notes,
                }
            )

        total_samples = len(sample_records)
        positive_votes = sum(1 for rec in sample_records if rec["has_staff_tag"])
        mean_conf = (
            round(sum(float(rec["confidence"]) for rec in sample_records) / total_samples, 4)
            if total_samples > 0
            else 0.0
        )
        majority_needed = max(1, math.ceil(total_samples / 2))
        vlm_is_staff = bool(
            (not args.dry_run)
            and (
                positive_votes >= majority_needed
                or (positive_votes >= 1 and mean_conf >= 0.45)
            )
        )
        dominant_tone = max(set(tones), key=tones.count) if tones else "unknown"

        track_results.append(
            {
                "track_id": tid,
                "frame_count": int(trk["frame_count"]),
                "start_frame": int(trk["start_frame"]),
                "end_frame": int(trk["end_frame"]),
                "positive_votes": positive_votes,
                "total_samples": total_samples,
                "mean_confidence": mean_conf,
                "vlm_is_staff": vlm_is_staff,
                "dominant_shirt_tone": dominant_tone,
                "samples": sample_records,
            }
        )

        for rec in sample_records:
            qc_tiles.append(
                {
                    "track_id": tid,
                    "frame_idx": rec["frame_idx"],
                    "crop_path": rec["crop_path"],
                    "has_staff_tag": rec["has_staff_tag"],
                    "confidence": rec["confidence"],
                    "vlm_is_staff": vlm_is_staff,
                }
            )

    out_json_path = Path(args.out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    qc_grid_path = Path(args.qc_grid)

    payload = {
        "model": active_model,
        "requested_model": args.model,
        "dry_run": bool(args.dry_run),
        "ref_tag": str(ref_tag_path),
        "crops_dir": str(args.crops_dir),
        "min_track_frames": int(args.min_track_frames),
        "samples_per_track": int(args.samples_per_track),
        "batch_size": int(args.batch_size),
        "eligible_track_count": len(track_results),
        "staff_track_ids": [t["track_id"] for t in track_results if t["vlm_is_staff"]],
        "out_json": str(out_json_path),
        "qc_grid": str(qc_grid_path),
        "tracks": track_results,
    }
    out_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _save_qc_grid(qc_tiles, qc_grid_path=qc_grid_path, dry_run=bool(args.dry_run))
    _print_track_summary(payload)
    return payload


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_autolabel(args)


if __name__ == "__main__":
    main()
