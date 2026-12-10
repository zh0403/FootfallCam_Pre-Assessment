"""Generate a zero-leakage synthetic YOLO detection dataset for Stage 2 piano-key staff tags."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.synthetic import generate_overhead_person_roi, load_reference_tag_template


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for synthetic tag dataset generation."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic overhead piano-key tag dataset in Ultralytics YOLO format."
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/datasets/synthetic_tags",
        help="Output dataset root directory.",
    )
    parser.add_argument(
        "--train-count",
        type=int,
        default=4000,
        help="Total number of synthetic training samples.",
    )
    parser.add_argument(
        "--val-count",
        type=int,
        default=500,
        help="Total number of synthetic validation samples.",
    )
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=0.45,
        help="Fraction of hard-negative samples without staff tags (0.0 to 1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic dataset generation.",
    )
    parser.add_argument(
        "--ref-tag",
        type=str,
        default=None,
        help="Optional reference badge image path blended alongside procedural tags.",
    )
    parser.add_argument(
        "--preview-out",
        type=str,
        default="outputs/qc/synthetic_preview_grid.jpg",
        help="Output path for 5x5 visual QC contact sheet.",
    )
    return parser.parse_args(argv)


def _render_preview_tile(
    roi: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    tile_size: int = 256,
) -> np.ndarray:
    """Draw ground-truth green box (or NEG badge) onto a copy of an ROI for QC inspection."""
    tile = cv2.resize(roi, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
    is_pos = len(boxes) > 0
    border_color = (60, 210, 60) if is_pos else (140, 140, 140)
    cv2.rectangle(tile, (0, 0), (tile_size - 1, tile_size - 1), border_color, 3)

    for cx, cy, bw, bh in boxes:
        x1 = max(0, round((cx - bw * 0.5) * tile_size))
        y1 = max(0, round((cy - bh * 0.5) * tile_size))
        x2 = min(tile_size - 1, round((cx + bw * 0.5) * tile_size))
        y2 = min(tile_size - 1, round((cy + bh * 0.5) * tile_size))
        cv2.rectangle(tile, (x1, y1), (x2, y2), (0, 255, 0), 2)

    label = "POS" if is_pos else "NEG"
    cv2.rectangle(tile, (4, 4), (58, 26), (20, 20, 20), -1)
    cv2.putText(
        tile,
        label,
        (9, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        border_color,
        1,
        cv2.LINE_AA,
    )
    return tile


def _save_preview_grid(
    pos_tiles: list[np.ndarray],
    neg_tiles: list[np.ndarray],
    preview_path: Path,
    grid_rows: int = 5,
    grid_cols: int = 5,
) -> None:
    """Assemble and save a 5x5 contact sheet mixing positive and hard-negative samples."""
    total_slots = grid_rows * grid_cols
    target_neg = min(len(neg_tiles), max(1, round(total_slots * 0.32))) if neg_tiles else 0
    target_pos = min(len(pos_tiles), total_slots - target_neg)

    selected: list[np.ndarray] = []
    pos_idx = 0
    neg_idx = 0
    for slot in range(total_slots):
        want_neg = (slot % 3 == 2) and neg_idx < target_neg
        if want_neg:
            selected.append(neg_tiles[neg_idx])
            neg_idx += 1
        elif pos_idx < target_pos:
            selected.append(pos_tiles[pos_idx])
            pos_idx += 1
        elif neg_idx < len(neg_tiles):
            selected.append(neg_tiles[neg_idx])
            neg_idx += 1
        elif pos_idx < len(pos_tiles):
            selected.append(pos_tiles[pos_idx])
            pos_idx += 1
        else:
            selected.append(np.zeros((256, 256, 3), dtype=np.uint8))

    rows = [
        np.hstack(selected[r * grid_cols : (r + 1) * grid_cols])
        for r in range(grid_rows)
    ]
    grid = np.vstack(rows)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview_path), grid)


def _generate_split(
    split_name: str,
    count: int,
    neg_ratio: float,
    out_dir: Path,
    rng: np.random.Generator,
    ref_tag_bgr: np.ndarray | None = None,
    collect_preview: bool = False,
) -> tuple[dict[str, int], list[np.ndarray], list[np.ndarray]]:
    """Generate one dataset split (train or val) in standard Ultralytics YOLO format."""
    img_dir = out_dir / "images" / split_name
    lbl_dir = out_dir / "labels" / split_name

    # Clean stale .png/.jpg/.txt files and Ultralytics .cache files before writing
    for directory in (img_dir, lbl_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / "labels" / f"{split_name}.cache"
    if cache_file.exists():
        cache_file.unlink()

    neg_count = round(count * neg_ratio)
    pos_count = count - neg_count
    flags = [True] * pos_count + [False] * neg_count
    rng.shuffle(flags)

    pos_tiles: list[np.ndarray] = []
    neg_tiles: list[np.ndarray] = []

    for idx, has_tag in enumerate(flags):
        roi, boxes = generate_overhead_person_roi(
            roi_size=256,
            has_tag=bool(has_tag),
            rng=rng,
            ref_tag_bgr=ref_tag_bgr,
        )
        stem = f"{split_name}_{idx:05d}"
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), roi, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        lines = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for (cx, cy, bw, bh) in boxes]
        label_text = "\n".join(lines) + ("\n" if lines else "")
        (lbl_dir / f"{stem}.txt").write_text(label_text, encoding="utf-8")

        if collect_preview:
            if has_tag and len(pos_tiles) < 20:
                pos_tiles.append(_render_preview_tile(roi, boxes))
            elif (not has_tag) and len(neg_tiles) < 12:
                neg_tiles.append(_render_preview_tile(roi, boxes))

    stats = {"total": count, "positive": pos_count, "negative": neg_count}
    return stats, pos_tiles, neg_tiles


def generate_dataset(args: argparse.Namespace) -> dict[str, dict[str, int]]:
    """Generate full synthetic train/val YOLO dataset, data.yaml, and QC preview grid."""
    if args.train_count < 0 or args.val_count < 0:
        raise ValueError("--train-count and --val-count must be non-negative")
    if not (0.0 <= args.neg_ratio <= 1.0):
        raise ValueError(f"--neg-ratio must be in [0.0, 1.0], got {args.neg_ratio}")

    ref_tag_bgr: np.ndarray | None = None
    ref_tag_path = getattr(args, "ref_tag", None)
    if ref_tag_path:
        ref_tag_bgr = load_reference_tag_template(ref_tag_path)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    train_stats, pos_tiles, neg_tiles = _generate_split(
        split_name="train",
        count=args.train_count,
        neg_ratio=args.neg_ratio,
        out_dir=out_dir,
        rng=rng,
        ref_tag_bgr=ref_tag_bgr,
        collect_preview=True,
    )
    val_stats, _, _ = _generate_split(
        split_name="val",
        count=args.val_count,
        neg_ratio=args.neg_ratio,
        out_dir=out_dir,
        rng=rng,
        ref_tag_bgr=ref_tag_bgr,
        collect_preview=False,
    )

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["staff_tag"],
    }
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    preview_path = Path(args.preview_out)
    _save_preview_grid(pos_tiles, neg_tiles, preview_path)

    print("\n=== Synthetic Piano-Key Tag Dataset Summary ===")
    print(f"Dataset Dir : {out_dir}")
    print(f"YOLO Config : {yaml_path}")
    print(f"QC Preview  : {preview_path}")
    print(f"Ref Tag     : {ref_tag_path if ref_tag_path else 'None (100% procedural)'}")
    print(
        f"Train Split : {train_stats['total']} total "
        f"({train_stats['positive']} positive, {train_stats['negative']} negative)"
    )
    print(
        f"Val Split   : {val_stats['total']} total "
        f"({val_stats['positive']} positive, {val_stats['negative']} negative)"
    )
    return {"train": train_stats, "val": val_stats}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    generate_dataset(args)


if __name__ == "__main__":
    main()
