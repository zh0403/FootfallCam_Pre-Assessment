"""Stage 2 training & ONNX distillation CLI for the staff name-tag verifier."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PipelineConfig, select_device
from src.tag_verifier import OnnxTagVerifier


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Stage 2 YOLO11n tag detector training and ONNX export."""
    parser = argparse.ArgumentParser(
        description="Train Stage 2 YOLO11n staff name-tag verifier and export verified ONNX."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="outputs/datasets/synthetic_tags/data.yaml",
        help="Path to YOLO dataset data.yaml.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="yolo11n.pt",
        help="Ultralytics base checkpoint to fine-tune.",
    )
    parser.add_argument("--epochs", type=int, default=45, help="Maximum training epochs.")
    parser.add_argument("--imgsz", type=int, default=256, help="Square training/export image size.")
    parser.add_argument("--batch", type=int, default=64, help="Training batch size.")
    parser.add_argument(
        "--export-path",
        type=str,
        default="models/tag_verifier.onnx",
        help="Destination path for the exported ONNX model.",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs/tag_detector",
        help="Ultralytics training output project directory.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="yolo11n_tag",
        help="Ultralytics run name under --project.",
    )
    return parser.parse_args(argv)


def _compute_box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute IoU between two xyxy bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _select_parity_images(data_yaml: Path, count: int = 10) -> list[Path]:
    """Select up to ``count`` validation images, preferring a mix of positive and negative samples."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    dataset_root = Path(cfg.get("path", data_yaml.parent))
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml.parent / dataset_root).resolve()

    val_rel = cfg.get("val", "images/val")
    val_img_dir = dataset_root / val_rel
    if not val_img_dir.exists():
        raise FileNotFoundError(f"Validation image directory not found: {val_img_dir}")

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_images = sorted(p for p in val_img_dir.iterdir() if p.suffix.lower() in exts)
    if len(all_images) <= count:
        return all_images

    labels_dir = dataset_root / "labels" / val_img_dir.name
    positives: list[Path] = []
    negatives: list[Path] = []
    for img_path in all_images:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists() and label_path.read_text(encoding="utf-8").strip():
            positives.append(img_path)
        else:
            negatives.append(img_path)

    selected: list[Path] = []
    pos_target = min(len(positives), max(1, count - 2)) if negatives else min(len(positives), count)
    selected.extend(positives[:pos_target])
    remaining = count - len(selected)
    if remaining > 0:
        selected.extend(negatives[:remaining])
    if len(selected) < count:
        used = set(selected)
        for img_path in all_images:
            if img_path not in used:
                selected.append(img_path)
            if len(selected) >= count:
                break
    return selected[:count]


def _run_parity_check(
    best_model: object,
    onnx_path: Path,
    val_images: list[Path],
    imgsz: int,
    conf_threshold: float,
    iou_threshold: float,
) -> dict:
    """Compare PyTorch ``best.pt`` (rect=False) against ``OnnxTagVerifier`` on validation images."""
    verifier = OnnxTagVerifier(
        model_path=onnx_path,
        input_size=imgsz,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        enable_light_shirt_clahe=False,
    )

    score_diffs: list[float] = []
    box_ious: list[float] = []
    presence_matches = 0
    per_image: list[dict] = []

    for img_path in val_images:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        # Run PyTorch on CPU float32 with rect=False for exact apples-to-apples preprocessing parity.
        pt_results = best_model.predict(
            source=img_bgr,
            imgsz=imgsz,
            conf=conf_threshold,
            iou=iou_threshold,
            rect=False,
            half=False,
            device="cpu",
            verbose=False,
        )
        pt_prob = 0.0
        pt_box: tuple[float, float, float, float] | None = None
        if pt_results and pt_results[0].boxes is not None and len(pt_results[0].boxes) > 0:
            confs = pt_results[0].boxes.conf.cpu().numpy()
            xyxy = pt_results[0].boxes.xyxy.cpu().numpy()
            top_idx = int(np.argmax(confs))
            pt_prob = float(confs[top_idx])
            pt_box = tuple(float(v) for v in xyxy[top_idx])

        ort_det = verifier.predict_roi(img_bgr)
        ort_detected = ort_det.roi_bbox_xyxy is not None
        pt_detected = pt_box is not None
        ort_prob = float(ort_det.prob) if ort_detected else 0.0

        presence_match = pt_detected == ort_detected
        if presence_match:
            presence_matches += 1

        score_diff = abs(pt_prob - ort_prob)
        score_diffs.append(score_diff)

        iou_val: float | None = None
        if pt_box is not None and ort_det.roi_bbox_xyxy is not None:
            iou_val = _compute_box_iou(pt_box, ort_det.roi_bbox_xyxy)
            box_ious.append(iou_val)

        per_image.append(
            {
                "image": img_path.name,
                "pt_detected": pt_detected,
                "ort_detected": ort_detected,
                "pt_prob": round(pt_prob, 6),
                "ort_prob": round(ort_prob, 6),
                "abs_score_diff": round(score_diff, 6),
                "box_iou": round(iou_val, 6) if iou_val is not None else None,
            }
        )

    evaluated = len(per_image)
    max_score_diff = max(score_diffs) if score_diffs else 0.0
    mean_score_diff = float(np.mean(score_diffs)) if score_diffs else 0.0
    min_box_iou = min(box_ious) if box_ious else None
    mean_box_iou = float(np.mean(box_ious)) if box_ious else None

    return {
        "images_evaluated": evaluated,
        "ort_providers": verifier.providers,
        "presence_match_count": presence_matches,
        "presence_match_rate": round(presence_matches / evaluated, 4) if evaluated else 0.0,
        "max_abs_score_diff": round(float(max_score_diff), 6),
        "mean_abs_score_diff": round(float(mean_score_diff), 6),
        "positive_pairs_compared": len(box_ious),
        "min_box_iou": round(float(min_box_iou), 6) if min_box_iou is not None else None,
        "mean_box_iou": round(float(mean_box_iou), 6) if mean_box_iou is not None else None,
        "passed": (
            evaluated > 0
            and presence_matches == evaluated
            and max_score_diff < 1e-2
            and (min_box_iou is None or min_box_iou >= 0.95)
        ),
        "samples": per_image,
    }


def train_and_export(args: argparse.Namespace) -> dict:
    """Train YOLO11n tag verifier, evaluate on val split, export ONNX, and verify parity."""
    from ultralytics import YOLO

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset data.yaml not found: {data_path}")

    device = select_device()
    project_dir = Path(args.project)
    export_path = Path(args.export_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out = Path("outputs/diagnostics/stage2_training_metrics.json")
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Training Stage 2 tag verifier ({args.base_model}) on device='{device}'...")
    t_start = time.perf_counter()
    model = YOLO(args.base_model)
    train_kwargs = {
        "data": str(data_path.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": device,
        "project": str(project_dir.resolve()),
        "name": args.name,
        "degrees": 180.0,
        "flipud": 0.5,
        "fliplr": 0.5,
        "mosaic": 0.3,
        "scale": 0.35,
        "hsv_h": 0.015,
        "hsv_s": 0.30,
        "hsv_v": 0.35,
        "patience": 15,
        "workers": 4,
        "exist_ok": True,
    }
    cache_mode: str | bool = "ram"
    try:
        train_results = model.train(cache="ram", **train_kwargs)
    except (TypeError, ValueError, RuntimeError, MemoryError, OSError) as exc:
        print(f"WARNING: cache='ram' failed ({exc}); falling back to cache=False.")
        cache_mode = False
        model = YOLO(args.base_model)
        train_results = model.train(cache=False, **train_kwargs)
    train_elapsed_sec = time.perf_counter() - t_start

    save_dir = Path(getattr(train_results, "save_dir", project_dir / args.name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected trained checkpoint not found: {best_pt}")

    print(f"\nEvaluating best checkpoint on validation split: {best_pt}")
    best_model = YOLO(str(best_pt))
    val_results = best_model.val(
        data=str(data_path.resolve()),
        imgsz=args.imgsz,
        device=device,
        split="val",
        workers=4,
    )

    box_metrics = val_results.box
    val_summary = {
        "mAP50": round(float(box_metrics.map50), 6),
        "mAP50_95": round(float(box_metrics.map), 6),
        "precision": round(float(box_metrics.mp), 6),
        "recall": round(float(box_metrics.mr), 6),
    }
    print(
        f"Validation metrics -> mAP50: {val_summary['mAP50']:.4f} | "
        f"mAP50-95: {val_summary['mAP50_95']:.4f} | "
        f"Precision: {val_summary['precision']:.4f} | "
        f"Recall: {val_summary['recall']:.4f}"
    )

    print(f"\nExporting {best_pt} to ONNX (imgsz={args.imgsz}, opset=17, simplify=True)...")
    simplified = True
    try:
        exported = best_model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=17,
            dynamic=False,
            simplify=True,
            device="cpu",
        )
    except (RuntimeError, ValueError, ImportError, OSError, AssertionError, KeyError, TypeError) as exc:
        print(f"WARNING: ONNX export with simplify=True failed ({exc}); retrying with simplify=False.")
        simplified = False
        exported = best_model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=17,
            dynamic=False,
            simplify=False,
            device="cpu",
        )

    exported_onnx = Path(str(exported))
    if not exported_onnx.exists():
        raise FileNotFoundError(f"Ultralytics ONNX export did not produce expected file: {exported_onnx}")

    shutil.copy2(exported_onnx, export_path)
    onnx_size_bytes = export_path.stat().st_size
    onnx_size_mb = round(onnx_size_bytes / (1024.0 * 1024.0), 3)
    print(f"Copied ONNX model to {export_path} ({onnx_size_mb:.3f} MB, simplified={simplified})")

    cfg = PipelineConfig()
    parity_images = _select_parity_images(data_path, count=10)
    print(f"\nRunning PyTorch-vs-ONNX parity check on {len(parity_images)} validation images...")
    parity = _run_parity_check(
        best_model=best_model,
        onnx_path=export_path,
        val_images=parity_images,
        imgsz=args.imgsz,
        conf_threshold=cfg.tag_conf_threshold,
        iou_threshold=cfg.tag_iou_threshold,
    )
    print(
        f"Parity check -> passed={parity['passed']} | "
        f"matches={parity['presence_match_count']}/{parity['images_evaluated']} | "
        f"max_score_diff={parity['max_abs_score_diff']:.6f} | "
        f"min_box_iou={parity['min_box_iou']}"
    )

    report = {
        "device": device,
        "base_model": args.base_model,
        "data_yaml": str(data_path),
        "epochs_requested": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "cache": cache_mode,
        "train_elapsed_sec": round(train_elapsed_sec, 2),
        "best_pt": str(best_pt),
        "export_path": str(export_path),
        "onnx_simplified": simplified,
        "onnx_size_bytes": onnx_size_bytes,
        "onnx_size_mb": onnx_size_mb,
        "validation_metrics": val_summary,
        "parity_check": parity,
    }
    metrics_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved training & parity metrics to {metrics_out}")
    return report


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train_and_export(args)


if __name__ == "__main__":
    main()
