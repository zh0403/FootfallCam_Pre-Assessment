"""Stage 2: Pure ONNX Runtime staff name-tag verifier and ROI-to-frame coordinate inversion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PREFERRED_ORT_PROVIDERS: tuple[str, ...] = (
    "CUDAExecutionProvider",
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)


@dataclass(frozen=True)
class TagDetection:
    """Single-frame Stage 2 staff name-tag verification result."""

    prob: float
    roi_bbox_xyxy: tuple[float, float, float, float] | None
    frame_bbox_xyxy: tuple[float, float, float, float] | None


def select_ort_providers() -> list[str]:
    """Select ONNX Runtime execution providers in cross-platform priority order.

    Prioritizes ``CUDAExecutionProvider`` -> ``CoreMLExecutionProvider`` -> ``CPUExecutionProvider``.
    """
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    selected = [provider for provider in PREFERRED_ORT_PROVIDERS if provider in available]
    return selected if selected else ["CPUExecutionProvider"]


def map_roi_box_to_frame(
    roi_bbox_xyxy: tuple[float, float, float, float],
    person_bbox_xyxy: tuple[float, float, float, float],
    frame_shape: tuple[int, ...],
    pad_ratio: float,
    roi_size: int,
) -> tuple[float, float, float, float]:
    """Invert ``crop_person_roi`` square-letterbox transform back to full-frame coordinates."""
    if roi_size <= 0 or len(frame_shape) < 2:
        return (0.0, 0.0, 0.0, 0.0)

    img_h, img_w = int(frame_shape[0]), int(frame_shape[1])
    if img_h <= 0 or img_w <= 0:
        return (0.0, 0.0, 0.0, 0.0)

    px1, py1, px2, py2 = (float(v) for v in person_bbox_xyxy)
    if px2 < px1:
        px1, px2 = px2, px1
    if py2 < py1:
        py1, py2 = py2, py1

    box_w = px2 - px1
    box_h = py2 - py1
    if box_w <= 0.0 or box_h <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)

    pad_ratio = max(0.0, float(pad_ratio))
    pad_x = box_w * pad_ratio
    pad_y = box_h * pad_ratio

    ix1 = max(0, min(img_w, math.floor(px1 - pad_x)))
    iy1 = max(0, min(img_h, math.floor(py1 - pad_y)))
    ix2 = max(0, min(img_w, math.ceil(px2 + pad_x)))
    iy2 = max(0, min(img_h, math.ceil(py2 + pad_y)))

    crop_w = ix2 - ix1
    crop_h = iy2 - iy1
    if crop_w <= 0 or crop_h <= 0:
        return (0.0, 0.0, 0.0, 0.0)

    scale = roi_size / float(max(crop_h, crop_w))
    new_w = max(1, min(roi_size, round(crop_w * scale)))
    new_h = max(1, min(roi_size, round(crop_h * scale)))
    y_off = (roi_size - new_h) // 2
    x_off = (roi_size - new_w) // 2

    rx1, ry1, rx2, ry2 = (float(v) for v in roi_bbox_xyxy)
    if rx2 < rx1:
        rx1, rx2 = rx2, rx1
    if ry2 < ry1:
        ry1, ry2 = ry2, ry1

    fx1 = ix1 + (rx1 - x_off) * (crop_w / float(new_w))
    fy1 = iy1 + (ry1 - y_off) * (crop_h / float(new_h))
    fx2 = ix1 + (rx2 - x_off) * (crop_w / float(new_w))
    fy2 = iy1 + (ry2 - y_off) * (crop_h / float(new_h))

    fx1 = float(np.clip(fx1, float(ix1), float(ix2)))
    fy1 = float(np.clip(fy1, float(iy1), float(iy2)))
    fx2 = float(np.clip(fx2, float(ix1), float(ix2)))
    fy2 = float(np.clip(fy2, float(iy1), float(iy2)))
    return (fx1, fy1, fx2, fy2)


def passes_geometric_sanity(
    roi_bbox_xyxy: tuple[float, float, float, float],
    frame_bbox_xyxy: tuple[float, float, float, float] | None,
    person_bbox_xyxy: tuple[float, float, float, float] | None,
    roi_size: int,
    person_inner_margin_ratio: float = 0.05,
    tag_min_roi_ratio: float = 0.04,
    tag_max_roi_ratio: float = 0.25,
    tag_min_aspect: float = 0.45,
    tag_max_aspect: float = 2.30,
) -> bool:
    """Validate camera-agnostic geometric constraints for a candidate Stage 2 tag box.

    Enforces:
      1. ROI width and height ratios strictly within ``[tag_min_roi_ratio, tag_max_roi_ratio]``.
      2. Aspect ratio ``w / h`` within ``[tag_min_aspect, tag_max_aspect]``.
      3. When ``frame_bbox_xyxy`` and ``person_bbox_xyxy`` are provided, mapped frame box center
         ``(cx, cy)`` lies strictly inside ``person_bbox_xyxy`` inset by
         ``person_inner_margin_ratio`` on each side.
    """
    if roi_size <= 0:
        return False

    rx1, ry1, rx2, ry2 = (float(v) for v in roi_bbox_xyxy)
    rw = rx2 - rx1
    rh = ry2 - ry1
    if rw <= 0.0 or rh <= 0.0:
        return False

    w_ratio = rw / float(roi_size)
    h_ratio = rh / float(roi_size)
    if not (tag_min_roi_ratio <= w_ratio <= tag_max_roi_ratio):
        return False
    if not (tag_min_roi_ratio <= h_ratio <= tag_max_roi_ratio):
        return False

    aspect = rw / rh
    if not (tag_min_aspect <= aspect <= tag_max_aspect):
        return False

    if frame_bbox_xyxy is not None and person_bbox_xyxy is not None:
        px1, py1, px2, py2 = (float(v) for v in person_bbox_xyxy)
        if px2 < px1:
            px1, px2 = px2, px1
        if py2 < py1:
            py1, py2 = py2, py1

        pw = px2 - px1
        ph = py2 - py1
        if pw <= 0.0 or ph <= 0.0:
            return False

        margin = max(0.0, float(person_inner_margin_ratio))
        inset_x = pw * margin
        inset_y = ph * margin

        fx1, fy1, fx2, fy2 = (float(v) for v in frame_bbox_xyxy)
        cx = 0.5 * (fx1 + fx2)
        cy = 0.5 * (fy1 + fy2)

        if not ((px1 + inset_x) < cx < (px2 - inset_x)):
            return False
        if not ((py1 + inset_y) < cy < (py2 - inset_y)):
            return False

    return True


def is_light_torso_roi(roi_bgr: np.ndarray, luma_threshold: float = 140.0) -> bool:
    """Return True if any interior quadrant of the ROI contains a bright/white shirt region.

    Inspects the inner ``[15%:85%, 15%:85%]`` region in CIE LAB ``L``, divided into 4
    overlapping interior quadrants (top, bottom, left, right) plus the center. Returns
    ``True`` if any interior quadrant has 75th-percentile ``L >= luma_threshold`` or the
    overall inner 85th-percentile ``L >= luma_threshold``. This reliably catches off-center
    white shirts near oblique corridor edges where dark trousers occupy the ROI center.
    """
    if roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3 or roi_bgr.size == 0:
        return False

    h, w = roi_bgr.shape[:2]
    y1 = round(h * 0.15)
    y2 = round(h * 0.85)
    x1 = round(w * 0.15)
    x2 = round(w * 0.85)
    inner = roi_bgr[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else roi_bgr

    l_chan = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB)[:, :, 0]
    thr = float(luma_threshold)
    if float(np.percentile(l_chan, 85)) >= thr:
        return True

    ih, iw = l_chan.shape
    if ih >= 4 and iw >= 4:
        mid_y_hi = max(1, round(ih * 0.55))
        mid_y_lo = min(ih - 1, round(ih * 0.45))
        mid_x_hi = max(1, round(iw * 0.55))
        mid_x_lo = min(iw - 1, round(iw * 0.45))
        cy1 = ih // 4
        cy2 = max(cy1 + 1, (3 * ih) // 4)
        cx1 = iw // 4
        cx2 = max(cx1 + 1, (3 * iw) // 4)

        quadrants = (
            l_chan[:mid_y_hi, :],          # top
            l_chan[mid_y_lo:, :],          # bottom
            l_chan[:, :mid_x_hi],          # left
            l_chan[:, mid_x_lo:],          # right
            l_chan[cy1:cy2, cx1:cx2],      # center
        )
        for region in quadrants:
            if region.size > 0 and float(np.percentile(region, 75)) >= thr:
                return True
        return False

    return float(np.percentile(l_chan, 75)) >= thr


def is_light_ring_around_box(
    frame_bgr: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    luma_threshold: float = 140.0,
) -> bool:
    """Return True if the local shirt fabric ring surrounding ``box_xyxy`` is light/white.

    Samples the CIE LAB ``L`` median inside an expanded bounding box (``+0.6x`` box width
    and height on each side) minus the inner tag box itself, avoiding bright floor pixels
    far from the chest badge.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.size == 0:
        return False

    img_h, img_w = frame_bgr.shape[:2]
    bx1, by1, bx2, by2 = (float(v) for v in box_xyxy)
    if bx2 < bx1:
        bx1, bx2 = bx2, bx1
    if by2 < by1:
        by1, by2 = by2, by1

    bw = bx2 - bx1
    bh = by2 - by1
    if bw <= 0.0 or bh <= 0.0:
        return False

    expand_x = 0.6 * bw
    expand_y = 0.6 * bh
    ox1 = max(0, min(img_w, math.floor(bx1 - expand_x)))
    oy1 = max(0, min(img_h, math.floor(by1 - expand_y)))
    ox2 = max(0, min(img_w, math.ceil(bx2 + expand_x)))
    oy2 = max(0, min(img_h, math.ceil(by2 + expand_y)))

    if ox2 <= ox1 or oy2 <= oy1:
        return False

    patch = frame_bgr[oy1:oy2, ox1:ox2]
    ph, pw = patch.shape[:2]
    ring_mask = np.ones((ph, pw), dtype=bool)

    ix1 = max(0, min(pw, math.floor(bx1) - ox1))
    iy1 = max(0, min(ph, math.floor(by1) - oy1))
    ix2 = max(0, min(pw, math.ceil(bx2) - ox1))
    iy2 = max(0, min(ph, math.ceil(by2) - oy1))
    if ix2 > ix1 and iy2 > iy1:
        ring_mask[iy1:iy2, ix1:ix2] = False

    if not np.any(ring_mask):
        return False

    l_chan = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)[:, :, 0]
    ring_luma = l_chan[ring_mask]
    if ring_luma.size == 0:
        return False
    return float(np.median(ring_luma)) >= float(luma_threshold)


def enhance_light_roi(
    roi_bgr: np.ndarray,
    clip_limit: float = 3.5,
    tile_grid_size: int = 8,
    gamma: float = 1.35,
) -> np.ndarray:
    """Apply LAB-CLAHE plus gentle gamma darkening to restore dark tag teeth on bright shirts."""
    if roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3 or roi_bgr.size == 0:
        raise ValueError(f"Expected non-empty HxWx3 BGR image, got shape {roi_bgr.shape}")

    grid = max(1, int(tile_grid_size))
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(grid, grid))
    l_enhanced = clahe.apply(l_chan)
    bgr_enhanced = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    gamma_val = max(1e-3, float(gamma))
    lut = np.clip(
        ((np.arange(256, dtype=np.float32) / 255.0) ** gamma_val) * 255.0,
        0.0,
        255.0,
    ).astype(np.uint8)
    return cv2.LUT(bgr_enhanced, lut)


class OnnxTagVerifier:
    """Pure ONNX Runtime YOLO11 single-class staff name-tag detector on square person ROIs."""

    def __init__(
        self,
        model_path: str | Path,
        input_size: int = 256,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        person_inner_margin_ratio: float = 0.05,
        tag_min_roi_ratio: float = 0.04,
        tag_max_roi_ratio: float = 0.25,
        tag_min_aspect: float = 0.45,
        tag_max_aspect: float = 2.30,
        enable_light_shirt_clahe: bool = True,
        light_shirt_luma_threshold: float = 140.0,
        clahe_clip_limit: float = 3.5,
        clahe_tile_grid_size: int = 8,
        clahe_gamma: float = 1.35,
        light_shirt_tag_conf_threshold: float = 0.35,
        providers: list[str] | None = None,
        session: Any | None = None,
    ) -> None:
        if input_size <= 0:
            raise ValueError(f"input_size must be positive, got {input_size}")

        self.model_path = Path(model_path)
        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.person_inner_margin_ratio = float(person_inner_margin_ratio)
        self.tag_min_roi_ratio = float(tag_min_roi_ratio)
        self.tag_max_roi_ratio = float(tag_max_roi_ratio)
        self.tag_min_aspect = float(tag_min_aspect)
        self.tag_max_aspect = float(tag_max_aspect)
        self.enable_light_shirt_clahe = bool(enable_light_shirt_clahe)
        self.light_shirt_luma_threshold = float(light_shirt_luma_threshold)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid_size = int(clahe_tile_grid_size)
        self.clahe_gamma = float(clahe_gamma)
        self.light_shirt_tag_conf_threshold = float(light_shirt_tag_conf_threshold)

        if session is not None:
            self.session = session
            self.providers = (
                list(session.get_providers())
                if hasattr(session, "get_providers")
                else (list(providers) if providers is not None else ["CPUExecutionProvider"])
            )
            self.input_name = (
                session.get_inputs()[0].name
                if hasattr(session, "get_inputs") and session.get_inputs()
                else "images"
            )
        else:
            if not self.model_path.exists():
                raise FileNotFoundError(f"ONNX tag verifier model not found: {self.model_path}")

            import onnxruntime as ort

            requested_providers = providers if providers is not None else select_ort_providers()
            self.session = ort.InferenceSession(
                str(self.model_path),
                providers=requested_providers,
            )
            self.providers = list(self.session.get_providers())
            self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, roi_bgr: np.ndarray) -> np.ndarray:
        """Convert BGR ROI crop to contiguous float32 NCHW tensor normalized to [0, 1]."""
        if roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3 or roi_bgr.size == 0:
            raise ValueError(f"Expected non-empty HxWx3 BGR image, got shape {roi_bgr.shape}")

        img = roi_bgr
        if img.shape[0] != self.input_size or img.shape[1] != self.input_size:
            interp = (
                cv2.INTER_AREA
                if max(img.shape[0], img.shape[1]) > self.input_size
                else cv2.INTER_LINEAR
            )
            img = cv2.resize(img, (self.input_size, self.input_size), interpolation=interp)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
        return np.ascontiguousarray(chw[None, ...], dtype=np.float32)

    @staticmethod
    def _normalize_output_layout(raw_output: np.ndarray) -> np.ndarray:
        """Normalize YOLO11 ONNX raw output to shape ``(N, C)`` with ``C >= 5``."""
        arr = np.asarray(raw_output, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape[0] != 1:
                raise ValueError(f"Expected batch size 1, got shape {arr.shape}")
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D or 3D YOLO output tensor, got shape {raw_output.shape}")

        rows, cols = arr.shape
        if rows == 0 or cols == 0:
            return np.empty((0, 5), dtype=np.float32)

        # Standard YOLO11 single-class export is [1, 5, N] (e.g., [1, 5, 1344]).
        # Defensively support transposed [1, N, 5] as well.
        if rows == 5 and cols != 5:
            return arr.T
        if cols == 5 and rows != 5:
            return arr
        if rows == 5 and cols == 5:
            row4_probs = np.all((arr[4, :] >= 0.0) & (arr[4, :] <= 1.0))
            col4_probs = np.all((arr[:, 4] >= 0.0) & (arr[:, 4] <= 1.0))
            if row4_probs and not col4_probs:
                return arr.T
            if col4_probs and not row4_probs:
                return arr
            return arr.T

        # Generic multi-class fallback: smaller axis >= 5 is typically feature channels (4 + nc).
        if rows < cols and rows >= 5:
            return arr.T
        if cols >= 5:
            return arr
        raise ValueError(f"Unsupported YOLO output tensor shape: {raw_output.shape}")

    def _decode_nms_candidates(
        self,
        raw_output: np.ndarray,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> tuple[list[tuple[float, tuple[float, float, float, float]]], float]:
        """Decode raw YOLO11 output and return all post-NMS candidates sorted by score descending."""
        conf_thr = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        iou_thr = self.iou_threshold if iou_threshold is None else float(iou_threshold)

        preds = self._normalize_output_layout(raw_output)
        if preds.shape[0] == 0:
            return [], 0.0

        scores = preds[:, 4] if preds.shape[1] == 5 else np.max(preds[:, 4:], axis=1)
        max_raw_prob = float(np.clip(np.max(scores), 0.0, 1.0))

        keep_mask = scores >= conf_thr
        if not np.any(keep_mask):
            return [], max_raw_prob

        filtered = preds[keep_mask]
        filt_scores = np.clip(scores[keep_mask], 0.0, 1.0)

        cx = filtered[:, 0]
        cy = filtered[:, 1]
        bw = np.maximum(0.0, filtered[:, 2])
        bh = np.maximum(0.0, filtered[:, 3])

        x1 = np.clip(cx - bw / 2.0, 0.0, float(self.input_size))
        y1 = np.clip(cy - bh / 2.0, 0.0, float(self.input_size))
        x2 = np.clip(cx + bw / 2.0, 0.0, float(self.input_size))
        y2 = np.clip(cy + bh / 2.0, 0.0, float(self.input_size))

        nms_boxes = [
            [float(bx1), float(by1), float(max(0.0, bx2 - bx1)), float(max(0.0, by2 - by1))]
            for bx1, by1, bx2, by2 in zip(x1, y1, x2, y2)
        ]
        nms_scores = [float(s) for s in filt_scores]

        indices = cv2.dnn.NMSBoxes(
            bboxes=nms_boxes,
            scores=nms_scores,
            score_threshold=conf_thr,
            nms_threshold=iou_thr,
        )
        if indices is None or len(indices) == 0:
            return [], max_raw_prob

        kept_indices = sorted(
            (int(i) for i in np.asarray(indices).reshape(-1)),
            key=lambda idx: nms_scores[idx],
            reverse=True,
        )
        candidates = [
            (
                float(nms_scores[idx]),
                (float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx])),
            )
            for idx in kept_indices
        ]
        return candidates, max_raw_prob

    def parse_outputs(
        self,
        raw_output: np.ndarray,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        person_bbox_xyxy: tuple[float, float, float, float] | None = None,
        frame_shape: tuple[int, ...] | None = None,
        pad_ratio: float = 0.12,
    ) -> TagDetection:
        """Decode raw YOLO11 ONNX output, run NMS, and return highest-scoring geometrically valid tag."""
        candidates, max_raw_prob = self._decode_nms_candidates(
            raw_output=raw_output,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
        if not candidates:
            return TagDetection(prob=max_raw_prob, roi_bbox_xyxy=None, frame_bbox_xyxy=None)

        for score, roi_box in candidates:
            frame_box: tuple[float, float, float, float] | None = None
            if person_bbox_xyxy is not None and frame_shape is not None:
                frame_box = map_roi_box_to_frame(
                    roi_bbox_xyxy=roi_box,
                    person_bbox_xyxy=person_bbox_xyxy,
                    frame_shape=frame_shape,
                    pad_ratio=pad_ratio,
                    roi_size=self.input_size,
                )

            if passes_geometric_sanity(
                roi_bbox_xyxy=roi_box,
                frame_bbox_xyxy=frame_box,
                person_bbox_xyxy=person_bbox_xyxy,
                roi_size=self.input_size,
                person_inner_margin_ratio=self.person_inner_margin_ratio,
                tag_min_roi_ratio=self.tag_min_roi_ratio,
                tag_max_roi_ratio=self.tag_max_roi_ratio,
                tag_min_aspect=self.tag_min_aspect,
                tag_max_aspect=self.tag_max_aspect,
            ):
                return TagDetection(
                    prob=score,
                    roi_bbox_xyxy=roi_box,
                    frame_bbox_xyxy=frame_box,
                )

        # All above-threshold candidates failed geometric sanity (e.g., desk/margin clutter).
        return TagDetection(prob=0.0, roi_bbox_xyxy=None, frame_bbox_xyxy=None)

    def _infer_and_filter(
        self,
        roi_bgr: np.ndarray,
        person_bbox_xyxy: tuple[float, float, float, float] | None = None,
        frame_shape: tuple[int, ...] | None = None,
        pad_ratio: float = 0.12,
        conf_threshold: float | None = None,
    ) -> TagDetection:
        """Run ONNX inference, NMS, and strict geometric sanity filtering on one BGR ROI."""
        tensor = self.preprocess(roi_bgr)
        outputs = self.session.run(None, {self.input_name: tensor})
        if not outputs:
            return TagDetection(prob=0.0, roi_bbox_xyxy=None, frame_bbox_xyxy=None)

        return self.parse_outputs(
            outputs[0],
            conf_threshold=conf_threshold,
            person_bbox_xyxy=person_bbox_xyxy,
            frame_shape=frame_shape,
            pad_ratio=pad_ratio,
        )

    def detect(
        self,
        roi_bgr: np.ndarray,
        person_bbox_xyxy: tuple[float, float, float, float] | None = None,
        frame_shape: tuple[int, ...] | None = None,
        pad_ratio: float = 0.12,
    ) -> TagDetection:
        """Detect a staff name tag on one BGR ROI with automatic light-shirt CLAHE fallback."""
        raw_det = self._infer_and_filter(
            roi_bgr=roi_bgr,
            person_bbox_xyxy=person_bbox_xyxy,
            frame_shape=frame_shape,
            pad_ratio=pad_ratio,
            conf_threshold=self.conf_threshold,
        )
        if raw_det.roi_bbox_xyxy is not None:
            return raw_det

        if self.enable_light_shirt_clahe and is_light_torso_roi(
            roi_bgr,
            luma_threshold=self.light_shirt_luma_threshold,
        ):
            enhanced_roi = enhance_light_roi(
                roi_bgr,
                clip_limit=self.clahe_clip_limit,
                tile_grid_size=self.clahe_tile_grid_size,
                gamma=self.clahe_gamma,
            )
            enh_det = self._infer_and_filter(
                roi_bgr=enhanced_roi,
                person_bbox_xyxy=person_bbox_xyxy,
                frame_shape=frame_shape,
                pad_ratio=pad_ratio,
                conf_threshold=self.light_shirt_tag_conf_threshold,
            )
            if enh_det.roi_bbox_xyxy is not None:
                return enh_det
            return TagDetection(
                prob=max(raw_det.prob, enh_det.prob),
                roi_bbox_xyxy=None,
                frame_bbox_xyxy=None,
            )

        return raw_det

    def predict_roi(
        self,
        roi_bgr: np.ndarray,
        person_bbox_xyxy: tuple[float, float, float, float] | None = None,
        frame_shape: tuple[int, ...] | None = None,
        pad_ratio: float = 0.12,
    ) -> TagDetection:
        """Run ONNX inference on one BGR ROI crop, filter geometrically, and map to full frame."""
        return self.detect(
            roi_bgr=roi_bgr,
            person_bbox_xyxy=person_bbox_xyxy,
            frame_shape=frame_shape,
            pad_ratio=pad_ratio,
        )
