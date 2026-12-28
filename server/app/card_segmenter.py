"""Cross-platform OpenCV bank card localization, deskewing, and digit segmentation."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Tuple

import cv2
import numpy as np

if TYPE_CHECKING:
    from .card_detector import CardNumberDetector


@dataclass
class SegmentedDigit:
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) on rectified 640px card image
    crop_rgb_24: np.ndarray          # (24, 24, 3) uint8 RGB
    crop_base64: str                 # data:image/png;base64,...


@dataclass
class CardSegmentationResult:
    digits: List[SegmentedDigit]
    strip_base64: str
    annotated_card_base64: str
    card_width: int
    card_height: int
    detector_backend: str = "opencv_classic"


def _encode_png_data_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def decode_upload_image(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解码上传的图片文件，请检查是否为有效的 JPG/PNG/BMP 图像。")
    return img


def prepare_single_digit(img_bgr: np.ndarray, size: int = 24) -> SegmentedDigit:
    """Prepare a pre-cropped single-digit image for direct CNN inference."""
    h, w = img_bgr.shape[:2]
    interp = cv2.INTER_AREA if min(h, w) >= size else cv2.INTER_CUBIC
    resized_bgr = cv2.resize(img_bgr, (size, size), interpolation=interp)
    resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    preview_bgr = cv2.resize(resized_bgr, (96, 96), interpolation=cv2.INTER_NEAREST)
    return SegmentedDigit(
        bbox=(0, 0, w, h),
        crop_rgb_24=resized_rgb,
        crop_base64=_encode_png_data_url(preview_bgr),
    )


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect


def _detect_and_rectify_card(img_bgr: np.ndarray, target_w: int = 640, target_h: int = 404) -> np.ndarray:
    """Detect outer card quadrilateral on a desk/background and warp to canonical 640x404."""
    h, w = img_bgr.shape[:2]
    if h < 80 or w < 120:
        scale = target_w / float(max(w, 1))
        return cv2.resize(img_bgr, (target_w, max(120, int(round(h * scale)))), interpolation=cv2.INTER_CUBIC)

    work_scale = min(1.0, 960.0 / float(max(h, w)))
    work = cv2.resize(img_bgr, (int(w * work_scale), int(h * work_scale)), interpolation=cv2.INTER_AREA)
    wh, ww = work.shape[:2]
    img_area = float(wh * ww)

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 140)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:8]

    best_quad = None
    best_area = 0.0
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        # Skip tiny contours or contours covering >95% of already-cropped cards
        if area < 0.18 * img_area or area > 0.95 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.025 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
            w_top = np.linalg.norm(pts[1] - pts[0])
            w_bot = np.linalg.norm(pts[2] - pts[3])
            h_left = np.linalg.norm(pts[3] - pts[0])
            h_right = np.linalg.norm(pts[2] - pts[1])
            avg_w = 0.5 * (w_top + w_bot)
            avg_h = 0.5 * (h_left + h_right)
            if avg_h < 20:
                continue
            ar = avg_w / avg_h
            # ISO/IEC 7810 ID-1 bank card aspect ratio is 1.586 (allow perspective tolerance)
            if 1.28 <= ar <= 1.92 and area > best_area:
                best_area = area
                best_quad = pts / work_scale

    if best_quad is not None:
        dst = np.array(
            [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
            dtype=np.float32,
        )
        M = cv2.getPerspectiveTransform(best_quad, dst)
        return cv2.warpPerspective(img_bgr, M, (target_w, target_h), flags=cv2.INTER_CUBIC)

    scale = target_w / float(max(w, 1))
    out_h = max(120, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale <= 1.0 else cv2.INTER_CUBIC
    return cv2.resize(img_bgr, (target_w, out_h), interpolation=interp)


def _compute_morph_maps(card_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute CLAHE luminance, top-hat, black-hat, and horizontal gradient feature maps."""
    lab = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)

    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    tophat = cv2.morphologyEx(l_eq, cv2.MORPH_TOPHAT, rect_kernel)
    blackhat = cv2.morphologyEx(l_eq, cv2.MORPH_BLACKHAT, rect_kernel)

    # Combine top-hat + black-hat + mild horizontal Scharr gradient for same-color 3D embossed relief
    grad_x = cv2.Scharr(l_eq, cv2.CV_32F, 1, 0)
    grad_x = np.abs(grad_x)
    gmax = float(np.percentile(grad_x, 99.5)) if grad_x.size else 0.0
    grad_u8 = np.clip(grad_x / max(gmax, 1e-5) * 255.0, 0, 255).astype(np.uint8)

    morph_max = np.maximum(tophat, blackhat)
    # Blend morphological contrast with horizontal relief strokes
    enhanced = np.maximum(morph_max, (grad_u8.astype(np.float32) * 0.55).astype(np.uint8))
    return l_eq, tophat, blackhat, enhanced


def _find_digit_groups(enhanced: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Locate aligned horizontal groups belonging to the main bank card number row."""
    h, w = enhanced.shape[:2]

    grad_x = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
    grad_x = np.absolute(grad_x)
    gmin, gmax = float(grad_x.min()), float(grad_x.max())
    if gmax - gmin < 1e-5:
        return []
    grad_norm = ((grad_x - gmin) / (gmax - gmin) * 255.0).astype(np.uint8)

    # Close horizontally to merge characters inside each 3/4/6-digit group
    k_w = max(13, int(round(w * 0.026)) | 1)
    group_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 5))
    closed = cv2.morphologyEx(grad_norm, cv2.MORPH_CLOSE, group_kernel)
    _, thresh = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    sq_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, sq_kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        ar = bw / float(max(bh, 1))
        yc = y + bh / 2.0
        # Broad candidate band; row scoring below will prefer the true card-number row
        if (
            0.28 * h <= yc <= 0.86 * h
            and 1.35 <= ar <= 20.0
            and 0.04 * h <= bh <= 0.19 * h
            and bw >= 0.065 * w
        ):
            candidates.append((x, y, bw, bh))

    if not candidates:
        return []

    # Group candidates into horizontal rows and score each row
    best_row: List[Tuple[int, int, int, int]] = []
    best_score = -1.0
    for anchor in candidates:
        ay = anchor[1] + anchor[3] / 2.0
        ah = anchor[3]
        row = [
            o
            for o in candidates
            if abs((o[1] + o[3] / 2.0) - ay) <= max(0.08 * h, ah * 1.1)
            and 0.60 * ah <= o[3] <= 1.65 * ah
        ]
        row.sort(key=lambda b: b[0])
        total_w = sum(r[2] for r in row)
        span_w = (row[-1][0] + row[-1][2]) - row[0][0]
        row_yc = float(np.mean([r[1] + r[3] / 2.0 for r in row])) / float(h)
        # Prefer central-lower band (0.42..0.72), wide horizontal span, and 3-5 groups
        y_prior = 1.25 if 0.38 <= row_yc <= 0.74 else 0.75
        group_bonus = 1.15 if 3 <= len(row) <= 5 else 1.0
        score = (total_w + 0.35 * span_w) * y_prior * group_bonus
        if score > best_score:
            best_score = score
            best_row = row

    # Remove overlapping boxes within the winning row
    dedup: List[Tuple[int, int, int, int]] = []
    for b in best_row:
        if dedup and b[0] < dedup[-1][0] + dedup[-1][2] - 4:
            prev = dedup[-1]
            nx0 = min(prev[0], b[0])
            ny0 = min(prev[1], b[1])
            nx1 = max(prev[0] + prev[2], b[0] + b[2])
            ny1 = max(prev[1] + prev[3], b[1] + b[3])
            dedup[-1] = (nx0, ny0, nx1 - nx0, ny1 - ny0)
        else:
            dedup.append(b)
    return dedup


def _deskew_if_tilted(card_bgr: np.ndarray, groups: List[Tuple[int, int, int, int]]) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """Deskew mildly tilted card photos based on the detected digit-group baseline."""
    if len(groups) < 2:
        return card_bgr, groups
    xs = np.array([g[0] + g[2] / 2.0 for g in groups], dtype=np.float32)
    ys = np.array([g[1] + g[3] / 2.0 for g in groups], dtype=np.float32)
    if float(xs.max() - xs.min()) < card_bgr.shape[1] * 0.30:
        return card_bgr, groups

    slope, _ = np.polyfit(xs, ys, 1)
    angle_deg = float(np.degrees(np.arctan(slope)))
    if not (1.2 <= abs(angle_deg) <= 12.0):
        return card_bgr, groups

    h, w = card_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rotated = cv2.warpAffine(card_bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    _, _, _, enhanced_rot = _compute_morph_maps(rotated)
    groups_rot = _find_digit_groups(enhanced_rot)
    if groups_rot and sum(g[2] for g in groups_rot) >= 0.85 * sum(g[2] for g in groups):
        return rotated, groups_rot
    return card_bgr, groups


def _split_wide_interval(
    bin_roi: np.ndarray,
    x_start: int,
    x_end: int,
    y_min: int,
    y_max: int,
    char_h: int,
    pitch_hint: float | None = None,
) -> List[Tuple[int, int]]:
    """Split a merged multi-digit horizontal interval using vertical projection valleys."""
    width = x_end - x_start
    if width <= max(int(char_h * 1.15), 10):
        return [(x_start, x_end)]

    sub = bin_roi[y_min:y_max, x_start:x_end]
    proj = (sub > 0).sum(axis=0).astype(np.float32)
    if len(proj) >= 5:
        proj = np.convolve(proj, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")

    est_pitch = pitch_hint if (pitch_hint and pitch_hint >= 8.0) else max(char_h * 0.78, 8.0)
    est_n = max(2, int(round(width / est_pitch)))
    step = width / float(est_n)

    cuts: List[int] = [x_start]
    search_half = max(3, int(step * 0.28))
    for k in range(1, est_n):
        center = int(round(k * step))
        lo = max(1, center - search_half)
        hi = min(width - 1, center + search_half)
        if lo < hi:
            local_min = lo + int(np.argmin(proj[lo:hi]))
            if x_start + local_min - cuts[-1] >= 4:
                cuts.append(x_start + local_min)
            else:
                cuts.append(x_start + center)
        else:
            cuts.append(x_start + center)
    cuts.append(x_end)

    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] >= 4]


def _pick_single_polarity(
    tophat_roi: np.ndarray,
    blackhat_roi: np.ndarray,
    gray_roi: np.ndarray,
) -> np.ndarray:
    """Select bright-on-dark (tophat), dark-on-light (blackhat), or embossed gradient."""
    border_pixels = np.concatenate([gray_roi[0, :], gray_roi[-1, :], gray_roi[:, 0], gray_roi[:, -1]])
    bg_med = float(np.median(border_pixels)) if border_pixels.size else 128.0
    p95 = float(np.percentile(gray_roi, 95))
    p05 = float(np.percentile(gray_roi, 5))
    hi_contrast = p95 - bg_med
    lo_contrast = bg_med - p05

    # Pure same-color 3D embossed relief has nearly symmetric highlight & shadow peaks
    if min(hi_contrast, lo_contrast) >= 14.0 and abs(hi_contrast - lo_contrast) < 0.28 * max(hi_contrast, lo_contrast):
        # Use local gradient magnitude so embossed bevels stay connected without dark-shadow drift
        gx = np.abs(cv2.Sobel(gray_roi, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray_roi, cv2.CV_32F, 0, 1, ksize=3))
        mag = np.hypot(gx, gy)
        mmax = float(np.percentile(mag, 99.0)) if mag.size else 1.0
        return np.clip(mag / max(mmax, 1e-5) * 255.0, 0, 255).astype(np.uint8)

    if hi_contrast >= lo_contrast:
        return tophat_roi
    return blackhat_roi


def _extract_group_digits(
    tophat: np.ndarray,
    blackhat: np.ndarray,
    gray: np.ndarray,
    group_box: Tuple[int, int, int, int],
) -> List[Tuple[int, int, int, int]]:
    h, w = gray.shape[:2]
    gx, gy, gw, gh = group_box
    pad_x = max(2, int(gw * 0.03))
    pad_y = max(2, int(gh * 0.14))
    x0, y0 = max(0, gx - pad_x), max(0, gy - pad_y)
    x1, y1 = min(w, gx + gw + pad_x), min(h, gy + gh + pad_y)

    pol_roi = _pick_single_polarity(tophat[y0:y1, x0:x1], blackhat[y0:y1, x0:x1], gray[y0:y1, x0:x1])
    _, roi_bin = cv2.threshold(pol_roi, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    # Close tiny vertical breaks inside embossed digits without merging horizontal neighbors
    v_close = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    roi_bin = cv2.morphologyEx(roi_bin, cv2.MORPH_CLOSE, v_close)

    char_cnts, _ = cv2.findContours(roi_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes: List[Tuple[int, int, int, int]] = []
    for cc in char_cnts:
        cx, cy, cw, ch = cv2.boundingRect(cc)
        if ch >= 0.45 * gh and cw >= max(2, int(0.08 * gh)):
            raw_boxes.append((cx, cy, cw, ch))

    if not raw_boxes:
        return []

    raw_boxes.sort(key=lambda b: b[0])
    merged: List[List[int]] = []
    for cx, cy, cw, ch in raw_boxes:
        if merged and cx <= merged[-1][2] - 1:
            merged[-1][1] = min(merged[-1][1], cy)
            merged[-1][2] = max(merged[-1][2], cx + cw)
            merged[-1][3] = max(merged[-1][3], cy + ch)
        else:
            merged.append([cx, cy, cx + cw, cy + ch])

    # Estimate single-digit pitch if we already have clean isolated characters in this group
    isolated_w = [m[2] - m[0] for m in merged if (m[2] - m[0]) <= int(gh * 1.15) and (m[2] - m[0]) >= int(gh * 0.35)]
    pitch_hint = float(np.median(isolated_w)) * 1.08 if len(isolated_w) >= 2 else None

    digit_boxes: List[Tuple[int, int, int, int]] = []
    for mx0, my0, mx1, my1 in merged:
        mh = max(my1 - my0, int(gh * 0.7))
        for sx0, sx1 in _split_wide_interval(roi_bin, mx0, mx1, my0, my1, mh, pitch_hint=pitch_hint):
            col_slice = roi_bin[my0:my1, sx0:sx1]
            ys = np.where((col_slice > 0).any(axis=1))[0]
            if ys.size == 0:
                continue
            ty0 = my0 + int(ys.min())
            ty1 = my0 + int(ys.max()) + 1
            if ty1 - ty0 >= int(0.45 * gh) and sx1 - sx0 >= 4:
                digit_boxes.append((x0 + sx0, y0 + ty0, sx1 - sx0, ty1 - ty0))

    return sorted(digit_boxes, key=lambda b: b[0])


def _extract_candidate_boxes(card_bgr: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """Locate, optionally deskew, and extract individual digit bounding boxes."""
    gray, tophat, blackhat, enhanced = _compute_morph_maps(card_bgr)
    groups = _find_digit_groups(enhanced)
    if not groups:
        return card_bgr, []

    card_bgr, groups = _deskew_if_tilted(card_bgr, groups)
    gray, tophat, blackhat, _ = _compute_morph_maps(card_bgr)

    digit_boxes: List[Tuple[int, int, int, int]] = []
    for group_box in groups:
        digit_boxes.extend(_extract_group_digits(tophat, blackhat, gray, group_box))

    # Post-filter extreme height outliers relative to median digit height
    if len(digit_boxes) >= 4:
        med_h = float(np.median([b[3] for b in digit_boxes]))
        digit_boxes = [b for b in digit_boxes if 0.55 * med_h <= b[3] <= 1.55 * med_h]

    return card_bgr, sorted(digit_boxes, key=lambda b: b[0])


def segment_bank_card(
    img_bgr: np.ndarray,
    input_size: int = 24,
    detector: "CardNumberDetector | None" = None,
    detector_mode: str = "auto",
) -> CardSegmentationResult:
    """Rectify card, locate digit row (DL detector preferred with OpenCV fallback), crop 24x24x3 digits."""
    mode = (detector_mode or "auto").lower()
    use_dl = mode != "opencv" and detector is not None and detector.is_loaded

    card_bgr: np.ndarray | None = None
    boxes: List[Tuple[int, int, int, int]] = []
    pan_bbox: Tuple[int, int, int, int] | None = None
    backend = "opencv_classic"

    if use_dl and detector is not None:
        dl_card, dl_boxes, dl_pan = detector.detect_digits(img_bgr, target_w=640, target_h=404)
        # Accept DL output when valid PAN length (>=10) or explicitly blank/non-card (pan_bbox is None)
        if mode == "dl" or len(dl_boxes) >= 10 or (len(dl_boxes) == 0 and dl_pan is None):
            card_bgr, boxes, pan_bbox = dl_card, dl_boxes, dl_pan
            backend = "dl_unet_fpn"
        else:
            # Hybrid fallback: try OpenCV and pick whichever yields a healthier PAN count (13-19)
            cv_card = _detect_and_rectify_card(img_bgr, target_w=640, target_h=404)
            cv_card, cv_boxes = _extract_candidate_boxes(cv_card)
            if len(cv_boxes) > len(dl_boxes):
                card_bgr, boxes, pan_bbox = cv_card, cv_boxes, None
                backend = "opencv_classic"
            else:
                card_bgr, boxes, pan_bbox = dl_card, dl_boxes, dl_pan
                backend = "dl_unet_fpn"

    if card_bgr is None:
        card_bgr = _detect_and_rectify_card(img_bgr, target_w=640, target_h=404)
        card_bgr, boxes = _extract_candidate_boxes(card_bgr)
        backend = "opencv_classic"

    ch, cw = card_bgr.shape[:2]

    annotated = card_bgr.copy()
    if pan_bbox is not None:
        px, py, pw, ph = pan_bbox
        # Subtle emerald PAN-band frame (BGR #10B981 -> (129, 185, 16))
        cv2.rectangle(annotated, (max(0, px - 4), max(0, py - 4)), (min(cw - 1, px + pw + 4), min(ch - 1, py + ph + 4)), (129, 185, 16), 1)

    digits: List[SegmentedDigit] = []
    strip_tiles: List[np.ndarray] = []

    use_boxes = boxes[:20]
    centers_x = [b[0] + 0.5 * b[2] for b in use_boxes]
    for idx_b, (x, y, bw, bh) in enumerate(use_boxes):
        pad_x = max(1, int(round(bw * 0.08)))
        pad_y = max(1, int(round(bh * 0.08)))
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(cw, x + bw + pad_x), min(ch, y + bh + pad_y)
        # Never pad horizontally across the Voronoi midpoint into an adjacent digit's strokes!
        if idx_b > 0:
            left_vor = int(round(0.5 * (centers_x[idx_b - 1] + centers_x[idx_b])))
            x0 = max(x0, min(x, left_vor))
        if idx_b < len(use_boxes) - 1:
            right_vor = int(round(0.5 * (centers_x[idx_b] + centers_x[idx_b + 1])))
            x1 = min(x1, max(x + bw, right_vor))
        crop_bgr = card_bgr[y0:y1, x0:x1]
        if crop_bgr.size == 0:
            continue

        interp = cv2.INTER_AREA if min(crop_bgr.shape[0], crop_bgr.shape[1]) >= input_size else cv2.INTER_CUBIC
        resized_bgr = cv2.resize(crop_bgr, (input_size, input_size), interpolation=interp)
        resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        thumb_bgr = cv2.resize(resized_bgr, (64, 64), interpolation=cv2.INTER_CUBIC)
        digits.append(
            SegmentedDigit(
                bbox=(x0, y0, x1 - x0, y1 - y0),
                crop_rgb_24=resized_rgb,
                crop_base64=_encode_png_data_url(thumb_bgr),
            )
        )
        strip_tiles.append(cv2.resize(resized_bgr, (36, 36), interpolation=cv2.INTER_CUBIC))
        # OpenCV uses BGR channel order; indigo #4F46E5 -> (229, 70, 79)
        cv2.rectangle(annotated, (x0, y0), (x1, y1), (229, 70, 79), 2)

    strip_b64 = ""
    if strip_tiles:
        spacer = np.full((36, 4, 3), 245, dtype=np.uint8)
        parts: List[np.ndarray] = []
        for idx, tile in enumerate(strip_tiles):
            parts.append(tile)
            if idx < len(strip_tiles) - 1:
                parts.append(spacer)
        strip_b64 = _encode_png_data_url(np.concatenate(parts, axis=1))

    return CardSegmentationResult(
        digits=digits,
        strip_base64=strip_b64,
        annotated_card_base64=_encode_png_data_url(annotated),
        card_width=cw,
        card_height=ch,
        detector_backend=backend,
    )
