"""Cross-platform OpenCV bank card digit localization and segmentation."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class SegmentedDigit:
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) on normalized card image
    crop_rgb_24: np.ndarray          # (24, 24, 3) uint8 RGB
    crop_base64: str                 # data:image/png;base64,...


@dataclass
class CardSegmentationResult:
    digits: List[SegmentedDigit]
    strip_base64: str
    annotated_card_base64: str
    card_width: int
    card_height: int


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
    resized_bgr = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
    preview_bgr = cv2.resize(resized_bgr, (96, 96), interpolation=cv2.INTER_NEAREST)
    return SegmentedDigit(
        bbox=(0, 0, w, h),
        crop_rgb_24=resized_rgb,
        crop_base64=_encode_png_data_url(preview_bgr),
    )


def _extract_candidate_boxes(card_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Locate digit bounding boxes in the embossed/printed number band of a bank card."""
    h, w = card_bgr.shape[:2]
    gray = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)

    # Combine Top-hat (bright digits on dark cards) and Black-hat (dark digits on light cards)
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, rect_kernel)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)
    enhanced = np.maximum(tophat, blackhat)

    # Emphasize vertical strokes characteristic of card digits
    grad_x = cv2.Sobel(enhanced, cv2.CV_32F, 1, 0, ksize=3)
    grad_x = np.absolute(grad_x)
    gmin, gmax = float(grad_x.min()), float(grad_x.max())
    if gmax - gmin < 1e-5:
        return []
    grad_norm = ((grad_x - gmin) / (gmax - gmin) * 255.0).astype(np.uint8)

    # Close horizontally to find 4-digit groups first
    group_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    closed = cv2.morphologyEx(grad_norm, cv2.MORPH_CLOSE, group_kernel)
    _, thresh = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    sq_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, sq_kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    groups: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        ar = bw / float(max(bh, 1))
        yc = y + bh / 2.0
        # Bank card numbers typically sit in the central-lower horizontal band
        if 0.30 * h <= yc <= 0.85 * h and 1.6 <= ar <= 6.0 and 0.04 * h <= bh <= 0.18 * h and bw >= 0.08 * w:
            groups.append((x, y, bw, bh))

    # Align groups along the most populated horizontal row
    if groups:
        groups.sort(key=lambda b: b[1] + b[3] / 2.0)
        best_row: List[Tuple[int, int, int, int]] = []
        for g in groups:
            gy = g[1] + g[3] / 2.0
            row = [o for o in groups if abs((o[1] + o[3] / 2.0) - gy) <= 0.07 * h]
            if len(row) > len(best_row) or (
                len(row) == len(best_row) and sum(r[2] for r in row) > sum(r[2] for r in best_row)
            ):
                best_row = row
        groups = sorted(best_row, key=lambda b: b[0])

    # Split each group into individual characters
    digit_boxes: List[Tuple[int, int, int, int]] = []
    for gx, gy, gw, gh in groups:
        pad_x = max(2, int(gw * 0.04))
        pad_y = max(2, int(gh * 0.14))
        x0, y0 = max(0, gx - pad_x), max(0, gy - pad_y)
        x1, y1 = min(w, gx + gw + pad_x), min(h, gy + gh + pad_y)
        roi = enhanced[y0:y1, x0:x1]
        _, roi_bin = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        char_cnts, _ = cv2.findContours(roi_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        local_boxes: List[Tuple[int, int, int, int]] = []
        for cc in char_cnts:
            cx, cy, cw, ch = cv2.boundingRect(cc)
            if ch >= 0.45 * gh and 0.08 * gh <= cw <= 1.25 * gh:
                local_boxes.append((x0 + cx, y0 + cy, cw, ch))

        # Fallback: evenly split a 4-digit group if contours merged tightly
        if len(local_boxes) < 3 and gw >= gh * 2.2:
            est_n = max(3, min(5, int(round(gw / max(gh * 0.68, 1.0)))))
            step = gw / float(est_n)
            local_boxes = [
                (int(gx + i * step), gy, max(4, int(step)), gh)
                for i in range(est_n)
            ]
        digit_boxes.extend(sorted(local_boxes, key=lambda b: b[0]))

    return digit_boxes


def segment_bank_card(img_bgr: np.ndarray, input_size: int = 24) -> CardSegmentationResult:
    """Resize card, locate digit band, crop 24x24x3 digits, and render previews."""
    orig_h, orig_w = img_bgr.shape[:2]
    target_w = 640
    scale = target_w / float(max(orig_w, 1))
    card_bgr = cv2.resize(img_bgr, (target_w, max(120, int(round(orig_h * scale)))), interpolation=cv2.INTER_AREA)
    ch, cw = card_bgr.shape[:2]

    boxes = _extract_candidate_boxes(card_bgr)
    annotated = card_bgr.copy()
    digits: List[SegmentedDigit] = []
    strip_tiles: List[np.ndarray] = []

    for x, y, bw, bh in boxes[:20]:
        pad_x = max(1, int(bw * 0.08))
        pad_y = max(1, int(bh * 0.08))
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(cw, x + bw + pad_x), min(ch, y + bh + pad_y)
        crop_bgr = card_bgr[y0:y1, x0:x1]
        if crop_bgr.size == 0:
            continue

        resized_bgr = cv2.resize(crop_bgr, (input_size, input_size), interpolation=cv2.INTER_AREA)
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
        cv2.rectangle(annotated, (x0, y0), (x1, y1), (79, 70, 229), 2)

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
    )
