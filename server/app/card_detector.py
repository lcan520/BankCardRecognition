"""Deep Learning Bank-Card & Number Detector (Keras 3 / TF 2.x Multi-Task U-Net/FPN)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


IN_H, IN_W = 192, 320
OUT_H, OUT_W = 96, 160


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect


class CardNumberDetector:
    """Loads `card_number_detector_v1.keras` and performs two-pass card + PAN digit detection."""

    def __init__(self, model_path: Path | None) -> None:
        self.model_path = model_path
        self._model = None
        self.load_error: str | None = None
        if model_path is not None:
            self._load(model_path)

    def _load(self, model_path: Path) -> None:
        try:
            import tensorflow as tf  # noqa: WPS433

            self._model = tf.keras.models.load_model(str(model_path), compile=False)
            dummy = np.zeros((1, IN_H, IN_W, 3), dtype=np.float32)
            _ = self._model(dummy, training=False)
            self.load_error = None
        except Exception as exc:  # pragma: no cover
            self._model = None
            self.load_error = str(exc)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def predict_maps(self, img_bgr: np.ndarray) -> np.ndarray:
        """Run one forward pass and return (96, 160, 4) float32 maps [card, pan_band, centers, digit_fg]."""
        if self._model is None:
            raise RuntimeError("Deep learning card detector model is not loaded.")
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if min(rgb.shape[:2]) >= IN_H else cv2.INTER_CUBIC
        resized = cv2.resize(rgb, (IN_W, IN_H), interpolation=interp).astype(np.float32)
        out = self._model(resized[None, ...], training=False).numpy()[0]
        return out.astype(np.float32)

    def rectify_card(
        self,
        img_bgr: np.ndarray,
        target_w: int = 640,
        target_h: int = 404,
    ) -> Tuple[np.ndarray | None, bool, np.ndarray | None]:
        """
        Pass 1: Use DL card_mask to detect & perspective-rectify card on desk backgrounds.

        Returns:
            (rectified_bgr, has_card_signal, reusable_maps_or_none)
            When the input is already a cropped full card, returns reusable Pass-1 maps to avoid
            a redundant second forward pass.
        """
        h, w = img_bgr.shape[:2]
        maps = self.predict_maps(img_bgr)
        card_prob = maps[:, :, 0]
        pan_prob = maps[:, :, 1]

        card_bin = (card_prob >= 0.45).astype(np.uint8) * 255
        card_area_ratio = float((card_bin > 0).mean())
        pan_peak = float(pan_prob.max())

        # Clearly no card / blank / non-card scene
        if card_area_ratio < 0.08 and pan_peak < 0.35:
            return None, False, None

        # Check if card already fills the frame (avoid cropping corners of already-cropped cards!)
        ys_c, xs_c = np.where(card_bin > 0)
        span_x = float(xs_c.max() - xs_c.min() + 1) / float(OUT_W) if xs_c.size else 0.0
        span_y = float(ys_c.max() - ys_c.min() + 1) / float(OUT_H) if ys_c.size else 0.0
        if card_area_ratio >= 0.78 or (span_x >= 0.90 and span_y >= 0.88):
            scale_h = target_h if 1.20 <= (w / max(h, 1.0)) <= 1.95 else max(120, int(round(h * (target_w / max(w, 1.0)))))
            interp = cv2.INTER_AREA if w >= target_w else cv2.INTER_CUBIC
            return cv2.resize(img_bgr, (target_w, scale_h), interpolation=interp), True, maps

        # Card sitting on a desk / background -> fit convex 4-corner quad from DL card_mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        card_clean = cv2.morphologyEx(card_bin, cv2.MORPH_CLOSE, kernel, iterations=2)
        card_clean = cv2.morphologyEx(card_clean, cv2.MORPH_OPEN, kernel, iterations=1)
        cnts, _ = cv2.findContours(card_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(cnt) >= 0.08 * (OUT_H * OUT_W):
                quad_out = None
                peri = cv2.arcLength(cnt, True)
                for eps in (0.025, 0.035, 0.05, 0.07):
                    approx = cv2.approxPolyDP(cnt, eps * peri, True)
                    if len(approx) == 4 and cv2.isContourConvex(approx):
                        quad_out = approx.reshape(4, 2).astype(np.float32)
                        break
                if quad_out is None:
                    rect = cv2.minAreaRect(cnt)
                    quad_out = cv2.boxPoints(rect).astype(np.float32)

                # Scale quad from (OUT_W, OUT_H) back to original image (w, h)
                sx = float(w) / float(OUT_W)
                sy = float(h) / float(OUT_H)
                quad_orig = _order_quad_points(
                    np.stack([quad_out[:, 0] * sx, quad_out[:, 1] * sy], axis=1).astype(np.float32)
                )
                # Expand slightly outward (+3.5% from centroid) so soft card boundaries never clip edge digits
                center = quad_orig.mean(axis=0, keepdims=True)
                quad_orig = center + (quad_orig - center) * 1.035
                quad_orig[:, 0] = np.clip(quad_orig[:, 0], 0.0, float(w - 1))
                quad_orig[:, 1] = np.clip(quad_orig[:, 1], 0.0, float(h - 1))

                w_avg = 0.5 * (np.linalg.norm(quad_orig[1] - quad_orig[0]) + np.linalg.norm(quad_orig[2] - quad_orig[3]))
                h_avg = 0.5 * (np.linalg.norm(quad_orig[3] - quad_orig[0]) + np.linalg.norm(quad_orig[2] - quad_orig[1]))
                if h_avg >= 24.0 and 1.15 <= (w_avg / h_avg) <= 2.10:
                    dst = np.array(
                        [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
                        dtype=np.float32,
                    )
                    M = cv2.getPerspectiveTransform(quad_orig.astype(np.float32), dst)
                    return cv2.warpPerspective(img_bgr, M, (target_w, target_h), flags=cv2.INTER_CUBIC), True, None

        interp = cv2.INTER_AREA if w >= target_w else cv2.INTER_CUBIC
        out_h = max(120, int(round(h * (target_w / max(w, 1.0)))))
        return cv2.resize(img_bgr, (target_w, out_h), interpolation=interp), True, maps

    def _estimate_pan_angle(self, pan_prob: np.ndarray) -> float:
        ys, xs = np.where(pan_prob >= 0.40)
        if len(xs) < 25 or float(xs.max() - xs.min()) < OUT_W * 0.28:
            return 0.0
        weights = pan_prob[ys, xs]
        slope, _ = np.polyfit(xs.astype(np.float32), ys.astype(np.float32), 1, w=weights)
        # Convert slope from 160x96 grid back to 640x404 aspect ratio
        real_slope = slope * (404.0 / float(OUT_H)) / (640.0 / float(OUT_W))
        return float(np.degrees(np.arctan(real_slope)))

    def detect_digits(
        self,
        img_bgr: np.ndarray,
        target_w: int = 640,
        target_h: int = 404,
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], Tuple[int, int, int, int] | None]:
        """
        Full two-pass DL card rectification + tilt deskew + per-digit bbox extraction.

        Returns:
            (canonical_card_bgr, digit_bboxes_xywh, pan_band_bbox_xywh)
        """
        card_bgr, has_card, reused_maps = self.rectify_card(img_bgr, target_w=target_w, target_h=target_h)
        if not has_card or card_bgr is None:
            fallback = cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
            return fallback, [], None

        maps = reused_maps if reused_maps is not None else self.predict_maps(card_bgr)
        pan_prob = maps[:, :, 1]

        # Deskew mildly tilted cards (1.2..16 deg) using DL PAN-band centerline angle
        angle_deg = self._estimate_pan_angle(pan_prob)
        if 1.2 <= abs(angle_deg) <= 16.0:
            ch, cw = card_bgr.shape[:2]
            M_rot = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle_deg, 1.0)
            rotated = cv2.warpAffine(card_bgr, M_rot, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            maps_rot = self.predict_maps(rotated)
            if float(maps_rot[:, :, 1].max()) >= 0.35:
                card_bgr = rotated
                maps = maps_rot

        ch, cw = card_bgr.shape[:2]
        sx = float(cw) / float(OUT_W)
        sy = float(ch) / float(OUT_H)

        pan_prob = maps[:, :, 1]
        ctr_hm = maps[:, :, 2]
        fg_prob = maps[:, :, 3]

        if float(pan_prob.max()) < 0.30 or float(ctr_hm.max()) < 0.25:
            return card_bgr, [], None

        # Gate digit centers strictly inside the DL PAN band (rejects EMV chips, expiry, logos)
        pan_gate = cv2.dilate((pan_prob >= 0.22).astype(np.float32), np.ones((5, 5), np.float32))
        gated_hm = ctr_hm * pan_gate

        # Local 3x3 peak NMS on digit_center_heatmap with two-tier PAN-centerline hysteresis
        dil = cv2.dilate(gated_hm, np.ones((3, 3), np.float32))
        py_idx, px_idx = np.where((gated_hm == dil) & (gated_hm >= 0.28))
        raw_peaks = sorted(
            [(float(x), float(y), float(gated_hm[y, x])) for y, x in zip(py_idx, px_idx)],
            key=lambda t: -t[2],
        )

        def _refine_peak(x: float, y: float) -> Tuple[float, float]:
            ix, iy = int(round(x)), int(round(y))
            if 1 <= ix < OUT_W - 1 and 1 <= iy < OUT_H - 1:
                patch = gated_hm[iy - 1 : iy + 2, ix - 1 : ix + 2]
                denom_x = patch[1, 0] - 2.0 * patch[1, 1] + patch[1, 2]
                denom_y = patch[0, 1] - 2.0 * patch[1, 1] + patch[2, 1]
                if abs(denom_x) > 1e-5:
                    x += float(np.clip(0.5 * (patch[1, 0] - patch[1, 2]) / denom_x, -0.5, 0.5))
                if abs(denom_y) > 1e-5:
                    y += float(np.clip(0.5 * (patch[0, 1] - patch[2, 1]) / denom_y, -0.5, 0.5))
            return x, y

        # Suppress close seed peaks (<3.0px in 160x96 -> <12px in 640x404)
        peaks: List[Tuple[float, float, float]] = []
        for x, y, sc in raw_peaks:
            rx, ry = _refine_peak(x, y)
            if all(math.hypot(rx - kx, ry - ky) >= 3.0 for kx, ky, _ in peaks):
                peaks.append((rx, ry, sc))

        if len(peaks) < 4:
            return card_bgr, [], None

        # Fit dominant PAN centerline from high-confidence seed peaks
        med_y = float(np.median([p[1] for p in peaks]))
        inliers = [p for p in peaks if abs(p[1] - med_y) <= 7.5]
        slope, intercept = 0.0, med_y
        if len(inliers) >= 4:
            xs_in = np.array([p[0] for p in inliers], dtype=np.float32)
            ys_in = np.array([p[1] for p in inliers], dtype=np.float32)
            slope, intercept = np.polyfit(xs_in, ys_in, 1)
            peaks = [p for p in peaks if abs(p[1] - (slope * p[0] + intercept)) <= 5.0]

        # Hysteresis recovery: rescue partially occluded / busy-background digits sitting strictly
        # on the confirmed PAN centerline with 3x3 local mean foreground support
        fg_local = cv2.blur(fg_prob, (3, 3))
        ly_idx, lx_idx = np.where((gated_hm == dil) & (gated_hm >= 0.13) & (gated_hm < 0.28) & (fg_local >= 0.24))
        weak_peaks = sorted(
            [(float(x), float(y), float(gated_hm[y, x])) for y, x in zip(ly_idx, lx_idx)],
            key=lambda t: -t[2],
        )
        for wx, wy, wsc in weak_peaks:
            rx, ry = _refine_peak(wx, wy)
            if abs(ry - (slope * rx + intercept)) <= 1.9 and all(math.hypot(rx - kx, ry - ky) >= 3.4 for kx, ky, _ in peaks):
                peaks.append((rx, ry, wsc))

        peaks.sort(key=lambda p: p[0])

        # Cap to top 20 strongest if >20 peaks detected
        if len(peaks) > 20:
            top20 = sorted(peaks, key=lambda p: -p[2])[:20]
            peaks = sorted(top20, key=lambda p: p[0])

        # Estimate canonical digit height & spacing from digit_fg_mask + peaks
        fg_bin = (fg_prob >= 0.35) & (pan_gate > 0)
        pan_ys, pan_xs = np.where(pan_prob >= 0.40)
        pan_bbox = None
        if len(pan_xs) > 0:
            pbx0 = max(0, int(round(pan_xs.min() * sx)))
            pby0 = max(0, int(round(pan_ys.min() * sy)))
            pbx1 = min(cw, int(round((pan_xs.max() + 1) * sx)))
            pby1 = min(ch, int(round((pan_ys.max() + 1) * sy)))
            pan_bbox = (pbx0, pby0, pbx1 - pbx0, pby1 - pby0)

        # Compute typical nearest-neighbor pitch in output space
        diffs = [peaks[i + 1][0] - peaks[i][0] for i in range(len(peaks) - 1)]
        typ_pitch = float(np.percentile(diffs, 35)) if diffs else 6.5
        half_w_default = float(np.clip(typ_pitch * 0.43, 2.0, 5.2))

        # Measure per-peak vertical height from fg_bin around each peak column
        peak_hs: List[float] = []
        for px, py, _ in peaks:
            c0 = max(0, int(math.floor(px - 1.5)))
            c1 = min(OUT_W, int(math.ceil(px + 2.5)))
            r0 = max(0, int(math.floor(py - 9.0)))
            r1 = min(OUT_H, int(math.ceil(py + 10.0)))
            sub = fg_bin[r0:r1, c0:c1]
            ys_s = np.where(sub.any(axis=1))[0]
            if ys_s.size >= 2:
                peak_hs.append(float(ys_s.max() - ys_s.min() + 1))
        med_h_out = float(np.median(peak_hs)) if peak_hs else float(np.clip(typ_pitch * 1.15, 5.5, 11.5))
        half_h_default = float(np.clip(med_h_out * 0.52, 2.8, 7.5))

        boxes: List[Tuple[int, int, int, int]] = []
        for idx, (px, py, _) in enumerate(peaks):
            # Voronoi horizontal bounds prevent adjacent touching digits from bleeding into each other
            left_lim = 0.5 * (peaks[idx - 1][0] + px) if idx > 0 else max(0.0, px - half_w_default * 1.4)
            right_lim = 0.5 * (px + peaks[idx + 1][0]) if idx < len(peaks) - 1 else min(float(OUT_W), px + half_w_default * 1.4)

            lx0 = max(0, int(math.floor(max(left_lim, px - half_w_default * 1.25))))
            lx1 = min(OUT_W, int(math.ceil(min(right_lim, px + half_w_default * 1.25))))
            ly0 = max(0, int(math.floor(py - half_h_default * 1.25)))
            ly1 = min(OUT_H, int(math.ceil(py + half_h_default * 1.25)))

            sub_fg = fg_bin[ly0:ly1, lx0:lx1]
            ys_f, xs_f = np.where(sub_fg)
            if xs_f.size >= 3 and ys_f.size >= 3:
                ox0 = float(lx0 + xs_f.min())
                ox1 = float(lx0 + xs_f.max() + 1)
                oy0 = float(ly0 + ys_f.min())
                oy1 = float(ly0 + ys_f.max() + 1)
                # Ensure narrow digits like '1' keep balanced width around peak center
                min_w = half_w_default * 1.15
                if ox1 - ox0 < min_w:
                    mid_x = 0.5 * (ox0 + ox1)
                    ox0, ox1 = max(left_lim, mid_x - 0.5 * min_w), min(right_lim, mid_x + 0.5 * min_w)
                if oy1 - oy0 < med_h_out * 0.72:
                    oy0, oy1 = py - half_h_default, py + half_h_default
            else:
                ox0 = max(left_lim, px - half_w_default)
                ox1 = min(right_lim, px + half_w_default)
                oy0 = py - half_h_default
                oy1 = py + half_h_default

            bx0 = max(0, int(round(ox0 * sx)))
            by0 = max(0, int(round(oy0 * sy)))
            bx1 = min(cw, int(round(ox1 * sx)))
            by1 = min(ch, int(round(oy1 * sy)))
            if bx1 - bx0 >= 6 and by1 - by0 >= 12:
                boxes.append((bx0, by0, bx1 - bx0, by1 - by0))

        return card_bgr, boxes, pan_bbox
