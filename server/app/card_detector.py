"""Two-Stage Coarse-to-Fine Deep Learning Bank-Card & Number Detector (ONNX Runtime / Keras 3).

Stage 1 (`card_number_detector_v1.onnx`):
  Global 192x320 -> 96x160x4 FPN locating the bank card quad (`card_mask`) and PAN row band (`pan_band`).
Stage 2 (`pan_strip_detector_v1.onnx`, optional high-res refiner):
  Dedicated 64x512 -> 32x256x2 FPN running across the full rectified card width at the Stage-1 PAN row
  (~12 px/digit center separation vs ~5.5 px/digit on global map), eliminating inter-digit merging,
  straddling crops, glare dropouts, and edge-digit omissions.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, List, Tuple

import cv2
import numpy as np


IN_H, IN_W = 192, 320
OUT_H, OUT_W = 96, 160
STRIP_IN_H, STRIP_IN_W = 64, 512
STRIP_OUT_H, STRIP_OUT_W = 32, 256


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect


def _load_backend_model(
    model_path: Path,
    dummy_shape: Tuple[int, int, int, int],
) -> Tuple[Any, Any, str | None, str | None, str | None]:
    """Load an .onnx (preferred) or .keras model and return (ort_sess, keras_model, in_name, backend, error)."""
    try:
        dummy = np.zeros(dummy_shape, dtype=np.float32)
        if model_path.suffix.lower() == ".onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            _ = sess.run(None, {in_name: dummy})
            return sess, None, in_name, "onnxruntime", None
        import tensorflow as tf

        model = tf.keras.models.load_model(str(model_path), compile=False)
        _ = model(dummy, training=False)
        return None, model, None, "tensorflow", None
    except Exception as exc:  # pragma: no cover
        return None, None, None, None, str(exc)


class CardNumberDetector:
    """Two-stage DL bank-card rectifier + high-resolution PAN-strip per-digit detector."""

    def __init__(self, model_path: Path | None, strip_model_path: Path | None = None) -> None:
        self.model_path = model_path
        self.strip_model_path = strip_model_path
        self._ort_session: Any = None
        self._model: Any = None
        self._ort_input_name: str | None = None
        self.runtime_backend: str | None = None
        self.load_error: str | None = None

        self._strip_ort: Any = None
        self._strip_model: Any = None
        self._strip_in_name: str | None = None
        self.strip_runtime_backend: str | None = None
        self.strip_load_error: str | None = None

        if model_path is not None:
            self._ort_session, self._model, self._ort_input_name, self.runtime_backend, self.load_error = (
                _load_backend_model(model_path, (1, IN_H, IN_W, 3))
            )
        if strip_model_path is not None:
            (
                self._strip_ort,
                self._strip_model,
                self._strip_in_name,
                self.strip_runtime_backend,
                self.strip_load_error,
            ) = _load_backend_model(strip_model_path, (1, STRIP_IN_H, STRIP_IN_W, 3))

    @property
    def is_loaded(self) -> bool:
        return self._ort_session is not None or self._model is not None

    @property
    def is_strip_loaded(self) -> bool:
        return self._strip_ort is not None or self._strip_model is not None

    def predict_maps(self, img_bgr: np.ndarray) -> np.ndarray:
        """Stage 1: return (96, 160, 4) float32 maps [card, pan_band, centers, digit_fg]."""
        if not self.is_loaded:
            raise RuntimeError("Deep learning card detector model is not loaded.")
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if min(rgb.shape[:2]) >= IN_H else cv2.INTER_CUBIC
        resized = cv2.resize(rgb, (IN_W, IN_H), interpolation=interp).astype(np.float32)
        if self._ort_session is not None and self._ort_input_name is not None:
            out = self._ort_session.run(None, {self._ort_input_name: resized[None, ...]})[0][0]
            return np.asarray(out, dtype=np.float32)
        out = self._model(resized[None, ...], training=False).numpy()[0]
        return out.astype(np.float32)

    def predict_strip_maps(self, strip_bgr: np.ndarray) -> np.ndarray:
        """Stage 2: return (32, 256, 2) float32 maps [digit_center_hm, digit_fg_mask]."""
        if not self.is_strip_loaded:
            raise RuntimeError("Stage-2 PAN strip detector model is not loaded.")
        rgb = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if strip_bgr.shape[1] >= STRIP_IN_W else cv2.INTER_CUBIC
        resized = cv2.resize(rgb, (STRIP_IN_W, STRIP_IN_H), interpolation=interp).astype(np.float32)
        if self._strip_ort is not None and self._strip_in_name is not None:
            out = self._strip_ort.run(None, {self._strip_in_name: resized[None, ...]})[0][0]
            return np.asarray(out, dtype=np.float32)
        out = self._strip_model(resized[None, ...], training=False).numpy()[0]
        return out.astype(np.float32)

    def rectify_card(
        self,
        img_bgr: np.ndarray,
        target_w: int = 640,
        target_h: int = 404,
    ) -> Tuple[np.ndarray | None, bool, np.ndarray | None]:
        """
        Stage 1 card rectification: never clips outer edges or PAN digits even on light/white studio cards.

        Returns:
            (rectified_bgr, has_card_signal, reusable_maps_or_none)
        """
        h, w = img_bgr.shape[:2]
        maps = self.predict_maps(img_bgr)
        card_prob = maps[:, :, 0]
        pan_prob = maps[:, :, 1]

        # Lower threshold (0.30) + union with dilated PAN band prevents clipping light/cream card edges!
        pan_safe = cv2.dilate((pan_prob >= 0.25).astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
        card_bin = np.maximum((card_prob >= 0.30).astype(np.uint8) * 255, pan_safe)
        card_area_ratio = float((card_bin > 0).mean())
        pan_peak = float(pan_prob.max())

        # Clearly blank / non-card scene
        if card_area_ratio < 0.08 and pan_peak < 0.35:
            return None, False, None

        ys_c, xs_c = np.where(card_bin > 0)
        span_x = float(xs_c.max() - xs_c.min() + 1) / float(OUT_W) if xs_c.size else 0.0
        span_y = float(ys_c.max() - ys_c.min() + 1) / float(OUT_H) if ys_c.size else 0.0
        img_ar = float(w) / max(float(h), 1.0)

        # Already near-full-frame card (true ID-1 ~1.586 aspect ratio; do not skip desk photos like 4:3 / 5:4!)
        if (card_area_ratio >= 0.80) or (span_x >= 0.90 and span_y >= 0.86 and 1.38 <= img_ar <= 1.88):
            scale_h = target_h if 1.22 <= img_ar <= 1.95 else max(120, int(round(h * (target_w / max(w, 1.0)))))
            interp = cv2.INTER_AREA if w >= target_w else cv2.INTER_CUBIC
            return cv2.resize(img_bgr, (target_w, scale_h), interpolation=interp), True, maps

        # Card sitting on a desk/studio background -> fit safe quad from cleaned union mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        card_clean = cv2.morphologyEx(card_bin, cv2.MORPH_CLOSE, kernel, iterations=2)
        card_clean = cv2.morphologyEx(card_clean, cv2.MORPH_OPEN, kernel, iterations=1)
        cnts, _ = cv2.findContours(card_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(cnt) >= 0.08 * (OUT_H * OUT_W):
                rect = cv2.minAreaRect(cnt)
                box_pts = cv2.boxPoints(rect).astype(np.float32)
                # Normalize minAreaRect angle to [-45, 45]
                rw, rh = rect[1]
                r_ang = rect[2]
                if rw < rh:
                    r_ang = r_ang - 90.0 if r_ang > 0 else r_ang + 90.0

                quad_out = None
                # Only use 4-point convex approxPolyDP when perspective skew / tilt is non-trivial
                if abs(r_ang) > 3.5:
                    peri = cv2.arcLength(cnt, True)
                    for eps in (0.025, 0.035, 0.05, 0.07):
                        approx = cv2.approxPolyDP(cnt, eps * peri, True)
                        if len(approx) == 4 and cv2.isContourConvex(approx):
                            quad_out = approx.reshape(4, 2).astype(np.float32)
                            break
                if quad_out is None:
                    # Check if approxPolyDP gives a well-formed skewed trapezoid (reject broken/chipped masks)
                    bx_t, by_t, bw_t, bh_t = cv2.boundingRect(cnt)
                    extent = cv2.contourArea(cnt) / max(float(bw_t * bh_t), 1.0)
                    peri = cv2.arcLength(cnt, True)
                    approx = cv2.approxPolyDP(cnt, 0.035 * peri, True)
                    if extent >= 0.72 and len(approx) == 4 and cv2.isContourConvex(approx):
                        ap = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
                        w_top = float(np.linalg.norm(ap[1] - ap[0]))
                        w_bot = float(np.linalg.norm(ap[2] - ap[3]))
                        h_left = float(np.linalg.norm(ap[3] - ap[0]))
                        h_right = float(np.linalg.norm(ap[2] - ap[1]))
                        w_ratio = min(w_top, w_bot) / max(w_top, w_bot, 1.0)
                        h_ratio = min(h_left, h_right) / max(h_left, h_right, 1.0)
                        if w_ratio >= 0.74 and h_ratio >= 0.74 and (1.0 - w_ratio) > 0.07:
                            quad_out = ap
                if quad_out is None:
                    # Axis-aligned / flat card: use clean bounding rect (never clips corners!)
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    quad_out = np.array(
                        [[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]],
                        dtype=np.float32,
                    )

                sx = float(w) / float(OUT_W)
                sy = float(h) / float(OUT_H)
                quad_orig = _order_quad_points(
                    np.stack([quad_out[:, 0] * sx, quad_out[:, 1] * sy], axis=1).astype(np.float32)
                )
                # Expand outward (+6.5% X, +5.5% Y from centroid) so light-cream card borders never clip PAN!
                center = quad_orig.mean(axis=0, keepdims=True)
                delta = quad_orig - center
                delta[:, 0] *= 1.065
                delta[:, 1] *= 1.055
                quad_orig = center + delta
                quad_orig[:, 0] = np.clip(quad_orig[:, 0], 0.0, float(w - 1))
                quad_orig[:, 1] = np.clip(quad_orig[:, 1], 0.0, float(h - 1))

                w_avg = 0.5 * (np.linalg.norm(quad_orig[1] - quad_orig[0]) + np.linalg.norm(quad_orig[2] - quad_orig[3]))
                h_avg = 0.5 * (np.linalg.norm(quad_orig[3] - quad_orig[0]) + np.linalg.norm(quad_orig[2] - quad_orig[1]))
                if h_avg >= 24.0 and 1.15 <= (w_avg / h_avg) <= 2.20:
                    dst = np.array(
                        [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
                        dtype=np.float32,
                    )
                    M = cv2.getPerspectiveTransform(quad_orig.astype(np.float32), dst)
                    return cv2.warpPerspective(img_bgr, M, (target_w, target_h), flags=cv2.INTER_CUBIC), True, None

        interp = cv2.INTER_AREA if w >= target_w else cv2.INTER_CUBIC
        out_h = max(120, int(round(h * (target_w / max(w, 1.0)))))
        return cv2.resize(img_bgr, (target_w, out_h), interpolation=interp), True, maps

    def _dominant_pan_mask(self, pan_prob: np.ndarray, thr: float = 0.35) -> np.ndarray | None:
        """Isolate the dominant horizontal PAN row (merging same-row segments split by graphics, ignoring headers)."""
        pan_bin = (pan_prob >= thr).astype(np.uint8)
        n_cc, cc_labels, cc_stats, cc_cent = cv2.connectedComponentsWithStats(pan_bin)
        if n_cc <= 1:
            return None

        def _cc_score(k: int) -> float:
            area = float(cc_stats[k, cv2.CC_STAT_AREA])
            cw = float(cc_stats[k, cv2.CC_STAT_WIDTH])
            ch = float(cc_stats[k, cv2.CC_STAT_HEIGHT])
            yc = float(cc_cent[k, 1]) / float(OUT_H)
            # Strongly prefer wide horizontal PAN bands in central/lower card region over top headers
            y_prior = 1.35 if 0.32 <= yc <= 0.86 else 0.55
            ar_bonus = 1.25 if (cw / max(ch, 1.0)) >= 2.2 else 0.75
            return area * (1.0 + 0.035 * cw) * y_prior * ar_bonus

        best_cc = max(range(1, n_cc), key=_cc_score)
        best_yc = float(cc_cent[best_cc, 1])
        best_h = float(cc_stats[best_cc, cv2.CC_STAT_HEIGHT])
        dom_mask = cc_labels == best_cc
        # Merge co-linear horizontal segments split by bright graphics/logos across the PAN row
        y_tol = max(6.0, best_h * 0.75)
        for k in range(1, n_cc):
            if k == best_cc:
                continue
            if cc_stats[k, cv2.CC_STAT_AREA] >= 12 and abs(float(cc_cent[k, 1]) - best_yc) <= y_tol:
                dom_mask |= cc_labels == k
        return dom_mask

    def _estimate_pan_angle(self, pan_prob: np.ndarray) -> float:
        dom = self._dominant_pan_mask(pan_prob, thr=0.40)
        if dom is None:
            return 0.0
        ys, xs = np.where(dom)
        if len(xs) < 30 or float(xs.max() - xs.min()) < OUT_W * 0.32:
            return 0.0
        weights = pan_prob[ys, xs]
        slope, intercept = np.polyfit(xs.astype(np.float32), ys.astype(np.float32), 1, w=weights)
        # Reject non-linear/blob noise (e.g. merged header+PAN) so flat cards are NEVER spuriously rotated
        resid = float(np.sqrt(np.average((ys.astype(np.float32) - (slope * xs.astype(np.float32) + intercept)) ** 2, weights=weights)))
        if resid > 2.4:
            return 0.0
        real_slope = slope * (404.0 / float(OUT_H)) / (640.0 / float(OUT_W))
        return float(np.degrees(np.arctan(real_slope)))

    def _decode_stage2_strip(
        self,
        card_bgr: np.ndarray,
        pan_prob: np.ndarray,
    ) -> Tuple[List[Tuple[int, int, int, int]], Tuple[int, int, int, int] | None]:
        """Stage 2: High-res 64x512 -> 32x256 per-digit decoding across full card width."""
        ch, cw = card_bgr.shape[:2]
        dom_mask = self._dominant_pan_mask(pan_prob, thr=0.35)
        if dom_mask is None:
            ys_p, xs_p = np.where(pan_prob >= 0.25)
            if ys_p.size < 10:
                return [], None
            dom_mask = pan_prob >= 0.25
        else:
            ys_p, xs_p = np.where(dom_mask)

        sy_map = float(ch) / float(OUT_H)
        weights = pan_prob[dom_mask]
        yc_card = float(np.average(ys_p.astype(np.float32), weights=weights) * sy_map)
        # Robust vertical span (5th..95th percentile) resists noisy tail pixels
        pan_h_card = float((np.percentile(ys_p, 95) - np.percentile(ys_p, 5) + 2.0) * sy_map)
        strip_h = int(np.clip(pan_h_card * 2.20, 62, 96))

        sy0 = max(0, int(round(yc_card - strip_h * 0.5)))
        sy1 = min(ch, sy0 + strip_h)
        sy0 = max(0, sy1 - strip_h)
        # Span full card width so edge digits near card borders are never clipped
        sx0, sx1 = 0, cw

        strip_bgr = card_bgr[sy0:sy1, sx0:sx1]
        if strip_bgr.size == 0:
            return [], None

        s_maps = self.predict_strip_maps(strip_bgr)
        hm = s_maps[:, :, 0]
        fg = s_maps[:, :, 1]
        if float(hm.max()) < 0.25:
            return [], None

        # Stage-1 horizontal support mask mapped onto 32x256 strip:
        # inside Stage-1 pan_prob accept normal peaks (>=0.32); outside (e.g. rescuing edge digits
        # over artwork like CCB dragon) require strong Stage-2 peak confidence (>=0.48) so stray circles fail.
        pan_strip_s1 = cv2.resize(
            pan_prob[
                max(0, int(round(sy0 / sy_map))) : min(OUT_H, int(round(sy1 / sy_map)) + 1),
                max(0, int(round(sx0 / (float(cw) / float(OUT_W))))) : min(OUT_W, int(round(sx1 / (float(cw) / float(OUT_W)))) + 1),
            ],
            (STRIP_OUT_W, STRIP_OUT_H),
            interpolation=cv2.INTER_LINEAR,
        )
        s1_in = cv2.dilate((pan_strip_s1 >= 0.12).astype(np.float32), np.ones((5, 3), np.float32)) > 0
        fg_blur = cv2.blur(fg, (3, 3))

        # Local 3x3 peak NMS on 32x256 high-res heatmap (~12 px/digit spacing!)
        # Require foreground stroke support (fg_blur >= 0.45) so stray background/circle arcs fail.
        dil = cv2.dilate(hm, np.ones((3, 3), np.float32))
        seed_mask = (hm == dil) & (fg_blur >= 0.45) & ((s1_in & (hm >= 0.32)) | ((~s1_in) & (hm >= 0.48)))
        py_idx, px_idx = np.where(seed_mask)
        seed_raw = sorted(
            [(float(x), float(y), float(hm[y, x])) for y, x in zip(py_idx, px_idx)],
            key=lambda t: -t[2],
        )

        def _refine(x: float, y: float) -> Tuple[float, float]:
            ix, iy = int(round(x)), int(round(y))
            if 1 <= ix < STRIP_OUT_W - 1 and 1 <= iy < STRIP_OUT_H - 1:
                patch = hm[iy - 1 : iy + 2, ix - 1 : ix + 2]
                dx_d = patch[1, 0] - 2.0 * patch[1, 1] + patch[1, 2]
                dy_d = patch[0, 1] - 2.0 * patch[1, 1] + patch[2, 1]
                if abs(dx_d) > 1e-5:
                    x += float(np.clip(0.5 * (patch[1, 0] - patch[1, 2]) / dx_d, -0.5, 0.5))
                if abs(dy_d) > 1e-5:
                    y += float(np.clip(0.5 * (patch[0, 1] - patch[2, 1]) / dy_d, -0.5, 0.5))
            return x, y

        peaks: List[Tuple[float, float, float]] = []
        for x, y, sc in seed_raw:
            rx, ry = _refine(x, y)
            if all(math.hypot(rx - kx, ry - ky) >= 4.2 for kx, ky, _ in peaks):
                peaks.append((rx, ry, sc))

        if len(peaks) < 4:
            return [], None

        # Fit exact horizontal PAN centerline inside 32x256 strip (rejects chip / mini-PAN / expiry!)
        med_y = float(np.median([p[1] for p in peaks]))
        inliers = [p for p in peaks if abs(p[1] - med_y) <= 5.5]
        slope, intercept = 0.0, med_y
        if len(inliers) >= 4:
            xs_in = np.array([p[0] for p in inliers], dtype=np.float32)
            ys_in = np.array([p[1] for p in inliers], dtype=np.float32)
            slope, intercept = np.polyfit(xs_in, ys_in, 1)
            peaks = [p for p in peaks if abs(p[1] - (slope * p[0] + intercept)) <= 3.8]

        # Hysteresis recovery strictly along confirmed +-2.2px PAN centerline inside Stage-1 support
        ly_i, lx_i = np.where((hm == dil) & s1_in & (hm >= 0.20) & (hm < 0.32) & (fg_blur >= 0.45))
        weak = sorted(
            [(float(x), float(y), float(hm[y, x])) for y, x in zip(ly_i, lx_i)],
            key=lambda t: -t[2],
        )
        for wx, wy, wsc in weak:
            rx, ry = _refine(wx, wy)
            if abs(ry - (slope * rx + intercept)) <= 2.2 and all(math.hypot(rx - kx, ry - ky) >= 4.6 for kx, ky, _ in peaks):
                peaks.append((rx, ry, wsc))

        peaks.sort(key=lambda p: p[0])

        # Pitch-consistency duplicate suppression & horizontal chain continuity (drops distant logos/circles!)
        if len(peaks) >= 6:
            dxs = [peaks[i + 1][0] - peaks[i][0] for i in range(len(peaks) - 1)]
            typ_pitch = float(np.percentile(dxs, 35))
            min_sep = max(4.2, typ_pitch * 0.65)
            filtered: List[Tuple[float, float, float]] = []
            for p in peaks:
                if filtered and (p[0] - filtered[-1][0]) < min_sep:
                    if p[2] > filtered[-1][2]:
                        filtered[-1] = p
                else:
                    filtered.append(p)
            peaks = filtered

            # Split on huge empty gaps (>4.0 * pitch) and keep the longest contiguous PAN chain
            if len(peaks) >= 6:
                dxs2 = [peaks[i + 1][0] - peaks[i][0] for i in range(len(peaks) - 1)]
                typ_p2 = float(np.percentile(dxs2, 35))
                max_gap = max(28.0, typ_p2 * 4.0)
                chains: List[List[Tuple[float, float, float]]] = [[peaks[0]]]
                for p in peaks[1:]:
                    if (p[0] - chains[-1][-1][0]) > max_gap:
                        chains.append([p])
                    else:
                        chains[-1].append(p)
                peaks = max(chains, key=lambda c: (len(c), sum(x[2] for x in c)))

        if len(peaks) > 20:
            top20 = sorted(peaks, key=lambda p: -p[2])[:20]
            peaks = sorted(top20, key=lambda p: p[0])

        # Tight Voronoi per-digit bounding box extraction from high-res 32x256 fg mask
        fg_bin = fg >= 0.35
        dxs = [peaks[i + 1][0] - peaks[i][0] for i in range(len(peaks) - 1)]
        typ_pitch = float(np.percentile(dxs, 35)) if dxs else 11.0
        half_w_def = float(np.clip(typ_pitch * 0.43, 3.2, 8.8))

        # ISO/IEC 7811 monospace pitch regularization for glare-eroded group-edge digits:
        # When an edge digit has a wide open group gap on one side (>1.45*pitch) but drifted
        # inward toward its immediate neighbor (<0.86*pitch), gently pull its center back onto
        # the uniform intra-group pitch grid (<=0.25*pitch) so glare-faded top/left tips aren't clipped.
        if len(peaks) >= 8 and typ_pitch >= 5.5:
            reg_peaks: List[Tuple[float, float, float]] = list(peaks)
            for idx in range(len(peaks)):
                px, py, sc = peaks[idx]
                dl = (px - peaks[idx - 1][0]) if idx > 0 else 999.0
                dr = (peaks[idx + 1][0] - px) if idx < len(peaks) - 1 else 999.0
                if dl > typ_pitch * 1.45 and dr < typ_pitch * 0.86:
                    shift = min(typ_pitch * 0.24, typ_pitch - dr)
                    reg_peaks[idx] = (max(0.0, px - shift), py, sc)
                elif dr > typ_pitch * 1.45 and dl < typ_pitch * 0.86:
                    shift = min(typ_pitch * 0.24, typ_pitch - dl)
                    reg_peaks[idx] = (min(float(STRIP_OUT_W - 1), px + shift), py, sc)
            peaks = reg_peaks

        scale_x = float(sx1 - sx0) / float(STRIP_OUT_W)
        scale_y = float(sy1 - sy0) / float(STRIP_OUT_H)

        # Estimate canonical pixel height in card_bgr space, constrained to realistic digit aspect ratio (1.15..1.80)
        typ_w_card = half_w_def * 2.0 * scale_x
        peak_hs_card: List[float] = []
        for px, py, _ in peaks:
            c0 = max(0, int(math.floor(px - 2.0)))
            c1 = min(STRIP_OUT_W, int(math.ceil(px + 3.0)))
            r0 = max(0, int(math.floor(py - 9.0)))
            r1 = min(STRIP_OUT_H, int(math.ceil(py + 10.0)))
            ys_s = np.where(fg_bin[r0:r1, c0:c1].any(axis=1))[0]
            if ys_s.size >= 3:
                peak_hs_card.append(float(ys_s.max() - ys_s.min() + 1) * scale_y)
        raw_h_card = float(np.median(peak_hs_card)) if peak_hs_card else typ_w_card * 1.42
        canon_h_card = float(np.clip(raw_h_card, typ_w_card * 1.15, typ_w_card * 1.78))
        half_h_out = float(np.clip((canon_h_card / max(scale_y, 1e-5)) * 0.52, 3.5, 11.0))

        raw_rects: List[Tuple[float, float, float, float, float]] = []
        for idx, (px, py, _) in enumerate(peaks):
            left_lim = 0.5 * (peaks[idx - 1][0] + px) if idx > 0 else max(0.0, px - half_w_def * 1.4)
            right_lim = 0.5 * (px + peaks[idx + 1][0]) if idx < len(peaks) - 1 else min(float(STRIP_OUT_W), px + half_w_def * 1.4)

            lx0 = max(0, int(math.floor(max(left_lim, px - half_w_def * 1.20))))
            lx1 = min(STRIP_OUT_W, int(math.ceil(min(right_lim, px + half_w_def * 1.20))))
            ly0 = max(0, int(math.floor(py - half_h_out * 1.15)))
            ly1 = min(STRIP_OUT_H, int(math.ceil(py + half_h_out * 1.15)))

            ys_f, xs_f = np.where(fg_bin[ly0:ly1, lx0:lx1])
            if xs_f.size >= 5 and ys_f.size >= 5:
                ox0 = float(lx0 + xs_f.min())
                ox1 = float(lx0 + xs_f.max() + 1)
                oy0 = float(ly0 + ys_f.min())
                oy1 = float(ly0 + ys_f.max() + 1)
                # Prevent glare-eroded digits from shrinking below fixed-pitch width while
                # keeping box centered on the (pitch-regularized) peak & inside Voronoi limits!
                min_w = half_w_def * 1.55
                if ox1 - ox0 < min_w:
                    mid_x = 0.5 * (px + 0.5 * (ox0 + ox1))
                    ox0, ox1 = max(left_lim, mid_x - 0.5 * min_w), min(right_lim, mid_x + 0.5 * min_w)
                # Enforce realistic vertical bounds around peak center (prevents tall squished crops!)
                h_cur = (oy1 - oy0) * scale_y
                if h_cur < canon_h_card * 0.78 or h_cur > canon_h_card * 1.22:
                    oy0, oy1 = py - half_h_out, py + half_h_out
            else:
                ox0 = max(left_lim, px - half_w_def)
                ox1 = min(right_lim, px + half_w_def)
                oy0 = py - half_h_out
                oy1 = py + half_h_out
            y_line = float(slope * px + intercept)
            raw_rects.append((ox0, ox1, oy0, oy1, y_line))

        # Collinear ISO/IEC 7811 PAN-row alignment: all digits on a bank card share a uniform cap height
        # along the fitted centerline y_line(x), preventing glare-faded top/bottom strokes (e.g. '7')
        # from being locally clipped while preserving gentle residual card tilt without height bloat.
        if len(raw_rects) >= 6:
            dy_tops = [r[2] - r[4] for r in raw_rects]
            dy_bots = [r[3] - r[4] for r in raw_rects]
            row_dy_top = float(np.percentile(dy_tops, 30))
            row_dy_bot = float(np.percentile(dy_bots, 70))
            row_h_card = (row_dy_bot - row_dy_top) * scale_y
            if row_h_card > canon_h_card * 1.12:
                mid_dy = 0.5 * (row_dy_top + row_dy_bot)
                half_c = (canon_h_card / max(scale_y, 1e-5)) * 0.52
                row_dy_top, row_dy_bot = mid_dy - half_c, mid_dy + half_c
            aligned_rects = [(ox0, ox1, y_line + row_dy_top, y_line + row_dy_bot) for ox0, ox1, _, _, y_line in raw_rects]
        else:
            aligned_rects = [(ox0, ox1, oy0, oy1) for ox0, ox1, oy0, oy1, _ in raw_rects]

        boxes: List[Tuple[int, int, int, int]] = []
        for ox0, ox1, oy0, oy1 in aligned_rects:
            bx0 = max(0, int(round(sx0 + ox0 * scale_x)))
            by0 = max(0, int(round(sy0 + oy0 * scale_y)))
            bx1 = min(cw, int(round(sx0 + ox1 * scale_x)))
            by1 = min(ch, int(round(sy0 + oy1 * scale_y)))
            if bx1 - bx0 >= 6 and by1 - by0 >= 12:
                boxes.append((bx0, by0, bx1 - bx0, by1 - by0))

        # Conditional pixel-level vertical tightening ONLY when DL fg height bled into secondary text
        # (raw_h_card > 1.68 * typ_w_card), preserving each digit's sloped centerline offset.
        if len(boxes) >= 8 and raw_h_card > typ_w_card * 1.68:
            gray_card = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
            gx = np.abs(cv2.Sobel(gray_card, cv2.CV_32F, 1, 0, ksize=3))
            gy = np.abs(cv2.Sobel(gray_card, cv2.CV_32F, 0, 1, ksize=3))
            grad = gx + gy
            med_bh = int(round(float(np.median([b[3] for b in boxes]))))
            pad_search = 4
            prof_len = med_bh + 2 * pad_search
            if prof_len >= 16:
                profile = np.zeros(prof_len, dtype=np.float32)
                cnt_prof = 0
                for bx, by, bw_, bh_ in boxes:
                    r0 = by - pad_search
                    r1 = r0 + prof_len
                    if r0 >= 0 and r1 <= ch:
                        profile += grad[r0:r1, bx : bx + bw_].mean(axis=1)
                        cnt_prof += 1
                if cnt_prof >= 6:
                    profile /= float(cnt_prof)
                    p_med = float(np.median(profile))
                    p_max = float(profile.max())
                    thr = p_med + 0.25 * (p_max - p_med)
                    active = np.where(profile >= thr)[0]
                    if active.size >= 14:
                        d_top = int(active.min()) - pad_search - 2
                        d_bot = int(active.max()) - pad_search + 3
                        tight_h = d_bot - d_top
                        if typ_w_card * 1.05 <= tight_h <= typ_w_card * 1.90:
                            new_boxes: List[Tuple[int, int, int, int]] = []
                            for bx, by, bw_, _ in boxes:
                                ny0 = max(0, min(ch - tight_h, by + d_top))
                                new_boxes.append((bx, ny0, bw_, tight_h))
                            boxes = new_boxes

        pan_bbox = None
        if boxes:
            px0 = min(b[0] for b in boxes)
            py0 = min(b[1] for b in boxes)
            px1 = max(b[0] + b[2] for b in boxes)
            py1 = max(b[1] + b[3] for b in boxes)
            pan_bbox = (px0, py0, px1 - px0, py1 - py0)
        return boxes, pan_bbox

    def _decode_stage1_fallback(
        self,
        card_bgr: np.ndarray,
        maps: np.ndarray,
    ) -> Tuple[List[Tuple[int, int, int, int]], Tuple[int, int, int, int] | None]:
        """Fallback direct 96x160 peak decoder when Stage-2 strip detector is not present."""
        ch, cw = card_bgr.shape[:2]
        sx = float(cw) / float(OUT_W)
        sy = float(ch) / float(OUT_H)

        pan_prob = maps[:, :, 1]
        ctr_hm = maps[:, :, 2]
        fg_prob = maps[:, :, 3]
        if float(pan_prob.max()) < 0.30 or float(ctr_hm.max()) < 0.25:
            return [], None

        pan_gate = cv2.dilate((pan_prob >= 0.22).astype(np.float32), np.ones((5, 5), np.float32))
        gated_hm = ctr_hm * pan_gate
        dil = cv2.dilate(gated_hm, np.ones((3, 3), np.float32))
        py_idx, px_idx = np.where((gated_hm == dil) & (gated_hm >= 0.28))
        raw_peaks = sorted(
            [(float(x), float(y), float(gated_hm[y, x])) for y, x in zip(py_idx, px_idx)],
            key=lambda t: -t[2],
        )

        peaks: List[Tuple[float, float, float]] = []
        for x, y, sc in raw_peaks:
            if all(math.hypot(x - kx, y - ky) >= 3.0 for kx, ky, _ in peaks):
                peaks.append((x, y, sc))
        if len(peaks) < 4:
            return [], None

        med_y = float(np.median([p[1] for p in peaks]))
        inliers = [p for p in peaks if abs(p[1] - med_y) <= 7.5]
        slope, intercept = 0.0, med_y
        if len(inliers) >= 4:
            xs_in = np.array([p[0] for p in inliers], dtype=np.float32)
            ys_in = np.array([p[1] for p in inliers], dtype=np.float32)
            slope, intercept = np.polyfit(xs_in, ys_in, 1)
            peaks = [p for p in peaks if abs(p[1] - (slope * p[0] + intercept)) <= 5.0]
        peaks.sort(key=lambda p: p[0])

        fg_bin = (fg_prob >= 0.35) & (pan_gate > 0)
        diffs = [peaks[i + 1][0] - peaks[i][0] for i in range(len(peaks) - 1)]
        typ_pitch = float(np.percentile(diffs, 35)) if diffs else 6.5
        half_w = float(np.clip(typ_pitch * 0.43, 2.0, 5.2))
        half_h = float(np.clip(typ_pitch * 0.60, 2.8, 7.5))

        boxes: List[Tuple[int, int, int, int]] = []
        for idx, (px, py, _) in enumerate(peaks[:20]):
            left_lim = 0.5 * (peaks[idx - 1][0] + px) if idx > 0 else max(0.0, px - half_w * 1.4)
            right_lim = 0.5 * (px + peaks[idx + 1][0]) if idx < len(peaks) - 1 else min(float(OUT_W), px + half_w * 1.4)
            ox0, ox1 = max(left_lim, px - half_w), min(right_lim, px + half_w)
            oy0, oy1 = py - half_h, py + half_h
            bx0, by0 = max(0, int(round(ox0 * sx))), max(0, int(round(oy0 * sy)))
            bx1, by1 = min(cw, int(round(ox1 * sx))), min(ch, int(round(oy1 * sy)))
            if bx1 - bx0 >= 6 and by1 - by0 >= 12:
                boxes.append((bx0, by0, bx1 - bx0, by1 - by0))

        pan_bbox = None
        if boxes:
            px0, py0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            px1, py1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
            pan_bbox = (px0, py0, px1 - px0, py1 - py0)
        return boxes, pan_bbox

    def _decode_from_card_and_maps(
        self,
        card_bgr: np.ndarray,
        maps: np.ndarray,
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], Tuple[int, int, int, int] | None]:
        pan_prob = maps[:, :, 1]

        # Deskew mildly tilted cards (1.5..12 deg) ONLY when dominant PAN row is genuinely tilted
        # and rotation measurably straightens the PAN row!
        angle_deg = self._estimate_pan_angle(pan_prob)
        if 1.5 <= abs(angle_deg) <= 12.0:
            ch, cw = card_bgr.shape[:2]
            M_rot = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle_deg, 1.0)
            rotated = cv2.warpAffine(card_bgr, M_rot, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            maps_rot = self.predict_maps(rotated)
            new_angle = self._estimate_pan_angle(maps_rot[:, :, 1])
            if float(maps_rot[:, :, 1].max()) >= 0.35 and (abs(new_angle) <= 2.5 or abs(new_angle) < abs(angle_deg) * 0.85):
                card_bgr = rotated
                maps = maps_rot
                pan_prob = maps[:, :, 1]

        if float(pan_prob.max()) < 0.24:
            return card_bgr, [], None

        # Prefer Stage-2 high-resolution PanStripDigitNet (64x512 -> 32x256) when loaded!
        if self.is_strip_loaded:
            boxes, pan_bbox = self._decode_stage2_strip(card_bgr, pan_prob)
            if len(boxes) >= 8:
                return card_bgr, boxes, pan_bbox

        boxes, pan_bbox = self._decode_stage1_fallback(card_bgr, maps)
        return card_bgr, boxes, pan_bbox

    def _detect_single_orientation(
        self,
        img_bgr: np.ndarray,
        target_w: int = 640,
        target_h: int = 404,
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], Tuple[int, int, int, int] | None]:
        """Single-orientation coarse-to-fine DL card rectification + verified deskew + Stage-2 strip."""
        card_bgr, has_card, reused_maps = self.rectify_card(img_bgr, target_w=target_w, target_h=target_h)
        if not has_card or card_bgr is None:
            fallback = cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
            return fallback, [], None

        maps = reused_maps if reused_maps is not None else self.predict_maps(card_bgr)
        best_card, best_boxes, best_pan = self._decode_from_card_and_maps(card_bgr, maps)

        # Safeguard: if perspective warp on a cluttered desk/hologram degraded the PAN (<12 digits),
        # compare against decoding directly on the unwarped resized scene!
        if reused_maps is None and len(best_boxes) < 12:
            h, w = img_bgr.shape[:2]
            out_h = max(120, int(round(h * (target_w / max(w, 1.0)))))
            interp = cv2.INTER_AREA if w >= target_w else cv2.INTER_CUBIC
            unwarped = cv2.resize(img_bgr, (target_w, out_h), interpolation=interp)
            maps_u = self.predict_maps(unwarped)
            u_card, u_boxes, u_pan = self._decode_from_card_and_maps(unwarped, maps_u)
            if len(u_boxes) > len(best_boxes):
                return u_card, u_boxes, u_pan

        return best_card, best_boxes, best_pan

    def _pad_portrait_aspect(self, img_bgr: np.ndarray) -> np.ndarray:
        """Letterbox tall portrait cards to 1.586:1 so Stage-1 never squashes horizontal digits by 2.6x."""
        h, w = img_bgr.shape[:2]
        target_w = int(round(h * 1.586))
        if target_w <= w:
            return img_bgr
        pad_l = (target_w - w) // 2
        pad_r = target_w - w - pad_l
        border_col = [int(v) for v in np.median(img_bgr[:, [0, w - 1], :].reshape(-1, 3), axis=0)]
        return cv2.copyMakeBorder(img_bgr, 0, 0, pad_l, pad_r, cv2.BORDER_CONSTANT, value=border_col)

    def detect_digits(
        self,
        img_bgr: np.ndarray,
        target_w: int = 640,
        target_h: int = 404,
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], Tuple[int, int, int, int] | None]:
        """Full coarse-to-fine DL detection with automatic portrait-aspect & +-90deg orientation recovery."""
        h, w = img_bgr.shape[:2]
        is_portrait = h > w * 1.15
        primary_img = self._pad_portrait_aspect(img_bgr) if is_portrait else img_bgr
        best_card, best_boxes, best_pan = self._detect_single_orientation(primary_img, target_w=target_w, target_h=target_h)

        # If already a healthy PAN (12..19 digits), return immediately with zero extra latency
        if 12 <= len(best_boxes) <= 19:
            return best_card, best_boxes, best_pan

        # Automatic +-90 deg orientation recovery for sideways phone shots (e.g. rotated handheld cards)
        candidates = [
            (best_card, best_boxes, best_pan),
            self._detect_single_orientation(cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE), target_w=target_w, target_h=target_h),
            self._detect_single_orientation(cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE), target_w=target_w, target_h=target_h),
        ]
        if is_portrait:
            candidates.append(self._detect_single_orientation(img_bgr, target_w=target_w, target_h=target_h))

        def _cand_score(item: Tuple[np.ndarray, List[Tuple[int, int, int, int]], Tuple[int, int, int, int] | None]) -> Tuple[int, int]:
            n = len(item[1])
            in_valid = 1 if 12 <= n <= 19 else 0
            return (in_valid, n)

        return max(candidates, key=_cand_score)
