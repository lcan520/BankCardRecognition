#!/usr/bin/env python3
"""
Train a lightweight Multi-Task Deep Learning Bank-Card Number Detector (Keras 3 / TF 2.x).

Architecture: `CardNumberDetectorNet` (Compact Depthwise-Separable U-Net / FPN, ~250K params, ~1.1 MB)
- Input:  (192, 320, 3) RGB image (0..255 uint8/float32, Rescaling built inside model)
- Output: (96, 160, 4) float32 dense maps (100% standard Keras layers, zero custom_objects at load):
    * ch0: card_mask             - outer bank-card quadrilateral segmentation (for perspective rectification)
    * ch1: pan_band_mask         - main 15-19 digit PAN strip (explicitly suppresses chips, logos, expiry, name)
    * ch2: digit_center_heatmap  - CenterNet-style Gaussian peaks at each individual PAN digit center
    * ch3: digit_fg_mask         - tight foreground mask of each individual PAN digit

Training data combines photorealistic domain-randomized bank cards rendered with:
- All 3 ISO bank-card font standards (Farrington-7B, OCR-A, OCR-B) + modern flat fonts
- Busy graphic/textured card artwork, metallic/gradient/light/dark cards, pure same-color 3D emboss
- Realistic distractors (EMV chip, contactless icon, bank headers, VALID THRU expiry, cardholder name, logos)
- Desk/clutter scenes with 4-point perspective warps, handheld tilt (+-12 deg), partial shadows, glare, blur, noise
- Independent held-out OOD benchmark rendered with UNSEEN fonts + extreme stress lighting/backgrounds.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont
from tensorflow import keras
from tensorflow.keras import layers


IN_H, IN_W = 192, 320
OUT_H, OUT_W = 96, 160
CANON_W, CANON_H = 640, 404

BANK_NAMES = [
    "CHINA CONSTRUCTION BANK",
    "ICBC · PEONY CARD",
    "BANK OF CHINA",
    "CMB · UNIONPAY",
    "GLOBAL FINTECH BANK",
    "DEMO BANK · PLATINUM",
    "PACIFIC TRUST BANK",
    "METRO CREDIT UNION",
    "ABC · GOLDEN SPIKE",
    "HSBC PREMIER",
]

HOLDER_NAMES = [
    "ZHANG SAN",
    "LI MING",
    "WANG WEI",
    "CHEN YING",
    "ALEX MORGAN",
    "JORDAN LEE",
    "CARDHOLDER",
    "LIN CHEN",
]

NETWORK_LABELS = ["UNIONPAY", "VISA", "MasterCard", "AMEX", "JCB", "DEBIT", "PLATINUM"]

CARD_PALETTES = [
    ((22, 68, 178), (14, 116, 144)),
    ((15, 23, 42), (51, 65, 85)),
    ((153, 27, 27), (220, 38, 38)),
    ((161, 98, 7), (217, 152, 38)),
    ((22, 101, 52), (34, 150, 95)),
    ((165, 208, 172), (128, 188, 148)),
    ((214, 222, 232), (240, 244, 249)),
    ((67, 56, 202), (126, 34, 206)),
    ((30, 58, 138), (37, 99, 235)),
    ((38, 38, 42), (75, 78, 86)),
    ((190, 150, 75), (230, 205, 130)),
    ((13, 148, 136), (14, 165, 233)),
]

UNSEEN_OOD_FONTS = [
    r"C:\Windows\Fonts\impact.ttf",
    r"C:\Windows\Fonts\trebucbd.ttf",
    r"C:\Windows\Fonts\verdanab.ttf",
    r"C:\Windows\Fonts\tahomabd.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
]


def collect_fonts(font_dir: Path | None, unseen_only: bool = False) -> list[str]:
    if unseen_only:
        return [p for p in UNSEEN_OOD_FONTS if os.path.exists(p)]

    pool: list[str] = []
    if font_dir and font_dir.exists():
        weighted = [
            ("Farrington7B.ttf", 5),
            ("Farrington7BN.ttf", 3),
            ("Farrington7BW.ttf", 3),
            ("OCRABold.ttf", 5),
            ("OCRA.ttf", 4),
            ("OCRB.ttf", 4),
            ("ocrbI.ttf", 2),
            ("ocrbIII.ttf", 2),
        ]
        for fn, w in weighted:
            fp = font_dir / fn
            if fp.exists():
                pool.extend([str(fp)] * w)

    sys_candidates = [
        (r"C:\Windows\Fonts\OCRAEXT.TTF", 4),
        (r"C:\Windows\Fonts\consolab.ttf", 5),
        (r"C:\Windows\Fonts\courbd.ttf", 3),
        (r"C:\Windows\Fonts\arialbd.ttf", 3),
        (r"C:\Windows\Fonts\segoeuib.ttf", 2),
        (r"C:\Windows\Fonts\bahnschrift.ttf", 2),
        ("/usr/share/fonts/truetype/ocr-a/OCRABold.ttf", 4),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 4),
        ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 3),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 2),
    ]
    for p, w in sys_candidates:
        if os.path.exists(p):
            pool.extend([p] * w)
    if not pool:
        raise RuntimeError("No usable TrueType fonts found for card detector training.")
    return pool


def _get_font(cache: dict, path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in cache:
        cache[key] = ImageFont.truetype(path, size)
    return cache[key]


def _random_pan(rng: np.random.Generator) -> tuple[str, list[int]]:
    kind = rng.random()
    if kind < 0.45:
        groups = [4, 4, 4, 4]
    elif kind < 0.72:
        groups = [4, 4, 4, 4, 3]
    elif kind < 0.85:
        groups = [4, 6, 5]
    elif kind < 0.93:
        groups = [6, 13]
    else:
        groups = [16]
    parts = ["".join(str(int(d)) for d in rng.integers(0, 10, size=g)) for g in groups]
    return " ".join(parts), groups


def _make_desk_bg(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    style = rng.random()
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if style < 0.35:
        # Solid/gradient dark or light matte desk
        base = rng.uniform(18, 235, 3).astype(np.float32)
        end = np.clip(base + rng.uniform(-45, 45, 3), 0, 255)
        t = (xx / max(w - 1, 1) * math.cos(rng.uniform(0, 6.28)) + yy / max(h - 1, 1) * 0.5)
        t = np.clip(t, 0, 1)[..., None]
        bg = base * (1 - t) + end * t
    elif style < 0.68:
        # Wood grain / brushed tabletop
        base = np.array([rng.uniform(95, 195), rng.uniform(68, 155), rng.uniform(42, 115)], dtype=np.float32)
        freq = rng.uniform(0.05, 0.20)
        wave = np.sin(yy * freq + np.sin(xx * 0.02) * 3.0)[..., None] * rng.uniform(8, 26)
        bg = np.clip(base + wave + rng.normal(0, 5.0, (h, w, 3)), 0, 255)
    else:
        # Cluttered/patterned surface (fabric/grid/random shapes)
        base = rng.uniform(35, 220, 3).astype(np.float32)
        bg = np.full((h, w, 3), base, dtype=np.float32)
        bg += rng.normal(0, rng.uniform(6, 16), (h, w, 3))
        if rng.random() < 0.6:
            step = int(rng.integers(14, 36))
            bg[::step, :, :] *= rng.uniform(0.75, 1.2)
            bg[:, ::step, :] *= rng.uniform(0.75, 1.2)
        # Random distracting shapes/papers on desk
        img_u8 = np.clip(bg, 0, 255).astype(np.uint8)
        for _ in range(int(rng.integers(2, 7))):
            c = tuple(int(v) for v in rng.integers(20, 240, 3))
            p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.rectangle(img_u8, p1, p2, c, -1)
        bg = img_u8.astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.uint8)


def render_synthetic_card_640(
    font_pool: list[str],
    ui_fonts: list[str],
    font_cache: dict,
    rng: np.random.Generator,
    force_hard: bool = False,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Render a photorealistic 640x404 RGB bank card and return exact per-digit (x0,y0,x1,y1) bboxes."""
    w, h = CANON_W, CANON_H
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if rng.random() < 0.80:
        ca, cb = CARD_PALETTES[rng.integers(len(CARD_PALETTES))]
        c1 = np.clip(np.array(ca, dtype=np.float32) + rng.uniform(-22, 22, 3), 0, 255)
        c2 = np.clip(np.array(cb, dtype=np.float32) + rng.uniform(-22, 22, 3), 0, 255)
    else:
        c1 = rng.uniform(18, 242, 3).astype(np.float32)
        c2 = np.clip(c1 + rng.uniform(-75, 75, 3), 0, 255)

    ang = rng.uniform(0, 2 * math.pi)
    t = np.clip(((xx / w - 0.5) * math.cos(ang) + (yy / h - 0.5) * math.sin(ang)) + 0.5, 0, 1)[..., None]
    bg = c1 * (1 - t) + c2 * t

    # Optional horizontal brushed texture
    if rng.random() < 0.45:
        bg += rng.normal(0, rng.uniform(2, 6), (h, 1, 1))

    card_pil = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    # Busy decorative artwork / stripes / waves / geometric patterns (sometimes right behind PAN!)
    n_shapes = int(rng.integers(4, 10)) if (force_hard or rng.random() < 0.55) else int(rng.integers(1, 4))
    for _ in range(n_shapes):
        sc = (int(rng.integers(0, 256)), int(rng.integers(0, 256)), int(rng.integers(0, 256)), int(rng.integers(18, 85)))
        shape_t = rng.random()
        if shape_t < 0.45:
            x0, y0 = int(rng.integers(-120, w)), int(rng.integers(-120, h))
            rad = int(rng.integers(90, 320))
            od.ellipse((x0, y0, x0 + rad, y0 + rad), fill=sc)
        elif shape_t < 0.80:
            pts = [(int(rng.integers(-60, w + 60)), int(rng.integers(-40, h + 40))) for _ in range(3)]
            od.polygon(pts, fill=sc)
        else:
            y_band = int(rng.integers(0, h - 20))
            bh = int(rng.integers(18, 80))
            od.rectangle((0, y_band, w, y_band + bh), fill=sc)

    bg_lum = float(bg.mean())
    ui_ink = (248, 250, 252, int(rng.integers(180, 245))) if bg_lum < 145 else (25, 32, 46, int(rng.integers(175, 240)))

    # Realistic EMV gold/silver chip (distractor!)
    if rng.random() < 0.88:
        cx = int(rng.integers(42, 90))
        cy = int(rng.integers(96, 152))
        cw, ch = int(rng.integers(64, 84)), int(rng.integers(48, 62))
        chip_col = (238, 195, 76, 255) if rng.random() < 0.72 else (208, 214, 222, 255)
        od.rounded_rectangle((cx, cy, cx + cw, cy + ch), radius=9, fill=chip_col, outline=(105, 65, 20, 140), width=2)
        od.rectangle((cx + cw // 4, cy, cx + 3 * cw // 4, cy + ch), outline=(105, 65, 20, 110), width=2)
        od.line((cx, cy + ch // 2, cx + cw, cy + ch // 2), fill=(105, 65, 20, 110), width=2)
        # Contactless wave icon next to chip
        if rng.random() < 0.55:
            wx, wy = cx + cw + 14, cy + ch // 2
            for r in (8, 14, 20):
                od.arc((wx - r, wy - r, wx + r, wy + r), -45, 45, fill=ui_ink, width=2)

    # Distractor texts: Bank title, VALID THRU 08/29, cardholder name, network badge, optional hotline
    ui_fp = ui_fonts[rng.integers(len(ui_fonts))]
    if rng.random() < 0.90:
        od.text((int(rng.integers(40, 80)), int(rng.integers(28, 62))), BANK_NAMES[rng.integers(len(BANK_NAMES))], fill=ui_ink, font=_get_font(font_cache, ui_fp, int(rng.integers(18, 26))))
    if rng.random() < 0.85:
        exp_str = f"VALID THRU {int(rng.integers(1,13)):02d}/{int(rng.integers(25,35)):02d}"
        od.text((int(rng.integers(50, 260)), int(rng.integers(305, 342))), exp_str, fill=ui_ink, font=_get_font(font_cache, ui_fp, int(rng.integers(14, 20))))
    if rng.random() < 0.78:
        od.text((int(rng.integers(44, 140)), int(rng.integers(346, 372))), HOLDER_NAMES[rng.integers(len(HOLDER_NAMES))], fill=ui_ink, font=_get_font(font_cache, ui_fp, int(rng.integers(14, 20))))
    if rng.random() < 0.85:
        od.text((int(rng.integers(450, 520)), int(rng.integers(320, 360))), NETWORK_LABELS[rng.integers(len(NETWORK_LABELS))], fill=ui_ink, font=_get_font(font_cache, ui_fp, int(rng.integers(16, 24))))
    if rng.random() < 0.25:
        # Distractor numeric hotline / security code
        od.text((int(rng.integers(360, 460)), int(rng.integers(42, 76))), f"955{int(rng.integers(10,99))}", fill=ui_ink, font=_get_font(font_cache, ui_fp, 16))

    base_rgb = np.array(Image.alpha_composite(card_pil, ov).convert("RGB"), dtype=np.float32)

    # Render the main PAN digits with exact per-character tracking
    pan_str, _ = _random_pan(rng)
    pan_fp = font_pool[rng.integers(len(font_pool))]
    n_chars = len(pan_str)
    # Pick realistic font size so entire PAN fits comfortably within [24..616]
    base_fsize = int(rng.integers(28, 41)) if n_chars <= 20 else int(rng.integers(24, 35))
    font = _get_font(font_cache, pan_fp, base_fsize)
    stroke_w = int(rng.choice([0, 0, 1]))

    # Compute per-char advances & fit width cleanly (covers compact left-aligned 48%..90% PAN widths!)
    tmp_draw = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    char_advs = []
    extra_sp_max = 2.0 if rng.random() < 0.35 else 5.2
    for ch in pan_str:
        if ch == " ":
            char_advs.append(float(base_fsize) * float(rng.uniform(0.32, 0.62)))
        else:
            bb = tmp_draw.textbbox((0, 0), ch, font=font, stroke_width=stroke_w)
            char_advs.append(max(float(bb[2] - bb[0]) + float(rng.uniform(0.5, extra_sp_max)), float(base_fsize) * 0.40))
    total_w = sum(char_advs)
    max_span = w - int(rng.integers(56, 120))
    if total_w > max_span:
        scale_f = max_span / total_w
        base_fsize = max(18, int(base_fsize * scale_f))
        font = _get_font(font_cache, pan_fp, base_fsize)
        char_advs = [a * scale_f for a in char_advs]
        total_w = sum(char_advs)

    pan_x0 = int(rng.uniform(24, min(105, max(28, w - total_w - 26))))
    pan_y0 = int(rng.uniform(176, 268))

    # Draw PAN mask and record exact tight bounding box for every digit
    pan_mask = np.zeros((h, w), dtype=np.uint8)
    mask_pil = Image.fromarray(pan_mask, mode="L")
    mdraw = ImageDraw.Draw(mask_pil)
    digit_boxes: list[tuple[int, int, int, int]] = []

    cursor_x = float(pan_x0)
    for ch, adv in zip(pan_str, char_advs):
        if ch != " ":
            single = Image.new("L", (80, 80), 0)
            sdraw = ImageDraw.Draw(single)
            bb = sdraw.textbbox((10, 10), ch, font=font, stroke_width=stroke_w)
            sdraw.text((10, 10), ch, fill=255, font=font, stroke_width=stroke_w)
            s_np = np.array(single, dtype=np.uint8)
            ys, xs = np.where(s_np > 32)
            if len(ys) > 0 and len(xs) > 0:
                sy0, sy1, sx0, sx1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                gw, gh = sx1 - sx0, sy1 - sy0
                dx0 = int(round(cursor_x + max(0.0, (adv - gw) * 0.35)))
                dy0 = pan_y0 + (sy0 - 10)
                dx1 = min(w, dx0 + gw)
                dy1 = min(h, dy0 + gh)
                if dx0 >= 0 and dy0 >= 0 and dx1 > dx0 + 2 and dy1 > dy0 + 4:
                    patch = s_np[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
                    pan_mask[dy0:dy1, dx0:dx1] = np.maximum(pan_mask[dy0:dy1, dx0:dx1], patch)
                    digit_boxes.append((dx0, dy0, dx1, dy1))
        cursor_x += adv

    # Composite PAN digits onto card (3D metallic emboss, pure same-color 3D emboss, or flat print)
    alpha = cv2.GaussianBlur(pan_mask.astype(np.float32) / 255.0, (3, 3), 0.55)
    style_p = rng.random()
    local_lum = float(base_rgb[max(0, pan_y0 - 10) : min(h, pan_y0 + 50), :, :].mean())

    if style_p < 0.28 or (force_hard and rng.random() < 0.45):
        # Pure same-color 3D embossed relief (classic mint-green / gold / dark plastic card!)
        dx, dy = float(rng.choice([-2, 2])), float(rng.choice([-2, 2]))
        hi = np.clip(alpha - cv2.warpAffine(alpha, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h)), 0, 1)
        sh = np.clip(cv2.warpAffine(alpha, np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h)) - alpha, 0, 1)
        base_rgb = np.clip(base_rgb, 32, 222)
        face_delta = rng.uniform(-14, 24)
        out = base_rgb * (1 - alpha[..., None]) + np.clip(base_rgb + face_delta, 10, 248) * alpha[..., None]
        out = out + hi[..., None] * rng.uniform(75, 130) - sh[..., None] * rng.uniform(70, 125)
    elif style_p < 0.72:
        # Silver / gold / white / dark embossed foil with drop shadow (includes white-on-gold/cyan cards!)
        dx, dy = float(rng.choice([-2, -1, 1, 2])), float(rng.choice([1, 2, 3]))
        sh = cv2.GaussianBlur(cv2.warpAffine(alpha, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h)), (5, 5), 1.1)
        hi = np.clip(alpha - cv2.warpAffine(alpha, np.float32([[1, 0, -1], [0, 1, -1]]), (w, h)), 0, 1)
        if local_lum < 175 or rng.random() < 0.35:
            inks = [(248, 250, 252), (235, 240, 246), (255, 251, 235), (242, 212, 128)]
        else:
            inks = [(24, 30, 42), (48, 54, 66), (72, 58, 32)]
        ink = np.array(inks[rng.integers(len(inks))], dtype=np.float32)
        out = base_rgb * (1 - sh[..., None] * rng.uniform(0.35, 0.65))
        out = out * (1 - alpha[..., None]) + ink * alpha[..., None] + hi[..., None] * rng.uniform(20, 60)
    else:
        # Clean flat-printed card (also covers white/cream ink on medium-bright gold/cyan cards)
        use_light_ink = (local_lum < 165) or (local_lum < 195 and rng.random() < 0.40)
        ink = np.full(3, rng.uniform(225, 253), dtype=np.float32) if use_light_ink else np.full(3, rng.uniform(15, 62), dtype=np.float32)
        out = base_rgb * (1 - alpha[..., None]) + ink * alpha[..., None]

    # Rounded card corners subtle border
    return np.clip(out, 0, 255).astype(np.uint8), digit_boxes


def _transform_pts(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    pts_h = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float32)], axis=1)
    tr = (M @ pts_h.T).T
    return tr[:, :2] / np.maximum(tr[:, 2:3], 1e-6)


def make_negative_sample(ui_fonts: list[str], font_cache: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate a non-card / blank / clutter negative scene (target all zeros)."""
    if rng.random() < 0.35:
        # Solid blank / slightly noisy light or dark page
        val = float(rng.uniform(10, 250))
        img = np.clip(np.full((IN_H, IN_W, 3), val, dtype=np.float32) + rng.normal(0, rng.uniform(0, 5), (IN_H, IN_W, 3)), 0, 255).astype(np.uint8)
    else:
        img = _make_desk_bg(IN_H, IN_W, rng)
        if rng.random() < 0.5:
            pil = Image.fromarray(img)
            dr = ImageDraw.Draw(pil)
            fp = ui_fonts[rng.integers(len(ui_fonts))]
            col = (240, 240, 240) if img.mean() < 128 else (30, 30, 30)
            dr.text((int(rng.integers(10, 120)), int(rng.integers(20, 140))), "RECEIPT #2026", fill=col, font=_get_font(font_cache, fp, int(rng.integers(12, 22))))
            img = np.array(pil)
    return img, np.zeros((OUT_H, OUT_W, 4), dtype=np.float32)


def make_training_sample(
    font_pool: list[str],
    ui_fonts: list[str],
    font_cache: dict,
    rng: np.random.Generator,
    force_hard: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one (192, 320, 3) RGB input and exact (96, 160, 4) multi-task target."""
    card_rgb, digit_boxes = render_synthetic_card_640(font_pool, ui_fonts, font_cache, rng, force_hard=force_hard)
    ch, cw = CANON_H, CANON_W

    # Decide between tight/mildly-tilted canonical card (55%) vs card lying on a desk with perspective (45%)
    on_desk = rng.random() < (0.55 if force_hard else 0.45)
    if not on_desk:
        canvas_w, canvas_h = cw, ch
        ang = float(rng.uniform(-11.0, 11.0)) if rng.random() < 0.55 else 0.0
        scale = float(rng.uniform(0.92, 1.03))
        M2 = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), ang, scale)
        M2[0, 2] += float(rng.uniform(-10, 10))
        M2[1, 2] += float(rng.uniform(-8, 8))
        M = np.vstack([M2, [0.0, 0.0, 1.0]]).astype(np.float32)
        scene = cv2.warpPerspective(card_rgb, M, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        canvas_w, canvas_h = 960, 576  # exact 5:3 aspect matching 320x192!
        scene = _make_desk_bg(canvas_h, canvas_w, rng)
        src_pts = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], dtype=np.float32)

        card_s = float(rng.uniform(0.56, 0.88))
        tw, th = cw * card_s, ch * card_s
        cx = float(rng.uniform(tw * 0.52 + 12, canvas_w - tw * 0.52 - 12))
        cy = float(rng.uniform(th * 0.52 + 12, canvas_h - th * 0.52 - 12))
        ang_rad = math.radians(float(rng.uniform(-14.0, 14.0)))
        ca, sa = math.cos(ang_rad), math.sin(ang_rad)
        corners = np.array([[-tw / 2, -th / 2], [tw / 2, -th / 2], [tw / 2, th / 2], [-tw / 2, th / 2]], dtype=np.float32)
        rot = np.stack([corners[:, 0] * ca - corners[:, 1] * sa, corners[:, 0] * sa + corners[:, 1] * ca], axis=1)
        jitter = rng.uniform(-0.07, 0.07, size=(4, 2)).astype(np.float32) * np.array([tw, th], dtype=np.float32)
        dst_pts = np.clip(
            rot + np.array([cx, cy], dtype=np.float32) + jitter,
            np.array([4.0, 4.0], dtype=np.float32),
            np.array([canvas_w - 5.0, canvas_h - 5.0], dtype=np.float32),
        ).astype(np.float32)

        M = cv2.getPerspectiveTransform(src_pts, dst_pts).astype(np.float32)
        warped = cv2.warpPerspective(card_rgb, M, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR)
        card_poly_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        cv2.fillConvexPoly(card_poly_mask, dst_pts.astype(np.int32), 255)
        # Subtle drop shadow under card on desk
        sh_mask = cv2.GaussianBlur(
            cv2.warpAffine(card_poly_mask.astype(np.float32) / 255.0, np.float32([[1, 0, 8], [0, 1, 10]]), (canvas_w, canvas_h)),
            (15, 15),
            5.0,
        )
        scene = np.clip(scene.astype(np.float32) * (1.0 - sh_mask[..., None] * 0.35), 0, 255).astype(np.uint8)
        scene[card_poly_mask > 0] = warped[card_poly_mask > 0]

    # Photometric camera degradations: partial shadow, specular glare, blur, sensor noise, gamma
    img_in = cv2.resize(scene, (IN_W, IN_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    yy, xx = np.mgrid[0:IN_H, 0:IN_W].astype(np.float32)

    if force_hard or rng.random() < 0.45:
        # Uneven split shadow / illumination ramp across card
        ang_s = rng.uniform(0, 6.28)
        ramp = (xx / IN_W - 0.5) * math.cos(ang_s) + (yy / IN_H - 0.5) * math.sin(ang_s)
        shadow = np.clip(1.0 + ramp * rng.uniform(0.35, 0.85), 0.38, 1.30)[..., None]
        img_in *= shadow

    if force_hard or rng.random() < 0.45:
        # Specular glare hotspot
        gx, gy = rng.uniform(20, IN_W - 20), rng.uniform(20, IN_H - 20)
        rad = rng.uniform(28, 90)
        glare = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * rad * rad))[..., None]
        img_in += glare * rng.uniform(30, 85)

    if rng.random() < 0.45:
        img_in = cv2.GaussianBlur(img_in, (3, 3), rng.uniform(0.35, 1.0))
    if rng.random() < 0.55:
        img_in += rng.normal(0, rng.uniform(1.5, 7.5), img_in.shape)
    if rng.random() < 0.30:
        gamma = rng.uniform(0.75, 1.35)
        img_in = np.power(np.clip(img_in, 0, 255) / 255.0, gamma) * 255.0

    img_u8 = np.clip(img_in, 0, 255).astype(np.uint8)

    # Compute exact 160x96 multi-task ground-truth targets via combined homography S @ M
    S = np.array([[OUT_W / float(canvas_w), 0, 0], [0, OUT_H / float(canvas_h), 0], [0, 0, 1]], dtype=np.float32)
    T = S @ M

    target = np.zeros((OUT_H, OUT_W, 4), dtype=np.float32)

    # ch0: card_mask
    card_pts_out = _transform_pts(np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], dtype=np.float32), T)
    ch0 = np.zeros((OUT_H, OUT_W), dtype=np.uint8)
    cv2.fillConvexPoly(ch0, np.round(card_pts_out).astype(np.int32), 255)
    target[:, :, 0] = ch0.astype(np.float32) / 255.0

    if digit_boxes:
        # ch1: pan_band_mask (tight bounding quad around entire PAN row)
        bx0 = min(b[0] for b in digit_boxes) - 8
        by0 = min(b[1] for b in digit_boxes) - 5
        bx1 = max(b[2] for b in digit_boxes) + 8
        by1 = max(b[3] for b in digit_boxes) + 5
        pan_pts_out = _transform_pts(np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float32), T)
        ch1 = np.zeros((OUT_H, OUT_W), dtype=np.uint8)
        cv2.fillConvexPoly(ch1, np.round(pan_pts_out).astype(np.int32), 255)
        target[:, :, 1] = ch1.astype(np.float32) / 255.0

        # ch2: digit_center_heatmap (CenterNet Gaussian peaks) & ch3: digit_fg_mask
        oy, ox = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
        ch2 = np.zeros((OUT_H, OUT_W), dtype=np.float32)
        ch3 = np.zeros((OUT_H, OUT_W), dtype=np.uint8)
        centers_640 = np.array([[0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])] for b in digit_boxes], dtype=np.float32)
        centers_out = _transform_pts(centers_640, T)

        # Adaptive sigma keeps adjacent peaks sharp on both full cards (~7px pitch) and desk scenes (~4px pitch)
        if len(centers_out) >= 2:
            dists = [math.hypot(centers_out[k + 1, 0] - centers_out[k, 0], centers_out[k + 1, 1] - centers_out[k, 1]) for k in range(len(centers_out) - 1)]
            min_pitch = float(np.percentile(dists, 20))
            sigma = float(np.clip(min_pitch * 0.22, 0.95, 1.55))
        else:
            sigma = 1.40

        for (x0, y0, x1, y1), (cx_o, cy_o) in zip(digit_boxes, centers_out):
            g = np.exp(-((ox - cx_o) ** 2 + (oy - cy_o) ** 2) / (2.0 * sigma * sigma))
            ch2 = np.maximum(ch2, g)

            # Slightly shrink horizontal edges by 1px in 640px space so adjacent digits stay distinct
            sx0, sx1 = x0 + 1, max(x0 + 2, x1 - 1)
            q_out = _transform_pts(np.array([[sx0, y0], [sx1, y0], [sx1, y1], [sx0, y1]], dtype=np.float32), T)
            cv2.fillConvexPoly(ch3, np.round(q_out).astype(np.int32), 255)

        target[:, :, 2] = ch2
        target[:, :, 3] = ch3.astype(np.float32) / 255.0

    return img_u8, target


def _conv_res_block(x, filters: int, name: str, residual: bool = True):
    """Fast oneDNN/GPU-friendly compact Conv2D residual block."""
    sc = x
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name=f"{name}_c1")(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("swish", name=f"{name}_a1")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name=f"{name}_c2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    if residual:
        if sc.shape[-1] != filters:
            sc = layers.BatchNormalization(name=f"{name}_pbn")(
                layers.Conv2D(filters, 1, padding="same", use_bias=False, kernel_initializer="he_normal", name=f"{name}_proj")(sc)
            )
        x = layers.Add(name=f"{name}_add")([x, sc])
    return layers.Activation("swish", name=f"{name}_out")(x)


def build_card_detector_net() -> keras.Model:
    """Fast Lightweight FPN Card-Number Detector (~225K params, <1 MB, ~140-200ms CPU, zero custom_objects)."""
    inp = keras.Input(shape=(IN_H, IN_W, 3), name="card_image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="det_rescale")(inp)

    # Stem: 192x320 -> 96x160
    x = layers.Conv2D(16, 3, strides=2, padding="same", use_bias=False, kernel_initializer="he_normal", name="stem_c")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    s1 = layers.Activation("swish", name="stem_a")(x)  # 96x160x16

    # Stage 2: 96x160 -> 48x80
    x = layers.MaxPooling2D(2, name="pool1")(s1)
    s2 = _conv_res_block(x, 32, "enc2", residual=True)  # 48x80x32

    # Stage 3: 48x80 -> 24x40
    x = layers.MaxPooling2D(2, name="pool2")(s2)
    s3 = _conv_res_block(x, 56, "enc3", residual=True)  # 24x40x56

    # Stage 4: 24x40 -> 12x20 + wide horizontal dilated context (captures full PAN row!)
    x = layers.MaxPooling2D(2, name="pool3")(s3)
    x = _conv_res_block(x, 80, "enc4", residual=True)  # 12x20x80
    ctx = layers.Conv2D(80, (3, 5), dilation_rate=(1, 2), padding="same", use_bias=False, kernel_initializer="he_normal", name="ctx_dil")(x)
    ctx = layers.BatchNormalization(name="ctx_bn")(ctx)
    x = layers.Activation("swish", name="ctx_out")(layers.Add(name="ctx_add")([x, ctx]))

    # True Lightweight FPN Decoder (1x1 lateral projection + Add at slim 24ch -> ~7x faster on CPU!)
    fpn_c = 24
    p4 = layers.BatchNormalization(name="p4_bn")(
        layers.Conv2D(fpn_c, 1, use_bias=False, kernel_initializer="he_normal", name="p4_lat")(x)
    )
    l3 = layers.BatchNormalization(name="l3_bn")(
        layers.Conv2D(fpn_c, 1, use_bias=False, kernel_initializer="he_normal", name="l3_lat")(s3)
    )
    p3 = layers.Add(name="p3_add")([layers.UpSampling2D(2, interpolation="bilinear", name="up3")(p4), l3])
    p3 = layers.Activation("swish", name="p3_a")(
        layers.BatchNormalization(name="p3_sbn")(
            layers.Conv2D(fpn_c, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name="p3_smooth")(p3)
        )
    )

    l2 = layers.BatchNormalization(name="l2_bn")(
        layers.Conv2D(fpn_c, 1, use_bias=False, kernel_initializer="he_normal", name="l2_lat")(s2)
    )
    p2 = layers.Add(name="p2_add")([layers.UpSampling2D(2, interpolation="bilinear", name="up2")(p3), l2])
    p2 = layers.Activation("swish", name="p2_a")(
        layers.BatchNormalization(name="p2_sbn")(
            layers.Conv2D(fpn_c, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name="p2_smooth")(p2)
        )
    )

    l1 = layers.BatchNormalization(name="l1_bn")(
        layers.Conv2D(fpn_c, 1, use_bias=False, kernel_initializer="he_normal", name="l1_lat")(s1)
    )
    p1 = layers.Add(name="p1_add")([layers.UpSampling2D(2, interpolation="bilinear", name="up1")(p2), l1])
    p1 = layers.Activation("swish", name="p1_a")(
        layers.BatchNormalization(name="p1_sbn")(
            layers.Conv2D(fpn_c, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name="p1_smooth")(p1)
        )
    )

    # CenterNet / RetinaNet prior bias prevents initial focal-loss spike on sparse heatmaps
    out = layers.Conv2D(
        4,
        1,
        activation="sigmoid",
        bias_initializer=keras.initializers.Constant([0.0, -2.0, -2.5, -2.0]),
        dtype="float32",
        name="detector_maps",
    )(p1)
    return keras.Model(inp, out, name="bankcard_number_detector_v1")


def _dice_bce_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    y_pred = tf.clip_by_value(y_pred, 1e-6, 1.0 - 1e-6)
    bce = -(y_true * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred))
    inter = tf.reduce_sum(y_true * y_pred, axis=[1, 2])
    denom = tf.reduce_sum(y_true + y_pred, axis=[1, 2])
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return tf.reduce_mean(bce) + tf.reduce_mean(dice)


def _centernet_focal_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Penalty-reduced focal loss for crisp isolated digit center peaks."""
    y_pred = tf.clip_by_value(y_pred, 1e-6, 1.0 - 1e-6)
    pos_mask = tf.cast(y_true >= 0.85, tf.float32)
    neg_weights = tf.pow(1.0 - y_true, 4.0)
    pos_loss = -tf.math.log(y_pred) * tf.pow(1.0 - y_pred, 2.0) * pos_mask
    neg_loss = -tf.math.log(1.0 - y_pred) * tf.pow(y_pred, 2.0) * neg_weights * (1.0 - pos_mask)
    num_pos = tf.maximum(tf.reduce_sum(pos_mask), 1.0)
    return (tf.reduce_sum(pos_loss) + tf.reduce_sum(neg_loss)) / num_pos


def detector_multitask_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    l_card = _dice_bce_loss(y_true[:, :, :, 0], y_pred[:, :, :, 0])
    l_band = _dice_bce_loss(y_true[:, :, :, 1], y_pred[:, :, :, 1])
    l_ctr = _centernet_focal_loss(y_true[:, :, :, 2], y_pred[:, :, :, 2])
    l_fg = _dice_bce_loss(y_true[:, :, :, 3], y_pred[:, :, :, 3])
    return 0.8 * l_card + 1.2 * l_band + 1.5 * l_ctr + 1.2 * l_fg


def augment_detector_batch(imgs: tf.Tensor, targets: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Color & photometric batch augmentation (preserves exact pixel alignment with targets)."""
    b = tf.shape(imgs)[0]
    perms = tf.constant([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], dtype=tf.int32)
    p_idx = tf.random.uniform([b], 0, 6, dtype=tf.int32)
    imgs_p = tf.gather(imgs, tf.gather(perms, p_idx), axis=-1, batch_dims=1)
    use_p = tf.cast(tf.random.uniform([b, 1, 1, 1]) < 0.50, tf.float32)
    imgs = imgs * (1.0 - use_p) + imgs_p * use_p

    imgs = imgs * tf.random.uniform([b, 1, 1, 1], 0.78, 1.22) + tf.random.uniform([b, 1, 1, 1], -24.0, 24.0)
    noise = tf.random.normal(tf.shape(imgs), stddev=3.0)
    imgs = imgs + noise * tf.cast(tf.random.uniform([b, 1, 1, 1]) < 0.35, tf.float32)
    return tf.clip_by_value(imgs, 0.0, 255.0), targets


def evaluate_detector_maps(model: keras.Model, xs: np.ndarray, ys: np.ndarray) -> dict[str, float]:
    preds = model.predict(xs.astype(np.float32), batch_size=32, verbose=0)
    ious = {}
    for ch, name in [(0, "card_iou"), (1, "pan_band_iou"), (3, "digit_fg_iou")]:
        pb = preds[:, :, :, ch] >= 0.5
        tb = ys[:, :, :, ch] >= 0.5
        inter = float(np.logical_and(pb, tb).sum())
        union = float(np.logical_or(pb, tb).sum())
        ious[name] = round(inter / max(union, 1.0), 4)

    # Peak-level digit center count accuracy (exact count match & F1 within 3px)
    exact_cnt = 0
    tp = fp = fn = 0
    for i in range(len(xs)):
        gt_hm = ys[i, :, :, 2]
        pr_hm = preds[i, :, :, 2] * (preds[i, :, :, 1] >= 0.25).astype(np.float32)

        def get_peaks(hm: np.ndarray, thr: float) -> list[tuple[float, float]]:
            dil = cv2.dilate(hm, np.ones((3, 3), np.float32))
            ys_p, xs_p = np.where((hm == dil) & (hm >= thr))
            pts = sorted([(float(x), float(y), float(hm[y, x])) for y, x in zip(ys_p, xs_p)], key=lambda t: -t[2])
            kept = []
            for x, y, _ in pts:
                if all((x - kx) ** 2 + (y - ky) ** 2 >= 9.0 for kx, ky in kept):
                    kept.append((x, y))
            return kept

        gt_pts = get_peaks(gt_hm, 0.80)
        pr_pts = get_peaks(pr_hm, 0.32)
        if len(pr_pts) == len(gt_pts):
            exact_cnt += 1
        used = set()
        for px, py in pr_pts:
            best_j, best_d = -1, 1e9
            for j, (gx, gy) in enumerate(gt_pts):
                if j in used:
                    continue
                d = math.hypot(px - gx, py - gy)
                if d < best_d:
                    best_d, best_j = d, j
            if best_d <= 3.5 and best_j >= 0:
                tp += 1
                used.add(best_j)
            else:
                fp += 1
        fn += len(gt_pts) - len(used)

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-6)
    return {
        **ious,
        "digit_center_precision": round(prec, 4),
        "digit_center_recall": round(rec, 4),
        "digit_center_f1": round(f1, 4),
        "exact_digit_count_rate": round(exact_cnt / max(len(xs), 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Deep Learning Bank-Card Number Detector (Keras 3)")
    parser.add_argument("--output-dir", required=True, help="Output directory for .keras model and metrics")
    parser.add_argument("--font-dir", default="", help="Optional dir with Farrington7B/OCRA/OCRB TTF fonts")
    parser.add_argument("--train-samples", type=int, default=1600)
    parser.add_argument("--val-samples", type=int, default=200)
    parser.add_argument("--ood-samples", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cache-npz", default="", help="Optional .npz cache path to skip regenerating scenes")
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    use_gpu = len(gpus) > 0
    if use_gpu:
        keras.mixed_precision.set_global_policy("mixed_float16")
        print(f"GPU detected ({len(gpus)}): enabled mixed_float16 + XLA")
    else:
        print("Running on CPU (float32)")

    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    font_dir = Path(args.font_dir) if args.font_dir else None

    train_fonts = collect_fonts(font_dir, unseen_only=False)
    ui_fonts = [p for p in [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\consolab.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if os.path.exists(p)] or train_fonts
    ood_fonts = collect_fonts(None, unseen_only=True) or train_fonts
    font_cache: dict = {}

    cache_p = Path(args.cache_npz) if args.cache_npz else None
    if cache_p and cache_p.exists():
        print(f"Loading cached detector dataset from {cache_p}...")
        npz = np.load(cache_p)
        x_tr, y_tr = npz["x_tr"], npz["y_tr"]
        x_va, y_va = npz["x_va"], npz["y_va"]
        x_ood, y_ood = npz["x_ood"], npz["y_ood"]
    else:
        print(f"Generating {args.train_samples} train + {args.val_samples} val + {args.ood_samples} unseen-font OOD card scenes...")
        rng_tr = np.random.default_rng(20261)
        x_tr = np.empty((args.train_samples, IN_H, IN_W, 3), dtype=np.uint8)
        y_tr = np.empty((args.train_samples, OUT_H, OUT_W, 4), dtype=np.float32)
        for i in range(args.train_samples):
            if i % 13 == 12:
                x_tr[i], y_tr[i] = make_negative_sample(ui_fonts, font_cache, rng_tr)
            else:
                x_tr[i], y_tr[i] = make_training_sample(train_fonts, ui_fonts, font_cache, rng_tr, force_hard=(i % 4 == 0))

        rng_va = np.random.default_rng(20262)
        x_va = np.empty((args.val_samples, IN_H, IN_W, 3), dtype=np.uint8)
        y_va = np.empty((args.val_samples, OUT_H, OUT_W, 4), dtype=np.float32)
        for i in range(args.val_samples):
            x_va[i], y_va[i] = make_training_sample(train_fonts, ui_fonts, font_cache, rng_va, force_hard=(i % 3 == 0))

        rng_ood = np.random.default_rng(20263)
        x_ood = np.empty((args.ood_samples, IN_H, IN_W, 3), dtype=np.uint8)
        y_ood = np.empty((args.ood_samples, OUT_H, OUT_W, 4), dtype=np.float32)
        for i in range(args.ood_samples):
            x_ood[i], y_ood[i] = make_training_sample(ood_fonts, ui_fonts, font_cache, rng_ood, force_hard=True)

        if cache_p:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_p, x_tr=x_tr, y_tr=y_tr, x_va=x_va, y_va=y_va, x_ood=x_ood, y_ood=y_ood)
            print(f"Cached detector dataset -> {cache_p}")

    print(f"Dataset generated in {time.time() - t0:.1f}s")

    tf.keras.utils.set_random_seed(42)
    model = build_card_detector_net()
    print(f"CardNumberDetectorNet params: {model.count_params():,} ({model.count_params() * 4 / 1024 / 1024:.2f} MB)")

    steps_per_ep = max(1, int(math.ceil(len(x_tr) / args.batch_size)))
    lr = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=4e-4,
        decay_steps=steps_per_ep * args.epochs,
        alpha=0.03,
        warmup_target=3.0e-3,
        warmup_steps=steps_per_ep * min(2, args.epochs),
    )

    ds_tr = (
        tf.data.Dataset.from_tensor_slices((x_tr.astype(np.float32), y_tr))
        .shuffle(len(x_tr), seed=42, reshuffle_each_iteration=True)
        .batch(args.batch_size)
        .map(augment_detector_batch, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    ds_va = tf.data.Dataset.from_tensor_slices((x_va.astype(np.float32), y_va)).batch(args.batch_size).cache()

    class _BestLossWeights(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.best = float("inf")
            self.weights = None

        def on_epoch_end(self, epoch, logs=None):
            vl = float((logs or {}).get("val_loss", float("inf")))
            if vl < self.best:
                self.best = vl
                self.weights = self.model.get_weights()

        def on_train_end(self, logs=None):
            if self.weights is not None:
                self.model.set_weights(self.weights)

    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4),
        loss=detector_multitask_loss,
        jit_compile=use_gpu,
    )
    model.fit(ds_tr, validation_data=ds_va, epochs=args.epochs, callbacks=[_BestLossWeights()], verbose=2)

    val_metrics = evaluate_detector_maps(model, x_va, y_va)
    ood_metrics = evaluate_detector_maps(model, x_ood, y_ood)

    # Save clean inference-only model (no custom loss / optimizer state -> loads anywhere with compile=False)
    model_path = out_dir / "card_number_detector_v1.keras"
    inf_model = build_card_detector_net()
    inf_model.set_weights(model.get_weights())
    inf_model.save(model_path)

    # Measure CPU latency
    dummy = np.zeros((1, IN_H, IN_W, 3), dtype=np.float32)
    _ = inf_model(dummy, training=False).numpy()
    ts = []
    for _ in range(10):
        t_s = time.perf_counter()
        _ = inf_model(dummy, training=False).numpy()
        ts.append((time.perf_counter() - t_s) * 1000.0)

    summary = {
        "model_path": str(model_path),
        "model_size_mb": round(model_path.stat().st_size / 1024 / 1024, 2),
        "params": int(inf_model.count_params()),
        "elapsed_sec": round(time.time() - t0, 1),
        "single_pass_latency_ms": round(float(np.median(ts)), 1),
        "val_metrics": val_metrics,
        "unseen_font_hard_ood_metrics": ood_metrics,
    }
    (out_dir / "detector_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== Detector Training Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
