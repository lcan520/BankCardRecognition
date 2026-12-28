#!/usr/bin/env python3
"""
Train Stage-2 High-Resolution PAN-Strip Digit Localization Network (`PanStripDigitNet`, Keras 3 + ONNX).

Solves the coarse whole-card heatmap bottleneck (~5.5 px/digit on 160x96 -> ~12 px/digit on 32x256!):
- Input:  (64, 512, 3) RGB horizontal strip cropped across the full card width centered on Stage-1's PAN row
- Output: (32, 256, 2) float32 dense maps:
    * ch0: digit_center_hm  - crisp CenterNet Gaussian peak at EVERY individual digit in the main PAN row
    * ch1: digit_fg_mask    - tight per-digit foreground box mask (preserving clean inter-digit gaps)

Explicitly trained for real-world internet & mobile bank-card conditions:
- All 3 ISO fonts (Farrington-7B, OCR-A, OCR-B) + Serif (Times/Georgia/Cambria) + Sans/Mono
- Low-resolution JPEG-compressed blurry thumbnails (downscaled to 190-280px wide + JPEG Q 35..80)
- Bright metallic gold/silver lens-flare glare sweeping across PAN digits
- Cream/light cards with subtle monochrome relief artwork (dragons/emblems) behind dark serif digits
- Pure same-color 3D embossed relief, holographic stripes, split half-card dark shadows
- Realistic edge distractors explicitly labeled 0: bottom edge of gold EMV chip (top-left),
  4-digit printed mini-PAN & expiry date (`07/22`, `VALID THRU`) creeping into bottom edge,
  card borders / white studio margins on left & right!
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


STRIP_H, STRIP_W = 64, 512
OUT_H, OUT_W = 32, 256

STRIP_PALETTES = [
    ((22, 68, 178), (14, 116, 144)),
    ((15, 23, 42), (51, 65, 85)),
    ((153, 27, 27), (220, 38, 38)),
    ((175, 138, 62), (228, 198, 118)),  # metallic gold (ICBC-like)
    ((212, 178, 98), (242, 224, 168)),  # bright champagne gold
    ((238, 232, 214), (248, 244, 232)), # cream/ivory matte (CCB-like)
    ((224, 228, 234), (244, 246, 249)), # silver/white card
    ((165, 208, 172), (128, 188, 148)), # mint green embossed
    ((22, 101, 52), (34, 150, 95)),
    ((67, 56, 202), (126, 34, 206)),
    ((13, 148, 136), (14, 165, 233)),
    ((38, 38, 42), (75, 78, 86)),
]


def collect_strip_fonts(font_dir: Path | None) -> list[str]:
    pool: list[str] = []
    if font_dir and font_dir.exists():
        for fn, w in [
            ("Farrington7B.ttf", 6),
            ("Farrington7BN.ttf", 4),
            ("Farrington7BW.ttf", 4),
            ("OCRABold.ttf", 5),
            ("OCRA.ttf", 4),
            ("OCRB.ttf", 4),
            ("ocrbI.ttf", 2),
            ("ocrbIII.ttf", 2),
        ]:
            fp = font_dir / fn
            if fp.exists():
                pool.extend([str(fp)] * w)

    sys_fonts = [
        # Serif fonts (critical for Chinese flat-printed bank cards like CCB!)
        (r"C:\Windows\Fonts\timesbd.ttf", 5),
        (r"C:\Windows\Fonts\times.ttf", 4),
        (r"C:\Windows\Fonts\georgiab.ttf", 4),
        (r"C:\Windows\Fonts\cambriab.ttf", 3),
        # Monospace & Sans
        (r"C:\Windows\Fonts\OCRAEXT.TTF", 4),
        (r"C:\Windows\Fonts\consolab.ttf", 5),
        (r"C:\Windows\Fonts\courbd.ttf", 3),
        (r"C:\Windows\Fonts\arialbd.ttf", 3),
        (r"C:\Windows\Fonts\segoeuib.ttf", 2),
        (r"C:\Windows\Fonts\bahnschrift.ttf", 2),
        # Linux / Colab fallbacks
        ("/usr/share/fonts/truetype/ocr-a/OCRABold.ttf", 4),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 4),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 4),
        ("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 3),
        ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 3),
    ]
    for p, w in sys_fonts:
        if os.path.exists(p):
            pool.extend([p] * w)
    if not pool:
        raise RuntimeError("No usable TrueType fonts found.")
    return pool


def _get_font(cache: dict, path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in cache:
        cache[key] = ImageFont.truetype(path, size)
    return cache[key]


def _random_pan(rng: np.random.Generator) -> str:
    p = rng.random()
    if p < 0.42:
        groups = [4, 4, 4, 4]
    elif p < 0.72:
        groups = [4, 4, 4, 4, 3]
    elif p < 0.85:
        groups = [4, 6, 5]
    elif p < 0.93:
        groups = [6, 13]
    else:
        groups = [16]
    return " ".join("".join(str(int(d)) for d in rng.integers(0, 10, size=g)) for g in groups)


def make_strip_sample(
    font_pool: list[str],
    ui_fonts: list[str],
    font_cache: dict,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Render one high-realism (64, 512, 3) PAN strip and exact (32, 256, 2) target."""
    # Render at 2x high-res (128 x 1024) for realistic antialiasing & emboss physics, then downsample
    H, W = 128, 1024
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    if rng.random() < 0.85:
        ca, cb = STRIP_PALETTES[rng.integers(len(STRIP_PALETTES))]
        c1 = np.clip(np.array(ca, dtype=np.float32) + rng.uniform(-18, 18, 3), 0, 255)
        c2 = np.clip(np.array(cb, dtype=np.float32) + rng.uniform(-18, 18, 3), 0, 255)
    else:
        c1 = rng.uniform(22, 246, 3).astype(np.float32)
        c2 = np.clip(c1 + rng.uniform(-65, 65, 3), 0, 255)

    ang = rng.uniform(0, 2 * math.pi)
    t = np.clip(((xx / W - 0.5) * math.cos(ang) + (yy / H - 0.5) * math.sin(ang)) + 0.5, 0, 1)[..., None]
    bg = c1 * (1.0 - t) + c2 * t

    # Optional brushed metallic horizontal grain
    if rng.random() < 0.45:
        bg += rng.normal(0, rng.uniform(1.5, 5.5), (H, 1, 1))

    # Optional subtle studio margin on left/right edge (simulates card_mask slightly wider than card!)
    margin_l = int(rng.integers(0, 52)) if rng.random() < 0.35 else 0
    margin_r = int(rng.integers(0, 52)) if rng.random() < 0.35 else 0
    if margin_l > 0 or margin_r > 0:
        desk_col = rng.uniform(215, 252, 3).astype(np.float32) if rng.random() < 0.65 else rng.uniform(25, 110, 3).astype(np.float32)
        if margin_l > 0:
            bg[:, :margin_l, :] = desk_col
        if margin_r > 0:
            bg[:, W - margin_r :, :] = desk_col

    pil = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    # Background artwork: monochrome relief illustrations (dragon/globe curves), holographic stripes/circles
    art_p = rng.random()
    if art_p < 0.45:
        # Subtle relief artwork (like dragon/emblem behind CCB digits or globe behind ICBC)
        for _ in range(int(rng.integers(4, 12))):
            delta = int(rng.choice([-28, -18, 18, 30]))
            col = tuple(int(np.clip(v + delta, 0, 255)) for v in c1) + (int(rng.integers(40, 110)),)
            x0, y0 = int(rng.integers(-60, W)), int(rng.integers(-40, H))
            rad = int(rng.integers(35, 160))
            if rng.random() < 0.6:
                od.arc((x0, y0, x0 + rad, y0 + rad), int(rng.integers(0, 180)), int(rng.integers(180, 360)), fill=col, width=int(rng.integers(3, 9)))
            else:
                od.ellipse((x0, y0, x0 + rad, y0 + rad), fill=col)
    elif art_p < 0.72:
        # High-contrast holographic/graphic stripes & rings
        for k in range(int(rng.integers(5, 11))):
            col = (int(rng.integers(40, 240)), int(rng.integers(40, 240)), int(rng.integers(40, 240)), int(rng.integers(35, 105)))
            od.line((k * 105, 0, k * 105 + 160, H), fill=col, width=int(rng.integers(4, 10)))
            if rng.random() < 0.5:
                od.ellipse((k * 95, 15, k * 95 + 90, 105), outline=col, width=4)

    # Distractor 1: Gold/silver EMV chip creeping into top-left edge (NEVER labeled as digit!)
    if rng.random() < 0.55:
        cx0 = margin_l + int(rng.integers(35, 130))
        cw = int(rng.integers(95, 135))
        ch = int(rng.integers(12, 34))
        chip_c = (232, 192, 78, 255) if rng.random() < 0.75 else (205, 212, 222, 255)
        od.rounded_rectangle((cx0, -10, cx0 + cw, ch), radius=8, fill=chip_c, outline=(110, 70, 22, 150), width=2)

    # Distractor 2: Tiny 4-digit mini-PAN or `07/22` / `月/年` / `VALID THRU` creeping into bottom edge!
    ui_fp = ui_fonts[rng.integers(len(ui_fonts))]
    bg_lum = float(bg.mean())
    ui_ink = (242, 246, 250, int(rng.integers(165, 235))) if bg_lum < 140 else (30, 36, 48, int(rng.integers(165, 235)))
    if rng.random() < 0.55:
        by = int(rng.integers(H - 26, H - 10))
        od.text((margin_l + int(rng.integers(55, 150)), by), f"{int(rng.integers(4000, 6999))}", fill=ui_ink, font=_get_font(font_cache, ui_fp, int(rng.integers(16, 23))))
    if rng.random() < 0.55:
        by = int(rng.integers(H - 26, H - 10))
        od.text((int(rng.integers(320, 620)), by), f"VALID THRU {int(rng.integers(1,13)):02d}/{int(rng.integers(22,34)):02d}", fill=ui_ink, font=_get_font(font_cache, ui_fp, int(rng.integers(15, 22))))

    base_rgb = np.array(Image.alpha_composite(pil, ov).convert("RGB"), dtype=np.float32)

    # Render main PAN string at realistic scale & vertical jitter inside the 128x1024 strip
    pan_str = _random_pan(rng)
    pan_fp = font_pool[rng.integers(len(font_pool))]
    n_digits = sum(c.isdigit() for c in pan_str)
    fsize = int(rng.integers(46, 72)) if n_digits <= 16 else int(rng.integers(42, 64))
    stroke_w = int(rng.choice([0, 0, 0, 1]))
    font = _get_font(font_cache, pan_fp, fsize)

    tmp_draw = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    space_scale = float(rng.uniform(0.32, 0.72))
    extra_adv = float(rng.uniform(1.0, 9.0))
    advs = []
    for ch in pan_str:
        if ch == " ":
            advs.append(float(fsize) * space_scale)
        else:
            bb = tmp_draw.textbbox((0, 0), ch, font=font, stroke_width=stroke_w)
            advs.append(max(float(bb[2] - bb[0]) + extra_adv, float(fsize) * 0.42))

    avail_w = W - margin_l - margin_r - int(rng.integers(50, 180))
    total_w = sum(advs)
    if total_w > avail_w:
        sc = avail_w / total_w
        fsize = max(30, int(fsize * sc))
        font = _get_font(font_cache, pan_fp, fsize)
        advs = [a * sc for a in advs]
        total_w = sum(advs)

    pan_x0 = margin_l + int(rng.uniform(22, max(26, W - margin_l - margin_r - total_w - 22)))
    # Allow vertical offset +-18px around strip vertical center (handles Stage-1 y_center jitter!)
    pan_yc = int(H * 0.5 + rng.uniform(-16, 16))

    pan_mask = np.zeros((H, W), dtype=np.uint8)
    digit_boxes: list[tuple[int, int, int, int]] = []
    cursor_x = float(pan_x0)

    # Estimate uniform baseline from digit '0'
    ref_im = Image.new("L", (120, 120), 0)
    ImageDraw.Draw(ref_im).text((15, 15), "0", fill=255, font=font, stroke_width=stroke_w)
    ry, _ = np.where(np.array(ref_im) > 32)
    ref_h = int(ry.max() - ry.min() + 1) if len(ry) else int(fsize * 0.72)
    base_y_top = pan_yc - ref_h // 2

    for ch, adv in zip(pan_str, advs):
        if ch != " ":
            single = Image.new("L", (120, 120), 0)
            ImageDraw.Draw(single).text((15, 15), ch, fill=255, font=font, stroke_width=stroke_w)
            s_np = np.array(single, dtype=np.uint8)
            ys, xs = np.where(s_np > 32)
            if len(ys) > 0 and len(xs) > 0:
                sy0, sy1, sx0, sx1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                gw, gh = sx1 - sx0, sy1 - sy0
                dx0 = int(round(cursor_x + max(0.0, (adv - gw) * 0.35)))
                dy0 = base_y_top + (ref_h - gh) // 2
                dx1 = min(W, dx0 + gw)
                dy1 = min(H, dy0 + gh)
                if dx0 >= 0 and dy0 >= 0 and dx1 > dx0 + 4 and dy1 > dy0 + 8:
                    patch = s_np[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
                    pan_mask[dy0:dy1, dx0:dx1] = np.maximum(pan_mask[dy0:dy1, dx0:dx1], patch)
                    digit_boxes.append((dx0, dy0, dx1, dy1))
        cursor_x += adv

    # Composite digits with rich physical styles: flat dark/light, metallic 3D emboss, pure same-color 3D emboss
    alpha = cv2.GaussianBlur(pan_mask.astype(np.float32) / 255.0, (3, 3), 0.65)
    style_p = rng.random()
    local_lum = float(base_rgb[max(0, pan_yc - 25) : min(H, pan_yc + 25), margin_l : W - margin_r].mean())

    if style_p < 0.25:
        # Pure same-color 3D embossed plastic relief
        dx, dy = float(rng.choice([-3, -2, 2, 3])), float(rng.choice([-3, -2, 2, 3]))
        hi = np.clip(alpha - cv2.warpAffine(alpha, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H)), 0, 1)
        sh = np.clip(cv2.warpAffine(alpha, np.float32([[1, 0, -dx], [0, 1, -dy]]), (W, H)) - alpha, 0, 1)
        base_rgb = np.clip(base_rgb, 34, 222)
        out = base_rgb * (1 - alpha[..., None]) + np.clip(base_rgb + rng.uniform(-16, 24), 10, 248) * alpha[..., None]
        out = out + hi[..., None] * rng.uniform(75, 135) - sh[..., None] * rng.uniform(70, 130)
    elif style_p < 0.65:
        # 3D metallic gold/silver/dark embossed with crisp dark outline + bevel (ICBC / classic credit card!)
        dx, dy = float(rng.choice([-3, -2, 2, 3])), float(rng.choice([2, 3, 4]))
        sh = cv2.GaussianBlur(cv2.warpAffine(alpha, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H)), (5, 5), 1.4)
        hi = np.clip(alpha - cv2.warpAffine(alpha, np.float32([[1, 0, -2], [0, 1, -2]]), (W, H)), 0, 1)
        # Optional dark rim outline (characteristic of metallic embossed gold/silver cards!)
        outline = np.clip(cv2.dilate(alpha, np.ones((3, 3), np.float32)) - alpha, 0, 1)
        if local_lum < 170:
            inks = [(245, 248, 252), (225, 232, 240), (242, 214, 132), (218, 188, 112)]
        else:
            inks = [(35, 40, 48), (185, 152, 78), (225, 215, 185)]
        ink = np.array(inks[rng.integers(len(inks))], dtype=np.float32)
        out = base_rgb * (1 - sh[..., None] * rng.uniform(0.35, 0.70))
        out = out * (1 - outline[..., None] * rng.uniform(0.30, 0.70))
        out = out * (1 - alpha[..., None]) + ink * alpha[..., None] + hi[..., None] * rng.uniform(35, 85)
    else:
        # Clean flat printed (crisp black serif on cream/white, or crisp white/gold on dark)
        ink = np.full(3, rng.uniform(8, 52), dtype=np.float32) if local_lum >= 145 else np.full(3, rng.uniform(222, 253), dtype=np.float32)
        out = base_rgb * (1 - alpha[..., None]) + ink * alpha[..., None]

    # Mild tilt inside the strip (+-3.0 deg)
    ang_deg = float(rng.uniform(-2.8, 2.8)) if rng.random() < 0.45 else 0.0
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang_deg, 1.0)
    if ang_deg != 0.0:
        out = cv2.warpAffine(out, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Realistic optical degradations: bright lens-flare glare, uneven half-shadow, low-res JPEG thumbnail!
    img_in = cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (STRIP_W, STRIP_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    yy_s, xx_s = np.mgrid[0:STRIP_H, 0:STRIP_W].astype(np.float32)

    if rng.random() < 0.45:
        # Bright spotlight / metallic glare flare sweeping over digits (like ICBC `9700 7000`!)
        gx, gy = rng.uniform(40, STRIP_W - 40), rng.uniform(0, STRIP_H)
        rx, ry = rng.uniform(45, 160), rng.uniform(20, 60)
        glare = np.exp(-(((xx_s - gx) / rx) ** 2 + ((yy_s - gy) / ry) ** 2) * 0.5)[..., None]
        img_in += glare * rng.uniform(35, 105)

    if rng.random() < 0.40:
        # Uneven split shadow across strip
        ramp = (xx_s / STRIP_W - 0.5) * float(rng.choice([-1.0, 1.0]))
        img_in *= np.clip(1.0 + ramp * rng.uniform(0.35, 0.85), 0.40, 1.28)[..., None]

    img_u8 = np.clip(img_in, 0, 255).astype(np.uint8)

    # 30% chance of low-res JPEG thumbnail degradation (downscale to ~180-280px wide + JPEG compress + upscale!)
    if rng.random() < 0.30:
        low_w = int(rng.integers(175, 290))
        low_h = max(20, int(round(STRIP_H * low_w / STRIP_W)))
        small = cv2.resize(img_u8, (low_w, low_h), interpolation=cv2.INTER_AREA)
        q = int(rng.integers(38, 82))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            img_u8 = cv2.resize(dec, (STRIP_W, STRIP_H), interpolation=cv2.INTER_CUBIC)
    else:
        if rng.random() < 0.40:
            img_u8 = cv2.GaussianBlur(img_u8, (3, 3), rng.uniform(0.3, 0.9))
        if rng.random() < 0.50:
            img_u8 = np.clip(img_u8.astype(np.float32) + rng.normal(0, rng.uniform(1.5, 6.5), img_u8.shape), 0, 255).astype(np.uint8)

    # Exact (32, 256, 2) target maps
    sx = OUT_W / float(W)
    sy = OUT_H / float(H)
    oy, ox = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    ch0 = np.zeros((OUT_H, OUT_W), dtype=np.float32)
    ch1 = np.zeros((OUT_H, OUT_W), dtype=np.uint8)

    for x0, y0, x1, y1 in digit_boxes:
        cx_hr, cy_hr = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if ang_deg != 0.0:
            cx_r = M[0, 0] * cx_hr + M[0, 1] * cy_hr + M[0, 2]
            cy_r = M[1, 0] * cx_hr + M[1, 1] * cy_hr + M[1, 2]
            pts = np.array([[x0 + 2, y0], [x1 - 2, y0], [x1 - 2, y1], [x0 + 2, y1]], dtype=np.float32)
            pts_r = np.stack([M[0, 0] * pts[:, 0] + M[0, 1] * pts[:, 1] + M[0, 2], M[1, 0] * pts[:, 0] + M[1, 1] * pts[:, 1] + M[1, 2]], axis=1)
        else:
            cx_r, cy_r = cx_hr, cy_hr
            pts_r = np.array([[x0 + 2, y0], [x1 - 2, y0], [x1 - 2, y1], [x0 + 2, y1]], dtype=np.float32)

        cx_o, cy_o = cx_r * sx, cy_r * sy
        # Crisp anisotropic Gaussian (sigma_x=1.65 at 256px width -> ~12px pitch cleanly isolated!)
        g = np.exp(-(((ox - cx_o) / 1.65) ** 2 + ((oy - cy_o) / 1.50) ** 2) * 0.5)
        ch0 = np.maximum(ch0, g)

        q_out = np.stack([pts_r[:, 0] * sx, pts_r[:, 1] * sy], axis=1)
        cv2.fillConvexPoly(ch1, np.round(q_out).astype(np.int32), 255)

    target = np.stack([ch0, ch1.astype(np.float32) / 255.0], axis=-1)
    return img_u8, target


def _res_conv(x, filters: int, name: str):
    sc = x
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name=f"{name}_c1")(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("swish", name=f"{name}_a1")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name=f"{name}_c2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    if sc.shape[-1] != filters:
        sc = layers.BatchNormalization(name=f"{name}_pbn")(
            layers.Conv2D(filters, 1, padding="same", use_bias=False, kernel_initializer="he_normal", name=f"{name}_proj")(sc)
        )
    return layers.Activation("swish", name=f"{name}_out")(layers.Add(name=f"{name}_add")([x, sc]))


def build_pan_strip_net() -> keras.Model:
    """Compact high-res PAN-Strip FPN (64x512x3 -> 32x256x2, ~160K params, <0.7 MB ONNX, ~1.5ms CPU)."""
    inp = keras.Input(shape=(STRIP_H, STRIP_W, 3), name="pan_strip")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="strip_rescale")(inp)

    # Stem: 64x512 -> 32x256
    x = layers.Conv2D(16, 3, strides=2, padding="same", use_bias=False, kernel_initializer="he_normal", name="s_stem_c")(x)
    x = layers.BatchNormalization(name="s_stem_bn")(x)
    s1 = layers.Activation("swish", name="s_stem_a")(x)  # 32x256x16

    # Stage 2: 32x256 -> 16x128
    x = layers.MaxPooling2D(2, name="s_pool1")(s1)
    s2 = _res_conv(x, 32, "s_enc2")  # 16x128x32

    # Stage 3: 16x128 -> 8x64 + wide horizontal dilated context (sees 5+ adjacent digits at once!)
    x = layers.MaxPooling2D(2, name="s_pool2")(s2)
    s3 = _res_conv(x, 56, "s_enc3")  # 8x64x56
    ctx = layers.Conv2D(56, (3, 5), dilation_rate=(1, 2), padding="same", use_bias=False, kernel_initializer="he_normal", name="s_ctx_c")(s3)
    ctx = layers.BatchNormalization(name="s_ctx_bn")(ctx)
    s3 = layers.Activation("swish", name="s_ctx_out")(layers.Add(name="s_ctx_add")([s3, ctx]))

    # Slim 24-ch FPN Decoder back to 32x256
    fpn_c = 24
    p3 = layers.BatchNormalization(name="s_p3_bn")(
        layers.Conv2D(fpn_c, 1, use_bias=False, kernel_initializer="he_normal", name="s_p3_lat")(s3)
    )
    l2 = layers.BatchNormalization(name="s_l2_bn")(
        layers.Conv2D(fpn_c, 1, use_bias=False, kernel_initializer="he_normal", name="s_l2_lat")(s2)
    )
    p2 = layers.Add(name="s_p2_add")([layers.UpSampling2D(2, interpolation="bilinear", name="s_up2")(p3), l2])
    p2 = layers.Activation("swish", name="s_p2_a")(
        layers.BatchNormalization(name="s_p2_sbn")(
            layers.Conv2D(fpn_c, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name="s_p2_smooth")(p2)
        )
    )

    l1 = layers.BatchNormalization(name="s_l1_bn")(
        layers.Conv2D(fpn_c, 1, use_bias=False, kernel_initializer="he_normal", name="s_l1_lat")(s1)
    )
    p1 = layers.Add(name="s_p1_add")([layers.UpSampling2D(2, interpolation="bilinear", name="s_up1")(p2), l1])
    p1 = layers.Activation("swish", name="s_p1_a")(
        layers.BatchNormalization(name="s_p1_sbn")(
            layers.Conv2D(fpn_c, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name="s_p1_smooth")(p1)
        )
    )

    out = layers.Conv2D(
        2,
        1,
        activation="sigmoid",
        bias_initializer=keras.initializers.Constant([-2.5, -1.5]),
        dtype="float32",
        name="strip_maps",
    )(p1)
    return keras.Model(inp, out, name="pan_strip_digit_detector_v1")


def _strip_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    y_pred = tf.clip_by_value(y_pred, 1e-6, 1.0 - 1e-6)
    # ch0: CenterNet penalty-reduced focal loss
    yt0, yp0 = y_true[:, :, :, 0], y_pred[:, :, :, 0]
    pos = tf.cast(yt0 >= 0.85, tf.float32)
    neg_w = tf.pow(1.0 - yt0, 4.0)
    l_pos = -tf.math.log(yp0) * tf.pow(1.0 - yp0, 2.0) * pos
    l_neg = -tf.math.log(1.0 - yp0) * tf.pow(yp0, 2.0) * neg_w * (1.0 - pos)
    l_ctr = (tf.reduce_sum(l_pos) + tf.reduce_sum(l_neg)) / tf.maximum(tf.reduce_sum(pos), 1.0)

    # ch1: BCE + Dice loss
    yt1, yp1 = y_true[:, :, :, 1], y_pred[:, :, :, 1]
    bce = -(yt1 * tf.math.log(yp1) + (1.0 - yt1) * tf.math.log(1.0 - yp1))
    inter = tf.reduce_sum(yt1 * yp1, axis=[1, 2])
    denom = tf.reduce_sum(yt1 + yp1, axis=[1, 2])
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return 1.5 * l_ctr + tf.reduce_mean(bce) + tf.reduce_mean(dice)


def _augment_strip(imgs: tf.Tensor, targets: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    b = tf.shape(imgs)[0]
    perms = tf.constant([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], dtype=tf.int32)
    p_idx = tf.random.uniform([b], 0, 6, dtype=tf.int32)
    imgs_p = tf.gather(imgs, tf.gather(perms, p_idx), axis=-1, batch_dims=1)
    use_p = tf.cast(tf.random.uniform([b, 1, 1, 1]) < 0.45, tf.float32)
    imgs = imgs * (1.0 - use_p) + imgs_p * use_p
    imgs = imgs * tf.random.uniform([b, 1, 1, 1], 0.80, 1.22) + tf.random.uniform([b, 1, 1, 1], -22.0, 22.0)
    return tf.clip_by_value(imgs, 0.0, 255.0), targets


def eval_strip_detector(model: keras.Model, xs: np.ndarray, ys: np.ndarray) -> dict[str, float]:
    preds = model.predict(xs.astype(np.float32), batch_size=32, verbose=0)
    pb = preds[:, :, :, 1] >= 0.5
    tb = ys[:, :, :, 1] >= 0.5
    fg_iou = float(np.logical_and(pb, tb).sum()) / max(float(np.logical_or(pb, tb).sum()), 1.0)

    exact_cnt = 0
    tp = fp = fn = 0
    for i in range(len(xs)):
        def peaks_of(hm: np.ndarray, thr: float) -> list[tuple[float, float]]:
            dil = cv2.dilate(hm, np.ones((3, 3), np.float32))
            ys_p, xs_p = np.where((hm == dil) & (hm >= thr))
            pts = sorted([(float(x), float(y), float(hm[y, x])) for y, x in zip(ys_p, xs_p)], key=lambda t: -t[2])
            kept = []
            for x, y, _ in pts:
                if all(math.hypot(x - kx, y - ky) >= 5.0 for kx, ky in kept):
                    kept.append((x, y))
            return kept

        gt_pts = peaks_of(ys[i, :, :, 0], 0.80)
        pr_pts = peaks_of(preds[i, :, :, 0], 0.35)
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
            if best_d <= 4.0 and best_j >= 0:
                tp += 1
                used.add(best_j)
            else:
                fp += 1
        fn += len(gt_pts) - len(used)

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-6)
    return {
        "digit_fg_iou": round(fg_iou, 4),
        "center_precision": round(prec, 4),
        "center_recall": round(rec, 4),
        "center_f1": round(f1, 4),
        "exact_digit_count_rate": round(exact_cnt / max(len(xs), 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-2 High-Res PanStripDigitNet (64x512 -> 32x256)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--font-dir", default="")
    parser.add_argument("--train-samples", type=int, default=2200)
    parser.add_argument("--val-samples", type=int, default=240)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--export-onnx", action="store_true", help="Also export .onnx right after training")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fonts = collect_strip_fonts(Path(args.font_dir) if args.font_dir else None)
    ui_fonts = [p for p in [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if os.path.exists(p)] or fonts
    cache: dict = {}

    print(f"Generating {args.train_samples} train + {args.val_samples} val high-res PAN strips (12 fonts+serif+JPEG+glare)...")
    rng_tr = np.random.default_rng(30301)
    x_tr = np.empty((args.train_samples, STRIP_H, STRIP_W, 3), dtype=np.uint8)
    y_tr = np.empty((args.train_samples, OUT_H, OUT_W, 2), dtype=np.float32)
    for i in range(args.train_samples):
        x_tr[i], y_tr[i] = make_strip_sample(fonts, ui_fonts, cache, rng_tr)

    rng_va = np.random.default_rng(30302)
    x_va = np.empty((args.val_samples, STRIP_H, STRIP_W, 3), dtype=np.uint8)
    y_va = np.empty((args.val_samples, OUT_H, OUT_W, 2), dtype=np.float32)
    for i in range(args.val_samples):
        x_va[i], y_va[i] = make_strip_sample(fonts, ui_fonts, cache, rng_va)
    print(f"Strips generated in {time.time() - t0:.1f}s")

    tf.keras.utils.set_random_seed(42)
    model = build_pan_strip_net()
    print(f"PanStripDigitNet params: {model.count_params():,}")

    steps = max(1, int(math.ceil(len(x_tr) / args.batch_size)))
    lr = keras.optimizers.schedules.CosineDecay(4e-4, steps * args.epochs, alpha=0.03, warmup_target=3.2e-3, warmup_steps=steps * 2)
    ds_tr = (
        tf.data.Dataset.from_tensor_slices((x_tr.astype(np.float32), y_tr))
        .shuffle(len(x_tr), seed=42, reshuffle_each_iteration=True)
        .batch(args.batch_size)
        .map(_augment_strip, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    ds_va = tf.data.Dataset.from_tensor_slices((x_va.astype(np.float32), y_va)).batch(args.batch_size).cache()

    class _BestW(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.best, self.w = float("inf"), None

        def on_epoch_end(self, epoch, logs=None):
            vl = float((logs or {}).get("val_loss", float("inf")))
            if vl < self.best:
                self.best, self.w = vl, self.model.get_weights()

        def on_train_end(self, logs=None):
            if self.w is not None:
                self.model.set_weights(self.w)

    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4), loss=_strip_loss)
    model.fit(ds_tr, validation_data=ds_va, epochs=args.epochs, callbacks=[_BestW()], verbose=2)

    val_metrics = eval_strip_detector(model, x_va, y_va)
    keras_path = out_dir / "pan_strip_detector_v1.keras"
    inf_m = build_pan_strip_net()
    inf_m.set_weights(model.get_weights())
    inf_m.save(keras_path)

    onnx_info = None
    if args.export_onnx:
        import onnxruntime as ort
        import tf2onnx

        onnx_path = out_dir / "pan_strip_detector_v1.onnx"
        spec = (tf.TensorSpec((None, STRIP_H, STRIP_W, 3), tf.float32, name="pan_strip"),)

        @tf.function(input_signature=spec)
        def serve(x):
            return inf_m(x, training=False)

        tf2onnx.convert.from_function(serve, input_signature=spec, opset=17, output_path=str(onnx_path))
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_n = sess.get_inputs()[0].name
        dummy = np.zeros((1, STRIP_H, STRIP_W, 3), dtype=np.float32)
        _ = sess.run(None, {in_n: dummy})
        ts = []
        for _ in range(15):
            ts0 = time.perf_counter()
            _ = sess.run(None, {in_n: dummy})
            ts.append((time.perf_counter() - ts0) * 1000.0)
        onnx_info = {
            "onnx_path": str(onnx_path),
            "onnx_size_mb": round(onnx_path.stat().st_size / 1024 / 1024, 2),
            "onnx_cpu_ms": round(float(np.median(ts)), 2),
        }

    summary = {
        "params": int(inf_m.count_params()),
        "elapsed_sec": round(time.time() - t0, 1),
        "val_metrics": val_metrics,
        "keras_path": str(keras_path),
        "onnx": onnx_info,
    }
    (out_dir / "strip_detector_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PanStripDigitNet Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
