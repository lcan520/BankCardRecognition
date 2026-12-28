#!/usr/bin/env python3
"""
RTX GPU-Accelerated PyTorch -> ONNX Trainer for Two-Stage Bank-Card Detectors (v2).

Trains BOTH stages on NVIDIA CUDA GPU (bfloat16/float16 AMP) and exports 100% drop-in NHWC ONNX models
compatible with `server/app/card_detector.py` (zero runtime dependency on PyTorch or TensorFlow):
  1. Stage-1 `card_number_detector_v1.onnx`: [N, 192, 320, 3] -> [N, 96, 160, 4]
     (card_mask, pan_band_mask, digit_center_hm, digit_fg_mask)
  2. Stage-2 `pan_strip_detector_v1.onnx`:   [N, 64, 512, 3]  -> [N, 32, 256, 2]
     (digit_center_hm, digit_fg_mask)

Domain-randomized synthetic physics explicitly targeting real-world bank card failure modes:
  - Chinese & English bank headers, circular seals, currency symbols (¥/$), mini-PANs, watermarks (=0)
  - Ultra-low-contrast / worn / uncolored 3D embossing (silver-on-silver, blue-on-blue, yellow, purple)
  - Bold crossing ribbons, gold swirl lines, diamond sunburst glare, world-map coastlines, cartoon/pixel art
  - Portrait / vertical-format cards, compact lower-left PANs, 12/15/16/18/19-digit layouts, tight serif pairs
  - Low-res JPEG thumbnail degradation, directional lens-flare glare, split half-card shadows, desk clutter.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path

# Allow borrowing cv2 / onnx / onnxruntime from server/.venv when running via a CUDA PyTorch venv
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SERVER_SITE = _REPO_ROOT / "server" / ".venv" / "Lib" / "site-packages"
if _SERVER_SITE.exists() and str(_SERVER_SITE) not in sys.path:
    sys.path.append(str(_SERVER_SITE))

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset


S1_IN_H, S1_IN_W = 192, 320
S1_OUT_H, S1_OUT_W = 96, 160
S2_IN_H, S2_IN_W = 64, 512
S2_OUT_H, S2_OUT_W = 32, 256
CANON_W, CANON_H = 640, 404

BANK_NAMES_EN = [
    "CHINA CONSTRUCTION BANK",
    "ICBC · PEONY CARD",
    "BANK OF CHINA",
    "CMB · UNIONPAY",
    "CHINA EVERBRIGHT BANK",
    "AGRICULTURAL BANK OF CHINA",
    "BANK OF COMMUNICATIONS",
    "GLOBAL FINTECH BANK",
    "HSBC PREMIER",
    "PLATINUM DEBIT",
]

BANK_NAMES_CN = [
    "中国工商银行",
    "中国建设银行",
    "中国农业银行",
    "中国银行",
    "招商银行",
    "中国光大银行",
    "交通银行",
    "中国邮政储蓄银行",
    "兴业银行",
    "平安银行",
    "储蓄卡",
    "借记卡",
    "白金卡",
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

NETWORK_LABELS = ["UNIONPAY", "VISA", "MasterCard", "AMEX", "JCB", "QuickPass", "DEBIT"]

CARD_PALETTES = [
    ((22, 68, 178), (14, 116, 144)),     # deep blue-teal
    ((15, 23, 42), (51, 65, 85)),        # dark slate
    ((153, 27, 27), (220, 38, 38)),      # crimson red
    ((178, 142, 62), (232, 202, 122)),   # metallic gold (ICBC)
    ((215, 185, 108), (245, 228, 172)),  # champagne gold
    ((238, 232, 214), (248, 244, 232)),  # cream ivory (CCB)
    ((218, 224, 232), (242, 246, 250)),  # bright silver-white
    ((165, 208, 172), (128, 188, 148)),  # mint green embossed
    ((22, 101, 52), (34, 150, 95)),      # emerald green
    ((67, 56, 202), (126, 34, 206)),     # royal purple
    ((95, 76, 138), (142, 118, 182)),    # worn muted purple
    ((238, 198, 52), (246, 222, 108)),   # bright yellow/orange
    ((30, 88, 175), (72, 145, 225)),     # medium blue (blue-on-blue emboss)
    ((172, 178, 186), (206, 212, 218)),  # flat silver-grey (silver-on-silver)
    ((34, 34, 38), (72, 75, 82)),        # matte black/charcoal
    ((13, 148, 136), (14, 165, 233)),    # cyan-teal
]


def _win_font_roots() -> list[Path]:
    return [Path(r"C:\Windows\Fonts"), Path("/mnt/c/Windows/Fonts"), Path("/usr/share/fonts")]


def collect_fonts(font_dir: Path | None) -> tuple[list[str], list[str], list[str]]:
    """Return (pan_fonts, ui_en_fonts, ui_cn_fonts)."""
    pan_pool: list[str] = []
    if font_dir and font_dir.exists():
        for fn, w in [
            ("Farrington7B.ttf", 7),
            ("Farrington7BN.ttf", 5),
            ("Farrington7BW.ttf", 5),
            ("OCRABold.ttf", 6),
            ("OCRA.ttf", 4),
            ("OCRB.ttf", 5),
            ("ocrbI.ttf", 2),
            ("ocrbIII.ttf", 2),
        ]:
            fp = font_dir / fn
            if fp.exists():
                pan_pool.extend([str(fp)] * w)

    sys_pan = [
        ("timesbd.ttf", 5),
        ("times.ttf", 4),
        ("georgiab.ttf", 4),
        ("cambriab.ttf", 3),
        ("OCRAEXT.TTF", 5),
        ("consolab.ttf", 5),
        ("courbd.ttf", 3),
        ("arialbd.ttf", 3),
        ("segoeuib.ttf", 2),
        ("bahnschrift.ttf", 2),
    ]
    ui_en: list[str] = []
    ui_cn: list[str] = []
    for root in _win_font_roots():
        if not root.exists():
            continue
        for fn, w in sys_pan:
            fp = root / fn
            if fp.exists():
                pan_pool.extend([str(fp)] * w)
        for fn in ["arialbd.ttf", "segoeuib.ttf", "consolab.ttf", "arial.ttf"]:
            fp = root / fn
            if fp.exists() and str(fp) not in ui_en:
                ui_en.append(str(fp))
        for fn in ["msyhbd.ttc", "simhei.ttf", "msyh.ttc", "simsun.ttc"]:
            fp = root / fn
            if fp.exists() and str(fp) not in ui_cn:
                ui_cn.append(str(fp))

    if not pan_pool:
        raise RuntimeError("No usable TrueType fonts found.")
    if not ui_en:
        ui_en = pan_pool[:3]
    if not ui_cn:
        ui_cn = ui_en
    return pan_pool, ui_en, ui_cn


def _get_font(cache: dict, path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in cache:
        cache[key] = ImageFont.truetype(path, size)
    return cache[key]


def _random_pan(rng: np.random.Generator) -> str:
    p = rng.random()
    if p < 0.38:
        groups = [4, 4, 4, 4]
    elif p < 0.65:
        groups = [4, 4, 4, 4, 3]
    elif p < 0.74:
        groups = [6, 13]
    elif p < 0.82:
        groups = [4, 6, 5]
    elif p < 0.89:
        groups = [4, 4, 4, 4, 2]
    elif p < 0.94:
        groups = [4, 4, 4]  # legacy 12-digit cards
    else:
        groups = [16]
    # Include frequent repeated digits ('0000', '2000', '1123') just like real Chinese bank cards!
    parts = []
    for gi, g in enumerate(groups):
        if gi == 0 and g >= 4 and rng.random() < 0.55:
            prefix = rng.choice(["6217", "6222", "6225", "6226", "6228", "6214", "4532", "5412", "4000", "3743"])
            rest = "".join(str(int(d)) for d in rng.integers(0, 10, size=max(0, g - len(prefix))))
            parts.append((prefix + rest)[:g])
        elif rng.random() < 0.25 and g >= 4:
            d0 = str(int(rng.integers(0, 10)))
            parts.append(d0 + "0" * (g - 1))
        else:
            parts.append("".join(str(int(d)) for d in rng.integers(0, 10, size=g)))
    return " ".join(parts)


def _draw_distractor_artwork(
    od: ImageDraw.ImageDraw,
    w: int,
    h: int,
    c1: np.ndarray,
    rng: np.random.Generator,
    hard: bool = False,
) -> None:
    """Render diverse real-world card graphics: ribbons, swirls, sunbursts, world-map lines, pixel blocks, relief."""
    mode = rng.random()
    if mode < 0.25:
        # Monochrome / subtle relief curves (dragon / emblem / globe behind PAN)
        for _ in range(int(rng.integers(5, 13))):
            delta = int(rng.choice([-32, -20, 20, 32]))
            col = tuple(int(np.clip(v + delta, 0, 255)) for v in c1) + (int(rng.integers(45, 115)),)
            x0, y0 = int(rng.integers(-60, w)), int(rng.integers(-50, h))
            rad = int(rng.integers(40, 200))
            if rng.random() < 0.6:
                od.arc((x0, y0, x0 + rad, y0 + rad), int(rng.integers(0, 180)), int(rng.integers(180, 360)), fill=col, width=int(rng.integers(3, 9)))
            else:
                od.ellipse((x0, y0, x0 + rad, y0 + rad), fill=col)
    elif mode < 0.48:
        # Bold crossing ribbon / wave / gold swirl curves cutting straight across the PAN row!
        n_lines = int(rng.integers(3, 9))
        for _ in range(n_lines):
            col = (int(rng.integers(20, 245)), int(rng.integers(20, 245)), int(rng.integers(20, 245)), int(rng.integers(60, 165)))
            y1 = int(rng.integers(0, h))
            y2 = int(rng.integers(0, h))
            od.line((0, y1, w, y2), fill=col, width=int(rng.integers(4, 22)))
        # Optional bright sunburst rays / geometric diamond facets
        if hard or rng.random() < 0.5:
            cx, cy = int(rng.integers(w // 4, 3 * w // 4)), int(rng.integers(h // 3, 2 * h // 3))
            for k in range(int(rng.integers(4, 10))):
                ang = k * (2 * math.pi / 8.0) + rng.uniform(-0.2, 0.2)
                pts = [(cx, cy), (int(cx + math.cos(ang) * w), int(cy + math.sin(ang) * w)), (int(cx + math.cos(ang + 0.22) * w), int(cy + math.sin(ang + 0.22) * w))]
                od.polygon(pts, fill=(255, 255, 255, int(rng.integers(28, 80))))
    elif mode < 0.72:
        # Multicolored pixel blocks / cartoon clutter / holographic ovals
        for _ in range(int(rng.integers(8, 22))):
            col = (int(rng.integers(15, 248)), int(rng.integers(15, 248)), int(rng.integers(15, 248)), int(rng.integers(40, 125)))
            x0, y0 = int(rng.integers(-30, w)), int(rng.integers(-30, h))
            bw, bh = int(rng.integers(24, 140)), int(rng.integers(20, 110))
            if rng.random() < 0.55:
                od.rectangle((x0, y0, x0 + bw, y0 + bh), fill=col)
            else:
                od.ellipse((x0, y0, x0 + bw, y0 + bh), fill=col, outline=(255, 255, 255, 65), width=2)
    else:
        # Subtle glossy arcs + fine world-map / guilloche contours
        for _ in range(int(rng.integers(3, 8))):
            col = (int(rng.integers(30, 240)), int(rng.integers(30, 240)), int(rng.integers(30, 240)), int(rng.integers(35, 95)))
            pts = [(int(rng.integers(0, w)), int(rng.integers(0, h))) for _ in range(int(rng.integers(4, 7)))]
            od.line(pts, fill=col, width=int(rng.integers(2, 6)))


def _composite_pan_digits(
    base_rgb: np.ndarray,
    pan_mask: np.ndarray,
    pan_y_lo: int,
    pan_y_hi: int,
    rng: np.random.Generator,
    force_hard: bool = False,
) -> np.ndarray:
    """Apply realistic flat, metallic 3D foil, or worn ultra-low-contrast uncolored embossing."""
    h, w = base_rgb.shape[:2]
    alpha = cv2.GaussianBlur(pan_mask.astype(np.float32) / 255.0, (3, 3), 0.60)
    local_lum = float(base_rgb[max(0, pan_y_lo) : min(h, pan_y_hi), :, :].mean())
    style_p = rng.random()

    if style_p < 0.34 or (force_hard and rng.random() < 0.45):
        # Ultra-low-contrast / uncolored / worn plastic 3D embossed relief!
        # Covers silver-on-silver, gold-on-yellow, blue-on-blue, purple-on-purple, mint green!
        shift = float(rng.choice([2, 3]))
        dx = float(rng.choice([-shift, shift]))
        dy = float(rng.choice([-shift, shift]))
        hi = np.clip(alpha - cv2.warpAffine(alpha, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h)), 0, 1)
        sh = np.clip(cv2.warpAffine(alpha, np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h)) - alpha, 0, 1)
        # Wide contrast range: from very faint worn (26..58) up to crisp uncolored plastic (60..130)
        is_faint = rng.random() < 0.55
        hi_str = rng.uniform(26, 62) if is_faint else rng.uniform(62, 130)
        sh_str = rng.uniform(24, 58) if is_faint else rng.uniform(58, 125)
        face_delta = rng.uniform(-16, 18)
        out = base_rgb * (1.0 - alpha[..., None]) + np.clip(base_rgb + face_delta, 8, 248) * alpha[..., None]
        # Optional patchy worn-off foil sheen on half of digits
        if rng.random() < 0.40:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            wear = np.clip(0.35 + 0.65 * np.sin(xx / max(w, 1) * rng.uniform(3, 9) + rng.uniform(0, 6.28)), 0.15, 1.0)[..., None]
            foil = np.full(3, 225.0 if local_lum < 160 else 195.0, dtype=np.float32)
            out = out * (1.0 - alpha[..., None] * wear * 0.35) + foil * (alpha[..., None] * wear * 0.35)
        out = out + hi[..., None] * hi_str - sh[..., None] * sh_str
        return np.clip(out, 0, 255).astype(np.uint8)

    if style_p < 0.70:
        # 3D metallic silver/gold/white/black embossed with crisp dark outline + bevel shadow
        dx, dy = float(rng.choice([-3, -2, -1, 1, 2, 3])), float(rng.choice([1, 2, 3]))
        sh = cv2.GaussianBlur(cv2.warpAffine(alpha, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h)), (5, 5), 1.2)
        hi = np.clip(alpha - cv2.warpAffine(alpha, np.float32([[1, 0, -1], [0, 1, -1]]), (w, h)), 0, 1)
        outline = np.clip(cv2.dilate(alpha, np.ones((3, 3), np.float32)) - alpha, 0, 1)
        if local_lum < 175 or rng.random() < 0.35:
            inks = [(248, 250, 252), (222, 228, 236), (242, 214, 130), (212, 182, 102)]
        else:
            inks = [(28, 34, 46), (175, 145, 75), (218, 214, 204)]
        ink = np.array(inks[rng.integers(len(inks))], dtype=np.float32)
        out = base_rgb * (1.0 - sh[..., None] * rng.uniform(0.32, 0.68))
        out = out * (1.0 - outline[..., None] * rng.uniform(0.25, 0.68))
        out = out * (1.0 - alpha[..., None]) + ink * alpha[..., None] + hi[..., None] * rng.uniform(25, 78)
        return np.clip(out, 0, 255).astype(np.uint8)

    # Clean flat-printed (crisp dark serif on light/cream/green, or crisp white on dark/blue/red/portrait)
    use_light = (local_lum < 152) or (local_lum < 185 and rng.random() < 0.35)
    ink = np.full(3, rng.uniform(228, 254), dtype=np.float32) if use_light else np.full(3, rng.uniform(8, 52), dtype=np.float32)
    out = base_rgb * (1.0 - alpha[..., None]) + ink * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _make_desk_bg(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    style = rng.random()
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if style < 0.28:
        # Solid/gradient matte desk
        base = rng.uniform(16, 240, 3).astype(np.float32)
        end = np.clip(base + rng.uniform(-45, 45, 3), 0, 255)
        t = np.clip(xx / max(w - 1, 1) * math.cos(rng.uniform(0, 6.28)) + yy / max(h - 1, 1) * 0.5, 0, 1)[..., None]
        bg = base * (1 - t) + end * t
    elif style < 0.52:
        # Wood grain / warm tabletop / skin-hand tones
        base = np.array([rng.uniform(95, 205), rng.uniform(68, 165), rng.uniform(42, 125)], dtype=np.float32)
        wave = np.sin(yy * rng.uniform(0.05, 0.18) + np.sin(xx * 0.02) * 3.0)[..., None] * rng.uniform(8, 26)
        bg = np.clip(base + wave + rng.normal(0, 5.0, (h, w, 3)), 0, 255)
    elif style < 0.76:
        # Dark laptop keyboard / grid pattern (like guai_11!)
        bg = np.full((h, w, 3), rng.uniform(18, 58, 3), dtype=np.float32)
        kx, ky = int(rng.integers(38, 68)), int(rng.integers(32, 54))
        for yk in range(4, h - ky, ky + 6):
            for xk in range(4, w - kx, kx + 6):
                val = rng.uniform(28, 72)
                bg[yk : yk + ky, xk : xk + kx, :] = val
        bg += rng.normal(0, 4.0, (h, w, 3))
    else:
        # Cluttered patterned cloth / marble / notebook / papers
        base = rng.uniform(40, 225, 3).astype(np.float32)
        bg = np.full((h, w, 3), base, dtype=np.float32) + rng.normal(0, rng.uniform(6, 15), (h, w, 3))
        img_u8 = np.clip(bg, 0, 255).astype(np.uint8)
        for _ in range(int(rng.integers(3, 9))):
            c = tuple(int(v) for v in rng.integers(18, 242, 3))
            p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.rectangle(img_u8, p1, p2, c, -1)
        bg = img_u8.astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _transform_pts(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    pts_h = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float32)], axis=1)
    tr = (M @ pts_h.T).T
    return tr[:, :2] / np.maximum(tr[:, 2:3], 1e-6)


# ==============================================================================
# STAGE-1 DATA GENERATOR (192x320 -> 96x160x4)
# ==============================================================================
def render_stage1_card(
    pan_fonts: list[str],
    ui_en: list[str],
    ui_cn: list[str],
    font_cache: dict,
    rng: np.random.Generator,
    portrait: bool = False,
    force_hard: bool = False,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Render a photorealistic landscape (640x404) or portrait (404x640) bank card with exact digit bboxes."""
    w, h = (CANON_H, CANON_W) if portrait else (CANON_W, CANON_H)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if rng.random() < 0.84:
        ca, cb = CARD_PALETTES[rng.integers(len(CARD_PALETTES))]
        c1 = np.clip(np.array(ca, dtype=np.float32) + rng.uniform(-22, 22, 3), 0, 255)
        c2 = np.clip(np.array(cb, dtype=np.float32) + rng.uniform(-22, 22, 3), 0, 255)
    else:
        c1 = rng.uniform(18, 242, 3).astype(np.float32)
        c2 = np.clip(c1 + rng.uniform(-75, 75, 3), 0, 255)

    ang = rng.uniform(0, 2 * math.pi)
    t = np.clip(((xx / w - 0.5) * math.cos(ang) + (yy / h - 0.5) * math.sin(ang)) + 0.5, 0, 1)[..., None]
    bg = c1 * (1 - t) + c2 * t
    if rng.random() < 0.45:
        bg += rng.normal(0, rng.uniform(1.5, 5.5), (h, 1, 1))

    card_pil = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    _draw_distractor_artwork(od, w, h, c1, rng, hard=force_hard)

    bg_lum = float(bg.mean())
    ui_ink = (248, 250, 252, int(rng.integers(185, 248))) if bg_lum < 145 else (22, 28, 40, int(rng.integers(180, 245)))

    # Realistic EMV chip
    if rng.random() < 0.85:
        cx = int(rng.integers(int(w * 0.07), int(w * 0.16)))
        cy = int(rng.integers(int(h * 0.24), int(h * 0.36)))
        cw_c, ch_c = int(rng.integers(54, 78)), int(rng.integers(42, 58))
        chip_col = (238, 195, 76, 255) if rng.random() < 0.72 else (208, 214, 222, 255)
        od.rounded_rectangle((cx, cy, cx + cw_c, cy + ch_c), radius=8, fill=chip_col, outline=(105, 65, 20, 145), width=2)
        od.rectangle((cx + cw_c // 4, cy, cx + 3 * cw_c // 4, cy + ch_c), outline=(105, 65, 20, 110), width=2)
        od.line((cx, cy + ch_c // 2, cx + cw_c, cy + ch_c // 2), fill=(105, 65, 20, 110), width=2)

    # Authentic Chinese & English bank headers (explicitly pan_band=0 so headers NEVER steal PAN!)
    en_fp = ui_en[rng.integers(len(ui_en))]
    cn_fp = ui_cn[rng.integers(len(ui_cn))]
    if rng.random() < 0.88:
        if rng.random() < 0.65:
            cn_txt = BANK_NAMES_CN[rng.integers(len(BANK_NAMES_CN))]
            od.text((int(rng.integers(24, int(w * 0.18))), int(rng.integers(18, int(h * 0.12)))), cn_txt, fill=ui_ink, font=_get_font(font_cache, cn_fp, int(rng.integers(20, 32))))
        else:
            od.text((int(rng.integers(24, int(w * 0.15))), int(rng.integers(20, int(h * 0.14)))), BANK_NAMES_EN[rng.integers(len(BANK_NAMES_EN))], fill=ui_ink, font=_get_font(font_cache, en_fp, int(rng.integers(16, 24))))
    if rng.random() < 0.82:
        exp_str = f"VALID THRU {int(rng.integers(1,13)):02d}/{int(rng.integers(24,35)):02d}"
        od.text((int(rng.integers(int(w * 0.10), int(w * 0.45))), int(rng.integers(int(h * 0.76), int(h * 0.86)))), exp_str, fill=ui_ink, font=_get_font(font_cache, en_fp, int(rng.integers(13, 19))))
    if rng.random() < 0.75:
        od.text((int(rng.integers(int(w * 0.08), int(w * 0.25))), int(rng.integers(int(h * 0.86), int(h * 0.93)))), HOLDER_NAMES[rng.integers(len(HOLDER_NAMES))], fill=ui_ink, font=_get_font(font_cache, en_fp, int(rng.integers(13, 19))))
    if rng.random() < 0.82:
        od.text((int(rng.integers(int(w * 0.66), int(w * 0.80))), int(rng.integers(int(h * 0.80), int(h * 0.90)))), NETWORK_LABELS[rng.integers(len(NETWORK_LABELS))], fill=ui_ink, font=_get_font(font_cache, en_fp, int(rng.integers(15, 22))))
    if rng.random() < 0.30:
        # Numeric hotline / mini-BIN distractor
        od.text((int(rng.integers(int(w * 0.55), int(w * 0.76))), int(rng.integers(int(h * 0.10), int(h * 0.18)))), f"955{int(rng.integers(10,99))}", fill=ui_ink, font=_get_font(font_cache, en_fp, 16))
    if rng.random() < 0.30:
        # Decorative circular seal (e.g., 储蓄) near right side
        sx_s, sy_s = int(rng.uniform(w * 0.76, w * 0.88)), int(rng.uniform(h * 0.46, h * 0.68))
        sr = int(rng.integers(16, 26))
        od.ellipse((sx_s - sr, sy_s - sr, sx_s + sr, sy_s + sr), outline=(195, 38, 38, 175), width=3)
        od.text((sx_s - sr // 2, sy_s - sr // 2), "储", fill=(195, 38, 38, 175), font=_get_font(font_cache, cn_fp, max(12, sr)))

    base_rgb = np.array(Image.alpha_composite(card_pil, ov).convert("RGB"), dtype=np.float32)

    # Render main PAN string (supports full-width, compact lower-left, 12-19 digits, portrait horizontal PAN!)
    pan_str = _random_pan(rng)
    pan_fp = pan_fonts[rng.integers(len(pan_fonts))]
    n_chars = len(pan_str)
    if portrait:
        base_fsize = int(rng.integers(18, 28))
    elif rng.random() < 0.18:
        # Compact lower-left flat PAN (like tuan_mc.jpg!)
        base_fsize = int(rng.integers(19, 27))
    else:
        base_fsize = int(rng.integers(27, 40)) if n_chars <= 20 else int(rng.integers(23, 34))
    font = _get_font(font_cache, pan_fp, base_fsize)
    stroke_w = int(rng.choice([0, 0, 1]))

    tmp_draw = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    char_advs = []
    extra_sp_max = 1.6 if rng.random() < 0.35 else 4.8
    for ch in pan_str:
        if ch == " ":
            char_advs.append(float(base_fsize) * float(rng.uniform(0.30, 0.62)))
        else:
            bb = tmp_draw.textbbox((0, 0), ch, font=font, stroke_width=stroke_w)
            char_advs.append(max(float(bb[2] - bb[0]) + float(rng.uniform(0.5, extra_sp_max)), float(base_fsize) * 0.40))
    total_w = sum(char_advs)
    max_span = w - int(rng.integers(28, 72))
    if total_w > max_span:
        sc = max_span / total_w
        base_fsize = max(14, int(base_fsize * sc))
        font = _get_font(font_cache, pan_fp, base_fsize)
        char_advs = [a * sc for a in char_advs]
        total_w = sum(char_advs)

    pan_x0 = int(rng.uniform(16, min(int(w * 0.18), max(18, int(w - total_w - 16)))))
    pan_y0 = int(rng.uniform(int(h * 0.42), int(h * 0.72)))

    pan_mask = np.zeros((h, w), dtype=np.uint8)
    digit_boxes: list[tuple[int, int, int, int]] = []
    cursor_x = float(pan_x0)
    for ch, adv in zip(pan_str, char_advs):
        if ch != " ":
            single = Image.new("L", (80, 80), 0)
            sdraw = ImageDraw.Draw(single)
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

    out = _composite_pan_digits(base_rgb, pan_mask, pan_y0 - 8, pan_y0 + 48, rng, force_hard=force_hard)
    return out, digit_boxes


def make_stage1_sample(
    pan_fonts: list[str],
    ui_en: list[str],
    ui_cn: list[str],
    font_cache: dict,
    rng: np.random.Generator,
    force_hard: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    # 7% negative non-card scene
    if rng.random() < 0.07:
        if rng.random() < 0.35:
            val = float(rng.uniform(12, 248))
            img = np.clip(np.full((S1_IN_H, S1_IN_W, 3), val, dtype=np.float32) + rng.normal(0, 4.0, (S1_IN_H, S1_IN_W, 3)), 0, 255).astype(np.uint8)
        else:
            img = _make_desk_bg(S1_IN_H, S1_IN_W, rng)
            if rng.random() < 0.5:
                pil = Image.fromarray(img)
                dr = ImageDraw.Draw(pil)
                col = (240, 240, 240) if img.mean() < 128 else (28, 28, 28)
                dr.text((int(rng.integers(10, 120)), int(rng.integers(15, 130))), BANK_NAMES_CN[rng.integers(len(BANK_NAMES_CN))], fill=col, font=_get_font(font_cache, ui_cn[0], 18))
                img = np.array(pil)
        return img, np.zeros((S1_OUT_H, S1_OUT_W, 4), dtype=np.float32)

    is_portrait = rng.random() < 0.12
    card_rgb, digit_boxes = render_stage1_card(pan_fonts, ui_en, ui_cn, font_cache, rng, portrait=is_portrait, force_hard=force_hard)
    ch, cw = card_rgb.shape[:2]

    if is_portrait:
        # Either letterboxed portrait card (matching _pad_portrait_aspect!) OR lying on desk
        canvas_w, canvas_h = 960, 576
        if rng.random() < 0.65:
            border_col = np.median(card_rgb[:, [0, cw - 1], :].reshape(-1, 3), axis=0).astype(np.uint8)
            scene = np.full((canvas_h, canvas_w, 3), border_col, dtype=np.uint8)
            sc = float(canvas_h) / float(ch) * float(rng.uniform(0.92, 1.0))
            tw, th = cw * sc, ch * sc
            cx, cy = canvas_w * 0.5 + rng.uniform(-18, 18), canvas_h * 0.5
            ang_rad = math.radians(float(rng.uniform(-4.0, 4.0)))
        else:
            scene = _make_desk_bg(canvas_h, canvas_w, rng)
            sc = float(canvas_h) / float(ch) * float(rng.uniform(0.62, 0.90))
            tw, th = cw * sc, ch * sc
            cx = float(rng.uniform(tw * 0.55 + 20, canvas_w - tw * 0.55 - 20))
            cy = float(rng.uniform(th * 0.52 + 8, canvas_h - th * 0.52 - 8))
            ang_rad = math.radians(float(rng.uniform(-10.0, 10.0)))
        src_pts = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], dtype=np.float32)
        ca, sa = math.cos(ang_rad), math.sin(ang_rad)
        corners = np.array([[-tw / 2, -th / 2], [tw / 2, -th / 2], [tw / 2, th / 2], [-tw / 2, th / 2]], dtype=np.float32)
        rot = np.stack([corners[:, 0] * ca - corners[:, 1] * sa, corners[:, 0] * sa + corners[:, 1] * ca], axis=1)
        dst_pts = np.clip(rot + np.array([cx, cy], dtype=np.float32), [2, 2], [canvas_w - 3, canvas_h - 3]).astype(np.float32)
        M = cv2.getPerspectiveTransform(src_pts, dst_pts).astype(np.float32)
        warped = cv2.warpPerspective(card_rgb, M, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR)
        pmask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        cv2.fillConvexPoly(pmask, dst_pts.astype(np.int32), 255)
        scene[pmask > 0] = warped[pmask > 0]
    else:
        on_desk = rng.random() < (0.60 if force_hard else 0.52)
        if not on_desk:
            canvas_w, canvas_h = cw, ch
            ang = float(rng.uniform(-10.0, 10.0)) if rng.random() < 0.50 else 0.0
            scale = float(rng.uniform(0.92, 1.03))
            M2 = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), ang, scale)
            M2[0, 2] += float(rng.uniform(-8, 8))
            M2[1, 2] += float(rng.uniform(-6, 6))
            M = np.vstack([M2, [0.0, 0.0, 1.0]]).astype(np.float32)
            scene = cv2.warpPerspective(card_rgb, M, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            canvas_w, canvas_h = 960, 576
            scene = _make_desk_bg(canvas_h, canvas_w, rng)
            src_pts = np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], dtype=np.float32)
            card_s = float(rng.uniform(0.50, 0.94))
            tw, th = cw * card_s, ch * card_s
            cx = float(rng.uniform(tw * 0.52 + 8, canvas_w - tw * 0.52 - 8))
            cy = float(rng.uniform(th * 0.52 + 8, canvas_h - th * 0.52 - 8))
            ang_rad = math.radians(float(rng.uniform(-14.0, 14.0)))
            ca, sa = math.cos(ang_rad), math.sin(ang_rad)
            corners = np.array([[-tw / 2, -th / 2], [tw / 2, -th / 2], [tw / 2, th / 2], [-tw / 2, th / 2]], dtype=np.float32)
            rot = np.stack([corners[:, 0] * ca - corners[:, 1] * sa, corners[:, 0] * sa + corners[:, 1] * ca], axis=1)
            jitter = rng.uniform(-0.07, 0.07, size=(4, 2)).astype(np.float32) * np.array([tw, th], dtype=np.float32)
            dst_pts = np.clip(rot + np.array([cx, cy], dtype=np.float32) + jitter, [3, 3], [canvas_w - 4, canvas_h - 4]).astype(np.float32)
            M = cv2.getPerspectiveTransform(src_pts, dst_pts).astype(np.float32)
            warped = cv2.warpPerspective(card_rgb, M, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR)
            pmask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
            cv2.fillConvexPoly(pmask, dst_pts.astype(np.int32), 255)
            sh_mask = cv2.GaussianBlur(cv2.warpAffine(pmask.astype(np.float32) / 255.0, np.float32([[1, 0, 8], [0, 1, 10]]), (canvas_w, canvas_h)), (15, 15), 5.0)
            scene = np.clip(scene.astype(np.float32) * (1.0 - sh_mask[..., None] * 0.35), 0, 255).astype(np.uint8)
            scene[pmask > 0] = warped[pmask > 0]
            # Optional phone camera watermark in bottom-left corner (like guai_02!)
            if rng.random() < 0.15:
                pil_s = Image.fromarray(scene)
                ImageDraw.Draw(pil_s).text((18, canvas_h - 32), "SHOT ON MI 10  AI CAMERA", fill=(245, 245, 245), font=_get_font(font_cache, ui_en[0], 18))
                scene = np.array(pil_s)

    # Camera degradations
    img_in = cv2.resize(scene, (S1_IN_W, S1_IN_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    yy, xx = np.mgrid[0:S1_IN_H, 0:S1_IN_W].astype(np.float32)
    if force_hard or rng.random() < 0.45:
        ang_s = rng.uniform(0, 6.28)
        ramp = (xx / S1_IN_W - 0.5) * math.cos(ang_s) + (yy / S1_IN_H - 0.5) * math.sin(ang_s)
        img_in *= np.clip(1.0 + ramp * rng.uniform(0.32, 0.85), 0.38, 1.30)[..., None]
    if force_hard or rng.random() < 0.45:
        gx, gy = rng.uniform(20, S1_IN_W - 20), rng.uniform(20, S1_IN_H - 20)
        rad = rng.uniform(26, 88)
        img_in += np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * rad * rad))[..., None] * rng.uniform(30, 92)
    img_u8 = np.clip(img_in, 0, 255).astype(np.uint8)
    if rng.random() < 0.28:
        q = int(rng.integers(36, 82))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            img_u8 = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if rng.random() < 0.40:
        img_u8 = cv2.GaussianBlur(img_u8, (3, 3), rng.uniform(0.35, 1.0))
    if rng.random() < 0.50:
        img_u8 = np.clip(img_u8.astype(np.float32) + rng.normal(0, rng.uniform(1.5, 7.0), img_u8.shape), 0, 255).astype(np.uint8)

    # Exact (96, 160, 4) target
    S = np.array([[S1_OUT_W / float(canvas_w), 0, 0], [0, S1_OUT_H / float(canvas_h), 0], [0, 0, 1]], dtype=np.float32)
    T = S @ M
    target = np.zeros((S1_OUT_H, S1_OUT_W, 4), dtype=np.float32)
    card_pts_out = _transform_pts(np.array([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]], dtype=np.float32), T)
    ch0 = np.zeros((S1_OUT_H, S1_OUT_W), dtype=np.uint8)
    cv2.fillConvexPoly(ch0, np.round(card_pts_out).astype(np.int32), 255)
    target[:, :, 0] = ch0.astype(np.float32) / 255.0

    if digit_boxes:
        bx0, by0 = min(b[0] for b in digit_boxes) - 8, min(b[1] for b in digit_boxes) - 5
        bx1, by1 = max(b[2] for b in digit_boxes) + 8, max(b[3] for b in digit_boxes) + 5
        pan_pts = _transform_pts(np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float32), T)
        ch1 = np.zeros((S1_OUT_H, S1_OUT_W), dtype=np.uint8)
        cv2.fillConvexPoly(ch1, np.round(pan_pts).astype(np.int32), 255)
        target[:, :, 1] = ch1.astype(np.float32) / 255.0

        oy, ox = np.mgrid[0:S1_OUT_H, 0:S1_OUT_W].astype(np.float32)
        ch2 = np.zeros((S1_OUT_H, S1_OUT_W), dtype=np.float32)
        ch3 = np.zeros((S1_OUT_H, S1_OUT_W), dtype=np.uint8)
        centers = np.array([[0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])] for b in digit_boxes], dtype=np.float32)
        centers_out = _transform_pts(centers, T)
        if len(centers_out) >= 2:
            dists = [math.hypot(centers_out[k + 1, 0] - centers_out[k, 0], centers_out[k + 1, 1] - centers_out[k, 1]) for k in range(len(centers_out) - 1)]
            sigma = float(np.clip(float(np.percentile(dists, 20)) * 0.22, 0.90, 1.50))
        else:
            sigma = 1.35
        for (x0, y0, x1, y1), (cx_o, cy_o) in zip(digit_boxes, centers_out):
            g = np.exp(-((ox - cx_o) ** 2 + (oy - cy_o) ** 2) / (2.0 * sigma * sigma))
            ch2 = np.maximum(ch2, g)
            q_out = _transform_pts(np.array([[x0 + 1, y0], [max(x0 + 2, x1 - 1), y0], [max(x0 + 2, x1 - 1), y1], [x0 + 1, y1]], dtype=np.float32), T)
            cv2.fillConvexPoly(ch3, np.round(q_out).astype(np.int32), 255)
        target[:, :, 2] = ch2
        target[:, :, 3] = ch3.astype(np.float32) / 255.0

    return img_u8, target


# ==============================================================================
# STAGE-2 DATA GENERATOR (64x512 -> 32x256x2)
# ==============================================================================
def make_stage2_strip(
    pan_fonts: list[str],
    ui_en: list[str],
    ui_cn: list[str],
    font_cache: dict,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    H, W = 128, 1024
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if rng.random() < 0.85:
        ca, cb = CARD_PALETTES[rng.integers(len(CARD_PALETTES))]
        c1 = np.clip(np.array(ca, dtype=np.float32) + rng.uniform(-18, 18, 3), 0, 255)
        c2 = np.clip(np.array(cb, dtype=np.float32) + rng.uniform(-18, 18, 3), 0, 255)
    else:
        c1 = rng.uniform(22, 246, 3).astype(np.float32)
        c2 = np.clip(c1 + rng.uniform(-65, 65, 3), 0, 255)

    ang = rng.uniform(0, 2 * math.pi)
    t = np.clip(((xx / W - 0.5) * math.cos(ang) + (yy / H - 0.5) * math.sin(ang)) + 0.5, 0, 1)[..., None]
    bg = c1 * (1.0 - t) + c2 * t
    if rng.random() < 0.45:
        bg += rng.normal(0, rng.uniform(1.5, 5.5), (H, 1, 1))

    # Optional studio/desk margin on left/right
    margin_l = int(rng.integers(0, 65)) if rng.random() < 0.35 else 0
    margin_r = int(rng.integers(0, 65)) if rng.random() < 0.35 else 0
    if margin_l > 0 or margin_r > 0:
        dc = rng.uniform(210, 252, 3).astype(np.float32) if rng.random() < 0.55 else rng.uniform(18, 95, 3).astype(np.float32)
        if margin_l > 0:
            bg[:, :margin_l, :] = dc
        if margin_r > 0:
            bg[:, W - margin_r :, :] = dc

    pil = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    _draw_distractor_artwork(od, W, H, c1, rng, hard=(rng.random() < 0.5))

    en_fp = ui_en[rng.integers(len(ui_en))]
    cn_fp = ui_cn[rng.integers(len(ui_cn))]
    bg_lum = float(bg.mean())
    ui_ink = (244, 248, 252, int(rng.integers(175, 245))) if bg_lum < 140 else (24, 30, 42, int(rng.integers(175, 245)))

    # 8% pure NEGATIVE distractor strips (Chinese/English bank headers, seals, clutter -> target ALL ZEROS!)
    if rng.random() < 0.08:
        if rng.random() < 0.65:
            od.text((int(rng.integers(40, 240)), int(rng.integers(22, 58))), BANK_NAMES_CN[rng.integers(len(BANK_NAMES_CN))] + "  BANK", fill=ui_ink, font=_get_font(font_cache, cn_fp, int(rng.integers(32, 54))))
        else:
            od.text((int(rng.integers(40, 220)), int(rng.integers(24, 58))), BANK_NAMES_EN[rng.integers(len(BANK_NAMES_EN))], fill=ui_ink, font=_get_font(font_cache, en_fp, int(rng.integers(28, 46))))
        out_neg = cv2.resize(np.array(Image.alpha_composite(pil, ov).convert("RGB")), (S2_IN_W, S2_IN_H), interpolation=cv2.INTER_AREA)
        return out_neg, np.zeros((S2_OUT_H, S2_OUT_W, 2), dtype=np.float32)

    # Top-edge gold/silver EMV chip distractor (=0)
    if rng.random() < 0.55:
        cx0 = margin_l + int(rng.integers(35, 130))
        cw_c, ch_c = int(rng.integers(95, 135)), int(rng.integers(12, 34))
        chip_c = (232, 192, 78, 255) if rng.random() < 0.75 else (205, 212, 222, 255)
        od.rounded_rectangle((cx0, -10, cx0 + cw_c, ch_c), radius=8, fill=chip_c, outline=(110, 70, 22, 150), width=2)

    # Bottom-edge mini-PAN / expiry distractor (=0)
    if rng.random() < 0.55:
        od.text((margin_l + int(rng.integers(55, 150)), int(rng.integers(H - 26, H - 10))), f"{int(rng.integers(4000, 6999))}", fill=ui_ink, font=_get_font(font_cache, en_fp, int(rng.integers(16, 22))))
    if rng.random() < 0.55:
        od.text((int(rng.integers(320, 640)), int(rng.integers(H - 26, H - 10))), f"VALID THRU {int(rng.integers(1,13)):02d}/{int(rng.integers(22,34)):02d}", fill=ui_ink, font=_get_font(font_cache, en_fp, int(rng.integers(15, 22))))

    # Render PAN digits & explicitly inject in-gap currency symbol '¥' / '$' or right circular seal (=0!)
    pan_str = _random_pan(rng)
    pan_fp = pan_fonts[rng.integers(len(pan_fonts))]
    n_digits = sum(c.isdigit() for c in pan_str)
    fsize = int(rng.integers(44, 72)) if n_digits <= 16 else int(rng.integers(38, 64))
    stroke_w = int(rng.choice([0, 0, 0, 1]))
    font = _get_font(font_cache, pan_fp, fsize)

    tmp_draw = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    space_scale = float(rng.uniform(0.30, 0.72))
    extra_adv = float(rng.uniform(0.5, 8.5))
    advs = []
    for ch in pan_str:
        if ch == " ":
            advs.append(float(fsize) * space_scale)
        else:
            bb = tmp_draw.textbbox((0, 0), ch, font=font, stroke_width=stroke_w)
            advs.append(max(float(bb[2] - bb[0]) + extra_adv, float(fsize) * 0.40))

    avail_w = W - margin_l - margin_r - int(rng.integers(44, 190))
    total_w = sum(advs)
    if total_w > avail_w:
        sc = avail_w / total_w
        fsize = max(28, int(fsize * sc))
        font = _get_font(font_cache, pan_fp, fsize)
        advs = [a * sc for a in advs]
        total_w = sum(advs)

    pan_x0 = margin_l + int(rng.uniform(18, max(22, W - margin_l - margin_r - total_w - 18)))
    pan_yc = int(H * 0.5 + rng.uniform(-18, 18))

    # Explicit in-row non-digit distractors (¥ symbol inside gap like shawn_5, circular seal on right like guai_06!)
    if rng.random() < 0.30:
        sym = rng.choice(["¥", "$", "€", "£", "e"])
        sym_x = int(rng.uniform(pan_x0 + 40, min(W - 60, pan_x0 + total_w - 40)))
        sym_col = (int(rng.integers(15, 245)), int(rng.integers(15, 245)), int(rng.integers(15, 245)), int(rng.integers(90, 210)))
        od.text((sym_x, pan_yc - 24), sym, fill=sym_col, font=_get_font(font_cache, cn_fp, int(rng.integers(34, 58))))
    if rng.random() < 0.25 and (pan_x0 + total_w + 75) < W:
        sx_s = int(pan_x0 + total_w + rng.uniform(22, 65))
        sr = int(rng.integers(24, 38))
        od.ellipse((sx_s - sr, pan_yc - sr, sx_s + sr, pan_yc + sr), outline=(195, 36, 36, 185), width=4)
        od.text((sx_s - sr // 2, pan_yc - sr // 2), "储蓄", fill=(195, 36, 36, 185), font=_get_font(font_cache, cn_fp, max(16, sr - 6)))

    base_rgb = np.array(Image.alpha_composite(pil, ov).convert("RGB"), dtype=np.float32)

    pan_mask = np.zeros((H, W), dtype=np.uint8)
    digit_boxes: list[tuple[int, int, int, int]] = []
    cursor_x = float(pan_x0)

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

    out = _composite_pan_digits(base_rgb, pan_mask, pan_yc - 32, pan_yc + 32, rng, force_hard=(rng.random() < 0.35)).astype(np.float32)

    # Mild tilt (+-3.5 deg)
    ang_deg = float(rng.uniform(-3.5, 3.5)) if rng.random() < 0.45 else 0.0
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang_deg, 1.0)
    if ang_deg != 0.0:
        out = cv2.warpAffine(out, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    img_in = cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (S2_IN_W, S2_IN_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    yy_s, xx_s = np.mgrid[0:S2_IN_H, 0:S2_IN_W].astype(np.float32)

    if rng.random() < 0.48:
        gx, gy = rng.uniform(35, S2_IN_W - 35), rng.uniform(0, S2_IN_H)
        rx, ry_g = rng.uniform(40, 155), rng.uniform(18, 56)
        img_in += np.exp(-(((xx_s - gx) / rx) ** 2 + ((yy_s - gy) / ry_g) ** 2) * 0.5)[..., None] * rng.uniform(35, 110)
    if rng.random() < 0.42:
        ramp = (xx_s / S2_IN_W - 0.5) * float(rng.choice([-1.0, 1.0]))
        img_in *= np.clip(1.0 + ramp * rng.uniform(0.35, 0.85), 0.38, 1.28)[..., None]

    img_u8 = np.clip(img_in, 0, 255).astype(np.uint8)
    if rng.random() < 0.34:
        low_w = int(rng.integers(175, 310))
        low_h = max(20, int(round(S2_IN_H * low_w / S2_IN_W)))
        small = cv2.resize(img_u8, (low_w, low_h), interpolation=cv2.INTER_AREA)
        q = int(rng.integers(36, 82))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            img_u8 = cv2.resize(cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), (S2_IN_W, S2_IN_H), interpolation=cv2.INTER_CUBIC)
    else:
        if rng.random() < 0.40:
            img_u8 = cv2.GaussianBlur(img_u8, (3, 3), rng.uniform(0.3, 0.9))
        if rng.random() < 0.50:
            img_u8 = np.clip(img_u8.astype(np.float32) + rng.normal(0, rng.uniform(1.5, 6.5), img_u8.shape), 0, 255).astype(np.uint8)

    # Exact (32, 256, 2) targets (sharper sigma_x=1.40 separates tight 19-digit serif pairs!)
    sx, sy = S2_OUT_W / float(W), S2_OUT_H / float(H)
    oy, ox = np.mgrid[0:S2_OUT_H, 0:S2_OUT_W].astype(np.float32)
    ch0 = np.zeros((S2_OUT_H, S2_OUT_W), dtype=np.float32)
    ch1 = np.zeros((S2_OUT_H, S2_OUT_W), dtype=np.uint8)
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
        g = np.exp(-(((ox - cx_o) / 1.40) ** 2 + ((oy - cy_o) / 1.45) ** 2) * 0.5)
        ch0 = np.maximum(ch0, g)
        q_out = np.stack([pts_r[:, 0] * sx, pts_r[:, 1] * sy], axis=1)
        cv2.fillConvexPoly(ch1, np.round(q_out).astype(np.int32), 255)
    return img_u8, np.stack([ch0, ch1.astype(np.float32) / 255.0], axis=-1)


# ==============================================================================
# PYTORCH ARCHITECTURES (NHWC I/O FOR 100% DROP-IN ONNX PARITY!)
# ==============================================================================
class ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.c2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.proj = nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False), nn.BatchNorm2d(out_c)) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.c1(x)))
        out = self.bn2(self.c2(out))
        return F.silu(out + self.proj(x))


class Stage1CardDetectorV2(nn.Module):
    """NHWC [N, 192, 320, 3] -> [N, 96, 160, 4] Multi-Task FPN with Multi-Scale Horizontal Context."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU())
        self.enc2 = ResBlock(24, 48)
        self.enc3 = ResBlock(48, 80)
        self.enc4 = ResBlock(80, 112)
        self.ctx1 = nn.Sequential(nn.Conv2d(112, 112, (3, 5), padding=(1, 4), dilation=(1, 2), bias=False), nn.BatchNorm2d(112))
        self.ctx2 = nn.Sequential(nn.Conv2d(112, 112, (3, 5), padding=(1, 8), dilation=(1, 4), bias=False), nn.BatchNorm2d(112))

        fpn = 32
        self.p4_lat = nn.Sequential(nn.Conv2d(112, fpn, 1, bias=False), nn.BatchNorm2d(fpn))
        self.l3_lat = nn.Sequential(nn.Conv2d(80, fpn, 1, bias=False), nn.BatchNorm2d(fpn))
        self.p3_sm = nn.Sequential(nn.Conv2d(fpn, fpn, 3, padding=1, bias=False), nn.BatchNorm2d(fpn), nn.SiLU())
        self.l2_lat = nn.Sequential(nn.Conv2d(48, fpn, 1, bias=False), nn.BatchNorm2d(fpn))
        self.p2_sm = nn.Sequential(nn.Conv2d(fpn, fpn, 3, padding=1, bias=False), nn.BatchNorm2d(fpn), nn.SiLU())
        self.l1_lat = nn.Sequential(nn.Conv2d(24, fpn, 1, bias=False), nn.BatchNorm2d(fpn))
        self.p1_sm = nn.Sequential(nn.Conv2d(fpn, fpn, 3, padding=1, bias=False), nn.BatchNorm2d(fpn), nn.SiLU())
        self.head = nn.Conv2d(fpn, 4, 1)
        nn.init.constant_(self.head.bias, 0.0)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([0.0, -2.0, -2.5, -2.0]))

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        x = x_nhwc.permute(0, 3, 1, 2) * (1.0 / 127.5) - 1.0
        s1 = self.stem(x)                                         # 96x160
        s2 = self.enc2(F.max_pool2d(s1, 2))                       # 48x80
        s3 = self.enc3(F.max_pool2d(s2, 2))                       # 24x40
        s4 = self.enc4(F.max_pool2d(s3, 2))                       # 12x20
        s4 = F.silu(s4 + self.ctx1(s4) + self.ctx2(s4))

        p4 = self.p4_lat(s4)
        p3 = self.p3_sm(F.interpolate(p4, scale_factor=2.0, mode="bilinear", align_corners=False) + self.l3_lat(s3))
        p2 = self.p2_sm(F.interpolate(p3, scale_factor=2.0, mode="bilinear", align_corners=False) + self.l2_lat(s2))
        p1 = self.p1_sm(F.interpolate(p2, scale_factor=2.0, mode="bilinear", align_corners=False) + self.l1_lat(s1))
        out = torch.sigmoid(self.head(p1).float())
        return out.permute(0, 2, 3, 1)


class Stage2PanStripNetV2(nn.Module):
    """NHWC [N, 64, 512, 3] -> [N, 32, 256, 2] High-Res PAN Strip Detector with Wide Horizontal Context."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU())
        self.enc2 = ResBlock(24, 48)
        self.enc3 = ResBlock(48, 88)
        self.ctx1 = nn.Sequential(nn.Conv2d(88, 88, (3, 5), padding=(1, 4), dilation=(1, 2), bias=False), nn.BatchNorm2d(88))
        self.ctx2 = nn.Sequential(nn.Conv2d(88, 88, (3, 5), padding=(1, 8), dilation=(1, 4), bias=False), nn.BatchNorm2d(88))

        fpn = 32
        self.p3_lat = nn.Sequential(nn.Conv2d(88, fpn, 1, bias=False), nn.BatchNorm2d(fpn))
        self.l2_lat = nn.Sequential(nn.Conv2d(48, fpn, 1, bias=False), nn.BatchNorm2d(fpn))
        self.p2_sm = nn.Sequential(nn.Conv2d(fpn, fpn, 3, padding=1, bias=False), nn.BatchNorm2d(fpn), nn.SiLU())
        self.l1_lat = nn.Sequential(nn.Conv2d(24, fpn, 1, bias=False), nn.BatchNorm2d(fpn))
        self.p1_sm = nn.Sequential(nn.Conv2d(fpn, fpn, 3, padding=1, bias=False), nn.BatchNorm2d(fpn), nn.SiLU())
        self.head = nn.Conv2d(fpn, 2, 1)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([-2.5, -1.5]))

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        x = x_nhwc.permute(0, 3, 1, 2) * (1.0 / 127.5) - 1.0
        s1 = self.stem(x)                                         # 32x256
        s2 = self.enc2(F.max_pool2d(s1, 2))                       # 16x128
        s3 = self.enc3(F.max_pool2d(s2, 2))                       # 8x64
        s3 = F.silu(s3 + self.ctx1(s3) + self.ctx2(s3))

        p3 = self.p3_lat(s3)
        p2 = self.p2_sm(F.interpolate(p3, scale_factor=2.0, mode="bilinear", align_corners=False) + self.l2_lat(s2))
        p1 = self.p1_sm(F.interpolate(p2, scale_factor=2.0, mode="bilinear", align_corners=False) + self.l1_lat(s1))
        out = torch.sigmoid(self.head(p1).float())
        return out.permute(0, 2, 3, 1)


def _dice_bce(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    yp = y_pred.clamp(1e-6, 1.0 - 1e-6)
    bce = -(y_true * torch.log(yp) + (1.0 - y_true) * torch.log(1.0 - yp)).mean()
    inter = (y_true * yp).sum(dim=(1, 2))
    denom = (y_true + yp).sum(dim=(1, 2))
    dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return bce + dice


def _focal_hm(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    yp = y_pred.clamp(1e-6, 1.0 - 1e-6)
    pos = (y_true >= 0.85).float()
    neg_w = torch.pow(1.0 - y_true, 4.0)
    l_pos = -torch.log(yp) * torch.pow(1.0 - yp, 2.0) * pos
    l_neg = -torch.log(1.0 - yp) * torch.pow(yp, 2.0) * neg_w * (1.0 - pos)
    return (l_pos.sum() + l_neg.sum()) / pos.sum().clamp(min=1.0)


def stage1_loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    return (
        0.8 * _dice_bce(y_true[..., 0], y_pred[..., 0])
        + 1.3 * _dice_bce(y_true[..., 1], y_pred[..., 1])
        + 1.5 * _focal_hm(y_true[..., 2], y_pred[..., 2])
        + 1.2 * _dice_bce(y_true[..., 3], y_pred[..., 3])
    )


def stage2_loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    return 1.6 * _focal_hm(y_true[..., 0], y_pred[..., 0]) + _dice_bce(y_true[..., 1], y_pred[..., 1])


def gpu_augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Fast GPU-native color/channel/brightness/noise batch augmentation (preserves exact pixel alignment)."""
    b = x.shape[0]
    dev = x.device
    perms = torch.tensor([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], device=dev)
    p_idx = torch.randint(0, 6, (b,), device=dev)
    xp = torch.gather(x, 3, perms[p_idx].view(b, 1, 1, 3).expand_as(x))
    use_p = (torch.rand((b, 1, 1, 1), device=dev) < 0.45).float()
    x = x * (1.0 - use_p) + xp * use_p

    # 15% grayscale
    gray = x.mean(dim=-1, keepdim=True).expand_as(x)
    use_g = (torch.rand((b, 1, 1, 1), device=dev) < 0.15).float()
    x = x * (1.0 - use_g) + gray * use_g

    gain = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.78, 1.24)
    bias = torch.empty((b, 1, 1, 1), device=dev).uniform_(-24.0, 24.0)
    x = x * gain + bias
    use_n = (torch.rand((b, 1, 1, 1), device=dev) < 0.35).float()
    x = x + torch.randn_like(x) * 3.0 * use_n
    return x.clamp(0.0, 255.0)


class ArrayDataset(Dataset):
    def __init__(self, xs: np.ndarray, ys: np.ndarray) -> None:
        self.xs = xs
        self.ys = ys

    def __len__(self) -> int:
        return len(self.xs)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.xs[idx]).float(), torch.from_numpy(self.ys[idx])


def _gen_chunk(args_tuple):
    stage, count, seed, pan_fonts, ui_en, ui_cn, hard_mod = args_tuple
    rng = np.random.default_rng(seed)
    cache: dict = {}
    if stage == 1:
        xs = np.empty((count, S1_IN_H, S1_IN_W, 3), dtype=np.uint8)
        ys = np.empty((count, S1_OUT_H, S1_OUT_W, 4), dtype=np.float32)
        for i in range(count):
            xs[i], ys[i] = make_stage1_sample(pan_fonts, ui_en, ui_cn, cache, rng, force_hard=(i % hard_mod == 0))
    else:
        xs = np.empty((count, S2_IN_H, S2_IN_W, 3), dtype=np.uint8)
        ys = np.empty((count, S2_OUT_H, S2_OUT_W, 2), dtype=np.float32)
        for i in range(count):
            xs[i], ys[i] = make_stage2_strip(pan_fonts, ui_en, ui_cn, cache, rng)
    return xs, ys


def generate_dataset_parallel(
    stage: int,
    n_samples: int,
    base_seed: int,
    pan_fonts: list[str],
    ui_en: list[str],
    ui_cn: list[str],
    workers: int = 8,
    hard_mod: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    workers = max(1, min(workers, os.cpu_count() or 4))
    chunk = math.ceil(n_samples / workers)
    tasks = []
    rem = n_samples
    for wi in range(workers):
        c = min(chunk, rem)
        if c <= 0:
            break
        tasks.append((stage, c, base_seed + wi * 997, pan_fonts, ui_en, ui_cn, hard_mod))
        rem -= c
    if workers == 1:
        return _gen_chunk(tasks[0])
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        parts = list(ex.map(_gen_chunk, tasks))
    return np.concatenate([p[0] for p in parts], axis=0), np.concatenate([p[1] for p in parts], axis=0)


def eval_stage1(model: nn.Module, xs: np.ndarray, ys: np.ndarray, device: torch.device) -> dict[str, float]:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(xs), 64):
            xb = torch.from_numpy(xs[i : i + 64]).float().to(device)
            preds.append(model(xb).cpu().numpy())
    pr = np.concatenate(preds, axis=0)
    out = {}
    for ch, name in [(0, "card_iou"), (1, "pan_band_iou"), (3, "digit_fg_iou")]:
        pb, tb = pr[..., ch] >= 0.5, ys[..., ch] >= 0.5
        out[name] = round(float(np.logical_and(pb, tb).sum()) / max(float(np.logical_or(pb, tb).sum()), 1.0), 4)
    return out


def eval_stage2(model: nn.Module, xs: np.ndarray, ys: np.ndarray, device: torch.device) -> dict[str, float]:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(xs), 64):
            xb = torch.from_numpy(xs[i : i + 64]).float().to(device)
            preds.append(model(xb).cpu().numpy())
    pr = np.concatenate(preds, axis=0)
    pb, tb = pr[..., 1] >= 0.5, ys[..., 1] >= 0.5
    fg_iou = float(np.logical_and(pb, tb).sum()) / max(float(np.logical_or(pb, tb).sum()), 1.0)

    exact_cnt = tp = fp = fn = 0
    for i in range(len(xs)):
        def peaks_of(hm: np.ndarray, thr: float):
            dil = cv2.dilate(hm, np.ones((3, 3), np.float32))
            ys_p, xs_p = np.where((hm == dil) & (hm >= thr))
            pts = sorted([(float(x), float(y), float(hm[y, x])) for y, x in zip(ys_p, xs_p)], key=lambda t: -t[2])
            kept = []
            for x, y, _ in pts:
                if all(math.hypot(x - kx, y - ky) >= 4.2 for kx, ky in kept):
                    kept.append((x, y))
            return kept

        gt = peaks_of(ys[i, ..., 0], 0.80)
        pd = peaks_of(pr[i, ..., 0], 0.35)
        if len(pd) == len(gt):
            exact_cnt += 1
        used = set()
        for px, py in pd:
            bj, bd = -1, 1e9
            for j, (gx, gy) in enumerate(gt):
                if j in used:
                    continue
                d = math.hypot(px - gx, py - gy)
                if d < bd:
                    bd, bj = d, j
            if bd <= 3.5 and bj >= 0:
                tp += 1
                used.add(bj)
            else:
                fp += 1
        fn += len(gt) - len(used)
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


def export_onnx_and_bench(model: nn.Module, in_shape: tuple[int, int, int, int], input_name: str, out_path: Path) -> dict[str, object]:
    model_cpu = model.cpu().eval()
    dummy = torch.zeros(in_shape, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model_cpu,
        (dummy,),
        str(out_path),
        opset_version=17,
        input_names=[input_name],
        output_names=["output"],
        dynamic_axes={input_name: {0: "batch"}, "output": {0: "batch"}},
        dynamo=False,
    )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(out_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_n = sess.get_inputs()[0].name
    sample = np.random.default_rng(42).uniform(0, 255, size=in_shape).astype(np.float32)
    with torch.no_grad():
        pt_out = model_cpu(torch.from_numpy(sample)).numpy()
    ort_out = sess.run(None, {in_n: sample})[0]
    diff = float(np.max(np.abs(pt_out - ort_out)))
    ts = []
    for _ in range(15):
        t0 = time.perf_counter()
        _ = sess.run(None, {in_n: sample})[0]
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {
        "onnx_path": str(out_path),
        "onnx_size_mb": round(out_path.stat().st_size / 1024 / 1024, 2),
        "max_abs_diff": round(diff, 7),
        "onnx_cpu_ms": round(float(np.median(ts)), 2),
    }


def train_model(
    stage: int,
    model: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> float:
    loss_fn = stage1_loss if stage == 1 else stage2_loss
    tr_loader = DataLoader(ArrayDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=(device.type == "cuda"))
    va_loader = DataLoader(ArrayDataset(x_va, y_va), batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-4)
    total_steps = max(1, len(tr_loader) * epochs)
    warm_steps = max(1, len(tr_loader) * min(2, epochs))

    def lr_lambda(step: int) -> float:
        if step < warm_steps:
            return 0.15 + 0.85 * (step / warm_steps)
        prog = (step - warm_steps) / max(1, total_steps - warm_steps)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    best_vl = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            xb = gpu_augment_batch(xb)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                pred = model(xb)
                loss = loss_fn(yb, pred)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item()) * len(xb)
        tr_loss /= len(x_tr)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    pred = model(xb)
                    loss = loss_fn(yb, pred)
                va_loss += float(loss.item()) * len(xb)
        va_loss /= len(x_va)
        if va_loss < best_vl:
            best_vl = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20, 25, 30, 35, epochs) or ep % 5 == 0:
            print(f"  [Stage-{stage}] Ep {ep:02d}/{epochs} | tr_loss={tr_loss:.4f} val_loss={va_loss:.4f} (best={best_vl:.4f}) {time.perf_counter()-t_ep:.1f}s")

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_vl


def main() -> None:
    parser = argparse.ArgumentParser(description="RTX GPU PyTorch->ONNX trainer for 2-stage bank-card detectors")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--font-dir", default="")
    parser.add_argument("--stage", choices=["both", "1", "2"], default="both")
    parser.add_argument("--s1-train", type=int, default=7500)
    parser.add_argument("--s1-val", type=int, default=500)
    parser.add_argument("--s1-epochs", type=int, default=32)
    parser.add_argument("--s2-train", type=int, default=10000)
    parser.add_argument("--s2-val", type=int, default=600)
    parser.add_argument("--s2-epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(42)
    np.random.seed(42)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pan_fonts, ui_en, ui_cn = collect_fonts(Path(args.font_dir) if args.font_dir else None)
    print(f"Loaded fonts: pan={len(pan_fonts)}, ui_en={len(ui_en)}, ui_cn={len(ui_cn)}")

    report: dict[str, object] = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"}

    if args.stage in ("both", "1"):
        t0 = time.time()
        print(f"\n=== Generating Stage-1 v2 Dataset ({args.s1_train} train + {args.s1_val} val, {args.workers} workers) ===")
        x_tr, y_tr = generate_dataset_parallel(1, args.s1_train, 50101, pan_fonts, ui_en, ui_cn, workers=args.workers)
        x_va, y_va = generate_dataset_parallel(1, args.s1_val, 50201, pan_fonts, ui_en, ui_cn, workers=args.workers)
        print(f"Stage-1 dataset ready in {time.time() - t0:.1f}s")
        m1 = Stage1CardDetectorV2().to(device)
        params1 = sum(p.numel() for p in m1.parameters())
        print(f"Stage1CardDetectorV2 params: {params1:,}")
        t_tr = time.time()
        vl1 = train_model(1, m1, x_tr, y_tr, x_va, y_va, args.s1_epochs, args.batch_size, device)
        val1 = eval_stage1(m1, x_va, y_va, device)
        onnx1 = export_onnx_and_bench(m1, (1, S1_IN_H, S1_IN_W, 3), "card_image", out_dir / "card_number_detector_v1.onnx")
        report["stage1"] = {"params": params1, "train_sec": round(time.time() - t_tr, 1), "best_val_loss": round(vl1, 4), "val_metrics": val1, "onnx": onnx1}
        print("Stage-1 v2 summary:", json.dumps(report["stage1"], ensure_ascii=False))
        del x_tr, y_tr, x_va, y_va, m1
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.stage in ("both", "2"):
        t0 = time.time()
        print(f"\n=== Generating Stage-2 v2 Dataset ({args.s2_train} train + {args.s2_val} val, {args.workers} workers) ===")
        x_tr, y_tr = generate_dataset_parallel(2, args.s2_train, 60101, pan_fonts, ui_en, ui_cn, workers=args.workers)
        x_va, y_va = generate_dataset_parallel(2, args.s2_val, 60201, pan_fonts, ui_en, ui_cn, workers=args.workers)
        print(f"Stage-2 dataset ready in {time.time() - t0:.1f}s")
        m2 = Stage2PanStripNetV2().to(device)
        params2 = sum(p.numel() for p in m2.parameters())
        print(f"Stage2PanStripNetV2 params: {params2:,}")
        t_tr = time.time()
        vl2 = train_model(2, m2, x_tr, y_tr, x_va, y_va, args.s2_epochs, args.batch_size, device)
        val2 = eval_stage2(m2, x_va, y_va, device)
        onnx2 = export_onnx_and_bench(m2, (1, S2_IN_H, S2_IN_W, 3), "pan_strip", out_dir / "pan_strip_detector_v1.onnx")
        report["stage2"] = {"params": params2, "train_sec": round(time.time() - t_tr, 1), "best_val_loss": round(vl2, 4), "val_metrics": val2, "onnx": onnx2}
        print("Stage-2 v2 summary:", json.dumps(report["stage2"], ensure_ascii=False))

    (out_dir / "gpu_detectors_v2_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ALL DONE ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
