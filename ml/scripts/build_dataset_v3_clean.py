#!/usr/bin/env python3
"""
Build the cleaned & upgraded BankCard Digits Dataset v3_clean (24x24x3).

Key upgrades over v2:
1. Rigorous real-data cleaning (with full audit manifest in `cleaning_manifest.json`):
   - Real train+val pool (2,594 deduplicated samples):
     * 25 unambiguous mislabels corrected via Confident Learning OOF + tile-by-tile visual audit
     * 14 corrupt / non-digit / multi-digit crops removed (incl. "VISA" logo, CJK char, blank/split crops)
     * 16 train<->test near-duplicates (grayscale normalized cosine >= 0.96) removed from train pool
     * 74 extreme internal near-duplicates (cosine >= 0.985) deduplicated
     -> 2,490 clean real digits (2,115 train / 375 val, stratified)
   - Benchmark test sets (transparent dual-track preservation):
     * `test_raw_clean.tfrecords` (1,452): untouched original 2019 deduplicated test set
     * `test_all.tfrecords` (1,523): untouched original 2019 full test set
     * `test_verified_clean.tfrecords` (1,440): conservative visual audit of `test_raw_clean`
       (54 unambiguous 2019 mislabels fixed, 12 corrupt/multi-digit bad crops removed,
        53 genuine hard/ambiguous samples preserved untouched)
2. Authentic ISO standard bank-card font synthesis (25,000 digits, 2,500/class):
   - ISO/IEC 7811 embossed credit-card font: Farrington 7B (`Farrington7B`, `Farrington7BN`, `Farrington7BW`, GPL v3)
   - ISO 1073/II financial font: OCR-B (`OCRB`, `ocrbI`, `ocrbIII`)
   - Cross-platform bold monospace/sans fallback fonts for modern flat-printed bank cards
   - 3D directional embossed bevel relief, metallic outline, flat print, top-aligned dark-card crops, sensor noise
3. Balanced SVHN real printed digits (10,000 digits, 1,000/class, label 10 -> 0).

Example usage:
    python ml/scripts/build_dataset_v3_clean.py \\
        --v2-tfrecords "/content/gdrive/My Drive/tensorflow-gpu/dataset/v2_tfrecords" \\
        --output-dir "/content/gdrive/My Drive/tensorflow-gpu/dataset"
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont


FEATURE_SPEC = {
    "image": tf.io.FixedLenFeature([], tf.string),
    "label": tf.io.FixedLenFeature([], tf.int64),
}

# Open-source ISO standard bank-card TTF fonts (downloaded into --font-dir when missing)
ISO_FONT_SOURCES: dict[str, tuple[str, int]] = {
    # ISO/IEC 7811 embossed bank card font (bcssupp0rt/farrington-7B-Font, GNU GPL v3)
    "Farrington7B.ttf": (
        "https://raw.githubusercontent.com/bcssupp0rt/farrington-7B-Font/master/Farrington7B.ttf",
        6,
    ),
    "Farrington7BN.ttf": (
        "https://raw.githubusercontent.com/bcssupp0rt/farrington-7B-Font/master/Farrington7BN.ttf",
        4,
    ),
    "Farrington7BW.ttf": (
        "https://raw.githubusercontent.com/bcssupp0rt/farrington-7B-Font/master/Farrington7BW.ttf",
        4,
    ),
    # ISO 1073/I OCR-A financial font (essential for boxy/padlock '8' & '9' on UnionPay/bank cards)
    "OCRABold.ttf": (
        "https://raw.githubusercontent.com/robertfoss/OCR-A-Bold/master/OCRABold.ttf",
        7,
    ),
    "OCRA.ttf": (
        "https://raw.githubusercontent.com/brendanjerwin/cold_steel_storage/master/OCRA.ttf",
        6,
    ),
    # ISO 1073/II financial OCR-B font (bcssupp0rt/ocrbfont)
    "OCRB.ttf": (
        "https://raw.githubusercontent.com/bcssupp0rt/ocrbfont/master/OCRB.ttf",
        5,
    ),
    "ocrbI.ttf": (
        "https://raw.githubusercontent.com/bcssupp0rt/ocrbfont/master/ocrbI.ttf",
        3,
    ),
    "ocrbIII.ttf": (
        "https://raw.githubusercontent.com/bcssupp0rt/ocrbfont/master/ocrbIII.ttf",
        2,
    ),
}

SYSTEM_FONT_CANDIDATES: list[tuple[str, int]] = [
    # Linux / Colab
    ("/usr/share/fonts/truetype/ocr-a/OCRABold.ttf", 4),
    ("/usr/share/fonts/truetype/ocr-a/OCRA.ttf", 3),
    ("/usr/share/fonts/truetype/ocr-a/OCRACondensed.ttf", 3),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 3),
    ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 2),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 2),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 2),
    ("/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf", 2),
    # Windows
    (r"C:\Windows\Fonts\OCRAEXT.TTF", 4),
    (r"C:\Windows\Fonts\consolab.ttf", 3),
    (r"C:\Windows\Fonts\courbd.ttf", 2),
    (r"C:\Windows\Fonts\arialbd.ttf", 2),
    (r"C:\Windows\Fonts\segoeuib.ttf", 2),
    (r"C:\Windows\Fonts\bahnschrift.ttf", 2),
    (r"C:\Windows\Fonts\calibrib.ttf", 1),
    # macOS
    ("/System/Library/Fonts/Menlo.ttc", 3),
    ("/System/Library/Fonts/Helvetica.ttc", 2),
]

# Conservative tile-by-tile visual audit manifests (indexed against v2 real_pool = train_real_dedup + val_real)
REAL_POOL_RELABEL: dict[int, int] = {
    2429: 6, 1963: 1, 1685: 6, 1187: 6, 2394: 8, 2028: 9, 2027: 8, 1211: 7,
    334: 8, 1353: 3, 584: 9, 1672: 9, 1648: 0, 1115: 2, 2116: 3, 1832: 2,
    2311: 8, 1442: 2, 374: 8, 1112: 8, 1100: 1, 1668: 2, 1660: 6, 1516: 2, 538: 2,
}
REAL_POOL_DROP: set[int] = {
    2264, 699, 2180, 1332, 1914, 2161, 1595, 315, 1163, 1678, 529, 940, 596, 15,
}

# Conservative visual audit manifests (indexed against v2 test_clean, n=1,452)
TEST_CLEAN_RELABEL: dict[int, int] = {
    52: 8, 98: 4, 103: 4, 106: 9, 119: 8, 173: 9, 269: 2, 299: 2, 342: 2, 381: 9,
    427: 7, 432: 8, 463: 7, 471: 7, 646: 2, 718: 5, 722: 8, 726: 8, 810: 8, 928: 8,
    939: 8, 945: 5, 959: 8, 973: 8, 976: 8, 982: 5, 1013: 5, 1024: 5, 1025: 5,
    1062: 1, 1068: 2, 1083: 1, 1090: 1, 1129: 2, 1179: 6, 1218: 6, 1244: 9, 1250: 6,
    1266: 6, 1281: 2, 1292: 3, 1295: 3, 1315: 2, 1334: 6, 1335: 9, 1348: 4, 1376: 8,
    1378: 8, 1407: 4, 1408: 4, 1410: 4, 1419: 4, 1435: 1, 1450: 4,
}
TEST_CLEAN_DROP: set[int] = {
    284, 338, 402, 458, 676, 682, 782, 783, 1065, 1367, 1368, 1451,
}

CARD_PALETTES = [
    (25, 95, 195), (15, 55, 145), (50, 140, 210),
    (160, 215, 175), (120, 195, 155), (25, 105, 55), (18, 68, 35),
    (185, 145, 65), (165, 115, 45), (210, 185, 115), (215, 195, 105),
    (165, 40, 35), (195, 65, 45), (120, 25, 30),
    (215, 225, 220), (190, 200, 205), (235, 238, 240),
    (45, 50, 60), (75, 80, 90), (22, 26, 32),
    (125, 75, 165), (175, 85, 135),
]


def load_tfrecord_arrays(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for raw in tf.data.TFRecordDataset(str(path)):
        ex = tf.io.parse_single_example(raw, FEATURE_SPEC)
        xs.append(tf.reshape(tf.io.decode_raw(ex["image"], tf.uint8), [24, 24, 3]).numpy())
        ys.append(int(ex["label"].numpy()))
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int32)


def write_tfrecord(path: Path, xs: np.ndarray, ys: np.ndarray, shuffle_seed: int | None = None) -> None:
    idxs = np.arange(len(xs))
    if shuffle_seed is not None:
        np.random.default_rng(shuffle_seed).shuffle(idxs)
    with tf.io.TFRecordWriter(str(path)) as writer:
        for i in idxs:
            ex = tf.train.Example(
                features=tf.train.Features(
                    feature={
                        "image": tf.train.Feature(
                            bytes_list=tf.train.BytesList(value=[xs[i].astype(np.uint8).tobytes()])
                        ),
                        "label": tf.train.Feature(int64_list=tf.train.Int64List(value=[int(ys[i])])),
                    }
                )
            )
            writer.write(ex.SerializeToString())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_font_digits(font_path: Path) -> bool:
    """Confirm the TrueType font renders visible non-empty glyphs for 0..9."""
    try:
        font = ImageFont.truetype(str(font_path), 40)
        for ch in "0123456789":
            im = Image.new("L", (48, 48), 0)
            ImageDraw.Draw(im).text((4, 4), ch, fill=255, font=font)
            if np.array(im).sum() == 0:
                return False
        return True
    except Exception:
        return False


def build_font_pool(font_dir: Path, download_fonts: bool = True) -> list[str]:
    font_dir.mkdir(parents=True, exist_ok=True)
    pool: list[str] = []

    for fname, (url, weight) in ISO_FONT_SOURCES.items():
        fp = font_dir / fname
        if not fp.exists() and download_fonts:
            try:
                urllib.request.urlretrieve(url, str(fp))
            except Exception as exc:
                print(f"[warn] Could not download {fname}: {exc}")
        if fp.exists() and verify_font_digits(fp):
            pool.extend([str(fp)] * weight)

    for sys_path, weight in SYSTEM_FONT_CANDIDATES:
        p = Path(sys_path)
        if p.exists() and verify_font_digits(p):
            pool.extend([str(p)] * weight)

    if not pool:
        raise RuntimeError(
            f"No usable TrueType fonts found. Download Farrington7B/OCRB into {font_dir} or install system fonts."
        )
    print(f"Font pool ready: {len(set(pool))} fonts (weighted size {len(pool)})")
    return pool


def make_card_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.80:
        c1 = np.array(CARD_PALETTES[rng.integers(len(CARD_PALETTES))], dtype=np.float32)
        c1 = np.clip(c1 + rng.uniform(-25, 25, 3), 0, 255)
    else:
        c1 = rng.uniform(18, 242, 3).astype(np.float32)
    c2 = np.clip(c1 + rng.uniform(-55, 55, 3), 0, 255)

    angle = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.clip(
        ((xx / max(w - 1, 1) - 0.5) * math.cos(angle) + (yy / max(h - 1, 1) - 0.5) * math.sin(angle)) + 0.5,
        0.0,
        1.0,
    )[..., None]
    bg = c1 * (1.0 - t) + c2 * t

    if rng.random() < 0.5:
        shape = (h, 1, 1) if rng.random() < 0.5 else (1, w, 1)
        bg += rng.normal(0, rng.uniform(2, 8), shape).astype(np.float32)
    if rng.random() < 0.4:
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        rad = rng.uniform(w * 0.4, w * 1.4)
        glow = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad * rad))[..., None]
        bg += glow * rng.uniform(-35, 55)
    return np.clip(bg, 0, 255)


def synthesize_card_digit(digit: int, pool: list[str], font_cache: dict, rng: np.random.Generator) -> np.ndarray:
    size = 72
    fp = pool[rng.integers(len(pool))]
    fsize = int(rng.integers(40, 55))
    key = (fp, fsize)
    if key not in font_cache:
        font_cache[key] = ImageFont.truetype(fp, fsize)
    font = font_cache[key]

    mask_img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask_img)
    sw = int(rng.choice([0, 0, 1, 1, 2]))
    bbox = draw.textbbox((0, 0), str(digit), font=font, stroke_width=sw)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ox = (size - tw) // 2 - bbox[0]
    oy = (size - th) // 2 - bbox[1]
    draw.text((ox, oy), str(digit), fill=255, font=font, stroke_width=sw)

    mask_np = np.array(mask_img, dtype=np.float32)
    mat = cv2.getRotationMatrix2D((size / 2, size / 2), rng.uniform(-7.0, 7.0), 1.0)
    mat[0, 1] += rng.uniform(-0.06, 0.06)
    mask_np = cv2.warpAffine(mask_np, mat, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)

    # Gentle morphology: allow dilation for bold emboss, only erode 2x2 when stroke is thick enough
    morph_p = rng.random()
    if morph_p < 0.28:
        k = int(rng.choice([2, 3]))
        mask_np = cv2.dilate(mask_np, np.ones((k, k), np.uint8), iterations=1)
    elif morph_p < 0.38 and sw >= 1:
        mask_np = cv2.erode(mask_np, np.ones((2, 2), np.uint8), iterations=1)

    alpha = np.clip(mask_np / 255.0, 0.0, 1.0)
    alpha_soft = cv2.GaussianBlur(alpha, (3, 3), rng.uniform(0.45, 1.15))
    bg = make_card_background(size, size, rng)
    bg_lum = float(bg.mean())
    p = rng.random()

    if p < 0.58:
        # 3D embossed bevel relief with guaranteed foreground/rim visibility (prevents invisible or 8->3 digits)
        dx = float(rng.choice([-3, -2, -1, 1, 2, 3]))
        dy = float(rng.choice([-3, -2, -1, 1, 2, 3]))
        hi = np.clip(alpha_soft - cv2.warpAffine(alpha_soft, np.float32([[1, 0, dx], [0, 1, dy]]), (size, size)), 0.0, 1.0)
        sh = np.clip(
            cv2.warpAffine(alpha_soft, np.float32([[1, 0, -dx * 1.2], [0, 1, -dy * 1.2]]), (size, size)) - alpha_soft,
            0.0,
            1.0,
        )
        # Subtle isotropic stroke rim so opposite side of 8/0/6 never disappears into the card
        rim = np.clip(alpha_soft - cv2.erode(alpha_soft, np.ones((3, 3), np.float32)), 0.0, 1.0)
        hi = cv2.GaussianBlur(hi, (3, 3), rng.uniform(0.4, 1.1))
        sh = cv2.GaussianBlur(sh, (5, 5), rng.uniform(0.8, 1.6))

        if rng.random() < 0.45:
            # Same-color embossed relief: mix subtle pure-bevel (~22%) and medium-contrast emboss
            bg = np.clip(bg, 36.0, 218.0)
            bg_lum = float(bg.mean())
            if rng.random() < 0.45:
                delta = rng.uniform(-16.0, 22.0)
                hi_gain, sh_gain = rng.uniform(78, 142), rng.uniform(70, 128)
            else:
                delta = rng.uniform(26.0, 56.0) * (-1.0 if bg_lum > 145.0 else 1.0)
                hi_gain, sh_gain = rng.uniform(62, 130), rng.uniform(58, 118)
            face = np.clip(bg + delta, 15.0, 245.0)
        else:
            # Silver / gold / dark metallic foil embossed ink with guaranteed luminance separation
            if bg_lum > 175.0:
                inks = [(38, 44, 52), (62, 68, 76), (95, 78, 45), (30, 52, 82)]
            else:
                inks = [(238, 242, 246), (218, 224, 232), (242, 212, 132), (250, 248, 240)]
            ink = np.clip(np.array(inks[rng.integers(len(inks))], dtype=np.float32) + rng.uniform(-14, 14, 3), 0, 255)
            mix = rng.uniform(0.50, 0.90)
            face = bg * (1.0 - mix) + ink * mix
            hi_gain, sh_gain = rng.uniform(62, 130), rng.uniform(58, 118)
        img = bg * (1.0 - alpha_soft[..., None]) + face * alpha_soft[..., None]
        rim_sign = -1.0 if bg_lum > 155.0 else 1.0
        img = (
            img
            + hi[..., None] * hi_gain
            - sh[..., None] * sh_gain
            + rim[..., None] * rim_sign * rng.uniform(16, 34)
        )
    elif p < 0.82:
        # Metallic / shadowed embossed digits with strict light/dark contrast
        dx, dy = float(rng.choice([-2, -1, 1, 2])), float(rng.choice([1, 2, 3]))
        sh = cv2.GaussianBlur(cv2.warpAffine(alpha_soft, np.float32([[1, 0, dx], [0, 1, dy]]), (size, size)), (5, 5), 1.3)
        ink = rng.uniform(212, 252, 3).astype(np.float32) if bg_lum < 135.0 else rng.uniform(14, 72, 3).astype(np.float32)
        img = bg * (1.0 - sh[..., None] * rng.uniform(0.32, 0.62))
        img = img * (1.0 - alpha_soft[..., None]) + ink * alpha_soft[..., None]
    else:
        # Flat printed digits with strict luminance contrast >= 65
        ink = rng.uniform(12, 72, 3).astype(np.float32) if bg_lum >= 125.0 else rng.uniform(202, 252, 3).astype(np.float32)
        op = rng.uniform(0.78, 1.0)
        img = bg * (1.0 - alpha_soft[..., None] * op) + ink * (alpha_soft[..., None] * op)

    ys, xs = np.where(alpha > 0.15)
    if len(ys) > 0 and len(xs) > 0:
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        bw, bh = max(x1 - x0 + 1, 8), max(y1 - y0 + 1, 8)
        # Non-negative vertical padding preserves Farrington-7B digit '1' bottom base serif!
        if rng.random() < 0.10:
            pad_t, pad_b = int(bh * rng.uniform(0.02, 0.08)), int(bh * rng.uniform(0.20, 0.42))
        else:
            pad_t, pad_b = int(bh * rng.uniform(0.03, 0.16)), int(bh * rng.uniform(0.04, 0.18))
        pad_l, pad_r = int(bw * rng.uniform(0.02, 0.20)), int(bw * rng.uniform(0.02, 0.20))
        crop = img[max(0, y0 - pad_t) : min(size, y1 + 1 + pad_b), max(0, x0 - pad_l) : min(size, x1 + 1 + pad_r)]
    else:
        crop = img

    if rng.random() < 0.08 and crop.shape[0] >= 14:
        bar_h = int(rng.integers(2, 4))
        # Never mask bottom of '1' (protects base serif against 1->7 ambiguity)
        if digit != 1 and rng.random() < 0.5:
            crop[-bar_h:, :] = np.clip(crop[-bar_h:, :] * rng.uniform(0.45, 0.8), 0, 255)
        else:
            crop[:bar_h, :] = np.clip(crop[:bar_h, :] * rng.uniform(0.45, 0.8), 0, 255)

    interp = int(rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    out = cv2.resize(np.clip(crop, 0, 255).astype(np.uint8), (24, 24), interpolation=interp).astype(np.float32)
    if rng.random() < 0.45:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.25, 0.80))
    if rng.random() < 0.55:
        out += rng.normal(0, rng.uniform(1.2, 6.5), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def load_svhn_balanced(
    svhn_per_class: int,
    rng: np.random.Generator,
    v2_zip: Path | None = None,
    svhn_mat: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if v2_zip is not None and v2_zip.exists():
        xs, ys = [], []
        with zipfile.ZipFile(v2_zip) as zf:
            for name in sorted(zf.namelist()):
                if "/images/svhn_balanced/" in name and name.endswith(".png"):
                    cls = int(name.split("/images/svhn_balanced/")[1].split("/")[0])
                    im = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
                    xs.append(np.array(im, dtype=np.uint8))
                    ys.append(cls)
        if xs:
            return np.stack(xs, axis=0), np.array(ys, dtype=np.int32)

    import scipy.io

    mat_path = svhn_mat or Path("/tmp/svhn_train_32x32.mat")
    mat_path.parent.mkdir(parents=True, exist_ok=True)
    if not mat_path.exists():
        urllib.request.urlretrieve("http://ufldl.stanford.edu/housenumbers/train_32x32.mat", str(mat_path))
    svhn = scipy.io.loadmat(str(mat_path))
    x_all = np.transpose(svhn["X"], (3, 0, 1, 2))
    y_all = svhn["y"].reshape(-1).astype(np.int32)
    y_all[y_all == 10] = 0
    xs, ys = [], []
    for d in range(10):
        idxs = np.where(y_all == d)[0]
        for idx in rng.choice(idxs, size=min(svhn_per_class, len(idxs)), replace=False):
            xs.append(cv2.resize(x_all[idx, 2:30, 2:30, :], (24, 24), interpolation=cv2.INTER_AREA))
            ys.append(d)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int32)


def stratified_split(y: np.ndarray, val_ratio: float = 0.15, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in range(10):
        idxs = np.where(y == c)[0]
        rng.shuffle(idxs)
        n_va = max(1, int(round(len(idxs) * val_ratio)))
        va.extend(idxs[:n_va].tolist())
        tr.extend(idxs[n_va:].tolist())
    return np.array(sorted(tr), dtype=np.int32), np.array(sorted(va), dtype=np.int32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cleaned BankCard Digits Dataset v3_clean (24x24x3)")
    parser.add_argument("--v2-tfrecords", required=True, help="Directory containing v2 TFRecords")
    parser.add_argument("--output-dir", required=True, help="Output directory for v3_clean dataset & zip")
    parser.add_argument("--v2-zip", default="", help="Optional path to bankcard_digits_dataset_v2.zip (reuses SVHN)")
    parser.add_argument("--svhn-mat", default="", help="Optional cache path for SVHN train_32x32.mat")
    parser.add_argument("--font-dir", default="card_fonts", help="Directory for Farrington-7B & OCR-B TTF fonts")
    parser.add_argument("--no-download-fonts", action="store_true", help="Do not download ISO fonts from GitHub")
    parser.add_argument("--syn-per-class", type=int, default=2500)
    parser.add_argument("--svhn-per-class", type=int, default=1000)
    parser.add_argument("--near-dup-test-thresh", type=float, default=0.96)
    parser.add_argument("--near-dup-internal-thresh", type=float, default=0.985)
    parser.add_argument("--skip-pngs", action="store_true", help="Skip PNG export (TFRecords only)")
    parser.add_argument("--skip-zip", action="store_true", help="Skip zip archive creation")
    parser.add_argument("--preview-grid", default="", help="Optional path to save a 10x10 synthetic sample preview PNG")
    args = parser.parse_args()

    t0 = time.time()
    v2_dir = Path(args.v2_tfrecords)
    out_base = Path(args.output_dir)
    out_root = out_base / "bankcard_digits_dataset_v3_clean"
    tfrec_dir = out_root / "tfrecords"
    img_dir = out_root / "images"

    x_rtr, y_rtr = load_tfrecord_arrays(v2_dir / "train_real_dedup.tfrecords")
    x_rva, y_rva = load_tfrecord_arrays(v2_dir / "val_real.tfrecords")
    x_real = np.concatenate([x_rtr, x_rva], axis=0)
    y_real = np.concatenate([y_rtr, y_rva], axis=0)
    x_te_raw, y_te_raw = load_tfrecord_arrays(v2_dir / "test_clean.tfrecords")
    x_te_all, y_te_all = load_tfrecord_arrays(v2_dir / "test_all.tfrecords")

    # 1. Clean test_clean -> test_verified_clean (preserve test_raw_clean untouched!)
    te_keep_idx, y_te_ver_list = [], []
    test_manifest: dict[str, list] = {"relabelled": [], "dropped": []}
    for i in range(len(x_te_raw)):
        if i in TEST_CLEAN_DROP:
            test_manifest["dropped"].append({"idx": i, "old_label": int(y_te_raw[i]), "reason": "corrupt_or_multidigit"})
            continue
        new_lbl = TEST_CLEAN_RELABEL.get(i, int(y_te_raw[i]))
        if i in TEST_CLEAN_RELABEL:
            test_manifest["relabelled"].append({"idx": i, "old_label": int(y_te_raw[i]), "new_label": new_lbl})
        te_keep_idx.append(i)
        y_te_ver_list.append(new_lbl)
    x_te_ver = x_te_raw[te_keep_idx]
    y_te_ver = np.array(y_te_ver_list, dtype=np.int32)

    # 2. Clean real_pool: drop corrupt + relabel mislabeled + remove train<->test & internal near-dups
    xr_g = x_real.mean(axis=-1).reshape(len(x_real), -1).astype(np.float32)
    xt_g = x_te_raw.mean(axis=-1).reshape(len(x_te_raw), -1).astype(np.float32)
    xr_n = (xr_g - xr_g.mean(1, keepdims=True)) / (xr_g.std(1, keepdims=True) + 1e-5)
    xt_n = (xt_g - xt_g.mean(1, keepdims=True)) / (xt_g.std(1, keepdims=True) + 1e-5)
    sim_rt = (xr_n @ xt_n.T) / xr_n.shape[1]
    train_leak_mask = sim_rt.max(axis=1) >= args.near_dup_test_thresh

    sim_rr = (xr_n @ xr_n.T) / xr_n.shape[1]
    dropped_near_dup_internal: set[int] = set()
    for i in range(len(x_real)):
        if i in dropped_near_dup_internal or i in REAL_POOL_DROP or train_leak_mask[i]:
            continue
        dups = np.where(sim_rr[i, i + 1 :] >= args.near_dup_internal_thresh)[0] + (i + 1)
        for j in dups:
            dropped_near_dup_internal.add(int(j))

    real_keep_idx, y_real_clean_list = [], []
    train_manifest: dict[str, list] = {
        "relabelled": [],
        "dropped_corrupt": [],
        "dropped_test_near_dup": [],
        "dropped_internal_near_dup": [],
    }
    for i in range(len(x_real)):
        if i in REAL_POOL_DROP:
            train_manifest["dropped_corrupt"].append({"idx": i, "old_label": int(y_real[i])})
            continue
        if train_leak_mask[i]:
            train_manifest["dropped_test_near_dup"].append(
                {"idx": i, "old_label": int(y_real[i]), "max_sim": round(float(sim_rt[i].max()), 4)}
            )
            continue
        if i in dropped_near_dup_internal:
            train_manifest["dropped_internal_near_dup"].append(i)
            continue
        new_lbl = REAL_POOL_RELABEL.get(i, int(y_real[i]))
        if i in REAL_POOL_RELABEL:
            train_manifest["relabelled"].append({"idx": i, "old_label": int(y_real[i]), "new_label": new_lbl})
        real_keep_idx.append(i)
        y_real_clean_list.append(new_lbl)

    x_real_clean = x_real[real_keep_idx]
    y_real_clean = np.array(y_real_clean_list, dtype=np.int32)
    tr_i, va_i = stratified_split(y_real_clean, val_ratio=0.15, seed=42)
    x_tr_c, y_tr_c = x_real_clean[tr_i], y_real_clean[tr_i]
    x_va_c, y_va_c = x_real_clean[va_i], y_real_clean[va_i]

    print(
        f"Real cleaned pool: {len(x_real)} -> {len(x_real_clean)} "
        f"(relabel={len(train_manifest['relabelled'])}, corrupt={len(train_manifest['dropped_corrupt'])}, "
        f"test_near_dup={len(train_manifest['dropped_test_near_dup'])}, "
        f"internal_near_dup={len(train_manifest['dropped_internal_near_dup'])})"
    )

    # 3. Synthesize Farrington-7B + OCR-B + flat card digits
    pool = build_font_pool(Path(args.font_dir), download_fonts=not args.no_download_fonts)
    font_cache: dict = {}
    rng = np.random.default_rng(202603)
    xs_syn, ys_syn = [], []
    for d in range(10):
        for _ in range(args.syn_per_class):
            xs_syn.append(synthesize_card_digit(d, pool, font_cache, rng))
            ys_syn.append(d)
    x_syn = np.stack(xs_syn, axis=0)
    y_syn = np.array(ys_syn, dtype=np.int32)
    print(f"Synthesized {len(x_syn)} ISO Farrington-7B/OCR-B digits (mean={x_syn.mean():.1f}, std={x_syn.std():.1f})")

    if args.preview_grid:
        grid = np.zeros((10 * 24, 10 * 24, 3), dtype=np.uint8)
        for d in range(10):
            for k in range(min(10, args.syn_per_class)):
                grid[d * 24 : (d + 1) * 24, k * 24 : (k + 1) * 24] = x_syn[d * args.syn_per_class + k]
        Image.fromarray(grid).save(args.preview_grid)
        print(f"Saved preview grid -> {args.preview_grid}")

    # 4. Load balanced SVHN digits
    x_svhn, y_svhn = load_svhn_balanced(
        args.svhn_per_class,
        rng,
        v2_zip=Path(args.v2_zip) if args.v2_zip else None,
        svhn_mat=Path(args.svhn_mat) if args.svhn_mat else None,
    )

    # 5. Write outputs
    if out_root.exists():
        shutil.rmtree(out_root)
    tfrec_dir.mkdir(parents=True, exist_ok=True)

    x_train_v3 = np.concatenate([x_tr_c, x_syn, x_svhn], axis=0).astype(np.uint8)
    y_train_v3 = np.concatenate([y_tr_c, y_syn, y_svhn], axis=0).astype(np.int32)

    tfr_meta: dict[str, dict] = {}
    for fname, xs, ys, seed in [
        ("train_v3_clean.tfrecords", x_train_v3, y_train_v3, 2026),
        ("train_real_clean.tfrecords", x_tr_c, y_tr_c, 2026),
        ("val_real_clean.tfrecords", x_va_c, y_va_c, None),
        ("test_verified_clean.tfrecords", x_te_ver, y_te_ver, None),
        ("test_raw_clean.tfrecords", x_te_raw, y_te_raw, None),
        ("test_all.tfrecords", x_te_all, y_te_all, None),
    ]:
        fp = tfrec_dir / fname
        write_tfrecord(fp, xs, ys, shuffle_seed=seed)
        tfr_meta[fname] = {
            "count": int(len(xs)),
            "size_bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
            "class_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(ys, return_counts=True))},
        }
        print(f"  wrote {fname:32s}: {len(xs):6d} ({fp.stat().st_size / 1024 / 1024:.2f} MB)")

    if not args.skip_pngs:
        img_dir.mkdir(parents=True, exist_ok=True)
        for sname, xs, ys in [
            ("real_train_clean", x_tr_c, y_tr_c),
            ("real_val_clean", x_va_c, y_va_c),
            ("real_test_verified_clean", x_te_ver, y_te_ver),
            ("synthetic_farrington_ocr", x_syn, y_syn),
            ("svhn_balanced", x_svhn, y_svhn),
        ]:
            for d in range(10):
                (img_dir / sname / str(d)).mkdir(parents=True, exist_ok=True)
            cnts = [0] * 10
            for im, lb in zip(xs, ys):
                lb = int(lb)
                idx = cnts[lb]
                cnts[lb] += 1
                Image.fromarray(im.astype(np.uint8)).save(
                    img_dir / sname / str(lb) / f"{sname}_{lb}_{idx:05d}.png", compress_level=1
                )

    (out_root / "cleaning_manifest.json").write_text(
        json.dumps({"real_pool_cleaning": train_manifest, "test_clean_audit": test_manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_root / "dataset_info.json").write_text(
        json.dumps(
            {
                "dataset_name": "bankcard_digits_dataset_v3_clean",
                "version": "3.0",
                "image_shape": [24, 24, 3],
                "fonts_used": sorted({os.path.basename(p) for p in pool}),
                "tfrecords": tfr_meta,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if not args.skip_zip:
        zip_out = out_base / "bankcard_digits_dataset_v3_clean.zip"
        with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for root, _, files in os.walk(out_root):
                for fn in sorted(files):
                    full = Path(root) / fn
                    zf.write(full, full.relative_to(out_base))
        print(f"Packaged zip ({zip_out.stat().st_size / 1024 / 1024:.2f} MB, sha256={sha256_file(zip_out)[:16]}...)")

    print(f"Finished v3_clean build in {time.time() - t0:.1f}s -> {out_root}")


if __name__ == "__main__":
    main()
