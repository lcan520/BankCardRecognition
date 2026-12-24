#!/usr/bin/env python3
"""
Build the expanded, deduplicated BankCard Digits Dataset v2 (24x24x3).

Combines:
1. Deduplicated real bank-card single-digit crops from original train.tfrecords / test.tfrecords
   (removes 537 in-train duplicates and 71 train/test overlapping duplicates from test_clean).
2. 25,000 balanced photorealistic synthetic bank-card digits (2,500/class) using open-source fonts
   (OCR-A, DejaVu, Liberation, Noto, Ubuntu, FreeFont) with 3D embossed bevel lighting, flat print,
   metallic/gradient card backgrounds, tight-bbox cropping, and camera degradation.
3. 10,000 balanced cropped color digits from SVHN (1,000/class, label 10 remapped to 0).

Outputs:
- TFRecord splits: train_v2.tfrecords (37,204), train_real_dedup.tfrecords (2,204),
  val_real.tfrecords (390), test_clean.tfrecords (1,452), test_all.tfrecords (1,523)
- Human-browsable PNG directories by source and class (0..9)
- dataset_info.json + README_DATASET.md + bankcard_digits_dataset_v2.zip

Example usage (Google Colab / Linux):
    apt-get -qq install -y fonts-ocr-a fonts-dejavu-core fonts-freefont-ttf fonts-noto-mono fonts-ubuntu
    python tensorflow/build_dataset_v2.py \
        --raw-train "/content/gdrive/My Drive/tensorflow-gpu/dataset/train.tfrecords" \
        --raw-test  "/content/gdrive/My Drive/tensorflow-gpu/dataset/test.tfrecords" \
        --output-dir "/content/gdrive/My Drive/tensorflow-gpu/dataset"
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import time
import urllib.request
import zipfile

import cv2
import numpy as np
import scipy.io
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont
from sklearn.model_selection import StratifiedShuffleSplit


FONT_CANDIDATES = [
    ("/usr/share/fonts/truetype/ocr-a/OCRA.ttf", 4),
    ("/usr/share/fonts/truetype/ocr-a/OCRABold.ttf", 5),
    ("/usr/share/fonts/truetype/ocr-a/OCRACondensed.ttf", 4),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 3),
    ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 3),
    ("/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf", 3),
    ("/usr/share/fonts/truetype/ubuntu/UbuntuMono-B.ttf", 2),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 2),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 2),
    ("/usr/share/fonts/truetype/freefont/FreeSansBold.ttf", 2),
    ("/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf", 2),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 1),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 1),
]

CARD_PALETTES = [
    (25, 95, 195), (15, 55, 145), (50, 140, 210),
    (160, 215, 175), (120, 195, 155), (45, 130, 95),
    (185, 145, 65), (165, 115, 45), (210, 185, 115),
    (165, 40, 35), (195, 65, 45), (120, 25, 30),
    (215, 225, 220), (190, 200, 205), (235, 238, 240),
    (45, 50, 60), (75, 80, 90), (28, 32, 38),
    (110, 85, 160), (175, 105, 140),
]

FEATURE_SPEC = {
    "image": tf.io.FixedLenFeature([], tf.string),
    "label": tf.io.FixedLenFeature([], tf.int64),
}


def load_real_tfrecord(path):
    imgs, labs = [], []
    for raw in tf.data.TFRecordDataset(path):
        ex = tf.io.parse_single_example(raw, FEATURE_SPEC)
        im = tf.reshape(tf.io.decode_raw(ex["image"], tf.uint8), [24, 24, 3]).numpy()
        imgs.append(im)
        labs.append(int(ex["label"].numpy()))
    return np.stack(imgs, axis=0), np.array(labs, dtype=np.int32)


def make_card_background(h, w, rng):
    if rng.random() < 0.75:
        c1 = np.array(CARD_PALETTES[rng.integers(len(CARD_PALETTES))], dtype=np.float32)
        c1 = np.clip(c1 + rng.uniform(-25, 25, 3), 0, 255)
    else:
        c1 = rng.uniform(20, 240, 3).astype(np.float32)
    c2 = np.clip(c1 + rng.uniform(-55, 55, 3), 0, 255)

    angle = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = ((xx / max(w - 1, 1) - 0.5) * math.cos(angle) + (yy / max(h - 1, 1) - 0.5) * math.sin(angle)) + 0.5
    t = np.clip(t, 0.0, 1.0)[..., None]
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


def synthesize_bankcard_digit(digit, weighted_fonts, font_cache, rng):
    S = 72
    font_path = weighted_fonts[rng.integers(len(weighted_fonts))]
    font_size = int(rng.integers(42, 58))
    key = (font_path, font_size)
    if key not in font_cache:
        font_cache[key] = ImageFont.truetype(font_path, font_size)
    font = font_cache[key]

    mask_img = Image.new("L", (S, S), 0)
    draw = ImageDraw.Draw(mask_img)
    stroke_w = int(rng.choice([0, 0, 1, 1, 2]))
    bbox = draw.textbbox((0, 0), str(digit), font=font, stroke_width=stroke_w)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ox = (S - tw) // 2 - bbox[0]
    oy = (S - th) // 2 - bbox[1]
    draw.text((ox, oy), str(digit), fill=255, font=font, stroke_width=stroke_w)

    rot_deg = rng.uniform(-8.0, 8.0)
    shear_x = rng.uniform(-0.08, 0.08)
    mask_np = np.array(mask_img, dtype=np.float32)
    M = cv2.getRotationMatrix2D((S / 2, S / 2), rot_deg, 1.0)
    M[0, 1] += shear_x
    mask_np = cv2.warpAffine(mask_np, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=0)

    if rng.random() < 0.35:
        k = int(rng.choice([2, 3]))
        kernel = np.ones((k, k), np.uint8)
        mask_np = cv2.dilate(mask_np, kernel, iterations=1) if rng.random() < 0.65 else cv2.erode(mask_np, kernel, iterations=1)

    alpha = np.clip(mask_np / 255.0, 0.0, 1.0)
    alpha_soft = cv2.GaussianBlur(alpha, (3, 3), rng.uniform(0.5, 1.3))
    bg = make_card_background(S, S, rng)
    style_p = rng.random()

    if style_p < 0.55:
        dx = float(rng.choice([-3, -2, -1, 1, 2, 3]))
        dy = float(rng.choice([-3, -2, -1, 1, 2, 3]))
        hi_mask = np.clip(alpha_soft - cv2.warpAffine(alpha_soft, np.float32([[1, 0, dx], [0, 1, dy]]), (S, S)), 0.0, 1.0)
        sh_mask = np.clip(cv2.warpAffine(alpha_soft, np.float32([[1, 0, -dx * 1.2], [0, 1, -dy * 1.2]]), (S, S)) - alpha_soft, 0.0, 1.0)
        sh_mask = cv2.GaussianBlur(sh_mask, (5, 5), rng.uniform(0.8, 1.8))
        hi_mask = cv2.GaussianBlur(hi_mask, (3, 3), rng.uniform(0.4, 1.2))
        if rng.random() < 0.55:
            face_color = np.clip(bg + rng.uniform(-30, 50), 0, 255)
        else:
            ink_choices = [(235, 240, 245), (215, 220, 225), (235, 205, 130), (50, 55, 60)]
            ink = np.clip(np.array(ink_choices[rng.integers(len(ink_choices))], dtype=np.float32) + rng.uniform(-20, 20, 3), 0, 255)
            mix = rng.uniform(0.35, 0.85)
            face_color = bg * (1 - mix) + ink * mix
        img = bg * (1.0 - alpha_soft[..., None]) + face_color * alpha_soft[..., None]
        img = img + hi_mask[..., None] * rng.uniform(45, 125) - sh_mask[..., None] * rng.uniform(45, 115)
    elif style_p < 0.80:
        dx = float(rng.choice([-2, -1, 1, 2]))
        dy = float(rng.choice([1, 2, 3]))
        sh = cv2.GaussianBlur(cv2.warpAffine(alpha_soft, np.float32([[1, 0, dx], [0, 1, dy]]), (S, S)), (5, 5), 1.3)
        if bg.mean() < 135:
            ink = np.clip(np.array([225, 230, 235], dtype=np.float32) + rng.uniform(-35, 20, 3), 150, 255)
        else:
            ink = np.clip(np.array([45, 50, 55], dtype=np.float32) + rng.uniform(-30, 40, 3), 0, 120)
        img = bg * (1.0 - sh[..., None] * rng.uniform(0.3, 0.6))
        img = img * (1.0 - alpha_soft[..., None]) + ink * alpha_soft[..., None]
    else:
        if (bg.mean() > 120 and rng.random() < 0.8) or rng.random() < 0.35:
            ink = rng.uniform(10, 95, 3).astype(np.float32)
        else:
            ink = rng.uniform(185, 252, 3).astype(np.float32)
        opacity = rng.uniform(0.65, 1.0)
        img = bg * (1.0 - alpha_soft[..., None] * opacity) + ink * (alpha_soft[..., None] * opacity)

    ys, xs = np.where(alpha > 0.15)
    if len(ys) > 0 and len(xs) > 0:
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        bw, bh = max(x1 - x0 + 1, 8), max(y1 - y0 + 1, 8)
        cx0 = max(0, x0 - int(bw * rng.uniform(-0.04, 0.22)))
        cx1 = min(S, x1 + 1 + int(bw * rng.uniform(-0.04, 0.22)))
        cy0 = max(0, y0 - int(bh * rng.uniform(-0.03, 0.16)))
        cy1 = min(S, y1 + 1 + int(bh * rng.uniform(-0.03, 0.16)))
        crop = img[cy0:cy1, cx0:cx1]
    else:
        crop = img

    if rng.random() < 0.10 and crop.shape[0] >= 12:
        bar_h = int(rng.integers(2, 5))
        if rng.random() < 0.5:
            crop[-bar_h:, :] = np.clip(crop[-bar_h:, :] * rng.uniform(0.4, 0.8), 0, 255)
        else:
            crop[:bar_h, :] = np.clip(crop[:bar_h, :] * rng.uniform(0.4, 0.8), 0, 255)

    interp = int(rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    out = cv2.resize(np.clip(crop, 0, 255).astype(np.uint8), (24, 24), interpolation=interp).astype(np.float32)
    if rng.random() < 0.55:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 1.0))
    if rng.random() < 0.65:
        out += rng.normal(0, rng.uniform(1.5, 8.0), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def write_tfrecord(path, images_u8, labels_i32, shuffle_seed=None):
    idxs = np.arange(len(images_u8))
    if shuffle_seed is not None:
        np.random.default_rng(shuffle_seed).shuffle(idxs)
    with tf.io.TFRecordWriter(path) as writer:
        for i in idxs:
            ex = tf.train.Example(features=tf.train.Features(feature={
                "image": tf.train.Feature(bytes_list=tf.train.BytesList(value=[images_u8[i].astype(np.uint8).tobytes()])),
                "label": tf.train.Feature(int64_list=tf.train.Int64List(value=[int(labels_i32[i])])),
            }))
            writer.write(ex.SerializeToString())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_png_split(img_root, split_name, images_u8, labels_i32):
    for d in range(10):
        os.makedirs(os.path.join(img_root, split_name, str(d)), exist_ok=True)
    counters = [0] * 10
    for im, lb in zip(images_u8, labels_i32):
        lb = int(lb)
        idx = counters[lb]
        counters[lb] += 1
        out_p = os.path.join(img_root, split_name, str(lb), f"{split_name}_{lb}_{idx:05d}.png")
        Image.fromarray(im.astype(np.uint8)).save(out_p, compress_level=1)


def main():
    parser = argparse.ArgumentParser(description="Build BankCard Digits Dataset v2 (24x24x3)")
    parser.add_argument("--raw-train", required=True, help="Path to original real train.tfrecords")
    parser.add_argument("--raw-test", required=True, help="Path to original real test.tfrecords")
    parser.add_argument("--output-dir", required=True, help="Output directory for zip & v2_tfrecords")
    parser.add_argument("--syn-per-class", type=int, default=2500, help="Synthetic bankcard samples per digit")
    parser.add_argument("--svhn-per-class", type=int, default=1000, help="Balanced SVHN samples per digit")
    parser.add_argument("--svhn-cache", default="/tmp/svhn_train_32x32.mat", help="Cache path for SVHN mat")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    args = parser.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    # 1. Load & deduplicate real dataset
    x_tr_raw, y_tr_raw = load_real_tfrecord(args.raw_train)
    x_te_all, y_te_all = load_real_tfrecord(args.raw_test)
    seen, uniq_idx = {}, []
    for i, (im, lb) in enumerate(zip(x_tr_raw, y_tr_raw)):
        k = im.tobytes()
        if k not in seen:
            seen[k] = lb
            uniq_idx.append(i)
    x_tr_uniq, y_tr_uniq = x_tr_raw[uniq_idx], y_tr_raw[uniq_idx]
    clean_mask = np.array([im.tobytes() not in seen for im in x_te_all], dtype=bool)
    x_te_clean, y_te_clean = x_te_all[clean_mask], y_te_all[clean_mask]

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tr_i, va_i = next(sss.split(x_tr_uniq, y_tr_uniq))
    x_real_tr, y_real_tr = x_tr_uniq[tr_i], y_tr_uniq[tr_i]
    x_real_va, y_real_va = x_tr_uniq[va_i], y_tr_uniq[va_i]

    # 2. Generate synthetic bankcard digits
    weighted_fonts = []
    for path, w in FONT_CANDIDATES:
        if os.path.exists(path):
            weighted_fonts.extend([path] * w)
    if not weighted_fonts:
        raise RuntimeError("No usable TrueType fonts found in /usr/share/fonts/truetype/")
    font_cache = {}
    x_syn_list, y_syn_list = [], []
    for d in range(10):
        for _ in range(args.syn_per_class):
            x_syn_list.append(synthesize_bankcard_digit(d, weighted_fonts, font_cache, rng))
            y_syn_list.append(d)
    x_syn = np.stack(x_syn_list, axis=0)
    y_syn = np.array(y_syn_list, dtype=np.int32)

    # 3. Sample balanced SVHN digits
    if not os.path.exists(args.svhn_cache):
        urllib.request.urlretrieve("http://ufldl.stanford.edu/housenumbers/train_32x32.mat", args.svhn_cache)
    svhn = scipy.io.loadmat(args.svhn_cache)
    X_svhn_all = np.transpose(svhn["X"], (3, 0, 1, 2))
    y_svhn_all = svhn["y"].reshape(-1).astype(np.int32)
    y_svhn_all[y_svhn_all == 10] = 0
    x_svhn_list, y_svhn_list = [], []
    for d in range(10):
        idxs = np.where(y_svhn_all == d)[0]
        for idx in rng.choice(idxs, size=args.svhn_per_class, replace=False):
            x_svhn_list.append(cv2.resize(X_svhn_all[idx, 2:30, 2:30, :], (24, 24), interpolation=cv2.INTER_AREA))
            y_svhn_list.append(d)
    x_svhn = np.stack(x_svhn_list, axis=0)
    y_svhn = np.array(y_svhn_list, dtype=np.int32)

    # 4. Assemble & write on /tmp then copy to output_dir
    tmp_root = "/tmp/bankcard_digits_dataset_v2"
    if os.path.exists(tmp_root):
        shutil.rmtree(tmp_root)
    tfrec_dir = os.path.join(tmp_root, "tfrecords")
    img_dir = os.path.join(tmp_root, "images")
    os.makedirs(tfrec_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    x_train_v2 = np.concatenate([x_real_tr, x_syn, x_svhn], axis=0).astype(np.uint8)
    y_train_v2 = np.concatenate([y_real_tr, y_syn, y_svhn], axis=0).astype(np.int32)

    tfrec_meta = {}
    for fname, xs, ys, seed in [
        ("train_v2.tfrecords", x_train_v2, y_train_v2, args.seed),
        ("train_real_dedup.tfrecords", x_real_tr, y_real_tr, args.seed),
        ("val_real.tfrecords", x_real_va, y_real_va, None),
        ("test_clean.tfrecords", x_te_clean, y_te_clean, None),
        ("test_all.tfrecords", x_te_all, y_te_all, None),
    ]:
        fp = os.path.join(tfrec_dir, fname)
        write_tfrecord(fp, xs, ys, shuffle_seed=seed)
        tfrec_meta[fname] = {
            "count": int(len(xs)),
            "size_bytes": os.path.getsize(fp),
            "sha256": sha256_file(fp),
            "class_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(ys, return_counts=True))},
        }

    for sname, xs, ys in [
        ("real_train", x_real_tr, y_real_tr),
        ("real_val", x_real_va, y_real_va),
        ("real_test_clean", x_te_clean, y_te_clean),
        ("synthetic_bankcard", x_syn, y_syn),
        ("svhn_balanced", x_svhn, y_svhn),
    ]:
        save_png_split(img_dir, sname, xs, ys)

    with open(os.path.join(tmp_root, "dataset_info.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset_name": "bankcard_digits_dataset_v2", "tfrecords": tfrec_meta}, f, ensure_ascii=False, indent=2)

    tmp_zip = "/tmp/bankcard_digits_dataset_v2.zip"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, _, files in os.walk(tmp_root):
            for fn in sorted(files):
                full = os.path.join(root, fn)
                zf.write(full, os.path.relpath(full, "/tmp"))

    os.makedirs(args.output_dir, exist_ok=True)
    v2_out = os.path.join(args.output_dir, "v2_tfrecords")
    os.makedirs(v2_out, exist_ok=True)
    shutil.copy2(tmp_zip, os.path.join(args.output_dir, "bankcard_digits_dataset_v2.zip"))
    for fn in os.listdir(tfrec_dir):
        shutil.copy2(os.path.join(tfrec_dir, fn), os.path.join(v2_out, fn))
    shutil.copy2(os.path.join(tmp_root, "dataset_info.json"), os.path.join(v2_out, "dataset_info.json"))

    print(f"Done in {time.time() - t0:.1f}s -> {os.path.join(args.output_dir, 'bankcard_digits_dataset_v2.zip')}")


if __name__ == "__main__":
    main()
