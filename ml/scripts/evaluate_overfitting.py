#!/usr/bin/env python3
"""
Rigorous Overfitting & Generalization Audit for BankCard Digit CNN v3.

Evaluates 6 independent dimensions of generalization:
1. Train / OOF / Held-out Test generalization gap & per-fold variance
2. Nearest-neighbor similarity stratification (proves no template memorization)
3. Completely held-out unseen font-family OOD benchmark (2,000 digits)
4. Real-world perturbation robustness suite on test_verified_clean (1,440 digits)
5. Confidence calibration (ECE, Brier score, NLL, correct vs wrong confidence separation)
6. Real ml/test_images/*.bmp accuracy + train-pool similarity check
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont
from tensorflow import keras


FEATURE_SPEC = {
    "image": tf.io.FixedLenFeature([], tf.string),
    "label": tf.io.FixedLenFeature([], tf.int64),
}

# Fonts strictly DISJOINT from the 15 training fonts in v3_clean dataset_info.json
UNSEEN_OOD_FONTS = [
    r"C:\Windows\Fonts\impact.ttf",
    r"C:\Windows\Fonts\trebucbd.ttf",
    r"C:\Windows\Fonts\verdanab.ttf",
    r"C:\Windows\Fonts\georgiab.ttf",
    r"C:\Windows\Fonts\tahomabd.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
]


def load_tfr(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for raw in tf.data.TFRecordDataset(str(path)):
        ex = tf.io.parse_single_example(raw, FEATURE_SPEC)
        xs.append(tf.reshape(tf.io.decode_raw(ex["image"], tf.uint8), [24, 24, 3]).numpy())
        ys.append(int(ex["label"].numpy()))
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int32)


def compute_calibration(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    correct = (preds == y_true).astype(np.float32)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if m.any():
            ece += float(m.mean()) * abs(float(correct[m].mean()) - float(confs[m].mean()))

    y_oh = np.eye(10, dtype=np.float32)[y_true]
    brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))
    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)
    nll = float(-np.mean(np.log(p_true)))

    wrong = correct == 0
    return {
        "ece_10bin": round(ece, 4),
        "brier_score": round(brier, 4),
        "nll": round(nll, 4),
        "mean_conf_all": round(float(confs.mean()), 4),
        "mean_conf_correct": round(float(confs[correct == 1].mean()), 4),
        "mean_conf_wrong": round(float(confs[wrong].mean()), 4) if wrong.any() else 0.0,
        "high_conf_090_errors": int(((confs >= 0.90) & wrong).sum()),
        "high_conf_090_precision": round(
            float(correct[confs >= 0.90].mean()), 4
        ) if (confs >= 0.90).any() else 1.0,
        "high_conf_090_coverage": round(float((confs >= 0.90).mean()), 4),
    }


def make_unseen_font_ood(n_per_class: int = 200, seed: int = 9999) -> tuple[np.ndarray, np.ndarray, list[str]]:
    fonts = [p for p in UNSEEN_OOD_FONTS if os.path.exists(p)]
    rng = np.random.default_rng(seed)
    cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
    xs, ys = [], []
    S = 72
    for d in range(10):
        for _ in range(n_per_class):
            fp = fonts[rng.integers(len(fonts))]
            fsize = int(rng.integers(40, 54))
            if (fp, fsize) not in cache:
                cache[(fp, fsize)] = ImageFont.truetype(fp, fsize)
            font = cache[(fp, fsize)]
            mask_img = Image.new("L", (S, S), 0)
            draw = ImageDraw.Draw(mask_img)
            bbox = draw.textbbox((0, 0), str(d), font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text(((S - tw) // 2 - bbox[0], (S - th) // 2 - bbox[1]), str(d), fill=255, font=font)
            mask = np.array(mask_img, dtype=np.float32)
            M = cv2.getRotationMatrix2D((S / 2, S / 2), rng.uniform(-7.0, 7.0), 1.0)
            mask = cv2.warpAffine(mask, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=0)
            alpha = cv2.GaussianBlur(np.clip(mask / 255.0, 0, 1), (3, 3), 0.7)

            c1 = rng.uniform(25, 225, 3).astype(np.float32)
            c2 = np.clip(c1 + rng.uniform(-45, 45, 3), 0, 255)
            yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
            t = np.clip((xx + yy) / (2 * S), 0, 1)[..., None]
            bg = c1 * (1 - t) + c2 * t
            bg_lum = float(bg.mean())

            if rng.random() < 0.55:
                # 3D embossed
                dx, dy = float(rng.choice([-2, 2])), float(rng.choice([-2, 2]))
                hi = np.clip(alpha - cv2.warpAffine(alpha, np.float32([[1, 0, dx], [0, 1, dy]]), (S, S)), 0, 1)
                sh = np.clip(cv2.warpAffine(alpha, np.float32([[1, 0, -dx], [0, 1, -dy]]), (S, S)) - alpha, 0, 1)
                ink = np.full(3, 240.0 if bg_lum < 140 else 42.0, dtype=np.float32)
                mix = rng.uniform(0.35, 0.85)
                face = bg * (1 - mix) + ink * mix
                img = bg * (1 - alpha[..., None]) + face * alpha[..., None] + hi[..., None] * 90 - sh[..., None] * 85
            else:
                ink = np.full(3, 238.0 if bg_lum < 128 else 28.0, dtype=np.float32)
                img = bg * (1 - alpha[..., None]) + ink * alpha[..., None]

            y_idx, x_idx = np.where(alpha > 0.15)
            y0, y1, x0, x1 = int(y_idx.min()), int(y_idx.max()), int(x_idx.min()), int(x_idx.max())
            bh, bw = max(y1 - y0 + 1, 8), max(x1 - x0 + 1, 8)
            crop = img[
                max(0, y0 - int(bh * 0.08)) : min(S, y1 + 1 + int(bh * 0.10)),
                max(0, x0 - int(bw * 0.10)) : min(S, x1 + 1 + int(bw * 0.10)),
            ]
            out = cv2.resize(np.clip(crop, 0, 255).astype(np.uint8), (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
            out += rng.normal(0, 3.0, out.shape)
            xs.append(np.clip(out, 0, 255).astype(np.uint8))
            ys.append(d)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int32), [os.path.basename(f) for f in fonts]


def apply_perturbations(x: np.ndarray) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1234)
    xf = x.astype(np.float32)

    def rot_batch(deg: float) -> np.ndarray:
        M = cv2.getRotationMatrix2D((12.0, 12.0), deg, 1.0)
        return np.stack(
            [cv2.warpAffine(im, M, (24, 24), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for im in x]
        )

    def blur_batch(sig: float) -> np.ndarray:
        return np.stack([cv2.GaussianBlur(im, (3, 3), sig) for im in x])

    def edge_crop_3px() -> np.ndarray:
        out = []
        for im in x:
            sub = im[1:22, 2:22, :]
            out.append(cv2.resize(sub, (24, 24), interpolation=cv2.INTER_LINEAR))
        return np.stack(out)

    gray3 = np.repeat(xf.mean(axis=-1, keepdims=True), 3, axis=-1)
    mean_img = xf.mean(axis=(1, 2), keepdims=True)

    return {
        "clean_baseline": x,
        "brightness_+40": np.clip(xf + 40.0, 0, 255).astype(np.uint8),
        "brightness_-40": np.clip(xf - 40.0, 0, 255).astype(np.uint8),
        "contrast_0.6x": np.clip((xf - mean_img) * 0.60 + mean_img, 0, 255).astype(np.uint8),
        "blur_sigma_0.8": blur_batch(0.8),
        "blur_sigma_1.2": blur_batch(1.2),
        "noise_std_12": np.clip(xf + rng.normal(0, 12.0, xf.shape), 0, 255).astype(np.uint8),
        "noise_std_20": np.clip(xf + rng.normal(0, 20.0, xf.shape), 0, 255).astype(np.uint8),
        "rotate_+7deg": rot_batch(7.0),
        "rotate_-7deg": rot_batch(-7.0),
        "rgb_to_bgr_swap": x[:, :, :, ::-1].copy(),
        "pure_grayscale": np.clip(gray3, 0, 255).astype(np.uint8),
        "edge_crop_3px": edge_crop_3px(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Overfitting & generalization verification for BankCard CNN v3")
    parser.add_argument("--model", required=True, help="Path to best_model_v3_ensemble.keras")
    parser.add_argument("--v3-tfrecords", required=True, help="Path to v3_clean tfrecords dir")
    parser.add_argument("--metrics-json", default="", help="Optional path to training metrics_v3.json")
    parser.add_argument("--bmp-dir", default="ml/test_images", help="Path to real BMP test images")
    parser.add_argument("--out-json", default="", help="Optional output JSON report path")
    args = parser.parse_args()

    tfr = Path(args.v3_tfrecords)
    x_tr, y_tr = load_tfr(tfr / "train_real_clean.tfrecords")
    x_va, y_va = load_tfr(tfr / "val_real_clean.tfrecords")
    x_pool = np.concatenate([x_tr, x_va], axis=0)
    y_pool = np.concatenate([y_tr, y_va], axis=0)
    x_ver, y_ver = load_tfr(tfr / "test_verified_clean.tfrecords")
    x_raw, y_raw = load_tfr(tfr / "test_raw_clean.tfrecords")

    model = keras.models.load_model(args.model, compile=False)

    # 1. Generalization gap + per-fold breakdown
    p_pool = model.predict(x_pool.astype(np.float32), batch_size=256, verbose=0)
    p_ver = model.predict(x_ver.astype(np.float32), batch_size=256, verbose=0)
    p_raw = model.predict(x_raw.astype(np.float32), batch_size=256, verbose=0)

    train_pool_acc = float((np.argmax(p_pool, 1) == y_pool).mean())
    ver_acc = float((np.argmax(p_ver, 1) == y_ver).mean())
    raw_acc = float((np.argmax(p_raw, 1) == y_raw).mean())

    submodels = [l for l in model.layers if isinstance(l, keras.Model)]
    fold_ver_accs = []
    fold_preds = []
    for sm in submodels:
        pf = sm.predict(x_ver.astype(np.float32), batch_size=256, verbose=0)
        fold_ver_accs.append(round(float((np.argmax(pf, 1) == y_ver).mean()), 4))
        fold_preds.append(np.argmax(pf, 1))
    unanimous = float(np.all(np.stack(fold_preds, 0) == fold_preds[0], axis=0).mean()) if len(fold_preds) >= 2 else 1.0

    oof_acc = None
    if args.metrics_json and Path(args.metrics_json).exists():
        oof_acc = json.loads(Path(args.metrics_json).read_text(encoding="utf-8")).get("oof_or_val_acc")

    # 2. Nearest-neighbor similarity stratification (anti-memorization test)
    xp_g = x_pool.mean(axis=-1).reshape(len(x_pool), -1).astype(np.float32)
    xv_g = x_ver.mean(axis=-1).reshape(len(x_ver), -1).astype(np.float32)
    xp_n = (xp_g - xp_g.mean(1, keepdims=True)) / (xp_g.std(1, keepdims=True) + 1e-5)
    xv_n = (xv_g - xv_g.mean(1, keepdims=True)) / (xv_g.std(1, keepdims=True) + 1e-5)
    max_sim = ((xv_n @ xp_n.T) / xp_n.shape[1]).max(axis=1)

    sim_buckets = {}
    for label, lo, hi in [
        ("<0.70 (most_novel)", -1.0, 0.70),
        ("0.70-0.80", 0.70, 0.80),
        ("0.80-0.90", 0.80, 0.90),
        ("0.90-0.96 (closest_allowed)", 0.90, 0.9601),
    ]:
        m = (max_sim >= lo) & (max_sim < hi)
        sim_buckets[label] = {
            "count": int(m.sum()),
            "acc": round(float((np.argmax(p_ver[m], 1) == y_ver[m]).mean()), 4) if m.any() else None,
        }

    # 3. Completely unseen font-family OOD test
    x_ood, y_ood, ood_fonts = make_unseen_font_ood(n_per_class=200)
    p_ood = model.predict(x_ood.astype(np.float32), batch_size=256, verbose=0)
    ood_acc = float((np.argmax(p_ood, 1) == y_ood).mean())
    ood_top2 = float(np.any(np.argsort(p_ood, 1)[:, -2:] == y_ood[:, None], axis=1).mean())

    # 4. Perturbation robustness suite on test_verified_clean
    perturbs = apply_perturbations(x_ver)
    robustness = {}
    for name, xp in perturbs.items():
        pp = model.predict(xp.astype(np.float32), batch_size=256, verbose=0)
        robustness[name] = round(float((np.argmax(pp, 1) == y_ver).mean()), 4)

    # 5. Confidence calibration on test_verified_clean
    calibration = compute_calibration(p_ver, y_ver)

    # 6. Real ml/test_images/*.bmp unseen similarity check
    bmp_results = []
    bmp_dir = Path(args.bmp_dir)
    if bmp_dir.exists():
        for fname in sorted(os.listdir(bmp_dir)):
            if not fname.endswith(".bmp"):
                continue
            truth = int(fname.split("_")[0])
            im = cv2.cvtColor(cv2.imread(str(bmp_dir / fname)), cv2.COLOR_BGR2RGB)
            im24 = cv2.resize(im, (24, 24), interpolation=cv2.INTER_AREA)
            prob = model.predict(im24[None].astype(np.float32), verbose=0)[0]
            g = im24.mean(axis=-1).reshape(1, -1).astype(np.float32)
            gn = (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-5)
            ms = float(((gn @ xp_n.T) / xp_n.shape[1]).max())
            bmp_results.append(
                {
                    "file": fname,
                    "truth": truth,
                    "pred": int(np.argmax(prob)),
                    "conf": round(float(prob.max()), 4),
                    "max_sim_to_train": round(ms, 4),
                }
            )

    report = {
        "generalization_gap": {
            "real_pool_in_sample_ensemble_acc": round(train_pool_acc, 4),
            "real_pool_3fold_oof_acc": oof_acc,
            "test_verified_clean_acc": round(ver_acc, 4),
            "test_raw_clean_acc": round(raw_acc, 4),
            "in_sample_minus_test_verified_gap": round(train_pool_acc - ver_acc, 4),
            "test_minus_oof_gap": round(ver_acc - oof_acc, 4) if oof_acc is not None else None,
            "individual_fold_test_verified_accs": fold_ver_accs,
            "fold_std": round(float(np.std(fold_ver_accs)), 4) if fold_ver_accs else 0.0,
            "inter_fold_unanimous_agreement": round(unanimous, 4),
        },
        "anti_memorization_similarity_buckets": {
            "max_sim_overall": round(float(max_sim.max()), 4),
            "median_sim_overall": round(float(np.median(max_sim)), 4),
            "buckets": sim_buckets,
        },
        "unseen_font_ood": {
            "fonts": ood_fonts,
            "count": int(len(y_ood)),
            "top1_acc": round(ood_acc, 4),
            "top2_acc": round(ood_top2, 4),
        },
        "perturbation_robustness_on_test_verified": robustness,
        "calibration_on_test_verified": calibration,
        "real_bmp_check": bmp_results,
    }

    txt = json.dumps(report, ensure_ascii=False, indent=2)
    print(txt)
    if args.out_json:
        Path(args.out_json).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
