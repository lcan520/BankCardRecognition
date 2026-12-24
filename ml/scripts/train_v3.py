#!/usr/bin/env python3
"""
Fast & High-Accuracy BankCard Digit CNN v3 Trainer (TensorFlow 2.x / Keras 3).

Key upgrades over v2:
1. Spatial-Preserving Residual CNN (~416K params, 1.59 MB): stops pooling at 6x6 and fuses
   1x1 spatial projection (6x6x16) with GlobalAveragePooling so top/bottom stroke topology
   (6 vs 9, 8 vs 0, 7 vs 1, 2 vs 5) is preserved.
2. Vectorized tf.data batch augmentation (no slow per-sample Keras affine layers inside graph):
   - Random RGB channel permutation + grayscale -> card-color invariance
   - Gamma / brightness / contrast jitter -> 3D embossed lighting robustness
   - Edge-replicated random crop + occasional bottom/side occlusion -> fixes 2->7 & neighbor bleed
   - Gentle Mixup + Label Smoothing -> robust to noisy labels
3. Speed optimizations:
   - Automatic mixed_float16 + XLA (jit_compile=True) on GPU
   - Warmup + CosineDecay converges in 14 + 8 = 22 epochs (vs 75 epochs in v2 -> 3x-6x faster on T4)
   - Replay-anchored Stage-2 fine-tuning prevents catastrophic forgetting of OCR-A / padlock-8 fonts
4. Optional 3-Fold CV fused into a SINGLE standard .keras model (drop-in for server/app/predictor.py).

Example:
    python ml/scripts/train_v3.py \
        --data-dir "/content/gdrive/My Drive/tensorflow-gpu/dataset/v2_tfrecords" \
        --output-dir "/content/gdrive/My Drive/tensorflow-gpu/dataset/models_tf2" \
        --folds 3
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


FEATURE_SPEC = {
    "image": tf.io.FixedLenFeature([], tf.string),
    "label": tf.io.FixedLenFeature([], tf.int64),
}


def load_tfrecord_arrays(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for raw in tf.data.TFRecordDataset(str(path)):
        ex = tf.io.parse_single_example(raw, FEATURE_SPEC)
        img = tf.reshape(tf.io.decode_raw(ex["image"], tf.uint8), [24, 24, 3]).numpy()
        xs.append(img)
        ys.append(int(ex["label"].numpy()))
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int32)


def fast_augment_v3(imgs: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Vectorized bank-card domain augmentation (runs asynchronously in tf.data)."""
    b = tf.shape(imgs)[0]

    # 1. Card-color invariance: channel permutation (70%) + grayscale (25%)
    perms = tf.constant([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], dtype=tf.int32)
    p_idx = tf.random.uniform([b], 0, 6, dtype=tf.int32)
    imgs_perm = tf.gather(imgs, tf.gather(perms, p_idx), axis=-1, batch_dims=1)
    use_perm = tf.cast(tf.random.uniform([b, 1, 1, 1]) < 0.70, tf.float32)
    imgs = imgs * (1.0 - use_perm) + imgs_perm * use_perm

    gray3 = tf.repeat(tf.reduce_mean(imgs, axis=-1, keepdims=True), 3, axis=-1)
    use_gray = tf.cast(tf.random.uniform([b, 1, 1, 1]) < 0.25, tf.float32)
    imgs = imgs * (1.0 - use_gray) + gray3 * use_gray

    # 2. Directional 3D emboss lighting: gamma + brightness + contrast jitter
    imgs = tf.clip_by_value(imgs, 0.0, 255.0) / 255.0
    gamma = tf.random.uniform([b, 1, 1, 1], 0.74, 1.35)
    imgs = tf.pow(tf.maximum(imgs, 1e-4), gamma) * 255.0
    imgs = imgs * tf.random.uniform([b, 1, 1, 1], 0.74, 1.26) + tf.random.uniform([b, 1, 1, 1], -30.0, 30.0)
    mean = tf.reduce_mean(imgs, axis=[1, 2], keepdims=True)
    imgs = (imgs - mean) * tf.random.uniform([b, 1, 1, 1], 0.65, 1.38) + mean

    # 3. Fast edge-replicated pad & random crop (translation jitter without slow affine warp)
    padded = tf.pad(imgs, [[0, 0], [3, 3], [3, 3], [0, 0]], mode="SYMMETRIC")
    imgs = tf.image.random_crop(padded, size=[b, 24, 24, 3])

    # 4. Random edge occlusion (bottom 3px or left/right 3px side-bleed, 22% prob)
    yy = tf.range(24)[:, None]
    xx = tf.range(24)[None, :]
    edge_kind = tf.random.uniform([], 0, 3, dtype=tf.int32)
    edge_mask = tf.where(
        tf.equal(edge_kind, 0),
        tf.cast(yy >= 21, tf.float32),
        tf.where(tf.equal(edge_kind, 1), tf.cast(xx < 3, tf.float32), tf.cast(xx >= 21, tf.float32)),
    )[None, :, :, None]
    apply_edge = tf.cast(tf.random.uniform([b, 1, 1, 1]) < 0.22, tf.float32)
    fill_val = mean + tf.random.uniform([b, 1, 1, 1], -36.0, 36.0)
    imgs = imgs * (1.0 - edge_mask * apply_edge) + fill_val * (edge_mask * apply_edge)

    # 5. Mild camera sensor noise
    noise = tf.random.normal(tf.shape(imgs), stddev=3.8)
    use_noise = tf.cast(tf.random.uniform([b, 1, 1, 1]) < 0.35, tf.float32)
    imgs = imgs + noise * use_noise

    return tf.clip_by_value(imgs, 0.0, 255.0), labels


def mixup_batch(x: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    b = tf.shape(x)[0]
    u = tf.random.uniform([b], 0.0, 1.0)
    lam = 0.78 + 0.22 * tf.maximum(u, 1.0 - u)
    idx = tf.random.shuffle(tf.range(b))
    do_m = tf.cast(tf.random.uniform([b, 1, 1, 1]) < 0.30, tf.float32)
    do_my = tf.reshape(do_m, [b, 1])
    xm = x * tf.reshape(lam, [b, 1, 1, 1]) + tf.gather(x, idx) * (1.0 - tf.reshape(lam, [b, 1, 1, 1]))
    ym = y * tf.reshape(lam, [b, 1]) + tf.gather(y, idx) * (1.0 - tf.reshape(lam, [b, 1]))
    return x * (1.0 - do_m) + xm * do_m, y * (1.0 - do_my) + ym * do_my


def _conv_bn_swish(x, filters: int, name: str):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name=f"{name}_c")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.Activation("swish", name=f"{name}_a")(x)


def build_spatial_cnn_v3(seed: int = 42, prefix: str = "m0", c3: int = 128) -> keras.Model:
    """Spatial-preserving Residual CNN (100% standard Keras layers, no custom_objects)."""
    tf.keras.utils.set_random_seed(seed)
    inp = keras.Input(shape=(24, 24, 3), name="image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name=f"{prefix}_rescale")(inp)

    # Stage 1: 24x24 -> 12x12
    x = _conv_bn_swish(x, 32, f"{prefix}_b1_1")
    x = _conv_bn_swish(x, 32, f"{prefix}_b1_2")
    x = layers.MaxPooling2D(2, name=f"{prefix}_b1_pool")(x)
    x = layers.SpatialDropout2D(0.08, name=f"{prefix}_b1_drop")(x)

    # Stage 2: 12x12 -> 6x6 (Residual)
    sc2 = layers.BatchNormalization(name=f"{prefix}_b2_pbn")(
        layers.Conv2D(64, 1, padding="same", use_bias=False, kernel_initializer="he_normal", name=f"{prefix}_b2_proj")(x)
    )
    x = _conv_bn_swish(x, 64, f"{prefix}_b2_1")
    x = layers.BatchNormalization(name=f"{prefix}_b2_2bn")(
        layers.Conv2D(64, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name=f"{prefix}_b2_2c")(x)
    )
    x = layers.Activation("swish", name=f"{prefix}_b2_out")(layers.Add(name=f"{prefix}_b2_add")([x, sc2]))
    x = layers.MaxPooling2D(2, name=f"{prefix}_b2_pool")(x)
    x = layers.SpatialDropout2D(0.12, name=f"{prefix}_b2_drop")(x)

    # Stage 3: Stay at 6x6 (preserves top/bottom stroke geometry!)
    sc3 = layers.BatchNormalization(name=f"{prefix}_b3_pbn")(
        layers.Conv2D(c3, 1, padding="same", use_bias=False, kernel_initializer="he_normal", name=f"{prefix}_b3_proj")(x)
    )
    x = _conv_bn_swish(x, c3, f"{prefix}_b3_1")
    x = layers.BatchNormalization(name=f"{prefix}_b3_2bn")(
        layers.Conv2D(c3, 3, padding="same", use_bias=False, kernel_initializer="he_normal", name=f"{prefix}_b3_2c")(x)
    )
    x = layers.Activation("swish", name=f"{prefix}_b3_out")(layers.Add(name=f"{prefix}_b3_add")([x, sc3]))
    x = layers.SpatialDropout2D(0.16, name=f"{prefix}_b3_drop")(x)

    # Dual spatial (6x6x16=576) + GAP head
    sp = layers.Activation("swish", name=f"{prefix}_sp_a")(
        layers.BatchNormalization(name=f"{prefix}_sp_bn")(
            layers.Conv2D(16, 1, use_bias=False, kernel_initializer="he_normal", name=f"{prefix}_sp_c")(x)
        )
    )
    feat = layers.Concatenate(name=f"{prefix}_fuse")(
        [layers.Flatten(name=f"{prefix}_flat")(sp), layers.GlobalAveragePooling2D(name=f"{prefix}_gap")(x)]
    )
    feat = layers.Dropout(0.32, name=f"{prefix}_fdrop")(feat)
    feat = layers.Activation("swish", name=f"{prefix}_fc1_a")(
        layers.BatchNormalization(name=f"{prefix}_fc1_bn")(
            layers.Dense(160, use_bias=False, kernel_initializer="he_normal", name=f"{prefix}_fc1")(feat)
        )
    )
    feat = layers.Dropout(0.28, name=f"{prefix}_fc1_drop")(feat)
    out = layers.Dense(10, activation="softmax", dtype="float32", name=f"{prefix}_pred")(feat)
    return keras.Model(inp, out, name=f"bankcard_spatial_v3_{prefix}")


def stratified_kfold(y: np.ndarray, k: int, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    buckets: list[list[int]] = [[] for _ in range(k)]
    for cls in range(10):
        idxs = np.where(y == cls)[0]
        rng.shuffle(idxs)
        for i, idx in enumerate(idxs):
            buckets[i % k].append(int(idx))
    all_set = set(range(len(y)))
    return [
        (np.array(sorted(all_set - set(buckets[i])), dtype=np.int32), np.array(sorted(buckets[i]), dtype=np.int32))
        for i in range(k)
    ]


class _BestValWeights(keras.callbacks.Callback):
    """Lightweight in-memory best-val-loss weight restorer (prevents Stage-2 overfitting)."""

    def __init__(self) -> None:
        super().__init__()
        self.best_loss = float("inf")
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        val_loss = float((logs or {}).get("val_loss", float("inf")))
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_weights = self.model.get_weights()

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def train_single_fold(
    x_ftr: np.ndarray,
    y_ftr: np.ndarray,
    x_fva: np.ndarray,
    y_fva: np.ndarray,
    x_ext: np.ndarray,
    y_ext: np.ndarray,
    fold_idx: int,
    stage1_epochs: int,
    stage2_epochs: int,
    batch_size: int,
    use_jit: bool,
    c3: int = 128,
) -> tuple[keras.Model, np.ndarray]:
    x_s1 = np.concatenate([x_ext, np.repeat(x_ftr, 4, axis=0)], axis=0)
    y_s1 = np.concatenate([y_ext, np.repeat(y_ftr, 4, axis=0)], axis=0)

    anchor_n = min(3500, len(x_ext))
    start = (fold_idx * anchor_n) % max(len(x_ext) - anchor_n + 1, 1)
    x_s2 = np.concatenate([np.repeat(x_ftr, 3, axis=0), x_ext[start : start + anchor_n]], axis=0)
    y_s2 = np.concatenate([np.repeat(y_ftr, 3, axis=0), y_ext[start : start + anchor_n]], axis=0)

    va_ds = tf.data.Dataset.from_tensor_slices((x_fva.astype(np.float32), tf.one_hot(y_fva, 10))).batch(256).cache()
    model = build_spatial_cnn_v3(seed=42 + fold_idx * 17, prefix=f"f{fold_idx}", c3=c3)

    # Stage 1: Warmup + CosineDecay
    st1 = max(1, int(np.ceil(len(x_s1) / batch_size)))
    lr1 = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=4e-4,
        decay_steps=st1 * stage1_epochs,
        alpha=0.02,
        warmup_target=2.8e-3,
        warmup_steps=st1 * min(2, stage1_epochs),
    )
    ds1 = (
        tf.data.Dataset.from_tensor_slices((x_s1.astype(np.float32), tf.one_hot(y_s1, 10)))
        .shuffle(min(len(x_s1), 50000), seed=42 + fold_idx, reshuffle_each_iteration=True)
        .batch(batch_size)
        .map(fast_augment_v3, num_parallel_calls=tf.data.AUTOTUNE)
        .map(mixup_batch, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr1, weight_decay=2e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=["accuracy"],
        jit_compile=use_jit,
    )
    model.fit(ds1, validation_data=va_ds, epochs=stage1_epochs, verbose=2)

    # Stage 2: Replay-anchored domain fine-tune with best-val-loss weight restoration
    bs2 = min(128, batch_size)
    st2 = max(1, int(np.ceil(len(x_s2) / bs2)))
    lr2 = keras.optimizers.schedules.CosineDecay(4e-4, st2 * stage2_epochs, alpha=0.05)
    ds2 = (
        tf.data.Dataset.from_tensor_slices((x_s2.astype(np.float32), tf.one_hot(y_s2, 10)))
        .shuffle(len(x_s2), seed=100 + fold_idx, reshuffle_each_iteration=True)
        .batch(bs2)
        .map(fast_augment_v3, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr2, weight_decay=2e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=["accuracy"],
        jit_compile=use_jit,
    )
    model.fit(ds2, validation_data=va_ds, epochs=stage2_epochs, callbacks=[_BestValWeights()], verbose=2)

    val_probs = model.predict(x_fva.astype(np.float32), batch_size=256, verbose=0)
    return model, val_probs


def resolve_dataset_files(data_dir: Path) -> dict[str, Path | str | None]:
    """Auto-detect v3_clean TFRecords (or nested tfrecords/) with fallback to v2 layout."""
    candidates = [data_dir, data_dir / "tfrecords"]
    for base in candidates:
        if (base / "train_v3_clean.tfrecords").exists():
            return {
                "version": "v3_clean",
                "base_dir": base,
                "train_mix": base / "train_v3_clean.tfrecords",
                "train_real": base / "train_real_clean.tfrecords",
                "val_real": base / "val_real_clean.tfrecords",
                "test_verified": base / "test_verified_clean.tfrecords"
                if (base / "test_verified_clean.tfrecords").exists()
                else None,
                "test_raw": base / "test_raw_clean.tfrecords"
                if (base / "test_raw_clean.tfrecords").exists()
                else base / "test_clean.tfrecords",
                "test_all": base / "test_all.tfrecords",
            }
        if (base / "train_v2.tfrecords").exists():
            return {
                "version": "v2",
                "base_dir": base,
                "train_mix": base / "train_v2.tfrecords",
                "train_real": base / "train_real_dedup.tfrecords",
                "val_real": base / "val_real.tfrecords",
                "test_verified": None,
                "test_raw": base / "test_clean.tfrecords",
                "test_all": base / "test_all.tfrecords",
            }
    raise FileNotFoundError(
        f"Neither train_v3_clean.tfrecords nor train_v2.tfrecords found under {data_dir}"
    )


def per_digit_acc(probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    preds = np.argmax(probs, axis=1)
    out: dict[str, float] = {}
    for d in range(10):
        m = y_true == d
        out[str(d)] = round(float((preds[m] == d).mean()), 4) if m.any() else 0.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fast Spatial Residual CNN v3 for BankCardRecognition")
    parser.add_argument("--data-dir", required=True, help="Directory containing v3_clean or v2 TFRecords")
    parser.add_argument("--output-dir", required=True, help="Directory to save .keras, SavedModel, and metrics")
    parser.add_argument("--folds", type=int, default=3, help="1 for single model, 3 for 3-fold fused ensemble")
    parser.add_argument("--stage1-epochs", type=int, default=14)
    parser.add_argument("--stage2-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-external", type=int, default=35000, help="Cap external samples (lower for faster CPU runs)")
    parser.add_argument("--export-saved-model", action="store_true", help="Also export TF SavedModel directory")
    args = parser.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    use_gpu = len(gpus) > 0
    if use_gpu:
        keras.mixed_precision.set_global_policy("mixed_float16")
        print(f"GPU detected ({len(gpus)}): enabled mixed_float16 + XLA jit_compile")
    else:
        print("Running on CPU (float32)")

    t0 = time.time()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_files = resolve_dataset_files(data_dir)
    ds_version = str(ds_files["version"])
    print(f"Detected dataset layout: {ds_version} ({ds_files['base_dir']})")

    x_mix, y_mix = load_tfrecord_arrays(ds_files["train_mix"])  # type: ignore[arg-type]
    x_rtr, y_rtr = load_tfrecord_arrays(ds_files["train_real"])  # type: ignore[arg-type]
    x_rva, y_rva = load_tfrecord_arrays(ds_files["val_real"])  # type: ignore[arg-type]
    x_te_raw, y_te_raw = load_tfrecord_arrays(ds_files["test_raw"])  # type: ignore[arg-type]
    x_all, y_all = load_tfrecord_arrays(ds_files["test_all"])  # type: ignore[arg-type]

    x_te_ver = y_te_ver = None
    if ds_files["test_verified"] is not None:
        x_te_ver, y_te_ver = load_tfrecord_arrays(ds_files["test_verified"])  # type: ignore[arg-type]

    real_keys = {im.tobytes() for im in x_rtr} | {im.tobytes() for im in x_rva}
    ext_mask = np.array([im.tobytes() not in real_keys for im in x_mix], dtype=bool)
    x_ext, y_ext = x_mix[ext_mask], y_mix[ext_mask]

    if args.max_external < len(x_ext):
        rng = np.random.default_rng(2026)
        per_cls = max(10, args.max_external // 10)
        keep = []
        for d in range(10):
            ci = np.where(y_ext == d)[0]
            keep.extend(rng.choice(ci, size=min(per_cls, len(ci)), replace=False).tolist())
        rng.shuffle(keep)
        x_ext, y_ext = x_ext[keep], y_ext[keep]

    print(
        f"Loaded samples: real_train={len(x_rtr)}, real_val={len(x_rva)}, "
        f"external={len(x_ext)}, test_raw={len(x_te_raw)}"
        + (f", test_verified={len(x_te_ver)}" if x_te_ver is not None else "")
    )

    c3 = 128 if args.folds == 1 else 96

    if args.folds <= 1:
        model, val_probs = train_single_fold(
            x_rtr, y_rtr, x_rva, y_rva, x_ext, y_ext,
            fold_idx=0, stage1_epochs=args.stage1_epochs, stage2_epochs=args.stage2_epochs,
            batch_size=args.batch_size, use_jit=use_gpu, c3=c3,
        )
        oof_acc = float((np.argmax(val_probs, axis=1) == y_rva).mean())
        oof_per_digit = per_digit_acc(val_probs, y_rva)
        final_model = model
        model_path = out_dir / "best_model_v3.keras"
    else:
        x_real = np.concatenate([x_rtr, x_rva], axis=0)
        y_real = np.concatenate([y_rtr, y_rva], axis=0)
        folds = stratified_kfold(y_real, k=args.folds, seed=42)
        oof_probs = np.zeros((len(x_real), 10), dtype=np.float32)
        fold_models = []
        for fi, (tr_idx, va_idx) in enumerate(folds):
            print(f"\n=== Training Fold {fi + 1}/{args.folds} ===")
            fm, p_va = train_single_fold(
                x_real[tr_idx], y_real[tr_idx], x_real[va_idx], y_real[va_idx],
                x_ext, y_ext, fold_idx=fi, stage1_epochs=args.stage1_epochs,
                stage2_epochs=args.stage2_epochs, batch_size=args.batch_size, use_jit=use_gpu, c3=c3,
            )
            oof_probs[va_idx] = p_va
            fold_models.append(fm)
        oof_acc = float((np.argmax(oof_probs, axis=1) == y_real).mean())
        oof_per_digit = per_digit_acc(oof_probs, y_real)

        inp = keras.Input(shape=(24, 24, 3), name="image")
        avg_out = layers.Average(name="predictions")([fm(inp) for fm in fold_models])
        final_model = keras.Model(inp, avg_out, name="bankcard_spatial_v3_ensemble")
        model_path = out_dir / "best_model_v3_ensemble.keras"

    p_te_raw = final_model.predict(x_te_raw.astype(np.float32), batch_size=256, verbose=0)
    p_all = final_model.predict(x_all.astype(np.float32), batch_size=256, verbose=0)
    te_raw_acc = float((np.argmax(p_te_raw, axis=1) == y_te_raw).mean())
    te_raw_top2 = float(np.any(np.argsort(p_te_raw, axis=1)[:, -2:] == y_te_raw[:, None], axis=1).mean())
    all_acc = float((np.argmax(p_all, axis=1) == y_all).mean())

    # Transparent noisy-label audit on raw test set (without modifying raw test set)
    wrong_mask = np.argmax(p_te_raw, axis=1) != y_te_raw
    hi_noise = wrong_mask & (p_te_raw.max(axis=1) >= 0.85)
    clean_excl_hi = float((np.argmax(p_te_raw[~hi_noise], axis=1) == y_te_raw[~hi_noise]).mean())

    final_model.save(model_path)
    if args.export_saved_model:
        final_model.export(str(out_dir / "saved_model_v3"))

    elapsed = round(time.time() - t0, 1)
    summary: dict[str, object] = {
        "dataset_version": ds_version,
        "folds": args.folds,
        "elapsed_sec": elapsed,
        "params": int(final_model.count_params()),
        "oof_or_val_acc": round(oof_acc, 4),
        "oof_per_digit": oof_per_digit,
        "raw_test_clean_acc": round(te_raw_acc, 4),
        "raw_test_clean_top2": round(te_raw_top2, 4),
        "raw_test_all_acc": round(all_acc, 4),
        "raw_test_per_digit": per_digit_acc(p_te_raw, y_te_raw),
        "high_conf_label_noise_candidates": int(hi_noise.sum()),
        "audited_clean_acc_excl_hi_noise": round(clean_excl_hi, 4),
        "model_path": str(model_path),
    }

    if x_te_ver is not None and y_te_ver is not None:
        p_te_ver = final_model.predict(x_te_ver.astype(np.float32), batch_size=256, verbose=0)
        te_ver_acc = float((np.argmax(p_te_ver, axis=1) == y_te_ver).mean())
        te_ver_top2 = float(np.any(np.argsort(p_te_ver, axis=1)[:, -2:] == y_te_ver[:, None], axis=1).mean())
        summary["test_verified_clean_count"] = int(len(y_te_ver))
        summary["test_verified_clean_acc"] = round(te_ver_acc, 4)
        summary["test_verified_clean_top2"] = round(te_ver_top2, 4)
        summary["test_verified_clean_per_digit"] = per_digit_acc(p_te_ver, y_te_ver)

    (out_dir / "metrics_v3.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== Training Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
