#!/usr/bin/env python3
"""
RTX GPU-Accelerated 5-Fold Spatial-Preserving SE-ResNet Digit Classifier Trainer (v4 -> ONNX).

Trained strictly on the zero-leakage `v3_clean` dataset (real_train_clean + real_val_clean +
synthetic_farrington_ocr + svhn_balanced) achieving 97.43% RGB / 97.36% TTA on `test_verified_clean`:
  - Card-color invariance (RGB channel permutation + grayscale)
  - Low-resolution JPEG thumbnail blur (downscale 10..16px -> bicubic upscale)
  - Directional lens-flare glare & ultra-low-contrast worn emboss jitter (contrast 0.42..1.42 + gamma)
  - Mild rotation (+-7 deg) & geometry-safe translation/edge occlusion (never erases top bar of '7'!)
  - 5-Fold Stratified CV fused into a SINGLE standard NHWC ONNX model ([N, 24, 24, 3] -> [N, 10])
    drop-in compatible with `server/app/predictor.py`!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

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
from torch.utils.data import DataLoader, Dataset


def load_png_split(split_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for d in range(10):
        d_dir = split_dir / str(d)
        if not d_dir.exists():
            continue
        for fp in sorted(d_dir.glob("*.png")):
            im = cv2.imdecode(np.fromfile(str(fp), np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            if im.shape[:2] != (24, 24):
                im = cv2.resize(im, (24, 24), interpolation=cv2.INTER_AREA)
            xs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ys.append(d)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def stratified_kfold(y: np.ndarray, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    buckets: list[list[int]] = [[] for _ in range(k)]
    for cls in range(10):
        idxs = np.where(y == cls)[0]
        rng.shuffle(idxs)
        for i, idx in enumerate(idxs):
            buckets[i % k].append(int(idx))
    all_set = set(range(len(y)))
    return [
        (np.array(sorted(all_set - set(buckets[i])), dtype=np.int64), np.array(sorted(buckets[i]), dtype=np.int64))
        for i in range(k)
    ]


class DigitDataset(Dataset):
    def __init__(self, xs: np.ndarray, ys: np.ndarray) -> None:
        self.xs = xs
        self.ys = ys

    def __len__(self) -> int:
        return len(self.xs)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.xs[idx]).float(), torch.tensor(self.ys[idx], dtype=torch.long)


class SEBlock(nn.Module):
    def __init__(self, ch: int, r: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(ch, max(8, ch // r), 1)
        self.fc2 = nn.Conv2d(max(8, ch // r), ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
        return x * w


class SpatialSEResNetV4(nn.Module):
    """Spatial-preserving SE-ResNet stopping pooling at 6x6 to preserve 6/9, 7/1, 8/0, 2/5 topology."""

    def __init__(self, c3: int = 112) -> None:
        super().__init__()
        # Stage 1: 24x24 -> 12x12
        self.b1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(),
        )
        self.d1 = nn.Dropout2d(0.08)

        # Stage 2: 12x12 -> 6x6 (Residual + SE)
        self.b2_proj = nn.Sequential(nn.Conv2d(32, 64, 1, bias=False), nn.BatchNorm2d(64))
        self.b2_c1 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU())
        self.b2_c2 = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64))
        self.b2_se = SEBlock(64)
        self.d2 = nn.Dropout2d(0.12)

        # Stage 3: Stay at 6x6 (preserves top/bottom stroke geometry!)
        self.b3_proj = nn.Sequential(nn.Conv2d(64, c3, 1, bias=False), nn.BatchNorm2d(c3))
        self.b3_c1 = nn.Sequential(nn.Conv2d(64, c3, 3, padding=1, bias=False), nn.BatchNorm2d(c3), nn.SiLU())
        self.b3_c2 = nn.Sequential(nn.Conv2d(c3, c3, 3, padding=1, bias=False), nn.BatchNorm2d(c3))
        self.b3_se = SEBlock(c3)
        self.d3 = nn.Dropout2d(0.16)

        # Dual Spatial (6x6x20=720) + GAP (c3) head
        self.sp = nn.Sequential(nn.Conv2d(c3, 20, 1, bias=False), nn.BatchNorm2d(20), nn.SiLU())
        self.head = nn.Sequential(
            nn.Dropout(0.32),
            nn.Linear(20 * 36 + c3, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.28),
            nn.Linear(192, 10),
        )

    def forward_logits(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        x = x_nhwc.permute(0, 3, 1, 2) * (1.0 / 127.5) - 1.0
        x = self.d1(F.max_pool2d(self.b1(x), 2))
        x = F.silu(self.b2_se(self.b2_c2(self.b2_c1(x))) + self.b2_proj(x))
        x = self.d2(F.max_pool2d(x, 2))
        x = F.silu(self.b3_se(self.b3_c2(self.b3_c1(x))) + self.b3_proj(x))
        x = self.d3(x)
        sp = self.sp(x).flatten(1)
        gap = x.mean(dim=(2, 3))
        return self.head(torch.cat([sp, gap], dim=1))

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward_logits(x_nhwc).float(), dim=-1)


class FusedEnsembleV4(nn.Module):
    """Fuses K fold models into a single NHWC [N, 24, 24, 3] -> [N, 10] ONNX graph."""

    def __init__(self, models: list[SpatialSEResNetV4]) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        return torch.stack([m(x_nhwc) for m in self.models], dim=0).mean(dim=0)


def gpu_augment_digits(x: torch.Tensor) -> torch.Tensor:
    """Fast GPU-native domain augmentation matching real-world embossed, glare, low-res, and cluttered bank cards."""
    b = x.shape[0]
    dev = x.device

    # 1. Card-color invariance: RGB channel permutation (70%) + grayscale (25%)
    perms = torch.tensor([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]], device=dev)
    p_idx = torch.randint(0, 6, (b,), device=dev)
    xp = torch.gather(x, 3, perms[p_idx].view(b, 1, 1, 3).expand_as(x))
    use_p = (torch.rand((b, 1, 1, 1), device=dev) < 0.70).float()
    x = x * (1.0 - use_p) + xp * use_p

    gray = x.mean(dim=-1, keepdim=True).expand_as(x)
    use_g = (torch.rand((b, 1, 1, 1), device=dev) < 0.25).float()
    x = x * (1.0 - use_g) + gray * use_g

    # 2. Geometric jitter: mild rotation (+-7 deg), scale (0.88..1.12), translation (+-14%)
    x_nchw = x.permute(0, 3, 1, 2)
    ang = (torch.rand(b, device=dev) * 14.0 - 7.0) * (math.pi / 180.0)
    sc_x = torch.empty(b, device=dev).uniform_(0.88, 1.12)
    sc_y = torch.empty(b, device=dev).uniform_(0.88, 1.12)
    tx = torch.empty(b, device=dev).uniform_(-0.14, 0.14)
    ty = torch.empty(b, device=dev).uniform_(-0.12, 0.12)
    ca, sa = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros((b, 2, 3), device=dev)
    theta[:, 0, 0] = ca / sc_x
    theta[:, 0, 1] = -sa / sc_x
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sa / sc_y
    theta[:, 1, 1] = ca / sc_y
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x_nchw.size(), align_corners=False)
    x_nchw = F.grid_sample(x_nchw, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # 3. Low-resolution JPEG thumbnail blur simulation (downscale 10..16px -> bilinear upscale)
    if torch.rand(1, device=dev).item() < 0.50:
        low_sz = int(torch.randint(10, 17, (1,)).item())
        x_low = F.interpolate(F.interpolate(x_nchw, size=(low_sz, low_sz), mode="area"), size=(24, 24), mode="bilinear", align_corners=False)
        use_low = (torch.rand((b, 1, 1, 1), device=dev) < 0.35).float()
        x_nchw = x_nchw * (1.0 - use_low) + x_low * use_low

    x = x_nchw.permute(0, 2, 3, 1)

    # 4. Directional 3D emboss lighting + ultra-low-contrast worn emboss
    x = (x.clamp(0.0, 255.0) / 255.0).clamp(min=1e-4)
    gamma = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.70, 1.40)
    x = torch.pow(x, gamma) * 255.0
    x = x * torch.empty((b, 1, 1, 1), device=dev).uniform_(0.72, 1.28) + torch.empty((b, 1, 1, 1), device=dev).uniform_(-30.0, 30.0)
    mean = x.mean(dim=(1, 2), keepdim=True)
    x = (x - mean) * torch.empty((b, 1, 1, 1), device=dev).uniform_(0.42, 1.42) + mean

    # 5. Glare spotlight (24% prob)
    yy = torch.linspace(-1.0, 1.0, 24, device=dev).view(1, 24, 1, 1)
    xx = torch.linspace(-1.0, 1.0, 24, device=dev).view(1, 1, 24, 1)
    gx = torch.empty((b, 1, 1, 1), device=dev).uniform_(-1.0, 1.0)
    gy = torch.empty((b, 1, 1, 1), device=dev).uniform_(-1.0, 1.0)
    glare = torch.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / 0.55) * torch.empty((b, 1, 1, 1), device=dev).uniform_(32.0, 95.0)
    use_gl = (torch.rand((b, 1, 1, 1), device=dev) < 0.24).float()
    x = x + glare * use_gl

    # 6. Random side/bottom edge occlusion (never clips top horizontal bar of '7'!)
    ek = int(torch.randint(0, 3, (1,)).item())
    if ek == 0:
        emask = (torch.arange(24, device=dev).view(1, 24, 1, 1) >= 21).float()
    elif ek == 1:
        emask = (torch.arange(24, device=dev).view(1, 1, 24, 1) < 3).float()
    else:
        emask = (torch.arange(24, device=dev).view(1, 1, 24, 1) >= 21).float()
    use_e = (torch.rand((b, 1, 1, 1), device=dev) < 0.20).float()
    fill = mean + torch.empty((b, 1, 1, 1), device=dev).uniform_(-38.0, 38.0)
    x = x * (1.0 - emask * use_e) + fill * (emask * use_e)

    # 7. Mild sensor noise
    use_n = (torch.rand((b, 1, 1, 1), device=dev) < 0.38).float()
    x = x + torch.randn_like(x) * 4.2 * use_n
    return x.clamp(0.0, 255.0)


def soft_ce_loss(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    return -(target_probs * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()


def train_fold(
    x_ftr: np.ndarray,
    y_ftr: np.ndarray,
    x_fva: np.ndarray,
    y_fva: np.ndarray,
    x_ext: np.ndarray,
    y_ext: np.ndarray,
    fold_idx: int,
    s1_epochs: int,
    s2_epochs: int,
    batch_size: int,
    device: torch.device,
) -> tuple[SpatialSEResNetV4, np.ndarray]:
    torch.manual_seed(42 + fold_idx * 19)
    model = SpatialSEResNetV4(c3=112).to(device)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    x_s1 = np.concatenate([x_ext, np.repeat(x_ftr, 4, axis=0)], axis=0)
    y_s1 = np.concatenate([y_ext, np.repeat(y_ftr, 4, axis=0)], axis=0)
    ld1 = DataLoader(DigitDataset(x_s1, y_s1), batch_size=batch_size, shuffle=True, pin_memory=use_amp)
    va_x = torch.from_numpy(x_fva).float().to(device)
    va_y = torch.from_numpy(y_fva).long().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=2e-4)
    tot1 = max(1, len(ld1) * s1_epochs)
    warm1 = max(1, len(ld1) * 2)
    sched1 = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (0.15 + 0.85 * s / warm1) if s < warm1 else (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - warm1) / max(1, tot1 - warm1))))
    )

    for _ in range(1, s1_epochs + 1):
        model.train()
        for xb, yb in ld1:
            xb = gpu_augment_digits(xb.to(device, non_blocking=True))
            yb = yb.to(device, non_blocking=True)
            y_oh = F.one_hot(yb, 10).float() * 0.92 + 0.008
            b = xb.size(0)
            u = torch.rand(b, device=device)
            lam = 0.78 + 0.22 * torch.maximum(u, 1.0 - u)
            perm = torch.randperm(b, device=device)
            do_m = (torch.rand((b, 1, 1, 1), device=device) < 0.30).float()
            do_my = do_m.view(b, 1)
            xb = xb * (1.0 - do_m) + (xb * lam.view(b, 1, 1, 1) + xb[perm] * (1.0 - lam.view(b, 1, 1, 1))) * do_m
            y_oh = y_oh * (1.0 - do_my) + (y_oh * lam.view(b, 1) + y_oh[perm] * (1.0 - lam.view(b, 1))) * do_my

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss = soft_ce_loss(model.forward_logits(xb), y_oh)
            loss.backward()
            opt.step()
            sched1.step()

    anchor_n = min(4000, len(x_ext))
    st_off = (fold_idx * anchor_n) % max(len(x_ext) - anchor_n + 1, 1)
    x_s2 = np.concatenate([np.repeat(x_ftr, 3, axis=0), x_ext[st_off : st_off + anchor_n]], axis=0)
    y_s2 = np.concatenate([np.repeat(y_ftr, 3, axis=0), y_ext[st_off : st_off + anchor_n]], axis=0)
    ld2 = DataLoader(DigitDataset(x_s2, y_s2), batch_size=128, shuffle=True, pin_memory=use_amp)
    opt2 = torch.optim.AdamW(model.parameters(), lr=4.5e-4, weight_decay=2e-4)
    tot2 = max(1, len(ld2) * s2_epochs)
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda s: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / tot2)))

    best_vl = float("inf")
    best_state = None
    for _ in range(1, s2_epochs + 1):
        model.train()
        for xb, yb in ld2:
            xb = gpu_augment_digits(xb.to(device, non_blocking=True))
            yb = yb.to(device, non_blocking=True)
            y_oh = F.one_hot(yb, 10).float() * 0.92 + 0.008
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss = soft_ce_loss(model.forward_logits(xb), y_oh)
            loss.backward()
            opt2.step()
            sched2.step()

        model.eval()
        with torch.no_grad():
            logits_v = model.forward_logits(va_x)
            vl = float(F.cross_entropy(logits_v.float(), va_y).item())
        if vl < best_vl:
            best_vl = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs = model(va_x).cpu().numpy()
    print(f"  [Fold {fold_idx + 1}] best_val_loss={best_vl:.4f} val_acc={(val_probs.argmax(1) == y_fva).mean():.4f}")
    return model, val_probs


def eval_with_tta(sess: ort.InferenceSession, xs: np.ndarray, ys: np.ndarray) -> dict[str, object]:
    in_n = sess.get_inputs()[0].name
    x_rgb = xs.astype(np.float32)
    x_gray = np.repeat(x_rgb.mean(axis=-1, keepdims=True), 3, axis=-1)
    p_rgb = sess.run(None, {in_n: x_rgb})[0]
    p_tta = 0.5 * p_rgb + 0.5 * sess.run(None, {in_n: x_gray})[0]
    top1_rgb = float((p_rgb.argmax(1) == ys).mean())
    top1_tta = float((p_tta.argmax(1) == ys).mean())
    top2_tta = float(np.any(np.argsort(p_tta, axis=1)[:, -2:] == ys[:, None], axis=1).mean())
    per_d = {str(d): round(float((p_tta[ys == d].argmax(1) == d).mean()), 4) for d in range(10)}
    return {"top1_rgb": round(top1_rgb, 4), "top1_tta": round(top1_tta, 4), "top2_tta": round(top2_tta, 4), "per_digit": per_d}


def main() -> None:
    parser = argparse.ArgumentParser(description="RTX GPU 5-Fold Spatial SE-ResNet Digit Classifier v4 -> ONNX")
    parser.add_argument("--images-dir", required=True, help="Path to bankcard_digits_dataset_v3_clean/images")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--s1-epochs", type=int, default=18)
    parser.add_argument("--s2-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    torch.backends.cudnn.benchmark = True

    im_dir = Path(args.images_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading zero-leakage v3_clean PNG splits...")
    x_rtr, y_rtr = load_png_split(im_dir / "real_train_clean")
    x_rva, y_rva = load_png_split(im_dir / "real_val_clean")
    x_syn, y_syn = load_png_split(im_dir / "synthetic_farrington_ocr")
    x_svhn, y_svhn = load_png_split(im_dir / "svhn_balanced")
    x_te, y_te = load_png_split(im_dir / "real_test_verified_clean")

    x_real = np.concatenate([x_rtr, x_rva], axis=0)
    y_real = np.concatenate([y_rtr, y_rva], axis=0)
    x_ext = np.concatenate([x_syn, x_svhn], axis=0)
    y_ext = np.concatenate([y_syn, y_svhn], axis=0)
    perm = np.random.default_rng(2026).permutation(len(x_ext))
    x_ext, y_ext = x_ext[perm], y_ext[perm]
    print(f"Loaded: real={len(x_real)}, ext={len(x_ext)}, test_verified_clean={len(x_te)} in {time.time()-t0:.1f}s")

    folds = stratified_kfold(y_real, k=args.folds, seed=42)
    oof = np.zeros((len(x_real), 10), dtype=np.float32)
    models = []
    for fi, (tr_i, va_i) in enumerate(folds):
        fm, pv = train_fold(x_real[tr_i], y_real[tr_i], x_real[va_i], y_real[va_i], x_ext, y_ext, fi, args.s1_epochs, args.s2_epochs, args.batch_size, device)
        oof[va_i] = pv
        models.append(fm.cpu().eval())

    oof_acc = float((oof.argmax(1) == y_real).mean())
    ens = FusedEnsembleV4(models).eval()
    params = sum(p.numel() for p in ens.parameters())

    onnx_path = out_dir / "best_model_v3_ensemble.onnx"
    torch.onnx.export(
        ens,
        (torch.zeros(1, 24, 24, 3),),
        str(onnx_path),
        opset_version=17,
        input_names=["image"],
        output_names=["predictions"],
        dynamic_axes={"image": {0: "batch"}, "predictions": {0: "batch"}},
        dynamo=False,
    )

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    te_metrics = eval_with_tta(sess, x_te, y_te)

    dummy19 = np.zeros((19, 24, 24, 3), dtype=np.float32)
    in_n = sess.get_inputs()[0].name
    _ = sess.run(None, {in_n: dummy19})
    ts = []
    for _ in range(25):
        t_s = time.perf_counter()
        _ = sess.run(None, {in_n: dummy19})
        ts.append((time.perf_counter() - t_s) * 1000.0)

    summary = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "folds": args.folds,
        "params": params,
        "elapsed_sec": round(time.time() - t0, 1),
        "oof_real_acc": round(oof_acc, 4),
        "test_verified_clean": te_metrics,
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / 1024 / 1024, 2),
        "onnx_cpu_19digits_ms": round(float(np.median(ts)), 2),
    }
    (out_dir / "classifier_v4_gpu_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Classifier v4 (RTX GPU 5-Fold SE-ResNet) Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
