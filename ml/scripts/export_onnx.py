#!/usr/bin/env python3
"""
Export BankCardRecognition Keras 3 models (Digit Classifier v3 + FPN Card-Number Detector)
to optimized ONNX format and verify numerical parity + CPU latency speedup with ONNX Runtime.

Example:
    python ml/scripts/export_onnx.py \
        --classifier server/models/best_model_v3_ensemble.keras \
        --detector server/models/card_number_detector_v1.keras
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf
from tensorflow import keras


def export_keras_to_onnx(
    keras_path: Path,
    onnx_path: Path,
    input_shape: tuple[int | None, ...],
    opset: int = 17,
) -> dict[str, object]:
    model = keras.models.load_model(str(keras_path), compile=False)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # Prefer native Keras 3 ONNX export if supported; fall back cleanly to tf2onnx.from_function
    exported = False
    export_method = ""
    try:
        model.export(str(onnx_path), format="onnx")
        if onnx_path.exists() and onnx_path.stat().st_size > 0:
            exported = True
            export_method = "keras.Model.export(format='onnx')"
    except Exception as exc:
        print(f"[info] Native keras.export(format='onnx') skipped ({exc}); using tf2onnx.convert.from_function")

    if not exported:
        import tf2onnx

        spec = (tf.TensorSpec(input_shape, tf.float32, name="image"),)

        @tf.function(input_signature=spec)
        def serving_fn(x):
            return model(x, training=False)

        tf2onnx.convert.from_function(
            serving_fn,
            input_signature=spec,
            opset=opset,
            output_path=str(onnx_path),
        )
        export_method = f"tf2onnx.from_function(opset={opset})"

    # Verify numerical parity & benchmark CPU latency (Keras vs ONNX Runtime)
    test_batch = 19 if input_shape[1] == 24 else 1
    concrete_shape = (test_batch, *[int(d) for d in input_shape[1:]])
    rng = np.random.default_rng(42)
    sample = rng.uniform(0, 255, size=concrete_shape).astype(np.float32)

    # Keras warmup + timed median
    keras_out = np.asarray(model(sample, training=False).numpy(), dtype=np.float32)
    k_ts = []
    for _ in range(8):
        t0 = time.perf_counter()
        _ = model(sample, training=False).numpy()
        k_ts.append((time.perf_counter() - t0) * 1000.0)

    # ONNX Runtime warmup + timed median
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    ort_out = np.asarray(sess.run(None, {in_name: sample})[0], dtype=np.float32)
    o_ts = []
    for _ in range(12):
        t0 = time.perf_counter()
        _ = sess.run(None, {in_name: sample})[0]
        o_ts.append((time.perf_counter() - t0) * 1000.0)

    max_abs_diff = float(np.max(np.abs(keras_out - ort_out)))
    keras_ms = float(np.median(k_ts))
    onnx_ms = float(np.median(o_ts))
    speedup = keras_ms / max(onnx_ms, 1e-3)

    return {
        "source_keras": str(keras_path),
        "output_onnx": str(onnx_path),
        "export_method": export_method,
        "keras_size_mb": round(keras_path.stat().st_size / 1024 / 1024, 2),
        "onnx_size_mb": round(onnx_path.stat().st_size / 1024 / 1024, 2),
        "test_shape": list(concrete_shape),
        "max_abs_diff": round(max_abs_diff, 7),
        "keras_cpu_ms": round(keras_ms, 2),
        "onnx_cpu_ms": round(onnx_ms, 2),
        "speedup_x": round(speedup, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BankCardRecognition Keras models to ONNX")
    parser.add_argument("--classifier", default="server/models/best_model_v3_ensemble.keras")
    parser.add_argument("--detector", default="server/models/card_number_detector_v1.keras")
    parser.add_argument("--strip-detector", default="server/models/pan_strip_detector_v1.keras")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    results = {}
    clf_p = Path(args.classifier)
    if clf_p.exists():
        results["classifier"] = export_keras_to_onnx(
            clf_p, clf_p.with_suffix(".onnx"), (None, 24, 24, 3), opset=args.opset
        )
    det_p = Path(args.detector)
    if det_p.exists():
        results["detector"] = export_keras_to_onnx(
            det_p, det_p.with_suffix(".onnx"), (None, 192, 320, 3), opset=args.opset
        )
    strip_p = Path(args.strip_detector)
    if strip_p.exists():
        results["strip_detector"] = export_keras_to_onnx(
            strip_p, strip_p.with_suffix(".onnx"), (None, 64, 512, 3), opset=args.opset
        )

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
