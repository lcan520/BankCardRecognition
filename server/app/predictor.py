"""Bank-card digit predictor supporting ONNX Runtime (preferred) and TF 2.x / Keras fallback + RGB/Gray TTA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np


class DigitPredictor:
    def __init__(self, model_path: Path | None, use_tta: bool = True) -> None:
        self.model_path = model_path
        self.use_tta = use_tta
        self._model: Any = None
        self._ort_session: Any = None
        self._ort_input_name: str | None = None
        self.runtime_backend: str | None = None
        self._load_error: str | None = None
        if model_path is not None:
            self._load_model(model_path)

    @property
    def is_loaded(self) -> bool:
        return self._ort_session is not None or self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _load_model(self, path: Path) -> None:
        try:
            if path.suffix.lower() == ".onnx":
                import onnxruntime as ort  # Lazy import

                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._ort_session = ort.InferenceSession(
                    str(path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._ort_input_name = self._ort_session.get_inputs()[0].name
                self.runtime_backend = "onnxruntime"
                # Warmup single batch
                dummy = np.zeros((1, 24, 24, 3), dtype=np.float32)
                _ = self._ort_session.run(None, {self._ort_input_name: dummy})
            else:
                import tensorflow as tf  # Lazy import so ONNX-only deployments need no TF

                if path.is_dir():
                    self._model = tf.keras.layers.TFSMLayer(str(path), call_endpoint="serve")
                else:
                    self._model = tf.keras.models.load_model(str(path), compile=False)
                self.runtime_backend = "tensorflow"
                dummy = np.zeros((1, 24, 24, 3), dtype=np.float32)
                _ = self._model(dummy, training=False)
            self._load_error = None
        except Exception as exc:  # pragma: no cover
            self._model = None
            self._ort_session = None
            self.runtime_backend = None
            self._load_error = str(exc)

    def _run_forward(self, batch_f32: np.ndarray) -> np.ndarray:
        if self._ort_session is not None and self._ort_input_name is not None:
            out = self._ort_session.run(None, {self._ort_input_name: batch_f32})[0]
            return np.asarray(out, dtype=np.float32)
        raw_out = self._model(batch_f32, training=False)
        return np.asarray(raw_out.numpy() if hasattr(raw_out, "numpy") else raw_out, dtype=np.float32)

    def predict_batch(self, crops_rgb_24: List[np.ndarray], use_tta: bool | None = None) -> List[Dict[str, Any]]:
        if not crops_rgb_24:
            return []
        if not self.is_loaded:
            raise RuntimeError(
                "尚未加载数字识别模型。请将导出的 best_model_v3_ensemble.onnx 或 best_model_v3_ensemble.keras "
                "放入 server/models/ 目录，或通过环境变量 BANKCARD_MODEL_PATH 指定模型路径。"
            )

        # Model includes Rescaling(1./127.5, offset=-1.0), so pass raw [0, 255] float32 directly
        batch_rgb = np.stack(crops_rgb_24, axis=0).astype(np.float32)
        n = len(batch_rgb)
        do_tta = self.use_tta if use_tta is None else use_tta
        if do_tta:
            # Dual-view RGB + Grayscale TTA: single batched pass eliminates card color-shift bias
            batch_gray = np.repeat(batch_rgb.mean(axis=-1, keepdims=True), 3, axis=-1)
            probs_both = self._run_forward(np.concatenate([batch_rgb, batch_gray], axis=0))
            probs = 0.5 * probs_both[:n] + 0.5 * probs_both[n:]
        else:
            probs = self._run_forward(batch_rgb)

        results: List[Dict[str, Any]] = []
        for row in probs:
            order = np.argsort(row)[::-1][:3]
            best = int(order[0])
            results.append(
                {
                    "digit": str(best),
                    "confidence": round(float(row[best]), 4),
                    "top3": [
                        {"digit": str(int(d)), "confidence": round(float(row[int(d)]), 4)}
                        for d in order
                    ],
                }
            )
        return results
