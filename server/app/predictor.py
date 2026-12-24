"""TensorFlow 2.x / Keras v2 bank-card digit predictor."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np


class DigitPredictor:
    def __init__(self, model_path: Path | None) -> None:
        self.model_path = model_path
        self._model: Any = None
        self._load_error: str | None = None
        if model_path is not None:
            self._load_model(model_path)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _load_model(self, path: Path) -> None:
        try:
            import tensorflow as tf  # Lazy import so health/meta tests stay lightweight

            if path.is_dir():
                self._model = tf.keras.layers.TFSMLayer(str(path), call_endpoint="serve")
            else:
                self._model = tf.keras.models.load_model(str(path), compile=False)
            self._load_error = None
        except Exception as exc:  # pragma: no cover
            self._model = None
            self._load_error = str(exc)

    def predict_batch(self, crops_rgb_24: List[np.ndarray]) -> List[Dict[str, Any]]:
        if not crops_rgb_24:
            return []
        if self._model is None:
            raise RuntimeError(
                "尚未加载 TF 2.x 识别模型。请将训练生成的 best_model_v3_ensemble.keras（或 best_model_v3.keras / best_model_v2.keras）"
                "放入 server/models/ 目录，或通过环境变量 BANKCARD_MODEL_PATH 指定模型路径。"
            )

        # Model includes Rescaling(1./127.5, offset=-1.0), so pass raw [0, 255] float32 directly
        batch = np.stack(crops_rgb_24, axis=0).astype(np.float32)
        raw_out = self._model(batch, training=False)
        probs = raw_out.numpy() if hasattr(raw_out, "numpy") else np.asarray(raw_out)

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
