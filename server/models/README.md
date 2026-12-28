# Model Weights Directory

将导出好的 ONNX（推荐，CPU 极速且免装 TensorFlow）或 TensorFlow 2.x / Keras 模型放到本目录即可被后端自动按优先级加载：

### 1. 单数字识别模型（Digit Classifier）
1. `best_model_v3_ensemble.onnx`（推荐：ONNX Runtime，仅 `3.74 MB`，19 位批推理约 `3.5 ms`）
2. `best_model_v3.onnx`
3. `best_model_v3_ensemble.keras`（3 折 Spatial Residual CNN v3）
4. `best_model_v3.keras` / `best_model_v2.keras` / `saved_model_v3/`

### 2. 深度学习两阶段卡号检测器（2-Stage DL Card-Number Detector，可选但推荐）
1. **Stage-1 全局卡面 & 卡号行检测器**：`card_number_detector_v1.onnx`（推荐：ONNX Runtime 轻量 FPN，仅 `1.08 MB`，CPU ~`1.1 ms`）或 `card_number_detector_v1.keras`
2. **Stage-2 高分辨率卡号条精检器**：`pan_strip_detector_v1.onnx`（推荐：`64×512 → 32×256` 高分辨率单数字精定位，仅 `0.47 MB`，CPU ~`0.8 ms`，显著提升复杂背景/反光/低清实拍图的逐位切分精度）或 `pan_strip_detector_v1.keras`
3. 若未放置检测器权重，后端会自动回退到经典 OpenCV 分割管线。

可通过 `python ml/scripts/export_onnx.py` 将 `.keras` 一键转为 `.onnx`，也可通过环境变量覆盖配置：

```bash
export BANKCARD_MODEL_PATH=/path/to/best_model_v3_ensemble.onnx
export BANKCARD_DETECTOR_PATH=/path/to/card_number_detector_v1.onnx
export BANKCARD_STRIP_DETECTOR_PATH=/path/to/pan_strip_detector_v1.onnx
export BANKCARD_DETECTOR_MODE=auto     # auto | dl | opencv
export BANKCARD_USE_TTA=1              # 1=开启 RGB+灰度双视图 TTA
export BANKCARD_LUHN_AUTOCORRECT=1     # 1=开启 Luhn Top-K 自动纠偏
```
