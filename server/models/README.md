# Model Weights Directory

将训练好的 TensorFlow 2.x / Keras 模型放到本目录即可被后端自动按优先级加载：

### 1. 单数字识别模型（Digit Classifier）
1. `best_model_v3_ensemble.keras`（推荐：3 折 Spatial Residual CNN v3 单文件融合模型）
2. `best_model_v3.keras`（单模 Spatial Residual CNN v3，约 `1.6 MB` 参数）
3. `best_model_v2.keras`（v2 3-Block CNN）
4. `saved_model_v3/` 或 `saved_model_v2/`

### 2. 深度学习卡号检测器（DL Card-Number Detector，可选但推荐）
1. `card_number_detector_v1.keras`（推荐：轻量多任务 U-Net/FPN，自动完成桌面卡面透视拉正 + 卡号行定位 + 单数字中心热力图检测；若不存在则自动回退到经典 OpenCV 分割管线）
2. `card_number_detector.keras`

也可以通过环境变量指定自定义路径与检测模式：

```bash
export BANKCARD_MODEL_PATH=/path/to/best_model_v3_ensemble.keras
export BANKCARD_DETECTOR_PATH=/path/to/card_number_detector_v1.keras
export BANKCARD_DETECTOR_MODE=auto  # auto | dl | opencv
```
