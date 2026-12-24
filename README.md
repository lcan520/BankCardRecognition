# BankCardRecognition

银行卡号识别项目，包含前端上传与展示（Vue）、后端卡号区域分割与推理服务（Spring Boot + OpenCV + TensorFlow）以及单字符数字（`0`–`9`）CNN 识别模型训练脚本（TensorFlow 2.x / Keras）。

## 项目结构

```text
BankCardRecognition/
├── client/          # Vue 前端（上传银行卡图片、展示识别结果，含 TF.js web_model）
├── server/          # Spring Boot 后端（OpenCV 银行卡定位/字符分割 + TensorFlow 推理）
└── tensorflow/      # 模型训练与测试 Notebook
    ├── cifar10.ipynb        # [主力训练] TF 2.x / Keras 单数字识别 CNN（24x24x3）
    ├── train.ipynb          # 历史 TF 1.x 实验（灰度 24x24x1）
    ├── trainTest.ipynb      # 历史 TF 1.x 实验（二值 16x16x1）
    ├── recognition.ipynb    # 历史识别脚本
    ├── correct.ipynb        # 图像矫正 / Hough 直线检测实验
    └── test_images/         # 24x24x3 示例单数字 BMP 图片
```

## 模型训练（TF 2.x / Keras 重构版）

主力训练脚本 [tensorflow/cifar10.ipynb](tensorflow/cifar10.ipynb) 已从旧版 Python 3.6 + TensorFlow 1.x 重构迁移至 **TensorFlow 2.x / Keras 3**（推荐在 Google Colab **T4 GPU** 运行时中运行）。

### 主要改进
- **现代 API 迁移**：使用 `tf.data.TFRecordDataset`、`keras.Model` Functional API 与 `model.fit()`，移除已废弃的 `placeholder` / `Session` / `QueueRunner`。
- **修复原版关键 Bug**：
  - 修复损失函数 `tf.reduce_mean(tf.reduce_sum(cross_entropy))` 未按 batch 取均值（loss 放大约 100 倍）的问题，改用 `CategoricalCrossentropy(label_smoothing=0.05)`。
  - 修复训练循环内每步调用 `tf.assign(lr, ...)` 持续往计算图追加节点的问题，改用 `ReduceLROnPlateau` + `EarlyStopping` + `ModelCheckpoint` 回调。
  - 移除全连接层中写死的 `batch_size=100`，支持动态输入 `(None, 24, 24, 3)` 单张推理。
- **数据去重与防泄漏**：训练前自动去除重复样本后再分层划分验证集，评估时同时输出全量测试集与剔除训练/测试重合样本后的真实泛化指标。
- **数字安全的数据增强**：内置小角度旋转、平移、缩放、对比度与亮度抖动（严禁水平/垂直翻转，避免 `6`/`9`、`2`/`5` 语义错乱）。
- **轻量化 CNN 与内置归一化**：3 层 `Conv2D-BatchNorm-ReLU` + `SpatialDropout2D` + `GlobalAveragePooling2D` + `AdamW`，模型内置 `Rescaling(1/127.5, -1.0)` 层，推理时直接传入 `[0, 255]` 像素即可，同时保存 `.keras` 与 `SavedModel` 产物。

### 训练效果对比（原版 TF 1.x vs 新版 TF 2.x）

| 指标 | 原版 TF 1.x | 新版 TF 2.x / Keras |
| :--- | :---: | :---: |
| 最佳验证集准确率 | — | **92.82%** |
| 全量测试集准确率（`n=1523`） | 86.00% | **90.87%** (+4.87%) |
| 去重叠测试集准确率（`n=1452`） | — | **90.70%** |
| 测试集 Loss | 180.252 | **0.5963**（全量）/ **0.6058**（去重叠） |
| 模型参数量 | ~12.23 MB | **306,538**（1.17 MB） |

## 数据集说明

- 输入格式：`24×24×3`（uint8 RGB/BGR）单数字切片，标签为 `0`–`9`，以 TFRecord 格式存储（字段：`image` bytes，`label` int64）。
- 原始数据集规模：训练集 `3,131` 张（去重后 `2,594` 张），测试集 `1,523` 张（去重叠后 `1,452` 张）。
- **扩充数据集下载链接（Google Drive）**：*待整理上传并补充共享链接*

## 快速开始（Google Colab）

1. 在 Google Colab 中打开 [tensorflow/cifar10.ipynb](tensorflow/cifar10.ipynb)，将运行时切换为 **T4 GPU**。
2. 将 `train.tfrecords` 和 `test.tfrecords` 放入 Google Drive 目录 `My Drive/tensorflow-gpu/dataset/`。
3. 依次运行各 Cell，训练产物（`best_model.keras`、`final_model.keras`、`saved_model/`、训练曲线与混淆矩阵）将自动保存至 `dataset/models_tf2/`。
