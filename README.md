# BankCardRecognition

银行卡号识别项目，包含前端上传与展示（Vue）、后端卡号区域分割与推理服务（Spring Boot + OpenCV + TensorFlow）以及单字符数字（`0`–`9`）CNN 识别模型训练与数据集构建脚本（TensorFlow 2.x / Keras）。

## 项目结构

```text
BankCardRecognition/
├── client/          # Vue 前端（上传银行卡图片、展示识别结果，含 TF.js web_model）
├── server/          # Spring Boot 后端（OpenCV 银行卡定位/字符分割 + TensorFlow 推理）
└── tensorflow/      # 模型训练、数据集构建与测试脚本
    ├── cifar10.ipynb        # [主力训练] TF 2.x / Keras 单数字识别 CNN（支持 v2 两阶段微调）
    ├── build_dataset_v2.py  # [数据构建] 扩充与去重银行卡单数字数据集 v2 生成脚本
    ├── train.ipynb          # 历史 TF 1.x 实验（灰度 24x24x1）
    ├── trainTest.ipynb      # 历史 TF 1.x 实验（二值 16x16x1）
    ├── recognition.ipynb    # 历史识别脚本
    ├── correct.ipynb        # 图像矫正 / Hough 直线检测实验
    └── test_images/         # 24x24x3 示例单数字 BMP 图片
```

## 模型训练（TF 2.x / Keras v2）

主力训练脚本 [tensorflow/cifar10.ipynb](tensorflow/cifar10.ipynb) 已从旧版 Python 3.6 + TensorFlow 1.x 迁移至 **TensorFlow 2.x / Keras 3**（推荐在 Google Colab **T4 GPU** 运行时运行）。

### 主要改进
- **现代 API 与 Bug 修复**：使用 `tf.data.TFRecordDataset`、`keras.Model` Functional API 与 `model.fit()`；修复原版损失函数未按 batch 取均值（loss 放大约 100 倍）、循环内 `tf.assign(lr, ...)` 不断追加图节点、`b_fc5` summary 变量写错、全连接层写死 `batch_size=100` 等问题。
- **两阶段训练策略（v2）**：先在扩充均衡训练集（真实重采样 + 25k 合成银行卡数字 + 10k SVHN）上预训练，再在去重真实银行卡数字上低学习率域微调，显著提升少数类识别率。
- **数据去重与防泄漏**：训练前去除重复样本再分层划分验证集，并单独维护剔除 71 张训练/测试重合样本后的独立基准测试集 `test_clean`（1,452 张）。
- **数字安全的数据增强**：内置小角度旋转、平移、缩放、对比度与亮度抖动（严禁水平/垂直翻转，避免 `6`/`9`、`2`/`5` 语义混淆）。
- **轻量化 CNN 与内置归一化**：3 层 `Conv2D-BatchNorm-ReLU` + `SpatialDropout2D` + `GlobalAveragePooling2D` + `AdamW`，模型内置 `Rescaling(1/127.5, -1.0)` 层，推理时直接传入 `[0, 255]` 像素即可，同时保存 `.keras` 与 `SavedModel` 产物。

### 训练效果对比（统一在真实银行卡测试集评估）

| 版本 / 方案 | 训练数据量 | 全量测试集 (`n=1523`) | 去重叠测试集 (`n=1452`) | 少数类 `9` F1 | 模型参数量 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 原版 TF 1.x | 3,131（含重复） | 86.00% (`loss=180.25`) | — | — | ~12.23 MB |
| TF 2.x / Keras v1（仅真实） | 2,204（去重） | 90.87% (`loss=0.5963`) | 90.70% (`loss=0.6058`) | 0.8024 | 306,538 (1.17 MB) |
| **TF 2.x / Keras v2（扩充数据两阶段）** | **37,204（均衡扩充）** | **91.33%** (`loss=0.5989`) | **91.25%** (`loss=0.6081`) | **0.8503** (+4.79%) | **306,538 (1.17 MB)** |

## 数据集说明（v2）

- **输入格式**：`24×24×3`（`uint8`）单数字切片，标签 `0`–`9`，同时提供 **TFRecord**（字段：`image` bytes，`label` int64）和 **PNG 分类目录（`0/`–`9/`）**。
- **数据集组成（共 39,046 张唯一样本）**：
  - `real_train`（`2,204` 张）：去重后的真实银行卡单数字切片
  - `real_val`（`390` 张）：分层划分的真实银行卡验证集
  - `real_test_clean`（`1,452` 张）：剔除与训练集重合的 71 张样本后的独立真实基准测试集（另附 `test_all.tfrecords` 1,523 张用于与历史结果对比）
  - `synthetic_bankcard`（`25,000` 张，每类 2,500 张）：使用 13 种开源字体（OCR-A、DejaVu、Liberation、Noto、Ubuntu、FreeFont）合成的 3D 浮雕金属高光/阴影、平印与多色拉丝渐变卡面数字
  - `svhn_balanced`（`10,000` 张，每类 1,000 张）：公开街景门牌号数据集 [SVHN](http://ufldl.stanford.edu/housenumbers/) 均衡采样（标签 `10` 已映射为 `0`，仅限非商业研究/教学使用）
- **文件包**：`bankcard_digits_dataset_v2.zip`（`118.81 MB`，SHA256 前缀 `f2c81c129c3b63ba`），已上传至 Google Drive：
  - **Google Drive 下载链接**：*待作者在 Google Drive 设为「知道链接的任何人可查看」后补充*
- **自行重新生成**：也可使用 [tensorflow/build_dataset_v2.py](tensorflow/build_dataset_v2.py) 复现整个 v2 数据集。

## 快速开始（Google Colab）

1. 在 Google Colab 中打开 [tensorflow/cifar10.ipynb](tensorflow/cifar10.ipynb)，将运行时切换为 **T4 GPU**。
2. 下载 `bankcard_digits_dataset_v2.zip` 并将其中的 `tfrecords/` 解压到 Google Drive 的 `My Drive/tensorflow-gpu/dataset/v2_tfrecords/`（若只有旧版 `train.tfrecords` / `test.tfrecords`，脚本也会自动回退为 v1 单阶段训练）。
3. 依次运行各 Cell，训练产物（`best_model_v2.keras`、`final_model_v2.keras`、`saved_model_v2/`、训练曲线与混淆矩阵）将自动保存至 `dataset/models_tf2/`。
