# BankCardRecognition (v2)

银行卡号智能识别全栈项目，包含全新重构的 **Vue 3 + Vite + TypeScript 客户端工作台**、**跨平台 Python FastAPI + OpenCV + TensorFlow 2.x 推理后端**，以及 **TF 2.x / Keras 单数字 CNN 训练与扩充数据集构建流水线**。

## 项目结构

```text
BankCardRecognition/
├── client/                        # [前端] Vue 3 + Vite 6 + TypeScript 金融科技风识别工作台
│   ├── public/samples/            # 内置 6 张真实 24×24 银行卡单数字样例 PNG
│   └── src/
│       ├── components/            # UploadDropzone / CardResultPanel / DigitBreakdown / HistoryPanel
│       ├── api/recognition.ts     # FastAPI 客户端（支持 /api/health、整卡与单数字双接口）
│       └── utils/cardUtils.ts     # Luhn 校验、4 位分组、发卡组织识别、Canvas 演示银行卡生成
├── server/                        # [后端] Python FastAPI + OpenCV + TensorFlow 2.x 跨平台推理服务
│   ├── app/
│   │   ├── main.py                # REST API (/api/health, /api/recognize/card, /api/recognize/digit, /recognition)
│   │   ├── card_segmenter.py      # 纯 OpenCV 银行卡号定位与字符分割（替代旧版 Windows 专用 DLL）
│   │   ├── predictor.py           # TF 2.x / Keras v2 批量推理封装（24×24×3 -> Top-3 概率）
│   │   └── card_meta.py           # Luhn 校验位验证与银联 / Visa / 万事达 / 运通 / JCB 识别
│   ├── models/                    # 放置训练导出的 best_model_v2.keras 或 saved_model_v2/
│   └── tests/                     # 单元测试
├── ml/                            # [模型与数据] TensorFlow 2.x 训练与数据集构建
│   ├── notebooks/
│   │   ├── train_tf2_v2.ipynb     # 主力 TF 2.x / Keras 训练 Notebook（支持 v2 两阶段微调）
│   │   └── legacy/                # 历史 TF 1.x 实验 Notebook 归档
│   ├── scripts/
│   │   └── build_dataset_v2.py    # 可复现的 v2 扩充数据集生成与打包脚本
│   └── test_images/               # 原始 24×24×3 示例单数字 BMP
└── legacy/
    └── server-java/               # 2019 年旧版 Spring Boot + Java 后端归档（已修复越界/重复调用/安全漏洞）
```

## 核心亮点

### 1. 全新客户端工作台（`client/`）
- 基于 **Vue 3 + Vite 6 + TypeScript** 完全重写，彻底移除 2019 年 Vue 2.5 / Webpack 3 / iView 旧依赖与历史安全告警。
- **双模式采集**：支持「整卡识别」与「单数字切片测试」，支持拖拽上传、点击选图及 `Ctrl+V` 剪贴板粘贴截图。
- **金融级交互体验**：动态发卡组织卡片视觉预览、4 位分组排版、**Luhn 校验位实时验证**、**人工逐位纠偏（键盘编辑 / 点击 Top-3 候选一键替换）**、一键复制卡号与本地历史记录。
- **开箱即用**：自动探测后端健康状态；未启动后端时自动进入**离线演示模式**（内置 3 张演示银行卡与 6 张真实切片），启动后端后无缝切换实时推理。

### 2. 跨平台推理后端（`server/`）
- 使用 **FastAPI + OpenCV + TensorFlow 2.x** 替代旧版依赖 Windows 专用 `test_opencv.dll` 的 Java 后端，支持 Windows / macOS / Linux。
- 结合 Top-hat / Black-hat 形态学与水平梯度定位银行卡号区域，自动切分 `24×24×3` 单数字并输出定位标注图、切片条与逐位 Top-3 置信度；同时保留 `/recognition` 兼容旧接口。

### 3. 模型训练与基准对比（`ml/`）
主力训练脚本 [ml/notebooks/train_tf2_v2.ipynb](ml/notebooks/train_tf2_v2.ipynb) 采用轻量 **3-Block CNN（306,538 参数 / 1.17 MB）** + 内置 `Rescaling(1/127.5, -1.0)` + 数字安全的数据增强 + 两阶段训练（扩充集预训练 → 真实银行卡域低学习率微调）。

| 版本 / 方案 | 训练样本数 | 全量测试集 (`n=1523`) | 去重叠测试集 (`n=1452`) | 少数类 `9` F1 | 模型参数量 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 原版 TF 1.x | 3,131（含重复） | 86.00% (`loss=180.25`) | — | — | ~12.23 MB |
| TF 2.x / Keras v1（仅真实） | 2,204（去重） | 90.87% (`loss=0.5963`) | 90.70% (`loss=0.6058`) | 0.8024 | 306,538 (1.17 MB) |
| **TF 2.x / Keras v2（扩充两阶段）** | **37,204** | **91.33%** (`loss=0.5989`) | **91.25%** (`loss=0.6081`) | **0.8503** (+4.79%) | **306,538 (1.17 MB)** |

## 数据集下载（v2）

- **Google Drive 下载链接**：[bankcard_digits_dataset_v2.zip (118.81 MB)](https://drive.google.com/file/d/1tOUUvK-RB9_NWvdZHLnOAW21HC10Gxot/view?usp=drive_link)（SHA256 前缀 `f2c81c129c3b63ba`）
- **格式**：`24×24×3`（`uint8`）单数字切片（标签 `0`–`9`），包内同时提供 **TFRecord** 与按 `0–9` 分目录的 **PNG 图像**，共 **39,046 张唯一样本**：
  - `real_train`（`2,204` 张）：去重后的真实银行卡单数字训练切片
  - `real_val`（`390` 张）：分层划分的真实银行卡验证集
  - `real_test_clean`（`1,452` 张）：剔除与训练集重合的 71 张后保留的独立真实基准测试集（另附 `test_all.tfrecords` 1,523 张）
  - `synthetic_bankcard`（`25,000` 张，每类 2,500 张）：13 种开源字体合成的 3D 浮雕金属高光/阴影、平印与多色拉丝渐变卡面数字
  - `svhn_balanced`（`10,000` 张，每类 1,000 张）：[SVHN](http://ufldl.stanford.edu/housenumbers/) 均衡采样彩色印刷数字（标签 `10` 已映射为 `0`，仅限非商业研究/教学使用）
- 也可通过 [ml/scripts/build_dataset_v2.py](ml/scripts/build_dataset_v2.py) 自行重新生成数据集。

## 快速开始

### 1. 启动前端工作台（支持离线演示，零依赖即刻体验）

```bash
cd client
npm install
npm run dev
# 访问 http://127.0.0.1:5173
```

### 2. 启动 Python 推理后端（启用真实模型推理）

```bash
cd server
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

# 将 Colab 训练导出的 best_model_v2.keras 放到 server/models/best_model_v2.keras
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. 在 Google Colab 重新训练模型

1. 在 Google Colab 中打开 [ml/notebooks/train_tf2_v2.ipynb](ml/notebooks/train_tf2_v2.ipynb)，将运行时切换为 **T4 GPU**。
2. 下载 `bankcard_digits_dataset_v2.zip` 并将其中的 `tfrecords/` 解压到 Google Drive 的 `My Drive/tensorflow-gpu/dataset/v2_tfrecords/`。
3. 依次运行各 Cell，训练好的 `best_model_v2.keras` 与 `saved_model_v2/` 将自动保存至 `dataset/models_tf2/`。
