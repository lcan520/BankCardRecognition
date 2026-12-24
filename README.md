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
├── server/                        # [后端] Python FastAPI + DL 卡号检测器 + OpenCV + TensorFlow 2.x 跨平台推理服务
│   ├── app/
│   │   ├── main.py                # REST API (/api/health, /api/recognize/card?detector=auto|dl|opencv, /api/recognize/digit, /recognition)
│   │   ├── card_detector.py       # 深度学习多任务 FPN 卡号检测器推理封装（桌面卡面拉正 + 卡号行定位 + 单数字中心热力图）
│   │   ├── card_segmenter.py      # 深度学习检测优先 + OpenCV 兜底的双引擎银行卡分割管线
│   │   ├── predictor.py           # TF 2.x / Keras v3 批量推理封装（24×24×3 -> Top-3 概率）
│   │   └── card_meta.py           # Luhn 校验位验证与银联 / Visa / 万事达 / 运通 / JCB 识别
│   ├── models/                    # 放置 best_model_v3_ensemble.keras 与 card_number_detector_v1.keras
│   └── tests/                     # 单元测试与全栈 E2E 压力测试
├── ml/                            # [模型与数据] TensorFlow 2.x 训练、验证与数据集构建
│   ├── notebooks/
│   │   ├── train_tf2_v2.ipynb     # 主力 TF 2.x / Keras v3 训练 Notebook（支持 v3_clean/v2、Spatial CNN + 混合精度加速）
│   │   └── legacy/                # 历史 TF 1.x 实验 Notebook 归档
│   ├── scripts/
│   │   ├── train_v3.py            # 独立 CLI 单数字分类训练脚本（自动兼容 v3_clean/v2、3 折融合集成、GPU mixed_float16 + XLA）
│   │   ├── train_card_detector.py # 深度学习银行卡号检测器（CardNumberDetectorNet FPN）训练与 OOD 评测脚本
│   │   ├── evaluate_overfitting.py # 6 维度过拟合与 OOD 泛化性自动化审计脚本
│   │   ├── build_dataset_v3_clean.py # v3_clean 清洗与三大 ISO 银行卡字体合成数据集构建脚本
│   │   └── build_dataset_v2.py    # 历史 v2 扩充数据集生成与打包脚本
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

### 2. 跨平台深度学习双阶段后端（`server/`）
- 使用 **FastAPI + 深度学习卡号检测器 + OpenCV + TensorFlow 2.x** 替代旧版依赖 Windows 专用 `test_opencv.dll` 的 Java 后端，支持 Windows / macOS / Linux，零额外重型框架依赖（复用同一套 TF 2.x / Keras 3 运行时）。
- **深度学习卡号检测器（[card_detector.py](server/app/card_detector.py) + [train_card_detector.py](ml/scripts/train_card_detector.py)）**：
  - 轻量级多任务 **FPN 检测网络（`CardNumberDetectorNet`，`282K` 参数、`1.29 MB`）**，单次前向输出 4 通道密集图：`card_mask`（桌面卡面四点透视分割）、`pan_band_mask`（15–19 位主卡号带分割，自动抑制 EMV 芯片 / 银行 Logo / `VALID THRU` / 持卡人姓名干扰）、`digit_center_heatmap`（CenterNet 高斯单数字中心热力图）与 `digit_fg_mask`（单数字紧致前景掩码）。
  - 验证集与未见字体 OOD 指标高度一致（无过拟合）：验证集 `card_iou = 0.9414`、`pan_band_iou = 0.9123`、单数字中心 `F1 = 0.9627`；7 款未见字体硬 OOD `card_iou = 0.9386`、`F1 = 0.9553`。
  - 默认 `BANKCARD_DETECTOR_MODE=auto` 优先启用深度学习检测（并在极端边缘场景自动与经典 OpenCV 兜底协同），API `/api/recognize/card?detector=auto|dl|opencv` 支持显式切换并回传 `detectorBackend`，同时保留 `/recognition` 兼容旧接口。

### 3. 模型训练、数据清洗与基准对比（`ml/`）
主力训练流水线（[ml/notebooks/train_tf2_v2.ipynb](ml/notebooks/train_tf2_v2.ipynb) / [ml/scripts/train_v3.py](ml/scripts/train_v3.py)）已升级至 **v3 空间保真残差网络（Spatial Residual CNN）+ `v3_clean` 清洗数据集**：
- **架构优化**：仅做 2 次池化（`24×24 → 12×12 → 6×6`），融合 `1×1 Conv` 空间特征与 `GAP`，保留数字上下拓扑（改善 `6/9`、`8/0`、`7/1`、`2/5` 区分）；无自定义层，3 折模型直接融合为单个 `.keras` 文件。
- **训练提速**：GPU 自动启用 `mixed_float16` + XLA `jit_compile=True`，改用向量化异步 `tf.data` 批处理增强（抗卡面底色偏移通道置换 + 浮雕 Gamma 光照 + 边缘遮挡 + Mixup）、`Warmup + CosineDecay` 以及 Stage-2 回放锚点 + `val_loss` 最优权重回滚，轮次从 `75` 轮降至 `14 + 6 = 20` 轮（单模 T4 预计 ~25–30s，较 v2 提速 4–5×）。

| 版本 / 方案 | 原始 `test_all` (`n=1523`) | 原始 `test_raw_clean` (`n=1452`) | 人工复核零泄漏 `test_verified_clean` (`n=1440`) | 训练轮次 / 参数量 |
| :--- | :---: | :---: | :---: | :---: |
| 原版 TF 1.x | 86.00% (`loss=180.25`) | — | — | 2001 steps / ~12.23 MB |
| TF 2.x / Keras v1（仅真实） | 90.87% | 90.70% | — | 63 ep / 306K (1.17 MB) |
| TF 2.x / Keras v2（v2 扩充两阶段） | 91.33% | 91.25% | — | ~52 ep / 306K (1.17 MB) |
| TF 2.x / Keras v3（空间残差 + v2 数据） | 91.99% | 91.80% (`Top-2: 95.73%`) | 96.04% | 22 ep / 303K 单折（976K 融合） |
| **TF 2.x / Keras v3（空间残差 + `v3_clean`）** | **92.58%** | **92.49%** (`Top-2: 96.01%`) | **96.88%（`Top-2: 98.96%`）** | **20 ep / 303K 单折（976K 融合）** |

> **过拟合与泛化性 6 维度验证（[evaluate_overfitting.py](ml/scripts/evaluate_overfitting.py)）**：
> - **泛化间隙极小**：真实池样本内 `98.07%` vs 零泄漏外部测试集 `test_verified_clean` **`96.88%`**（差距仅 **`1.20%`**）；3 个单折独立测试精度为 `96.11% / 95.83% / 96.32%`（标准差仅 **`0.20%`**）。
> - **反记忆分层证明**：按测试样本与训练集最大余弦相似度分桶，即使在外观最陌生的 `<0.70` 桶（`n=474`）仍达 **`92.41%`**，`0.70–0.80` 桶即达 **`98.03%`**。
> - **完全未见字体 OOD 测试**：7 款训练从未出现过的字体（`impact` / `trebucbd` / `verdanab` / `georgiab` / `tahomabd` / `timesbd` / `lucon`，`n=2,000`）Top-1 达 **`99.65%`**、Top-2 达 **`100.00%`**。
> - **鲁棒性与置信度校准**：亮度 `±40`、对比度 `0.6×`、高斯模糊 `σ=1.2`、RGB↔BGR 通道互换（`97.08%`）与纯灰度（`97.15%`）几乎零衰减；正确预测平均置信度 `0.9106` vs 错误预测仅 **`0.5028`**，`conf ≥ 0.90` 时精准率高达 **`99.83%`**（仅 2 例高置信错误），无过拟合与过度自信现象。
>
> **透明的数据清洗与双口径评测说明**：
> 1. **真实训练池清洗（`2,594 → 2,490`）**：结合 3 模型 Confident Learning OOF 与逐格目视核查，修复 **25 张** 明确错标、剔除 **14 张** 非数字/破损错裁图（含 `VISA` Logo、中文字符“全”、双位错裁与纯空白图）、移除 **16 张** 训练↔测试近重复泄漏样本（灰度归一化 cosine ≥ 0.96）及 **74 张** 库内极近重复样本（cosine ≥ 0.985），并完整记录于 `cleaning_manifest.json`。
> 2. **测试集双轨并存**：完整保留未改动 2019 原始 `test_raw_clean`（`n=1,452`）与 `test_all`（`n=1,523`），同时提供保守目视复核后的 `test_verified_clean`（`n=1,440`，修正 54 张明确错标、剔除 12 张双位/纯空白错裁图，其余 53 张真实难例原样保留）。即使在剔除 16 张近重复后，`v3_clean` 模型仍在未改动原始 `test_raw_clean` 上创下 **`92.49%`** 新高，在零泄漏 `test_verified_clean` 上达到 **`96.88%`**（`0–6` 及 `8` 全部超过 **`96.1%`**，数字 `8` 由 `91.06%` 跃升至 **`96.17%`**；项目 `ml/test_images/*.bmp` **8/8 = 100%**，整卡端到端 **82/82 = 100%**）。

## 数据集说明与下载

### v3_clean 清洗升级版（推荐，可由 [ml/scripts/build_dataset_v3_clean.py](ml/scripts/build_dataset_v3_clean.py) 一键复现）
- **核心升级**：清洗真实银行卡池（`2,115` 训练 / `375` 验证 / `1,440` 复核干净测试 + 未改动 `1,452` 原始基准），并将 25,000 张合成数字升级为 **三大国际金融标准字体全覆盖**：
  - **ISO/IEC 7811 Farrington 7B**（`Farrington7B` / `Farrington7BN` / `Farrington7BW`，开源 GPL v3，真实凸印信用卡标准字体）
  - **ISO 1073/I OCR-A**（`OCRABold` MIT / `OCRA` / `OCRAEXT`，专攻银联卡锁头形 `8` 与几何形 `9`）
  - **ISO 1073/II OCR-B**（`OCRB` / `ocrbI` / `ocrbIII`，国际金融标准字体）+ 现代平印无衬线/等宽粗体
  - 搭配 **10,000 张均衡 SVHN** 彩色实拍印刷数字，共 **38,930 张**干净唯一样本（附 `cleaning_manifest.json` 逐样本审计清单）。

### v2 公开下载（Google Drive）
- **Google Drive 下载链接**：[bankcard_digits_dataset_v2.zip (118.81 MB)](https://drive.google.com/file/d/1tOUUvK-RB9_NWvdZHLnOAW21HC10Gxot/view?usp=drive_link)（SHA256 前缀 `f2c81c129c3b63ba`）
- **格式**：`24×24×3`（`uint8`）单数字切片（标签 `0`–`9`），包内同时提供 **TFRecord** 与按 `0–9` 分目录的 **PNG 图像**，共 **39,046 张唯一样本**（`real_train` 2,204 / `real_val` 390 / `real_test_clean` 1,452 / `synthetic_bankcard` 25,000 / `svhn_balanced` 10,000；SVHN 仅限非商业研究/教学使用）。
- 下载 v2 后运行 `python ml/scripts/build_dataset_v3_clean.py --v2-tfrecords <v2_tfrecords> --v2-zip <v2.zip> --output-dir <out>` 即可在 ~25 秒内自动生成 `v3_clean` 清洗数据集。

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

# 将训练导出的 best_model_v3_ensemble.keras（或 best_model_v3.keras / best_model_v2.keras）放到 server/models/
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. 在 Google Colab 或本地 CLI 重新训练模型

1. 在 Google Colab 中打开 [ml/notebooks/train_tf2_v2.ipynb](ml/notebooks/train_tf2_v2.ipynb)，将运行时切换为 **T4 GPU**。
2. 将 `v3_clean`（或 `v2`）的 `tfrecords/` 放至 Google Drive 的 `My Drive/tensorflow-gpu/dataset/v3_clean_tfrecords/`（兼容自动回退 `v2_tfrecords/`）。
3. 依次运行各 Cell（或在本地执行 `python ml/scripts/train_v3.py --data-dir <tfrecords> --output-dir <models> --folds 3`），训练好的 `best_model_v3_ensemble.keras` 与 `saved_model_v3/` 将自动保存至 `dataset/models_tf2/`。
