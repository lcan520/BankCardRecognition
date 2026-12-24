# BankCardRecognition Inference Server (FastAPI + OpenCV + TF 2.x)

跨平台银行卡号识别后端服务，替代旧版依赖 Windows 专用 DLL 的 Java Spring Boot 服务（旧版已归档至 `legacy/server-java/`）。

## 快速启动

```bash
cd server
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

# 将训练好的 best_model_v2.keras 放到 server/models/best_model_v2.keras
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## API 接口

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /api/health` | 健康检查与模型加载状态 |
| `POST /api/recognize/card` | 上传整张银行卡图片，返回定位框图、字符切片条、逐位 Top-3 概率、Luhn 校验与发卡组织 |
| `POST /api/recognize/digit` | 上传单张数字切片（如 `24×24`），直接执行 CNN 分类并返回 Top-3 概率 |
| `POST /recognition` | 兼容旧版前端协议的接口别名 |
