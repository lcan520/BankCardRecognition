# Model Weights Directory

将训练好的 TensorFlow 2.x / Keras 模型放到本目录即可被后端自动加载：

- `best_model_v2.keras`（优先加载，由 `ml/notebooks/train_tf2_v2.ipynb` 训练导出）
- 或 `saved_model_v2/` 目录

也可以通过环境变量指定自定义路径：

```bash
export BANKCARD_MODEL_PATH=/path/to/best_model_v2.keras
```
