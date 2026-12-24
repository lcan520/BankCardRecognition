# Legacy Java Server (Archived)

此目录归档了 2019 年基于 **Spring Boot + Java 8 + TensorFlow 1.5 + Windows OpenCV DLL** 的旧版后端代码，仅供历史参考。

**新项目请直接使用根目录下的跨平台 Python FastAPI 推理后端 [`server/`](../../server/)（支持新版 TensorFlow 2.x / Keras v2 模型，无需 Windows 专用 DLL）。**

## 已修复的旧版已知 Bug 与安全问题
- `pom.xml`：移除未使用且存在高危反序列化漏洞的 `fastjson 1.2.25`，升级 `spring-boot-starter-parent` 至 `2.7.18`、`commons-io` 至 `2.18.0`。
- `TensorflowModel.java`：修复第 43 行 `floatResult[j].length` 越界 Bug（改为 `floatResult[i].length`），并用 try-with-resources 关闭模型文件流。
- `RecognitionService.java`：移除重复调用两次 `correctImage()` DLL 的问题、删除 JDK 11+ 已移除的无效导入 `com.sun.org.apache.bcel.internal.classfile.Code`、自动创建预览图输出目录。
- `ImageUtils.java`：修复颜色空间转换后新建的 `BufferedImage` 被丢弃未生效的 Bug。
- `RecognitionController.java`：补全空文件与无后缀校验，并在 `finally` 中清理临时文件。
