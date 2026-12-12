# 架构

```
界面与出口   本地 Web UI（浏览器）→ 跨平台桌面壳（Tauri 或 PySide6）；输出 XMP / 16-bit TIFF / 分层 PSD / 视频
     │
Agent 层     prompt → 工具调用（agent/）；MCP 服务；项目记忆 .lumora/taste.md
     │
判断层       分组 ingest/、选片 cull/、基准调色 single/grading.py、蒙版 masks/、自检
     │
处理管线     multi/、single/、timelapse/（Python，组合基座）
     │
开源基座     rawpy, OpenCV, astropy, photutils, astroalign, BiRefNet, SAM 2, psd-tools
             外部进程: Siril, darktable-cli, enfuse, focus-stack, ffmpeg
             加速: CPU 为基准；PyTorch (CUDA/MPS)、ONNX Runtime (CUDA/CoreML/DirectML)
             以后：MLX / Core ML / TensorRT 等平台专属后端
```

## 数据约定
- `Frame.data`：线性 float32 RGB，`H x W x 3`，HDR 允许 >1。
- `EditParams`（core/params.py）：全局色调/色彩、局部调整（按蒙版名）、胶片风格。可 `lerp`。
- `Project`（core/project.py）：组 + 每组编辑历史（来源：preset / ai-base / prompt / user），可撤销。

## Agent 协议
- 每个能力在 `agent/tools.py` 注册为 `Tool`（名称、说明、pydantic 输入模型、是否破坏性）。
- 同一注册表经 `lumora mcp` 暴露，供 Claude Desktop / Claude Code / 其他 agent 使用；将来可与 Photoshop 本地 MCP（Adobe 计划 2027 年初私测）协同。
- LLM 只拿到参数、蒙版列表、缩略图和偏好笔记，不上传原片。

## 跨平台原则
- 一套代码，macOS / Windows / Linux 行为一致；CPU 路径是正确性基准。
- 加速器只是可选后端，结果必须在测试容差内与 CPU 一致。
- 界面先做本地 Web UI（任何系统的浏览器可用），再用 Tauri 或 PySide6 打包成桌面应用。
- 外部引擎（Siril、darktable、enfuse、ffmpeg）三平台都有官方版本，路径探测在 `lumora/engines` 里按系统处理。
