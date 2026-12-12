# 架构

```
界面与出口   Web UI（先）→ Swift App（产品化）；输出 XMP / 16-bit TIFF / 分层 PSD / 视频
     │
Agent 层     prompt → 工具调用（agent/）；MCP 服务；项目记忆 .lumora/taste.md
     │
判断层       分组 ingest/、选片 cull/、基准调色 single/grading.py、蒙版 masks/、自检
     │
处理管线     multi/、single/、timelapse/（Python，组合基座）
     │
开源基座     rawpy, OpenCV, astropy, photutils, astroalign, BiRefNet, SAM 2, psd-tools
             外部进程: Siril, darktable-cli, enfuse, focus-stack, ffmpeg
             加速: PyTorch MPS, MLX, Core ML
```

## 数据约定
- `Frame.data`：线性 float32 RGB，`H x W x 3`，HDR 允许 >1。
- `EditParams`（core/params.py）：全局色调/色彩、局部调整（按蒙版名）、胶片风格。可 `lerp`。
- `Project`（core/project.py）：组 + 每组编辑历史（来源：preset / ai-base / prompt / user），可撤销。

## Agent 协议
- 每个能力在 `agent/tools.py` 注册为 `Tool`（名称、说明、pydantic 输入模型、是否破坏性）。
- 同一注册表经 `lumora mcp` 暴露，供 Claude Desktop / Claude Code / 其他 agent 使用；将来可与 Photoshop 本地 MCP（Adobe 计划 2027 年初私测）协同。
- LLM 只拿到参数、蒙版列表、缩略图和偏好笔记，不上传原片。
