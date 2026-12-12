# 架构

2026-12-12 重新设计：Lumora 是背靠 AI 的摄影后期工具（见 [ai-core.md](ai-core.md)）。所有需要判断的环节（调色、银河、流星、叠加、选片、合成、延时）都通过同一个 AI 任务接口交给模型；确定性工具负责测量和执行，规则默认值只做兜底。

```
界面与出口   本地 Web UI → 跨平台桌面壳（Tauri 或 PySide6）；对话框 + 前后对比 + 参数面板
             输出 XMP / 16-bit TIFF / 分层 PSD / LUT / 视频
     │
编排层       模式 A 内置：工作流 + 对话 agent，调用配置的模型（见 orchestration.md）
             模式 B 外接：Claude Code 等经 MCP/CLI 驱动同一批工具，并可回答 AI 任务
     │
AI 核心      ai/task.py：AITask（说明 + 输入 + 输出 schema + 校验 + 规则兜底）+ run_task
（大脑）     任务：grading（→ EditPlan → EditParams；auto / prompt / 自检）、meteor_review、
             以后 stack_plan、milky_way_plan、cull_judgement、merge_plan、timelapse_plan…
             provider：Claude、OpenAI 兼容（GPT、Gemini、Ollama、LM Studio、vLLM）、
             自训练模型（#14）、规则兜底
     │
判断层       分组 ingest/、选片 cull/（技术分 + 以后的模型审美判断）、AI 蒙版 masks/
     │
执行层       single/ 参数化渲染器（EditParams，确定性、可复现）；multi/、timelapse/
（手）
     │
开源基座     rawpy, OpenCV, astropy, photutils, astroalign, BiRefNet, SAM 2, psd-tools
             外部进程: Siril, darktable-cli, enfuse, focus-stack, ffmpeg
             加速: CPU 为基准；PyTorch (CUDA/MPS)、ONNX Runtime (CUDA/CoreML/DirectML)
```

## 数据约定
- `Frame.data`：线性 float32 RGB（Rec.2020 工作空间），`H x W x 3`，HDR 允许 >1。
- `EditParams`（core/params.py）：调色的唯一出口。默认值全是恒等变换；模型和规则只改字段值。可 `lerp`。
- `EditPlan`（ai/plan.py）：模型的输出。场景分析 + 要改的字段 + 局部调整 + 理由 + 置信度，版本号 `lumora.edit_plan/1`。
- `Project`（core/project.py）：组 + 每组编辑历史（来源：ai-base / prompt / user / preset），可撤销；以后同时保存每步的 EditPlan。

## Agent 协议
- 每个能力在 `agent/tools.py` 注册为 `Tool`；`grade_image` 是调色入口（auto 或带 prompt）。
- 同一注册表经 `lumora mcp` 暴露，外部 agent（Claude Desktop、Claude Code 等）也能调用；将来可与 Photoshop 本地 MCP 协同。
- 模型只拿到缩小的预览、统计、参数、EXIF 摘要和偏好笔记，不上传原片。

## 跨平台原则
- 一套代码，macOS / Windows / Linux 行为一致；CPU 路径是正确性基准。
- 加速器只是可选后端，结果必须在测试容差内与 CPU 一致。
- 本地模型通过 OpenAI 兼容接口接入（Ollama、LM Studio、vLLM 三平台都有），云端模型通过各自 SDK。
