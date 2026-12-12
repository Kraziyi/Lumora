# 架构

2026-12-12 重新设计：Lumora 是一个为 AI 直接使用而设计的摄影后期工具集（见 [ai-core.md](ai-core.md)、[orchestration.md](orchestration.md)）。所有需要判断的环节（调色、银河、流星、叠加、选片、合成、延时）都定义为 AI 任务；确定性工具负责测量和执行，规则默认值只做兜底。界面 app 以后单独建 repo。

```
大脑         对话里的 Claude、Claude Code 等 agent、以后的 app（单独 repo）+ 云端模型、
             内置 provider（批处理）、规则兜底 —— 都不属于本 repo 的核心
     │       经 CLI（lumora ai …）或 MCP（lumora mcp）
     │
AI 接口层    prepare / submit 请求文件夹（任何 AI 都能回答）、编辑历史（见 orchestration.md）
     │
AI 任务契约  ai/task.py：AITask（说明 + 输入 + 输出 schema + 校验 + 规则兜底）+ run_task
             任务：grading（→ EditPlan → EditParams；auto / prompt / 自检）、meteor_review、
             以后 stack_plan、milky_way_plan、cull_judgement、merge_plan、timelapse_plan…
             可选内置 provider：Claude、OpenAI 兼容（GPT、Gemini、Ollama、LM Studio、vLLM）、
             自训练模型（#14）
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
