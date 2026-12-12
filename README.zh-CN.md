# Lumora

[English](README.md) | **简体中文**

背靠 AI 的新一代摄影后期工具：风光、银河、流星雨、星空叠加、延时摄影，支持 macOS、Windows、Linux。**凡是需要判断的地方都交给模型：** 看懂场景并决定怎么调色，分辨流星、飞机和卫星，挑选叠加用的帧，给延时关键帧调色，并按你的一句话 prompt 做风格化修改。Lumora 校验模型的每个决定，再用确定性、可复现的工具执行；没有模型可用时，自动回退到规则默认做法。

**AI 原生，两种用法。** Lumora 内置 AI 编排（用你的 API key 或本地模型），同时所有能力都通过 MCP 和命令行开放给外部 AI agent（Claude Code、Claude Desktop、你自己的 agent）。两种方式共用同一套工具、同一套 AI 任务契约、同一套校验和编辑历史。详见 [docs/orchestration.md](docs/orchestration.md)。

> 状态：早期开发。模型驱动的调色核心（`lumora/ai`）、参数化编辑器和基础蒙版可用；分组、选片、多图合成、延时有基础实现。核心设计见 [docs/ai-core.md](docs/ai-core.md)。

## 工作方式

```
照片 ──► 预览图 + 统计信息 + 当前参数 + 你的 prompt
             │
             ▼
       调色模型（任意：Claude、GPT、Gemini、Ollama 上的本地 Qwen-VL、你自己训练的模型）
             │  “湖面上的银河，地平线有暖色光污染，地景欠曝 3 档
             │   → 白平衡偏冷、提亮地景、星点保持白色”
             ▼
       编辑计划（JSON）：场景分析 + 参数修改 + 局部蒙版 + 理由
             │
             ▼
       校验：白名单字段、夹紧到安全范围、蒙版落地，失败则修复或回退
             │
             ▼
       确定性渲染（EditParams）：可复现、可撤销、可插值
```

- **两种模式。** `auto`：模型分析场景，给出基础调色。`prompt`：“更冷一点，像北欧冬天”“压暗天空，雪保持白”“做成反转片的感觉”，在当前编辑上逐轮修改。可选自检：模型看一眼自己的结果再纠偏。
- **任意模型。** provider 可插拔（`lumora/ai/providers`）。内置 Claude（Anthropic SDK）和任意 OpenAI 兼容接口（OpenAI、Gemini 兼容端点、Ollama、LM Studio、vLLM）。自己训练的模型实现同一个接口即可，第三方 provider 可通过 entry point 注册。
- **永远可用。** 没配置模型，或所有模型都失败（没密钥、离线、输出无效）时，回退到规则化的默认调色。
- **AI 改参数，不改像素。** 每个决定都落在 `EditParams` 里，可以查看、手动微调、撤销、导出 LUT，也能在延时关键帧之间插值。
- **默认保护隐私。** 只发送缩小的预览图（≤1024px，不带元数据）和统计数字，而且只发给你配置的模型。用本地模型则完全不出本机。

```bash
export ANTHROPIC_API_KEY=...            # 或：ant auth login
lumora grade photo.ARW --provider claude --out photo.jpg
lumora grade photo.ARW --provider claude --prompt "更冷一点，北欧冬天" --prompt "对比再强一点"
lumora grade photo.ARW --provider "openai-compat:qwen2.5vl@http://localhost:11434/v1" --local-only
LUMORA_GRADER="claude,openai:gpt-5" lumora grade photo.ARW   # 回退链，最后是规则调色
```

```python
from lumora.ai import Grader, GradingSession
session = GradingSession(frame.data, Grader("claude"), meta=frame.exif)
session.auto()                      # 场景分析 + 基础调色
session.ask("天空更暗、更有氛围")    # 在此基础上风格化
session.params                      # 交给渲染器的 EditParams
```

### 所有模块共用一个 AI 接口

调色只是众多 AI 任务之一。每个模块都通过同一个接口（`lumora.ai.task`：`AITask` + `run_task`）向模型要决定，共用 provider、校验、隐私规则和规则兜底：

| 任务 | 模型决定什么 | 状态 |
| --- | --- | --- |
| `grading` | 场景、问题、全局与局部调整、按 prompt 风格化 | 已实现 |
| `meteor_review` | 流星、飞机、卫星还是噪点，是否属于该流星雨 | 已实现 |
| `stack_plan`、`milky_way_plan`、`meteor_composite_plan` | 剔除哪些帧、天地分离方式、去光污染与星点缩小强度、合成哪些流星 | 计划 |
| `cull_judgement`、`grouping_review`、`merge_plan` | 审美与连拍择优、模糊分组裁决、HDR/景深/全景参数 | 计划 |
| `timelapse_plan`、`qa_review` | 关键帧与分段意图、成片自检 | 计划 |

## 模块

| 模块 | 内容 | 代码位置 |
| --- | --- | --- |
| **AI 核心** | 通用 AI 任务 + 规则兜底；调色（场景分析、编辑计划、prompt 风格化、自检）；流星判定；provider 注册 | `lumora/ai` |
| Agent | 所有能力都是工具，经 MCP 提供给内置助手和外部 agent | `lumora/agent` |
| 单图 | 参数化调色（白平衡、影调、曲线、HSL、色彩分级、清晰度/纹理/去朦胧、锐化、降噪、镜头校正、裁剪拉直、暗角、颗粒、胶片风格、LUT）、规则默认调色 | `lumora/single` |
| 蒙版 | 线性/径向渐变、亮度与颜色范围、画笔、相加/相减/相交；AI 天空、地景、主体、人物、深度（规划中） | `lumora/masks` |
| 导入与分组 | 自动识别包围、景深、星空叠加、全景、延时、单张 | `lumora/ingest` |
| 选片 | 技术打分、星点质量、AI 审美判断（规划中）、写回 XMP 星级 | `lumora/cull` |
| 多图合成 | 包围曝光 HDR、景深合成、星空 + 地景分离叠加、全景、星轨 | `lumora/multi` |
| 延时摄影 | 对齐防抖、去闪烁、圣杯日转夜、AI 关键帧调色、视频导出 | `lumora/timelapse` |
| 外部引擎 | Siril、darktable、enfuse、focus-stack、ffmpeg（独立进程调用） | `lumora/engines` |

## 平台

一套代码，在 macOS、Windows、Linux 上行为一致。默认路径是纯 Python + NumPy/OpenCV（CPU），AI 模型通过 PyTorch / ONNX Runtime 运行在可用的加速器上（CUDA、Apple MPS、DirectML 或 CPU）。各平台专属加速（Apple Silicon 的 MLX / Core ML、NVIDIA 的 TensorRT 等）以后作为可选后端加入，且结果必须与 CPU 路径一致。

## 快速开始

```bash
# 按系统安装 uv 和 ffmpeg（macOS 用 brew，Windows 用 winget/scoop，Linux 用 apt/dnf）
git clone <this repo> && cd lumora
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,raw,claude,openai]"   # 按需再加 astro,ml,psd,agent
pytest                                   # 合成数据单测，不需要照片
lumora doctor                            # 查看加速器与外部工具是否可用
lumora cull ~/Pictures/某晚 --write-xmp
lumora hdr a.ARW b.ARW c.ARW --out hdr.tif
```

## 调色

每次编辑都是一份 JSON 格式的 `EditParams`（`lumora params-schema` 输出完整结构）。所有默认值都是"不改变"，所以预设只需写要改的项：

```json
{
  "white_balance": {"temperature_k": 4300},
  "tone": {"exposure_ev": 0.4, "highlights": -0.6, "shadows": 0.4},
  "curve": {"master": [[0.25, 0.2], [0.75, 0.8]]},
  "presence": {"clarity": 0.3, "dehaze": 0.2},
  "hsl": {"blue": {"saturation": -0.2, "luminance": -0.3}},
  "detail": {"sharpen_amount": 0.5, "noise_luminance": 0.3, "noise_color": 0.4},
  "local": [{"mask": {"components": [{"shape": {"type": "linear", "y0": 0, "y1": 0.5}}]},
             "tone": {"exposure_ev": -0.7}}]
}
```

```bash
lumora edit photo.ARW look.json --out photo.tif        # 16 位 TIFF（或 .jpg 预览）
lumora edit photo.ARW look.json --out photo.jpg --auto # 每张图自动定曝光、高光、阴影
lumora bake-lut look.json --out look.cube              # 把色彩部分导出为 3D LUT，给其他软件用
```

处理顺序：镜头校正、白平衡、曝光、RAW 基础影调、降噪、去朦胧/清晰度/纹理、影调、曲线、色彩、HSL、色彩分级、局部调整、胶片/LUT、锐化、裁剪拉直、暗角与颗粒。纯 NumPy + OpenCV 实现，各系统结果一致。

色彩：RAW 解码不截断，进入线性 Rec.2020 工作空间（按文件默认裁切，记录拍摄白平衡），并默认套用类似相机配置文件的基础影调曲线（`base.profile`，默认 `auto`）：中间灰保持不变，只柔化高光，不统一提亮。亮度由 `--auto` 或 `auto_tone` 工具按每张图的直方图单独决定曝光、高光和阴影。导出时转成 sRGB 并做色域映射，饱和度很高的天空也不会变色。

## 开发规范

确定性算法（调色、对齐、叠加、HDR 等）先写测试再实现，并加金标图回归测试，三平台容差比对；AI 与审美部分用指标 + 前后对比图人工评审。详见 [CONTRIBUTING.md](CONTRIBUTING.md)（英文）。

## 目录

```
src/lumora/
  core/       Frame、EditParams、项目与编辑历史、RAW/EXIF/TIFF/PSD 读写
  ingest/     拍摄分组
  cull/       打分与 XMP
  multi/      对齐、HDR、景深、星空叠加、全景、星轨
  ai/         模型驱动调色：编辑计划、provider（Claude、OpenAI 兼容、规则）、会话
  single/     渲染器、规则自动调色、梯度去除、降噪、胶片
  masks/      蒙版接口与模型
  timelapse/  去闪烁、圣杯、关键帧、ffmpeg 导出
  agent/      工具注册表、prompt、MCP 服务
  engines/    外部 CLI 封装
  accel/      加速器选择（CPU / CUDA / MPS / DirectML）
docs/         调研、架构、路线图、许可证清单
tests/        合成输入、性质测试、金标图回归（tests/golden）
```

## 许可证

本项目暂未选定许可证（是否开源取决于商业化决定，见路线图）。第三方组件许可证及**禁止商用的模型**见 [docs/licenses.md](docs/licenses.md)。
