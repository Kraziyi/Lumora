# Lumora

[English](README.md) | **简体中文**

跨平台（macOS、Windows、Linux）、本地优先的 AI 风光后期软件：星空、风光、延时摄影。先由 AI 完成分组、选片、多图合成和基准调色，再由你用一句话继续调整。

> 状态：项目框架（阶段 0）。模块接口已定，部分算法是可运行的基础实现，带 `TODO(phase-N)` 的地方待开发。完整调研与产品设计见 [docs/research.md](docs/research.md)。

## 能做什么（目标）

| 模块 | 内容 | 代码位置 |
| --- | --- | --- |
| 导入与分组 | 按时间/曝光自动识别包围、景深、星空叠加、全景、延时、单张 | `lumora/ingest` |
| 选片 | 清晰度、曝光、星点质量打分，写回 XMP 星级 | `lumora/cull` |
| 多图合成 | 包围曝光 HDR、景深合成、星空 + 地景分离叠加、全景、星轨 | `lumora/multi` |
| 单图 | 参数化调色（白平衡、影调、曲线、HSL、色彩分级、清晰度/纹理/去朦胧、锐化、降噪、镜头校正、裁剪拉直、暗角、颗粒、胶片风格、LUT）、AI 基准调色、光污染去除 | `lumora/single` |
| 蒙版 | 线性/径向渐变、亮度与颜色范围、画笔、相加/相减/相交；AI 天空、地景、主体、人物、深度（规划中） | `lumora/masks` |
| 延时摄影 | 对齐防抖、去闪烁、圣杯日转夜、AI 关键帧调色、视频导出 | `lumora/timelapse` |
| Agent | 所有能力都是工具，经 MCP 提供给内置助手和外部 agent | `lumora/agent` |
| 外部引擎 | Siril、darktable、enfuse、focus-stack、ffmpeg（独立进程调用） | `lumora/engines` |

核心原则：**AI 改参数，不直接改像素**。调色、局部调整、胶片风格都表示为 `EditParams`，可复现、可撤销、可插值（延时关键帧就是靠这个）。

## 平台

一套代码，在 macOS、Windows、Linux 上行为一致。默认路径是纯 Python + NumPy/OpenCV（CPU），AI 模型通过 PyTorch / ONNX Runtime 运行在可用的加速器上（CUDA、Apple MPS、DirectML 或 CPU）。各平台专属加速（Apple Silicon 的 MLX / Core ML、NVIDIA 的 TensorRT 等）以后作为可选后端加入，且结果必须与 CPU 路径一致。

## 快速开始

```bash
# 按系统安装 uv 和 ffmpeg（macOS 用 brew，Windows 用 winget/scoop，Linux 用 apt/dnf）
git clone <this repo> && cd lumora
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,raw]"           # 需要星空/AI 再加 astro,ml,psd,agent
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

确定性算法（调色、对齐、叠加、HDR 等）先写测试再实现，并加金标图回归测试，三平台容差比对；AI 与审美部分用指标 + 前后对比图人工评审。详见 [CONTRIBUTING.md](CONTRIBUTING.md)（英文）。速度基准（逐操作耗时与内存、PR 回归告警）和画质基准（精选真实 RAW 样本，对比 Lightroom/darktable）见 [benchmarks/README.md](benchmarks/README.md)（英文）。

## 目录

```
src/lumora/
  core/       Frame、EditParams、项目与编辑历史、RAW/EXIF/TIFF/PSD 读写
  ingest/     拍摄分组
  cull/       打分与 XMP
  multi/      对齐、HDR、景深、星空叠加、全景、星轨
  single/     渲染器、AI 基准调色、梯度去除、降噪、胶片
  masks/      蒙版接口与模型
  timelapse/  去闪烁、圣杯、关键帧、ffmpeg 导出
  agent/      工具注册表、prompt、MCP 服务
  engines/    外部 CLI 封装
  accel/      加速器选择（CPU / CUDA / MPS / DirectML）
docs/         调研、架构、路线图、许可证清单
tests/        合成输入、性质测试、金标图回归（tests/golden）
benchmarks/   速度基准、真实 RAW 画质基准（照片只留在本地）
```

## 许可证

本项目暂未选定许可证（是否开源取决于商业化决定，见路线图）。第三方组件许可证及**禁止商用的模型**见 [docs/licenses.md](docs/licenses.md)。
