# Lumora

[English](README.md) | **简体中文**

Mac 本地运行的 AI 风光后期软件：星空、风光、延时摄影。先由 AI 完成分组、选片、多图合成和基准调色，再由你用一句话继续调整。

> 状态：项目框架（阶段 0）。模块接口已定，部分算法是可运行的基础实现，带 `TODO(phase-N)` 的地方待开发。完整调研与产品设计见 [docs/research.md](docs/research.md)。

## 能做什么（目标）

| 模块 | 内容 | 代码位置 |
| --- | --- | --- |
| 导入与分组 | 按时间/曝光自动识别包围、景深、星空叠加、全景、延时、单张 | `lumora/ingest` |
| 选片 | 清晰度、曝光、星点质量打分，写回 XMP 星级 | `lumora/cull` |
| 多图合成 | 包围曝光 HDR、景深合成、星空 + 地景分离叠加、全景、星轨 | `lumora/multi` |
| 单图 | 参数化调色、AI 基准调色、光污染去除、降噪、胶片模拟 | `lumora/single` |
| 蒙版 | 天空、地景、主体、人物、深度、亮度范围 | `lumora/masks` |
| 延时摄影 | 对齐防抖、去闪烁、圣杯日转夜、AI 关键帧调色、视频导出 | `lumora/timelapse` |
| Agent | 所有能力都是工具，经 MCP 提供给内置助手和外部 agent | `lumora/agent` |
| 外部引擎 | Siril、darktable、enfuse、focus-stack、ffmpeg（独立进程调用） | `lumora/engines` |

核心原则：**AI 改参数，不直接改像素**。调色、局部调整、胶片风格都表示为 `EditParams`，可复现、可撤销、可插值（延时关键帧就是靠这个）。

## 快速开始（Apple Silicon Mac）

```bash
brew install uv ffmpeg exiftool          # 可选：siril, darktable, hugin
git clone <this repo> && cd lumora
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,raw]"           # 需要星空/AI 再加 astro,ml,psd,agent
pytest                                   # 合成数据单测，不需要照片
lumora doctor                            # 查看 MPS/MLX 与外部工具是否可用
lumora cull ~/Pictures/某晚 --write-xmp
lumora hdr a.ARW b.ARW c.ARW --out hdr.tif
```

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
  accel/      MPS / MLX 设备选择
docs/         调研、架构、路线图、许可证清单
tests/        合成数据单测
```

## 许可证

本项目暂未选定许可证（是否开源取决于商业化决定，见路线图）。第三方组件许可证及**禁止商用的模型**见 [docs/licenses.md](docs/licenses.md)。
