# Lumora

[English](README.md) | **简体中文**

**一个为 AI 直接使用而设计的摄影后期工具集。** AI（对话里的 Claude、Claude Code、本地模型，或者以后调用云端模型的 app）读懂照片内容，决定怎么修，再驱动 Lumora 的工具去修。Lumora 负责四件事：准备 AI 需要看的材料、提供表达决定的精确“词汇”、校验和记录编辑历史，以及确定性、可复现的风光、银河、流星雨、星空叠加、延时摄影工具。支持 macOS、Windows、Linux。

> 状态：早期开发。AI 任务接口、多轮编辑会话、参数化编辑器（含语义蒙版、修复和局部细节）、HDR / 景深 / 全景 / 星空叠加 / 星轨 / 流星工具和延时可用；选片还比较基础。文档（英文）：[架构](docs/architecture.md)、[AI 核心](docs/ai-core.md)、[工具](docs/tools.md)、[许可证](docs/licenses.md)。计划都在 GitHub issue 里：选片流程 #50、风光 #123、拍鸟 #122、GPU 覆盖 #144。

## AI 怎样用 Lumora 修一张照片

```
1. 准备   lumora ai prepare photo.ARW --prompt "更冷一点，北欧冬天"
          → 请求文件夹：预览图、统计信息、当前参数、任务说明、答案的 JSON schema
2. 决定   AI 看预览图：“蓝调时刻的雪山山脊，轻微偏绿，天空过曝”
          → 回答（JSON）：编辑计划（场景、参数修改、局部蒙版、理由，可分阶段），
            或 2–4 个方向，或一个澄清问题；附一句说明和下一步建议
3. 提交   lumora ai submit <请求> answer.json --out photo.jpg
          → 校验（白名单、安全范围、蒙版、锁定字段）；每个阶段或方向都成为这张照片
            编辑树里的一个状态，带预览图
4. 迭代   人随时看任意状态并插话：在当前状态或旧状态（分支）上说新的 prompt、
          挑一个方向、手动拉滑杆（之后 AI 不能改）、撤销/重做、对比、打分
```

- **AI 是大脑，Lumora 是手。** 每个判断都是一个 *AI 任务*，有说明、答案 schema 和规则兜底：现在有调色、流星/飞机判定，接下来是叠加选帧、银河处理方案、选片、合成参数、延时关键帧。
- **谁都可以当大脑。** 同一个请求文件夹和 schema，既可以给对话里的 Claude、Claude Code 或任何通过 MCP（`lumora mcp`）、命令行接入的 agent 使用，也可以通过内置 provider 无人值守批处理（`lumora ai auto`：Claude API，以及 GPT、Gemini、Ollama、LM Studio 等 OpenAI 兼容接口）。完全没有 AI 时，回退到规则默认做法。
- **人始终在回路里。** 每次编辑是一棵状态树（`lumora ai log`）：中间状态看得见，可以从任何状态继续，AI 尊重人的手动修改和锁定，什么都不会被删除。见 [docs/ai-core.md](docs/ai-core.md)。
- **AI 改参数，不改像素。** 决定都落在 `EditParams` 里，可以查看、手动微调、撤销、导出 LUT，也能在延时关键帧之间插值。
- **默认保护隐私。** AI 只看到缩小的预览图（≤1024px，不带元数据）、统计数字和参数，看不到原片和 GPS。在配置文件里设 `[privacy] faces = "blur"` 或 `"local-only"`，还可以不让它看到人脸。
- **只做工具。** 图形界面 app（拖入照片、调用云端模型）以后放在单独的 repo，以本工具集为引擎。

```bash
lumora ai tasks                      # Lumora 可以交给 AI 的决定
lumora ai spec edit                  # 任务说明 + 答案 schema
lumora ai prepare photo.ARW          # 基础调色请求（加 --prompt "..." 则修改当前编辑）
lumora ai submit <请求> answer.json --by claude --out photo.jpg
lumora ai log photo.ARW              # 编辑树：每个状态、谁做的、HEAD 在哪
lumora ai checkout photo.ARW n2      # 从旧状态继续（还有 undo、redo）
lumora ai prepare photo.ARW --finish crafted   # 重度精修、重塑光影；默认 natural，保留原味
lumora ai prepare photo.ARW --prompt "给三个方向" --kind variants; lumora ai select photo.ARW n7
lumora ai tweak photo.ARW tone.exposure_ev+=0.3   # 手动修改，之后的 AI 轮次不能改
lumora ai compare photo.ARW n5       # 前后对比图（还有 preview、strength、rate、lock）
lumora ai auto photo.ARW --provider claude   # 用内置 provider 无人值守，规则兜底
lumora ai sync a.ARW b.ARW c.ARW --only tone,color   # 同步设置（构图、镜头、局部蒙版各张保留）
lumora tool run edit_batch '{"files": ["a.ARW", "b.ARW"]}'  # 多张照片：每个场景 AI 只定一次方案，同场景的其他照片跟随
lumora ai looks a.ARW b.ARW --look violet_gold --strength 0.4 --strength 0.7   # 几种色调和力度放在一张带标注的对比图上，多张照片互相统一
lumora ai export *.ARW --out-dir out --format jpg --max-side 3000   # 批量导出；也可 ai auto *.ARW --out-dir out
lumora ai export *.ARW --out-dir out --recipe web --recipe print   # 一次导出多个版本：2048 像素锐化 JPEG + 16 位 Adobe RGB TIFF
lumora ai layers photo.ARW photo.psd --region sky   # 带蒙版和分组的 16 位 PSD，给 Photoshop 用
lumora ai config --init              # 一次性选好内置模型（模型链、选项、allow_remote）
lumora --state-dir ~/lumora-state ai prepare photo.ARW   # 会话和笔记不写在照片文件夹里（或设 LUMORA_HOME）
lumora ai taste photos/ --add "天空不要发紫"   # 口味笔记，这个文件夹里每轮 AI 都能看到
lumora ai taste raw/ --learn-from finished/          # 从你修好的成片里学习和相机直出的差别
lumora ai taste raw/ --scene "IMG_1=snow peak, blue hour"   # 给场景起名，不同场景分开学
lumora tool list                     # 全部工具，按分类列出，附 AI 决策点
lumora tool run render_image @args.json   # 用 JSON 参数调用任意工具
lumora mcp                           # 同一批工具提供给 Claude Desktop / Claude Code
```

### 在 Claude Code 或 Claude Desktop 里使用

```bash
uv sync --extra agent --extra raw            # 在克隆的 repo 里（按需加 masks、lens、heif、ml）
claude mcp add lumora -- /完整路径/.venv/bin/lumora mcp
```

Claude Desktop 在配置里加 `{"mcpServers": {"lumora": {"command": "/完整路径/lumora",
"args": ["mcp"]}}}`。之后直接用自然语言说（“修一下 IMG_1234.ARW，偏冷一点，天空干净”），agent 会调
`prepare_edit`、看预览、再用 `submit_edit` 提交。为了省 token，每个任务的说明每次对话只发一次
（`get_task_spec`），每张图只发一次（`images: auto`），见
[docs/ai-core.md](docs/ai-core.md#5-token-budget-70)。

### AI 任务

| 任务 | AI 决定什么 | 状态 |
| --- | --- | --- |
| `grading` | 场景、问题、全局与局部调整、按 prompt 风格化 | 已实现 |
| `meteor_review` | 流星、飞机、卫星还是噪点，是否属于该流星雨（偏离辐射点的角度来自可选的 ASTAP / astrometry.net 底片解算，或划痕延长线的交点） | 已实现 |
| `hdr`、`focus` | 合成方式、参考帧、去鬼影、剔除哪些帧、是否对齐 | 已实现 |
| `sky_join` | 堆栈好的天空放在单独拍的地景后面的位置、亮度，地平线和裁切 | 已实现 |
| `night_sets` | 一晚的每个文件是做什么用的：天空、地景（按对焦位置）、暗场、平场 | 已实现 |
| `astro_stack`、`star_trails`、`meteor_composite` | 剔除哪些帧、天地分离和地平线、刚性或广角天空配准、星轨补间隔与渐隐、合成哪些流星 | 已实现 |
| `framing` | 拉直角度（参考测得的地平线/竖线）、透视校正、裁切框和比例；你手动设过的值锁住不改 | 已实现 |
| `blemishes` | 脸上哪些斑点要修：先把每一处放大给 AI 看，挑中的才修；痣默认保留 | 已完成 |
| `film_grain` | 胶片扫描里哪些区域足够平滑，可以用来量颗粒 | 已实现 |
| `review` | 导出前最后检查：成片是否比相机直出更好，有没有光晕、色阶断层、噪点、发灰，并给出修正 | 已实现 |
| `caption` | 标题、说明和关键词，你确认后才写进导出文件 | 已实现 |
| `emission_nebulae` | 可选的 Hα 星云增强强度（0 = 不做）；只增强照片自己的红色信号，巡天图只指出位置 | 已实现 |
| `milky_way` | 只在天空去光污染（地平线光罩和梯度，地景不动）、星点缩小（所有星，或只缩小暗星）、下一步调色的 prompt | 已实现 |
| `background` | 叠加图、全景、合成图的背景提取：能跟住角落光罩的平滑曲面、除掉暗角、银河核心不参与取样；只改天空 | 已实现 |
| `timelapse` | 关键帧与分段意图、昼夜亮度过渡、去闪烁、稳定 | 已实现 |
| `panorama` | 投影方式、剔除哪些帧、波形校正、融合方式、曝光补偿、裁切 | 已实现 |
| `grouping_review`、`cull_group`、`cull_picks` | 判断不确定的分组是什么、连拍里留哪几张及理由、整组照片里最好的 N 张；你自己的选择会锁定 | 已实现 |

## 模块

| 模块 | 内容 | 代码位置 |
| --- | --- | --- |
| **AI 接口** | AI 任务与规则兜底、外部 AI 的准备/提交流程、编辑计划与校验、每张图的编辑历史、可选的内置 provider | `lumora/ai` |
| Agent / MCP | 所有能力都是工具，经 MCP 和命令行提供 | `lumora/agent` |
| 单图 | 参数化调色（白平衡、影调、曲线、HSL、色彩分级、清晰度/纹理/去朦胧、锐化、降噪、蒙版内局部细节、鸟眼/鸟身蒙版（保护羽毛颜色、去轻微拖影）、修复与传感器灰尘去除、清除沙地和雪地上的痕迹、星点层控制、自动镜头配置文件（`lens` extra）、去紫边/绿边、拉直、建筑透视校正、裁剪、暗角、颗粒、胶片风格（反转片、负片、黑白）、按真实底片实测的胶片颗粒、LUT）；把一组照片连成 35 毫米胶卷条，片边字样按 28 种胶卷还原（`lumora filmstrip`） | `lumora/single` |
| 蒙版 | 线性/径向渐变、亮度与颜色范围、画笔、相加/相减/相交；蒙版文件可指导夜景焦点堆栈（按哪里对齐、在哪里匹配曝光、哪块整块取自一帧）；AI 指着照片里的任何东西（湖、山脊、某栋房子）就能得到干净的蒙版；自动找出天空和主体；装 `masks` 扩展后用 ONNX 模型估计深度；没下载模型时用规则给出天空、前景和深度 | `lumora/masks` |
| 导入与分组 | 自动识别包围、景深、星空叠加、全景、延时、单张 | `lumora/ingest` |
| 选片 | 关键位置（人脸、鸟眼和鸟身）的清晰度、曝光、是否睁眼、星点与云；每组由 AI 或规则挑选；可撤销、可锁定、精选、写回 XMP 星级、直接给出合成和调色任务 | `lumora/cull` |
| 多图合成 | 包围曝光 HDR、景深合成、星空 + 地景分离叠加、广角与多机位星空对齐、全景、星轨（拱门洞口里的天空也能识别）、同机位多帧融合（天空和地面取自不同帧、连拍合成长曝光、保留某一帧的光线并借用整组连拍的细节降噪）、跟踪天空与单独地景合成、暗场与平场校准；`run_pipeline` 一次跑完一组照片的全部技术步骤，也可以直接处理一整晚混在一起的 RAW（`night_landscape`） | `lumora/multi` |
| 延时摄影 | 对齐防抖、不受过路灯光影响的去闪烁、用像素核对曝光变化的圣杯日转夜、自动白平衡平滑过渡、防止高光过曝的修正上限、前后亮度检查、AI 关键帧调色、视频导出 | `lumora/timelapse` |
| 延长星轨 | 用同一批真实星点，把只拍到几度的星轨画到指定角度（例如 110 度），另存为第二张图；文件名、返回结果和元数据都注明“延长”；星点不足以支持时会拒绝并说明原因 | `lumora/multi/trail_extend.py` |
| 外部引擎 | Siril、darktable、enfuse、focus-stack、ffmpeg（独立进程调用） | `lumora/engines` |

## 平台

装有 CUDA 版 PyTorch 时，分块渲染、批量导出和延时摄影的亮度测量会自动使用 CUDA。批量导出和延时处理每批只初始化一次设备。稳像平移在自动模式下由 OpenCV 处理，因为传输耗时超过了平移计算。可用 `lumora ai export --device cpu` 或 `edit_export_many`、`render_timelapse` 的 `device` 参数覆盖默认选择。显式指定 `cuda` 时，稳像平移也在 CUDA 上执行。用 `python -m benchmarks.speed --timelapse --stack-frames 6 --device auto` 测吞吐量，换成 `--device cpu` 可作对照。基准使用合成帧，不计磁盘读写和视频编码。

一套代码，在 macOS、Windows、Linux 上行为一致。默认路径是纯 Python + NumPy/OpenCV（CPU），AI 模型通过 PyTorch / ONNX Runtime 运行在可用的加速器上（CUDA、Apple MPS、DirectML 或 CPU）。各平台专属加速（Apple Silicon 的 MLX / Core ML、NVIDIA 的 TensorRT 等）以后作为可选后端加入，且结果必须与 CPU 路径一致。

GPU 加速：装了 `ml` 扩展（对应显卡的 PyTorch：NVIDIA 用 CUDA，AMD 用 ROCm，Apple Silicon 用 MPS）时，可加速的步骤（目前是星空叠加，其他工具见 #144）默认在 GPU 上跑，结果与 CPU 路径在测试容差内一致。设 `LUMORA_DEVICE=cpu` 走精确的 CPU 路径，设 `cuda` / `mps` 则强制要求 GPU；`lumora doctor` 会显示默认设备；没装 PyTorch 时显示 `"torch": null`（这时不会去找 GPU）。2400 万像素 16 帧的天地分离叠加，RTX 3080 Ti 比 12 核 CPU 快约 3.6 倍，单看 sigma 裁剪快约 12 倍。流星检测默认使用 CUDA 计算中位数（24 MP x 16 帧用时 14.1 秒，CPU 用时 17.0 秒），无 CUDA 时使用 CPU。

ONNX 遮罩建议在独立环境中只安装一种运行时。CPU 或 macOS CoreML 用 `pip install -e ".[masks]"`，Windows/Linux NVIDIA 显卡配好 CUDA 和 cuDNN 后用 `.[masks-cuda]`，Windows DirectML 用 `.[masks-dml]`。这些包共用同一个 Python 模块，GPU 扩展请勿与 `masks`、`ml` 或 `all` 混装。`lumora doctor` 会列出运行时支持的后端，GPU 加载失败时会提示并回退到 CPU。缓存深度模型后可运行 `python -m benchmarks.speed --ops onnx_depth --device auto` 查看实际后端和耗时。

## 快速开始

```bash
# 按系统安装 uv 和 ffmpeg（macOS 用 brew，Windows 用 winget/scoop，Linux 用 apt/dnf）
git clone <this repo> && cd lumora
uv sync --frozen --extra dev --extra raw --extra agent   # 按需再加 astro、lens、ml、psd、heif（HEIC）、claude、openai
uv run pytest                            # 单测 + 端到端旅程，全部用合成数据，不需要照片
source .venv/bin/activate                # 或者在命令前加 `uv run`
lumora doctor                            # 查看加速器与外部工具是否可用
lumora cull ~/Pictures/某晚 --write-xmp       # 合并进 LR 已有的侧车文件，不覆盖你已打的星级
lumora cull ~/Pictures/某次旅行 --picks 20 --plan   # 选出最好的 20 张，并输出调色和合成任务（JSON）
lumora hdr a.ARW b.ARW c.ARW --out hdr.tif
lumora filmstrip a.jpg b.jpg c.jpg d.jpg --film "Velvia 50" --out strip.jpg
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

处理顺序：镜头校正、去色边、白平衡、曝光、RAW 基础影调、降噪、去朦胧/清晰度/纹理、影调、曲线、色彩、HSL、色彩分级、局部调整、胶片/LUT、锐化、拉直/透视/裁剪、暗角，最后是颗粒。纯 NumPy + OpenCV 实现，各系统结果一致。

色彩：RAW 解码不截断，进入线性 Rec.2020 工作空间（按文件默认裁切，记录拍摄白平衡），并默认套用类似相机配置文件的基础影调曲线（`base.profile`，默认 `auto`）：中间灰保持不变，只柔化高光，不统一提亮。亮度由 `--auto` 或 `auto_tone` 工具按每张图的直方图单独决定曝光、高光和阴影。导出时转成 sRGB（或用 `--color-space` 选 Display P3、Adobe RGB、Rec. 2020）并做色域映射，饱和度很高的天空也不会变色。导出的 JPEG/TIFF 带 ICC 配置文件和原片的 EXIF（相机、镜头、曝光、拍摄时间和 GPS），也可带上你设置的作者、版权和确认过的说明（`lumora ai caption`）。`--strip-gps` 去掉位置；关键词提到鸟巢、濒危物种，或照片位于配置里的私密区域时会自动去掉。`--sharpen screen|glossy|matte`、`--upscale 2|4` 和 `--hdr`（在 HDR 屏幕上高光更亮的 JPEG）只影响导出文件，不改变编辑。TIFF 用 deflate 压缩。输入按 EXIF 方向转正；JPEG/TIFF/PNG 自带色彩配置文件（Adobe RGB、Display P3、ProPhoto、灰度）时按它转换，不再一律当 sRGB。HEIC/HEIF/HIF（手机、佳能 HIF）装上 `heif` 扩展即可读取：保留 10 位精度、配置文件或色彩信息、EXIF 和旋转（HDR 的 PQ/HLG 暂不支持）。发给 AI 的预览不带任何元数据。大图分块渲染和导出：2400 万像素照片的常规调色峰值内存不到 1 GB，1 亿像素文件也只需要自身大小的几倍。

## 开发规范

确定性算法（调色、对齐、叠加、HDR 等）先写测试再实现，并加金标图回归测试，三平台容差比对；AI 与审美部分用指标 + 前后对比图人工评审。详见 [CONTRIBUTING.md](CONTRIBUTING.md)（英文）。速度基准（逐操作耗时与内存、PR 回归告警）、画质基准（精选真实 RAW 样本，对比 Lightroom/darktable）和流星检测基准（在手工确认的序列上测召回率）见 [benchmarks/README.md](benchmarks/README.md)（英文）。

## 目录

```
src/lumora/
  core/       Frame、EditParams、色彩、RAW/EXIF/ICC/TIFF/HEIF 读写、状态目录
  ingest/     拍摄分组
  cull/       测量、选片记录与 XMP
  multi/      对齐、HDR、景深、星空叠加、全景、星轨
  ai/         AI 任务、外部 AI 准备/提交、编辑计划、编辑会话、检查、可选 provider
  single/     渲染器、规则自动调色、梯度去除、降噪、胶片
  masks/      蒙版接口与模型
  filmdata/   胶片素材库：每款胶片的各个版本、检查、挑选
  timelapse/  去闪烁、圣杯、关键帧、ffmpeg 导出
  agent/      工具注册表、MCP 服务
  engines/    外部 CLI 封装
  accel/      加速器选择（CPU / CUDA / MPS / DirectML）
docs/         架构、AI 核心、工具说明、许可证清单
film-data/    怎么量自己的胶片、加进素材库（CC0）
tests/        合成输入、性质测试、金标图回归（tests/golden）
benchmarks/   速度基准、真实 RAW 画质基准、流星检测基准（照片只留在本地）
```

## 许可证

Lumora 采用 [Apache License 2.0](LICENSE) 许可证（另见 [NOTICE](NOTICE)）。贡献的代码按同一许可证提交（Apache-2.0 第 5 条）。未来版本可能更换许可证；已按 Apache-2.0 发布的版本仍可继续按该许可证使用。第三方组件许可证及**禁止商用的模型**见 [docs/licenses.md](docs/licenses.md)。
