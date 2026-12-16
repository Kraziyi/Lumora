# 第三方许可证清单

数据截至 2026-12-13。工程判断，不是法律意见；发布前请律师确认。

Lumora 本身采用 Apache-2.0（见仓库根目录 LICENSE 与 NOTICE）。下表是它用到的第三方组件。GPL 代码不能并入 Apache-2.0 项目（GPL-2.0 与 Apache-2.0 不兼容），所以 GPL 引擎继续只作独立进程调用。

| 组件 | 用途 | 许可证 | 商用闭源产品 |
| --- | --- | --- | --- |
| numpy, OpenCV, tifffile, pydantic, typer | 基础 | BSD / Apache / MIT | 可以 |
| OpenCV SIFT（主包内，全景特征点） | 全景 | Apache-2.0（专利 2020 年已过期） | 可以 |
| rawpy / LibRaw | RAW 解码 | MIT / LGPL-2.1 或 CDDL | 可以（动态链接） |
| astropy, photutils, ccdproc | 天文 | BSD-3 | 可以 |
| astroalign | 星点配准 | MIT | 可以 |
| ASTAP（可选，外部程序） | 底片解算（`detect_meteors` 的 `plate_solve`） | MPL-2.0 | 可以；只作独立进程调用，由用户自行安装（另需星表数据库） |
| astrometry.net `solve-field`（可选，外部程序） | 底片解算 | BSD-3-Clause（少数文件 GPL-2+/GPL-3+） | 可以；只作独立进程调用，由用户自行安装（另需索引文件） |
| IMO 流星雨日历（2023 版工作表） | 流星雨极大、活动期、辐射点及漂移（`lumora.multi.radiant`，只用数值） | 事实数据，注明出处 | 可以 |
| sep | 源提取 | LGPL-3 + BSD | 可以（动态链接） |
| psd-tools | PSD | MIT | 可以 |
| Finkbeiner (2003) 全天 Hα 图（NASA LAMBDA `lambda_halpha_fwhm06_0512.fits`，可选） | `enhance_emission_nebulae` 的引导（只作“哪里有 Hα”的权重，不写进像素） | 公开科研数据（NASA LAMBDA 免费提供，要求引用 Finkbeiner 2003, ApJS 146, 407） | 可以；不随仓库分发，由用户下载 |
| pillow-heif / libheif / libde265 / x265（可选 `heif`） | 读 HEIC/HEIF/HIF | BSD-3 / LGPL-3 / LGPL-3 / GPL-2（x265 仅编码，Lumora 只解码） | 可以（动态链接；分发二进制时注意 x265 编码器是 GPL，需要时可换不带编码器的构建） |
| anthropic（Python SDK，可选） | Claude 调色 provider | MIT | 可以（模型调用受 Anthropic 服务条款约束） |
| openai（Python SDK，可选） | OpenAI / OpenAI 兼容调色 provider（GPT、Gemini 兼容端点、Ollama、LM Studio、vLLM） | Apache-2.0 | 可以（所接模型各自的许可证/条款另算，本地开源视觉模型需逐个核对） |
| PyTorch（可选 `ml`） | GPU 加速（CUDA / MPS / ROCm）、模型推理 | BSD-3（CUDA 运行库随 NVIDIA 许可，用户自行安装） | 可以 |
| BiRefNet | 抠图 | MIT | 可以 |
| SAM 2 | 分割 | Apache-2.0 | 可以 |
| SAM 3 | 文本提示分割 | Meta SAM License | 可以，附出口管制条款 |
| Depth Anything V2 Small | 深度（`lumora[masks]`，ONNX 权重 onnx-community/depth-anything-v2-small，首次使用时下载到 `~/.cache/lumora`） | Apache-2.0 | 可以 |
| ONNX Runtime（可选 `masks`） | 蒙版/深度模型推理 | MIT | 可以 |
| ADE20K 语义分割模型（天空/水/植被/山体） | 语义蒙版 | 视模型而定 | 暂不内置默认权重：接入前核对模型卡并在此登记；用户可用 `LUMORA_SEG_MODEL` 指向自己的 ONNX 文件。注意 SegFormer 官方权重是 NVIDIA 许可（非商用），**不可以** |
| Depth Anything V2 Base/Large | 深度 | CC BY-NC 4.0 | **不可以** |
| MetDetPy | 流星 | MPL-2.0 | 可以，改动文件需开源 |
| MediaPipe | 人脸/人物 | Apache-2.0 | 可以 |
| SpeciesNet (cameratrapai) | 物种 | Apache-2.0 | 可以 |
| focus-stack | 景深合成 | MIT | 可以 |
| Siril, darktable, RawTherapee, GraXpert 代码 | 外部引擎 | GPL-3.0 | 仅作独立进程调用，由用户自行安装 |
| enfuse / Hugin | 外部引擎 | GPL-2.0 | 同上 |
| ffmpeg | 视频 | LGPL 或 GPL（取决于编译选项） | 用 LGPL 构建 |
| GraXpert AI 模型 | 梯度/降噪 | CC BY-NC-SA 4.0 | **不可以** |
| pyiqa (IQA-PyTorch) | 画质评分 | PolyForm Noncommercial | **不可以** |
| InsightFace 预训练模型 | 人脸 | 非商用 | **不可以** |
| Ultralytics YOLO | 检测 | AGPL-3.0 | **需企业授权** |
| StarNet v2 | 去星 | 闭源二进制 | **需作者授权** |
