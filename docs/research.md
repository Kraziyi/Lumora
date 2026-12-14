# 调研与产品设计（摘要）

完整版本（含竞品表、开源库逐项评估、架构图、路线图图示）：
https://claude.ai/artifact/P3n5HC3bEbaBeEVJAp7Cma （2026-12-11）

## 结论
- 不从零写引擎。每个环节都有活跃、可商用的开源基座；自己写判断层（分组、选片、调色参数、自检）和 Agent 层（一句话微调、项目记忆）。
- 平台：跨平台统一（macOS、Windows、Linux），以后再按平台做专属加速（2026-12-12 决定）。
- 语言：Python 引擎；本 repo 只做工具，界面 app 以后单独建 repo（2026-12-12 决定）。推理用 PyTorch / ONNX Runtime，平台专属后端（MLX、Core ML、TensorRT）后加。暂不用 Rust/C++。
- 市场空白：没有产品把星空叠加、风光多图合成、对话式微调和本地运行做到一起。Lightroom、Luminar 有 AI 调色和对话助手；Aftershoot/Imagen 证明“学你的风格”能卖钱但集中在婚礼人像；LRTimelapse 依赖手调关键帧。
- 最大风险是许可证，见 [licenses.md](licenses.md)。

## 目标用户
拍风光、银河、延时的进阶爱好者和半职业摄影师；一晚几百到上千张素材，后期在 LR/PS 手工完成。

## 待决定
1. 先做自用工具，还是直接面向付费用户
2. 买断还是订阅
3. ~~是否开源~~：2026-12-14 暂定 Apache-2.0（见 LICENSE），以后商用可能更换；GPL 组件仍只作独立进程调用
