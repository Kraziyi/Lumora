# 工具层

Lumora 的每个能力都是注册表里的一个工具（`lumora/agent/tools.py`）：输入是 JSON，输出是 JSON（路径、参数、统计、分数），不直接返回像素。三种入口用的是同一份注册表：

| 入口 | 用法 |
| --- | --- |
| Python | `from lumora.agent.tools import run_tool; run_tool("render_image", {...})` |
| 命令行（对话里的 Claude 用这个） | `lumora tool list`、`lumora tool schema NAME`、`lumora tool run NAME '{"...": ...}'` 或 `lumora tool run NAME @args.json` |
| MCP（Claude Code / Desktop / 其他 agent） | `lumora mcp` |

## 规则

- 工具本身是确定性的，不调用模型。需要判断的地方写成 **AI 决策点**：要决定什么、由哪个 AI 任务（`lumora ai tasks`）来回答、没有人决定时用什么规则兜底。`lumora tool list` 会把决策点一起列出来。
- 新能力一律注册成工具，带上 `category` 和（如果有）`decision`。`tests/test_tools.py` 检查每个工具都写进了这份文档。
- 多图合成的结果默认写成 **线性 32 位浮点 TIFF**（`write_output`，带 `lumora:linear-working-space` 标记），保留高光余量，后续调色（`prepare_edit` / `render_image`）无损读回。要给 Photoshop/Lightroom 用，传 `"linear": false` 得到 16 位 sRGB TIFF；`.jpg/.png` 是预览。
- 不覆盖原图；不读写 GPS；输入路径只读。

## 多图工具的统一模式

每个多图能力是一对工具：

1. `prepare_<x>`：读取文件、在缩小的副本上测量，写一个请求文件夹（每帧缩略图 + 辅助图、测量值、答案 schema），返回给 AI 看。
2. `<x>`：按计划执行。计划可以来自 (a) `request` + `plan`（AI 看完请求后的回答，用任务自己的校验）、(b) 直接给 `plan`、(c) `provider`（内置模型）、(d) 都没有时任务的规则兜底。结果里写明 `decided_by` 和最终计划；计划不合法返回 `{"rejected": true, "reason": ...}`，AI 改正后重新提交。

合成结果之后照常走 `prepare_edit` / `submit_edit` 调色。

流星是两步决定：`detect_meteors` → AI 审核（`meteor_review`）→ `prepare_meteor_composite` → AI 定合成方案（`meteor_composite_plan`）→ `composite_meteors`。任何一步不回答都用规则。

延时：`prepare_timelapse` → AI 定计划 → `plan_timelapse`（返回关键帧和 prompt）→ AI 逐个关键帧 `prepare_edit`/`submit_edit` → `render_timelapse`（读各关键帧的编辑历史并插值）。

## 现有工具

| 分类 | 工具 | 做什么 | AI 决策点（任务 / 兜底） |
| --- | --- | --- | --- |
| meta | `list_tools` | 列出所有工具、输入 schema、分类和决策点 | — |
| meta | `list_ai_tasks` | 列出可交给 AI 的决定 | — |
| meta | `list_film_stocks` | 胶片模拟 id | — |
| meta | `ai_config` | 内置模型链（按顺序）、预览能否离开本机、来自哪些配置文件；不调用任何模型 | — |
| project | `list_groups` | 项目里的分组 | — |
| project | `adjust_group` | 替换分组的编辑参数（第 3 阶段） | 编辑参数 / `grading`，兜底 `auto_tone` |
| single | `render_image` | 把编辑参数渲染到图片上，写新文件 | — |
| single | `auto_tone` | 按直方图给出曝光、高光、阴影 | 本身就是规则兜底 |
| ai | `prepare_edit` | 准备一轮 AI 调色：说明、编辑路径（含人手动改动、锁定字段、反馈）、当前状态和起点的预览、答案 schema；`from_node` 从旧状态分支，`kind: variants` 要几个方向 | 怎么修这张图 / `edit`（答案信封 `lumora.answer/2`），兜底 `auto_tone` + 规则调色 |
| ai | `submit_edit` | 提交答案：校验（含锁定）、每个阶段/变体生成一个状态节点、返回预览和前后对比 | — |
| ai | `auto_edit` | 用内置 provider 链调色 | 同上，由内置 provider 决定 |
| ai | `edit_history` | 从起点到 HEAD 的每个状态：谁做的、提示词、意图、改了哪些字段 | — |
| ai | `edit_log` | 整棵编辑树：所有状态、HEAD、锁定字段、待回答的问题 | — |
| ai | `undo_edit` | HEAD 回到父状态（不删除任何东西） | — |
| ai | `edit_redo` | HEAD 前进到最新的子状态 | — |
| ai | `edit_checkout` | HEAD 移到任意状态，下一句 prompt 从那里继续 | — |
| ai | `edit_select` | 从 AI 给的几个方向里选一个，没选的记为反馈 | 人决定 |
| ai | `edit_tweak` | 人手动改参数（`'+0.3'` 为相对值），生成新状态并自动锁定 | 人决定 |
| ai | `edit_lock` | 锁定/解锁字段或分组，AI 改了会被拒绝 | 人决定 |
| ai | `edit_strength` | 把某个状态的计划按 0–1 强度重新应用，生成兄弟状态 | 人决定 |
| ai | `edit_rate` | 给状态打分或写评语，后续轮次作为反馈 | 人决定 |
| ai | `edit_compare` | 两个状态并排对比图（默认 HEAD 与父状态） | — |
| ai | `edit_preview` | 某个状态（默认 HEAD）的预览图 | — |
| ai | `taste_notes` | 读取或添加文件夹的口味笔记；评价会自动写入，之后每轮 AI 都能看到 | 人决定 |
| export | `edit_render` | 把某个状态（默认 HEAD）渲染成全尺寸 16 位 TIFF 或 JPG/PNG | — |
| multi | `prepare_hdr` | 准备 HDR 合成决定：每帧缩略图 + 运动图、曝光/过曝/死黑/运动比例 | 合成模式、参考帧、是否去鬼影、剔除哪些帧 / `hdr_merge` |
| multi | `merge_hdr` | 按计划合成包围曝光（辐射合成或曝光融合，去鬼影），写线性 TIFF 或预览 | 计划来自请求、调用方、内置 provider，或规则：有 EXIF 用辐射合成、中间曝光作参考（过曝严重就换暗一档）、有运动就去鬼影 |
| multi | `prepare_focus` | 准备焦点堆栈决定：每帧缩略图 + 焦点图（每个像素来自哪一帧）、覆盖比例、清晰度、放大率（呼吸效应）、对齐质量 | 参考帧、剔除哪些帧、是否对齐 / `focus_stack` |
| multi | `stack_focus` | 仿射对齐（处理对焦呼吸）+ 清晰度图 + 金字塔融合，避免硬切换的接缝和光晕 | 计划来源同上；规则：去掉“全图都糊、几乎没贡献”或对齐失败的帧，放大率最大的帧作参考（不留黑边） |
| astro | `prepare_astro_stack` | 准备星空叠加决定：拉伸后的联系表（每帧编号）、参考帧 + 自动天空蒙版、每帧星数/FWHM/拉长度/背景/噪声 | 剔除哪些帧、参考帧、叠加方法、是否天地分离、地平线折线（蒙版不对时） / `astro_stack` |
| astro | `stack_astro` | 天空按星点配准（相位相关 + ECC，只看天空）+ sigma 裁剪叠加，地景不配准单独叠加，羽化合成；可另存天空/地景两层 | 计划来源同上；规则：星数、FWHM、拖线、背景离群的帧剔除，最清晰的帧作参考，≥5 帧用 sigma 裁剪，自动蒙版 |
| astro | `detect_meteors` | 在序列里找划痕（每帧减去相邻帧中值，长而直的连通域），测长度/宽度/直线度/亮度曲线/出现帧数，写一个 `meteor_review` 请求（每个候选一张拉伸裁剪图） | 每条划痕是什么 / `meteor_review`，兜底长度/直线度/帧数/闪烁规则 |
| astro | `review_meteors` | 用内置模型判断候选（不经请求文件夹） | 同上 |
| astro | `prepare_meteor_composite` | 校验 AI 的审核结果（没有就用规则），在底图上画出编号的全部候选，准备合成决定 | 合成哪些流星、混合方式、亮度 / `meteor_composite_plan` |
| astro | `composite_meteors` | 把选中的流星按星点配准到底图（通常是 `stack_astro` 的结果）上，只叠流星本身，不叠那一帧的天空和星点 | 规则：审核为流星且置信度 ≥ 0.5 的全部合成，lighten，亮度 1 |
| timelapse | `prepare_timelapse` | 准备延时决定：抽样联系表 + 亮度/曝光曲线图，曝光跳档数、EV 范围、机位抖动 | 关键帧和区段 prompt、保留多少昼夜亮度变化、去闪烁窗口、是否稳定 / `timelapse_plan` |
| timelapse | `plan_timelapse` | 校验并保存计划，返回关键帧文件和各自的调色 prompt（再用 `prepare_edit`/`submit_edit` 调关键帧） | — |
| timelapse | `render_timelapse` | 关键帧调色插值到每一帧 + 曝光平滑（去闪烁/圣杯）+ 稳定，输出编号帧，可选 ffmpeg 编码 | 规则：均匀 3–9 个关键帧，圣杯保留一半亮度变化，否则纯去闪烁，有抖动就稳定 |
| export | `export_look_lut` | 把颜色部分烘焙成 .cube LUT | — |

## 计划中的工具

| 分类 | 工具 | AI 决策点 |
| --- | --- | --- |
| astro | 银河处理：背景/光污染梯度去除、星点缩小、银河核心增强（#31） | `milky_way_plan`：各步强度，天空与地景的调色交给 `grading` |
| astro | 星轨 / 彗星尾（#12，`multi/startrail.py` 已有算法，未注册成工具） | 衰减长度、是否加地景 |
| multi | 全景拼接（#12，`multi/panorama.py` 已有雏形） | 投影方式、裁切 |
| multi | HDR 与 enfuse 对比（#9） | — |
