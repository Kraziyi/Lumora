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
- 参数错误一行说清：缺的参数、不认识的参数（含嵌套路径，如 `params.tone.exposur`，并提示最接近的名字）、越界的值。不认识的参数一律报错，不再悄悄忽略。

## 多图工具的统一模式

每个多图能力是一对工具：

1. `prepare_<x>`：读取文件、在缩小的副本上测量，写一个请求文件夹（每帧缩略图 + 辅助图、测量值、答案 schema），返回给 AI 看。
2. `<x>`：按计划执行。计划可以来自 (a) `request` + `plan`（AI 看完请求后的回答，用任务自己的校验）、(b) 直接给 `plan`、(c) `provider`（内置模型）、(d) 都没有时任务的规则兜底。结果里写明 `decided_by` 和最终计划；计划不合法返回 `{"rejected": true, "reason": ...}`，AI 改正后重新提交。

合成结果之后照常走 `prepare_edit` / `submit_edit` 调色。

流星是两步决定：`detect_meteors` → AI 审核（`meteor_review`）→ `prepare_meteor_composite` → AI 定合成方案（`meteor_composite_plan`）→ `composite_meteors`。任何一步不回答都用规则。

`stack_astro` 分开叠天空和地景时（#66），合成沿着真实的天际线走：地平线以上一小段（`band_px`，默认长边的 1%）以及站在地上、比附近天空暗的东西（树、杆子、建筑，在天际线以上长边 15% 的范围内找，必须和地面连着）都用按拍摄原样叠的那一层，再平滑过渡到按星点配准的天空。这样风吹的树冠、被蒙版算成天空的树不会跟着星空转出暗色拖影和黑洞，边缘也没有亮边；那一段天空来自同一批帧、同一时间段，亮度和颜色一致，只是星点略有拖线。地面（蒙版以下）就是原样叠加层，逐位不变；计划给的地平线仍然优先。结果里的 `skyline`：`horizon_step_px`（相邻列天际线最大跳变）、`band_px`、`occluder_pct`（因为有遮挡物而用原样层的天空比例）、`seam_contrast_pct`（过渡区两层背景差，接近 0 表示没有接缝）。全景拼接时地景的接缝和曝光匹配还没做。

延时：`prepare_timelapse` → AI 定计划 → `plan_timelapse`（返回关键帧和 prompt）→ AI 逐个关键帧 `prepare_edit`/`submit_edit` → `render_timelapse`（读各关键帧的编辑历史并插值）。

## 现有工具

| 分类 | 工具 | 做什么 | AI 决策点（任务 / 兜底） |
| --- | --- | --- | --- |
| meta | `list_tools` | 列出所有工具、输入 schema、分类和决策点 | — |
| meta | `list_ai_tasks` | 列出可交给 AI 的决定 | — |
| meta | `get_task_spec` | 某个 AI 任务的说明和答案 schema 及其 spec_id（prepare_* 只返回 spec_id，每次对话按 id 读一次） | — |
| meta | `list_film_stocks` | 胶片模拟 id | — |
| meta | `ai_config` | 内置模型链（按顺序）、预览能否离开本机、来自哪些配置文件；不调用任何模型 | — |
| project | `list_groups` | 项目里的分组 | — |
| single | `render_image` | 把编辑参数渲染到图片上，写新文件 | — |
| single | `auto_tone` | 按直方图给出曝光、高光、阴影 | 本身就是规则兜底 |
| ai | `prepare_edit` | 准备一轮 AI 调色：说明、编辑路径（含人手动改动、锁定字段、反馈）、当前状态和起点的预览、答案 schema；`from_node` 从旧状态分支，`kind: variants` 要几个方向 | 怎么修这张图 / `edit`（答案信封 `lumora.answer/2`），兜底 `auto_tone` + 规则调色 |
| ai | `submit_edit` | 提交答案：校验（含锁定）、每个阶段/变体生成一个状态节点、返回预览和前后对比。饱和度保护（#63）：计划提高了饱和度、结果的彩色溢出 > 0.1 %（每通道）或贴着色域边缘 > 1 %，且比之前更差时，把它提高的饱和度字段按比例往回收到限内，结果里返回 `clamped`（字段、原值/保留值、原因、前后指标）并加一条警告；用户锁定的字段不动。HSL 色相偏移全局加局部叠加后每个色段合计最多 20°（单个来源更大时以它为上限，单独一处仍可到 ±30°） | 规则：上述阈值 |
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
| ai | `edit_sync` | 同步设置：把一张照片当前的调色（按区块）复制到其他照片，各自新增一个 `sync` 状态；构图、镜头、局部蒙版默认不同步，目标上锁定的字段保留 | — |
| ai | `edit_preview` | 某个状态（默认 HEAD）的预览图 | — |
| ai | `taste_notes` | 读取或添加文件夹的口味笔记；评价会自动写入，之后每轮 AI 都能看到 | 人决定 |
| export | `edit_render` | 把某个状态（默认 HEAD）渲染成全尺寸 16 位 TIFF 或 JPG/PNG | — |
| export | `edit_export_many` | 批量导出多张照片的当前编辑到一个文件夹（`<文件名>.<格式>`），单张失败不影响其他 | — |
| single | `compute_masks` | 语义蒙版（天空、水、植被、山体、前景、主体）和深度（0 近 1 远），每个一张 16 位 PNG，并标明由模型还是规则得出；没装 `[masks]` 时用规则兜底（天空、前景、深度） | — |
| single | `detect_sensor_dust` | 传感器灰尘：同一批照片里位置固定的暗斑（只看天空等平滑区域），返回 `EditParams.heal` 条目（`by: detect`）供确认后整批应用 | — |
| single | `measure_level` | 从地平线和竖线测倾斜：拉直角度（`rotate_deg` 的约定）、依据（地平线/竖线）、置信度、地平线高度；只测量 | — |
| ai | `prepare_framing` | 准备构图决定：测得的倾斜、当前几何、用户锁定的字段，画出检测线的原图 + 按测量拉直后带三分线的图 | 拉直角度、裁切（比例和框）/ `framing`，兜底：测量可信且在 10° 内就拉直，不裁切 |
| ai | `submit_framing` | 提交构图计划：校验锁定字段、裁切在画面内、比例和像素一致，作为编辑树里的一个状态记录（编辑已变化则成为分支），可渲染 | — |
| ai | `auto_framing` | 一步完成构图：直接给的计划、内置 provider 或规则 | 同上 |
| ai | `set_geometry` | 用户自己拉直/裁切，作为手动状态记录；设过的字段在会话里锁定（`geometry.rotate_deg` / `geometry.crop`），`unlock` 解锁 | — |
| multi | `prepare_hdr` | 准备 HDR 合成决定：每帧缩略图 + 运动图、曝光/过曝/死黑/运动比例 | 合成模式、参考帧、是否去鬼影、剔除哪些帧 / `hdr_merge` |
| multi | `merge_hdr` | 按计划合成包围曝光（辐射合成或曝光融合，去鬼影），写线性 TIFF 或预览 | 计划来自请求、调用方、内置 provider，或规则：有 EXIF 用辐射合成、中间曝光作参考（过曝严重就换暗一档）、有运动就去鬼影 |
| multi | `prepare_focus` | 准备焦点堆栈决定：每帧缩略图 + 焦点图（每个像素来自哪一帧）、覆盖比例、清晰度、放大率（呼吸效应）、对齐质量；可带 `areas`（见 `stack_focus`），存进请求里，执行时自动沿用；提供整块区域的帧不能被剔除 | 参考帧、剔除哪些帧、是否对齐 / `focus_stack` |
| multi | `stack_focus` | 仿射对齐（处理对焦呼吸）+ 清晰度图 + 金字塔融合，避免硬切换的接缝和光晕。夜景等天空、光线或主体不同的帧可用 `areas` 给蒙版（见下面“夜景焦点堆栈”）；在对齐区域上对不齐就拒绝（`rejected`），不输出图 | 计划来源同上；规则：去掉“全图都糊、几乎没贡献”或对齐失败的帧，放大率最大的帧作参考（不留黑边） |
| multi | `prepare_panorama` | 准备全景决定：估计相机（哪些帧连得上、整体视场角、两两匹配置信度），返回编号联系表 + 每种候选投影的快速拼接预览（绿框是自动裁切） | 投影方式、剔除哪些帧、波形校正、融合方式、曝光补偿、裁切 / `panorama_plan` |
| multi | `stitch_panorama` | 线性浮点拼接：仅旋转的相机模型（SIFT、光束法平差、波形校正）、所选投影、线性增益补偿、graph-cut 接缝、多频段或羽化融合、裁切；可降比例输出、另存覆盖蒙版 | 计划来源同上；规则：≤75°×75° 用平面（直线不弯），单排很宽用圆柱，否则球面；自动裁到没有空角的最大矩形；多频段；曝光补偿 |
| astro | `prepare_astro_stack` | 准备星空叠加决定：拉伸后的联系表（每帧编号）、参考帧 + 自动天空蒙版、每帧星数/FWHM/拉长度/背景/噪声，以及自检（#83）：`exposure_ev`（天空亮度相对序列中值的档数，曝光异常）、`ground_shift_px`（地景相对逐像素中值地景的位移，预览像素，三脚架被碰）、`ground_ev` / `glare_pct`（按曝光归一后地景整体变亮的档数、被照亮的地景像素比例，车灯、头灯）。`frame_masks` 给单帧蒙版，请求里列出哪些帧有蒙版 | 剔除哪些帧及每帧原因（`exclude_reasons`）、参考帧（不能是有蒙版的帧）、叠加方法、是否天地分离、地平线折线（蒙版不对时） / `astro_stack` |
| astro | `stack_astro` | 天空按星点配准（相位相关 + ECC，只看天空）+ sigma 裁剪叠加，地景不配准单独叠加，羽化合成；可另存天空/地景两层。帧在内存里存 float16（内存减半），分块转 float32 计算，内存不随帧数成倍增长。有 GPU 时默认在 GPU 上缩小、对齐、叠加（`device`：auto/cpu/cuda/mps，默认取 `LUMORA_DEVICE`，否则 auto），结果里返回所用 `device`。`frame_masks: [{frame, polygons: [[[x, y], ...]]（0..1）或 mask_path}]` 只在那一帧里去掉一块（比如某帧的车灯）：每种蒙版重叠方式用同一参考帧重新叠一次（不含遮住它的帧）再贴回那块区域，区域内结果和去掉那帧叠出来完全一样，区域外不变；最多 8 种重叠方式，参考帧不能有蒙版。蒙版用那一帧自己的像素坐标，天空部分有一点漂移，画大一圈 | 计划来源同上（用请求时沿用准备时的 `frame_masks`）；规则：曝光差 > 0.5 档、地景位移 > 1 像素、地景被照亮（> 0.5% 像素或整体 > 0.5 档）、星数、FWHM、拖线、背景离群的帧剔除，每帧写原因到 `plan.exclude_reasons`；最清晰的无蒙版帧作参考，≥5 帧用 sigma 裁剪，自动蒙版 |
| astro | `prepare_milky_way` | 准备银河处理决定：拉伸后的照片（检测到的天空标红）+ 将被减去的天空背景（同一拉伸）、梯度强度（背景起伏占天空亮度的 %）、地平线光罩强度 `glow_pct`（比同高度自然天空亮多少 %）、天空来源 `sky_source`（auto / all_sky / none）、星数/密度/FWHM | 去不去梯度、多项式阶数和强度、光罩去除比例 `glow_strength`、星点缩小多少 `star_reduction`、最亮的多少比例不缩小 `keep_bright_stars`、地平线折线、下一步调色的 prompt / `milky_way_plan` |
| astro | `process_milky_way` | 只改天空（#77）：天空来自计划的地平线，否则从图上自动检测（星点 + 亮度，逐列找地平线）；先去局部光罩（各向异性模型、平滑后的树线、按离树线高度的自然天空三次拟合、按光罩自身颜色减），再去整体梯度（多项式 + 鲁棒拟合），可选缩小星点：默认所有星一样；`keep_bright_stars` > 0（0..0.2，占检出星数的比例，常用 0.01）时按峰值亮度排序，最亮的原样保留，往下平滑过渡，其余按 `star_reduction` 变暗，只动每颗星自己的范围（随亮度和实测 FWHM 变化），星与星之间的天空逐位不变（#95 的一部分），并返回 `star_reduction`（FWHM、检出/保留/变暗的星数、星点范围占比）。羽化只往地景里走，按像素里天空的占比减，羽化以外的地景逐位不变；找不到天空就什么都不改并在 `warnings` 里说明。返回 `sky`（来源、天空占比、改动占比）、`foreground`（均值变化 %、色度偏移）、`warnings`；可另存背景/星点/蒙版；返回 `next`：用计划里的 prompt 调 `prepare_edit` 调色 | 计划来源同上；规则：没天空就不处理；梯度 > 10 % 就去（二阶），光罩 > 25 % 去掉 70 %，星密度 > 400/MP 缩小 0.3（所有星一样），不给 prompt |
| astro | `prepare_background` | 准备背景提取决定（#64），用于任何线性夜空图（`stack_astro`、`stitch_panorama`、`composite_meteors` 的输出）：拉伸后的图（用到的天空标红）+ 将被减去的背景曲面、残余梯度 `residual_pct`、暗角估计 `vignette_estimate_pct`、天空占比、没有数据的边（全景）占比。可给 `mask_path` 天空蒙版 | 去不去、强度、要除掉的暗角、曲面平滑度、不取样的区域（银河核心、亮星云多边形）、地平线 / `background_plan` |
| astro | `remove_background` | 只改天空：天空切成网格，每格取剔除星点后的中位数（空白边、地景、排除多边形不取样），明显高出邻格的格子（小星云、亮云）剔除后由邻格补上，轻微平滑、向角落线性外推后双三次放大成曲面，所以能跟住升进角落的光罩；暗角是单独的乘性项（cos⁴ 径向衰减，按每个半径的下包络稳健拟合，角落光罩不算暗角），先除再减。地景（羽化区以外）和空白边逐位不变。返回 `residual_gradient_pct` 前后、除掉的 `vignette_pct`、`warnings`；`save_layers` 另存 `<out>_background` 和 `<out>_mask.png` | 计划来源同 `process_milky_way`；规则：残余梯度 > 10% 才去，强度 1，不除暗角（没排除的银河带会被误当成暗角，留给模型或用户），没有天空就不动 |
| astro | `prepare_emission_nebulae` | 准备 Hα 发射星云决定（可选，默认不做）：拉伸后的照片 + 去噪后的红色超出图（只在引导范围内）、引导范围内红色超出的信噪比 `snr`、引导来源（none / file / survey）、连续谱拟合 R = aG + bB + c | 强度 0（不做）.. 8 / `emission_nebulae` |
| astro | `enhance_emission_nebulae` | 只增强照片自己的红色超出（#84）：在约 1/4 的无星代理图上用噪声白化的总最小二乘拟合连续谱（暖色星云、光污染、残留光罩都归 0），按强度加大去噪半径，乘以引导权重、天空蒙版（`mask_path` 或 `horizon`）和离地平线高度门限（`exclude_low`），加回 R，G/B 各加一点（深红色，不偏洋红/橙）。引导只决定“哪里”，巡天数据（如 Finkbeiner 2003，用户自行下载，HEALPix NESTED 银道坐标，`.npy` 或 `.fits`）经底片解算（`plate`）重投影后只作 0..1 权重，绝不写进像素。在 `process_milky_way` 之后、调色和流星合成之前用。返回强度、`snr`、各通道 `clip_pct`、增强区色相、`warnings`（强度超过 6.5 或超过信噪比时提示“涂抹感”）；可另存加上去的那一层 | 用户给的 `strength` 锁定优先；其次计划；规则：没有引导或 SNR < 3 就不做，否则 4 |
| astro | `separate_stars` | 星点分离（#65）：经典白色顶帽（不用模型）把夜空图拆成无星层和星点层，无星层 + 星点层 == 输入。用来查看或导出两层；要调星云而不动星点，在调色参数里设 `stars.separate`（`prepare_edit`/`submit_edit`）：在色彩/HSL/调色/局部调整之前分离，这些只作用于无星层，星点只跟全局影调和曲线，另有自己的 `brightness`、`saturation`、`reduction`，最后加回。返回两层路径和星点层的光量占比 | 无判断；是否分离由调色计划的 `stars.separate` 决定，规则不打开 |
| astro | `prepare_star_trails` | 准备星轨决定：编号联系表 + 整段直接 lighten 的效果（天空区域着色）、每帧天空背景/星数/划痕数、帧间星点移动 vs 单帧星弧长度（判断是否断点） | 剔除哪些帧、补间隔步数、是否平衡天空亮度、渐隐（彗星尾）、地景来源、地平线 / `star_trails_plan` |
| astro | `stack_star_trails` | 天空 lighten 叠加：按星点测出的旋转补帧间空隙、逐帧扣掉天空亮度变化、可渐隐；地景用中值/lighten/指定一帧（光绘）；每帧只读一次；可输出逐渐变长的星轨序列做延时 | 计划来源同上；规则：天空明显偏亮的帧剔除，星弧接不上就补间隔，平衡亮度，不渐隐，地景用中值 |
| astro | `detect_meteors` | 在序列里找划痕（每帧减去相邻帧中值，长而直的连通域），测长度/宽度/直线度/亮度曲线/出现帧数，写一个 `meteor_review` 请求（每个候选一张拉伸裁剪图）。默认全分辨率、分块计算，内存只保留几帧亮度；除直接阈值外还有一遍针对细线的匹配滤波，找出每像素只高出噪声几个 sigma 的暗流星。任何长度的序列都能检测（2 帧以上用相邻帧，单帧需要 `background_path`，如叠加图）；天空遮罩只在检测时放宽 `horizon_margin`（默认高度的 3%），贴着地平线的流星也保留，交给审核判断。结果的 `detection` 给出检测分辨率、每帧噪声、两遍各找到多少候选和所用 `device`。默认在 CPU 上算（在 RTX 3080 Ti 上 24 MP × 16 帧 CPU 16.9 秒，GPU 35.1 秒）；显式给 `device`（auto/cpu/cuda/mps）时整帧中值（噪声、天空亮度）在该设备上算，结果与 CPU 完全一致，`LUMORA_DEVICE` 不影响检测。可选辐射点（#79）：`plate_solve: true` 把缩小、只留天空、无元数据的叠加图（16 位 FITS）交给用户自己装的 ASTAP 或 astrometry.net `solve-field`（子进程），或用 `wcs_path` 给自己的解算结果；按流星雨目录（IMO 工作表的主要流星雨，`shower` 或按拍摄时间自动选，辐射点按日漂移）把辐射点放进画面，给每个候选算 `radiant_offset_deg`（天球上划痕与“背离辐射点方向”的夹角）和 `direction_ok`（没有越过辐射点）。解算失败就用划痕延长线的交点（至少 3 条一致），并在 `radiant.warnings` 里说明。每个候选还有 `snr`（峰值 / 该帧噪声）和 `taper`（两端比中间暗多少：卫星约 0，流星 0.3 以上）。结果里的 `radiant`：来源、流星雨、赤经赤纬、像素位置。`frame_masks`（格式同 `stack_astro`）：中心落在某帧蒙版里的划痕不进审核，也就不会被合成，结果的 `masked_out` 列出它们 | 每条划痕是什么 / `meteor_review`，兜底长度/直线度/帧数/闪烁规则（3 帧以上、不闪、两端不变暗的是卫星）；偏离辐射点 > 15° 或越过辐射点的流星标为非成员（偶发） |
| astro | `review_meteors` | 用内置模型判断候选（不经请求文件夹） | 同上 |
| astro | `prepare_meteor_composite` | 校验 AI 的审核结果（没有就用规则），在底图上画出编号的全部候选，准备合成决定；每个候选带 `snr`、`flux`、`radiant_offset_deg`、`direction_ok`。用户给的 `filters` 存进请求并告诉模型（锁定） | 合成哪些流星、混合方式、亮度、过滤条件（`filters`） / `meteor_composite_plan` |
| astro | `composite_meteors` | 把选中的流星按星点配准到底图（通常是 `stack_astro` 的结果）上，只叠流星本身（那一帧减相邻帧中值、在测得的划痕范围内的原始像素，不画线），不叠那一帧的天空和星点。每帧按天空亮度比换算到底图曝光，流星之间保持拍到的亮度比例；方案只能给一个全局亮度，单颗流星的增益 `meteor_gains` 只能由用户手动设，且不受方案亮度影响。返回每颗流星的 `meteors`：测得流量、输出流量、比例是否保持。过滤（#62）：`filters: {shower_only, radiant_tolerance_deg（默认 10）, min_length_px, min_snr, max_count（按流量留最亮的 N 颗）, exclude_labels}` 在方案选中的流星里再筛一遍；用户给的值锁定，方案改不了（结果的 `locked_filters`）；`include_ids` / `exclude_ids` 是用户强制保留 / 去掉。每颗被去掉的流星在 `dropped` 里有原因：`off_radiant`、`wrong_direction`、`too_short`、`too_faint`、`label`、`max_count`、`user_excluded`；辐射点未知时 `shower_only` 不筛并在 `warnings` 里说明。默认什么都不筛 | 规则：审核为流星且置信度 ≥ 0.5 的全部合成，lighten，亮度 1 |
| timelapse | `prepare_timelapse` | 准备延时决定：抽样联系表 + 亮度/曝光曲线图，曝光跳档数、EV 范围、机位抖动 | 关键帧和区段 prompt、保留多少昼夜亮度变化、去闪烁窗口、是否稳定 / `timelapse_plan` |
| timelapse | `plan_timelapse` | 校验并保存计划，返回关键帧文件和各自的调色 prompt（再用 `prepare_edit`/`submit_edit` 调关键帧） | — |
| timelapse | `render_timelapse` | 关键帧调色插值到每一帧 + 曝光平滑（去闪烁/圣杯）+ 稳定，输出编号帧，可选 ffmpeg 编码 | 规则：均匀 3–9 个关键帧，圣杯保留一半亮度变化，否则纯去闪烁，有抖动就稳定 |
| export | `export_look_lut` | 把颜色部分烘焙成 .cube LUT | — |

## 夜景焦点堆栈（`areas`）

相隔几分钟拍的两帧，星星会动，头灯只照亮其中一帧，人也可能只在一帧里。`prepare_focus` 和 `stack_focus` 的 `areas` 用蒙版图处理这种情况（白色 = 该区域，长宽比和照片一致，`invert: true` 取黑色部分）。每一项都可选；不给 `areas` 时结果和以前逐位相同。

| 字段 | 作用 |
| --- | --- |
| `align: {path, invert}` | 只在这里测对齐，给所有帧里都不动的部分（地面）。在区域内逐块匹配去掉了局部亮度和反差的细节，拟合平移 + 旋转 + 缩放，再用没参与拟合的另一半小块检验。少于 60 % 的小块落在 1 像素以内（长边 2048 的工作尺寸）就拒绝 |
| `exposure: {path, invert}` | 在这里测每个通道的增益，把各帧曝光配到参考帧；要选各帧光线相同的地方（没有灯光）。给了它，清晰度也改按局部亮度的比例计算，灯光亮的地方不会被当成更清晰 |
| `take: [{frame, path, invert}]` | 这块区域整块取自第 `frame` 帧（`files` 里的序号），区域内不和别的帧混合，蒙版画在那一帧上。重叠时后面的优先 |

`align` 和 `exposure` 按参考帧的像素读取，帧间只差几个像素时画在哪一帧上都可以。没有自动找人：蒙版由用户或其他工具给，例如 `process_milky_way` 的 `<out>_mask.png` 是天空蒙版，加 `invert` 就是地面。天空也会逐像素选帧，星点会重影，所以通常把天空也放进 `take`，只取一帧：

```json
{"files": ["far.tif", "near.tif"], "output_path": "out.tif",
 "areas": {"align": {"path": "sky.png", "invert": true},
           "exposure": {"path": "unlit_hill.png"},
           "take": [{"frame": 0, "path": "sky.png"}, {"frame": 1, "path": "person.png"}]}}
```

结果多出 `alignment`（每帧的 `residual_px` 检验误差中位数、`agree_pct`、`patches`、`scale`、`dx`、`dy`、`gain`）和 `warnings`（曝光区域光线其实不同；没给 `align` 而整幅对齐相关度低于 0.8）。`align: false` 跳过对齐和检验。

## 中间预览和状态记录

执行类工具（`merge_hdr`、`stack_focus`、`stitch_panorama`、`stack_astro`、`stack_star_trails`、`composite_meteors`、`process_milky_way`、`remove_background`、`render_timelapse`）都接受 `preview: {max_side, stretch}`（默认 1600 像素；夜景工具默认拉伸显示，只用于查看），在输出旁写 `<输出名>_preview.jpg`（sRGB，无元数据；延时是关键帧联系表 `preview.jpg`），结果里返回 `preview_path`、`images`（MCP 客户端直接显示）和 `state`：`{tool, inputs, params, decided_by, plan, outputs}`。这条记录同时作为 `merge` 节点写进输出文件的会话树（`record_tool_result`，结果里的 `session_node` 是节点 id），之后对输出图的调色都从这个节点往下接；人看完中间结果再给新的提示词时，AI 拿这条记录重新决定（见 docs/ai-contract.md）。延时输出的是一个文件夹，不建会话。`preview: null` 不写预览。

MCP 里每个工具多一个参数 `images`：`auto`（默认，本次对话里已发过的图不再内联，`edit_checkout`/`edit_select`/`undo_edit` 不发图）、`none`、`all`（全部重发）。没发的图在结果的 `unchanged_images` 里给路径（#72）。图也更小：`submit_edit` 只给新状态 512 像素的小图（全尺寸在 `preview_paths`）；`prepare_edit` 第一次看照片给 1024 像素，之后默认 512（`image_side` 可改），这张图和上一次 `submit_edit` 给的是同一个文件，所以不会重发；起点图用第一次看到的那张。`edit_preview` 的 `crop`（0..1 的 x, y, w, h）只看一块区域，越界直接拒绝。

## 指标和检查（#73）

执行类工具和 `submit_edit` 都返回 `metrics` 和 `checks`，AI 先看数字，`checks` 非空或最终复查时才看图。指标在不超过 512 像素的分析副本上算，结果确定：`tone`（亮度 p1/p50/p99、高光/暗部溢出 %、平均饱和度；`submit_edit` 还给相对上一个状态的 `delta`），`geometry`（地平线剩余倾斜、旋转加裁切损失的画面 %），`stars`（`stack_astro`：星数、FWHM、拉长度、相对参考帧的 FWHM 放大），`merge`（剔除帧 %），`regions` 和 `mask`（`process_milky_way`：天空/地面的 L、a*、b*、噪声，天空高光溢出；蒙版覆盖率、边缘比、置信度、不确定带占比）。阈值都在 `lumora/ai/checks.py` 的 `THRESHOLDS` 一张表里，例如高光溢出 > 1 %、星点拉长 > 1.3、对齐残差 > 1 px、地平线倾斜 > 1°、裁切损失 > 30 %、蒙版不确定 > 5 %。`alignment_residual` 用相位相关量对齐后的残差，供有对齐帧的工具使用。

## AI 模式和规则置信度（#74）

`config.toml` 的 `[ai] mode`（或环境变量 `LUMORA_AI_MODE`）：`off` 从不问模型（只走规则，不联网，`build_chain` 为空）；`auto`（默认）确定性步骤按规则执行；`review` 同 `auto`，低置信度的步骤另外返回 `review: {task, tool, reason}`，指明要调哪个 `prepare_*` 让 AI 决定这一步；`ai` 每个决策点都可以交给 AI（跟以前一样）。没给计划也没给 provider、按规则决定的执行工具返回 `confidence`（0..1）；低于 0.6 时照样用规则结果继续，并在 `warnings` 里写明哪个任务、多少置信度。目前有置信度的任务：`hdr_merge`（EXIF 曝光已知且各不相同 0.9，否则 0.4–0.5）、`astro_stack`（剔除 ≤ 25 % 且保留帧 FWHM 差 ≤ 1.3 倍 0.9，否则 0.5）。

## 计划中的工具

| 分类 | 工具 | AI 决策点 |
| --- | --- | --- |
| multi | HDR 与 enfuse 对比（#9） | — |
