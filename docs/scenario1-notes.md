# 场景 1 实测记录：在对话里用 Claude 修 yi 的真实 RAW

日期：2026-12-12。Lumora main `d1bd206`，macOS（Apple Silicon），Python 3.13。
大脑：对话里的 Claude（以 Claude Code 方式直接读 `instructions.md` / `message.md` / `image_0.jpg`，写 JSON 计划，`lumora ai submit --by claude-chat`）。
对应 issue：#29（场景 1），#30（评估）的一部分。

## 样张

从 `benchmarks/quality/manifest.json` 里选了 6 张，覆盖风光、城市、星空、流星；5 张有 yi 的 Lightroom 成片作参考。

| id | 相机 | 场景 | 参考 |
| --- | --- | --- | --- |
| lake-lone-tree (B0002005) | X2D | 白天湖中树、倒影 | LR jpg + xmp（有裁切） |
| mountain-alpenglow (IMG_6735) | R8 400mm | 黄昏雷尼尔、粉色天空、雾霾 | LR jpg + xmp |
| crepuscular-rays (IMG_6489) | R8 300mm | 逆光云层、光芒 | LR jpg + xmp |
| city-sunset-clouds (B0001995) | X2D | 城市、积云、日落 | LR jpg + xmp |
| mountain-milky-way (B0000310) | X2D ISO 6400 | 银河 + 雪山 + 湖 | 无 |
| perseids-milky-way (DSC07816) | A1 II ISO 6400 | 银河 + 流星 + 树影 | LR AI 降噪 jpg + xmp（有大幅裁切） |

原片不复制、不移动：用硬链接放进临时工作目录跑，`.lumora/` 历史也写在那里。

## 过程

每张：`prepare`（无 prompt，基础调色）→ 看预览写计划 → `submit` → 用 prompt 再改 1–2 轮
（例如“天空蓝得有点过了，收一点；近处水面再通透一些”、“晚霞的粉色再出来一些”、
“前景发紫了，天空再黑一点”、“银河太暗了，要更明显”）。共十几次 submit，没有一次被校验拒绝。

与参考成片的差（`benchmarks/quality/metrics.compare`，1024 px，自动对齐裁切；ΔE76 均值越小越接近）：

| 样张 | 自动曝光预览 | 第 1 轮 | 最后一轮 |
| --- | --- | --- | --- |
| B0002005 | 13.6 | 6.4 | 7.1（按 prompt 收了天空，偏离参考是预期的） |
| IMG_6735 | 10.7 | 6.9 | 7.2（按 prompt 加粉，比 yi 的更粉） |
| IMG_6489 | 15.5 | 10.5 | 9.4 |
| B0001995 | 13.7 | 13.5 | 6.9 |
| DSC07816 | 21.9 | 15.4 | 13.0 |

风光类一两轮就能接近 yi 的成片；星空类明显差一截（见下）。

## 发现的问题

按影响排序。标 **[本 PR]** 的已在 `feat/scenario1-findings` 里改了，其余建议开 issue。

1. **绝对值语义 + 隐藏的自动曝光 = 陷阱。** 新照片的 `tone.exposure_ev / shadows / highlights` 已经被自动曝光填好（例如 +2.0 EV），而计划里的 `adjustments` 是绝对值。我想“暗 0.4 档”时写了 `exposure_ev: -0.4`，实际是把 +1.72 换成 -0.4，暗了两档多。6 张里我犯了 3 次（IMG_6735、B0001995、DSC07816），而且只有看结果才发现。
   **[本 PR]** 计划新增 `deltas`（相对量，加到当前值上再夹到范围内），说明里写清楚自动曝光在哪里、什么时候用 deltas；同一字段两边都给时绝对值优先并给警告。
2. **`submit --out` 太慢。** 1 亿像素 3FR 全尺寸渲染 46–60 秒；`ai render --max-side 1024` 只要 2–5 秒，判断效果完全够用。**[本 PR]** `submit` 和 MCP `submit_edit` 加 `max_side`。（另：`submit` 用 `--out`，`render` 用位置参数，不一致。）
3. **`submit` 输出整份 EditParams（约 200 行），多数是默认值**，对 AI 的上下文是浪费。**[本 PR]** 只输出非默认值。
4. **当前局部调整的描述丢信息。** 只写 `"parametric: linear"`，没有序号、没有几何位置，AI 要用 `remove_local` 只能猜序号。**[本 PR]** 加 `index` 和每个形状的坐标。
5. **不能裁切/拉直/镜头校正。** `geometry` 和 `lens` 不在 AI 白名单里。yi 的 6 张参考里 2 张有明显裁切（湖中树、英仙座），裁切是成片的一大部分。建议开放 `geometry.crop / rotate_deg`（并在 scene 里让 AI 报告歪斜角）。
6. **请求里没有相机原始白平衡（K 值）。** `white_balance.temperature_k` 是绝对开尔文，但 AI 不知道起点；只能用 `color.temperature_shift`。星空通常要把色温压低很多（yi 的英仙座用的是 3700K），现在只能靠相对量摸。建议 Capture 里加 as-shot 色温/色调。
7. **基础渲染偏灰。** 所有预览 p1 亮度在 0.04–0.15，黑位很浮；yi 的 LR 修改量都很小（对比 +0~18），因为 Adobe Standard 本身就有对比。结果是每张计划都要先花力气加对比、压黑位。建议基础 profile 默认带一条温和的 S 曲线，或在任务说明里明说“预览是平的”。
8. **“sky / foreground” 只是地平线渐变。** 湖中树的树冠高出地平线，压天空时树冠也一起变暗；星空里提亮前景会把 ISO 6400 的紫色暗部噪声一起提出来，只能靠全局 shadow 色彩分级抵消，又把天空染绿。需要真正的天空/地面分割（已在计划中），在那之前建议让 `luminance` 蒙版能和渐变相交的写法出现在说明的例子里。
9. **星空工具不够。** 降噪和 LR AI 降噪差距明显；去光污染/气辉只能靠全局色温 + 局部 tint 渐变。这正是 `milky_way_plan` 任务和天空背景提取要解决的。
10. **评估指标在暗图上会骗人。** DSC07816 第一轮我把银河整个压没了（亮度太低），ΔE 反而只有 4.7（因为大部分像素是黑的）。#30 的评估需要按亮度或天空区域加权，或者加一个结构指标（星点/银河的局部对比）。
11. **历史写在照片旁边。** `.lumora/` 默认建在照片所在文件夹；在别人的图库里跑时不想动那个目录，只能硬链接到别处。建议支持 `LUMORA_HOME` 或 `--state-dir`。

## 任务说明（instructions）的观察

- 整体清楚，一次就能写出通过校验的计划；参数表、蒙版例子够用。
- 缺的：绝对/相对（已补）；预览是“平的中性渲染”这一点要更显眼；星空的常见做法（压黑位但别压掉银河、去绿要配合 tint）可以作为 genre 提示写进去。
- `--genre milky_way` 只是把一句提示放进 message，对计划没有实质帮助。

## 速度

| 步骤 | 1 亿像素 3FR | 2400 万像素 CR3 |
| --- | --- | --- |
| prepare（半尺寸解码 + 预览） | 1–4 s | 1–2 s |
| submit 全尺寸渲染 jpg | 46–62 s | 未测 |
| render --max-side 1024 | 4–5 s | ~1.7 s |
