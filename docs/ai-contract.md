# AI 任务契约层 v2：人在回路中的多轮编辑

状态：已实现第 1–4、6 步，第 5 步提供了接口（2026-12-12，yi 已确认第 11 节的三点建议）。代码：`lumora/ai/session.py`（状态树）、`lumora/ai/answer.py`（`edit` 任务和答案信封）、`lumora/ai/plan.py`（`stages`、锁定）。它取代 `ai-core.md` 里关于单轮 prepare/submit 的部分，向下兼容 `lumora.edit_plan/1`：裸计划照样接受，旧的 `.lumora/edits/*.json` 历史第一次打开时自动迁移成一条链。

## 0. 要解决的问题

现在的流程是“AI 准备 → AI 决定 → 提交 → 出图”，历史是一条直线。yi 要的是**人能看到每一步的中间状态，随时插话**：

- 看到 AI 每一步改了什么、改完是什么样，而不是只看最终结果；
- 在任何一个中间状态上说一句新的话（“天空别那么紫”“回到第二版，换个暖一点的方向”）；
- 自己动手微调一个滑块，AI 下一轮要知道并尊重；
- 让 AI 给几个方向挑一个；
- 能撤销、能回到任何一版、能对比任意两版；
- 不管是对话里的 Claude、Claude Code、以后的 app，还是批处理，都是同一套东西。

## 1. 核心概念

```
Session（一张图或一组图的一次编辑）
 └─ 状态树：每个 Node = 一个完整可渲染的状态
      root（中性基线：EditParams() + 每图自动曝光）
       ├─ n1  AI：基础调色              ← 每个节点都有预览图
       │   ├─ n2  AI：“天空更暗”
       │   │   └─ n3  人：曝光 +0.3（手动）
       │   │       └─ n4  AI：“去掉紫色”      ← HEAD（当前看到的）
       │   └─ n5  AI：“回到 n1，换暖色方向”  ← 分支
       └─ v1 v2 v3  AI 给的三个方向（兄弟节点，等人挑）
```

| 概念 | 含义 |
| --- | --- |
| **Session** | 一张照片（或一个合成组）的一次编辑会话。存放在 `<照片目录>/.lumora/sessions/<文件名>/`。 |
| **Node（状态）** | 不可变的快照：完整 `EditParams`（或合成参数）、父节点、谁做的（AI 名 / user / rule）、怎么来的（prompt、计划、理由）、预览图、时间。 |
| **HEAD** | 当前所在节点。人看到的、下一句 prompt 作用的就是它。撤销 = HEAD 移到父节点；回到某版 = HEAD 移到那个节点；历史从不删除。 |
| **Turn（一轮）** | 人的一句话 + AI 的一次回答，产生一个或多个新节点。 |
| **Lock（锁定）** | 人说“别动白平衡”或手动调过的字段，AI 后续不能改；改了会被校验拒绝并要求修正。 |

现有的 `EditHistory`（线性列表）迁移成只有一条链的树，旧文件自动读入。

## 2. 中间状态从哪来

三种粒度，都会变成可看的节点或预览：

1. **每一轮都是一个节点**（默认）：AI 的一次回答 = 一个新节点 + 预览图 + 和父节点的前后对比图。
2. **分阶段计划**：AI 的计划可以拆成有序的阶段，每个阶段单独生成一个中间预览，人可以在任意阶段喊停或在那里插话：
   ```json
   "stages": [
     {"name": "曝光与影调", "adjustments": {"tone": {...}}},
     {"name": "白平衡与色彩", "adjustments": {"white_balance": {...}, "hsl": {...}}},
     {"name": "局部：天空与地景", "local": [...]},
     {"name": "风格", "adjustments": {"grading": {...}, "film": {...}}}
   ]
   ```
   每个阶段是一个子节点（链式），最后一个阶段就是这轮的结果。没有 `stages` 时，整个计划是一个阶段（兼容 v1）。
3. **强度滑杆**：对某个节点的计划用 0–1 的强度重新应用（确定性，不调用 AI），生成一个兄弟节点。

多图工具（HDR、景深、叠加、流星合成、延时）同理：每个执行步骤产出一个节点，节点记录合成参数和一张预览；后续调色在它的结果上继续生成子节点。

## 3. 人怎么插话

| 人的动作 | 结果 | 需要 AI 吗 |
| --- | --- | --- |
| 在 HEAD 上说一句话 | 新一轮：AI 看 HEAD 的预览 + 路径上的对话 → 新节点 | 是 |
| 在某个旧节点上说一句话 | 先 checkout 那个节点，再新一轮 → 新分支 | 是 |
| “给我三个方向” | AI 回答 `variants`，生成 2–4 个兄弟节点 + 拼图对比 | 是 |
| 挑一个方向 | HEAD 移到那个节点；没选中的保留，作为口味反馈 | 否 |
| 手动调参数（“曝光 +0.3”或界面滑块） | 新节点，作者 user；改过的字段自动锁定 | 否 |
| 锁定/解锁字段 | 记录在会话里，随每次请求发给 AI | 否 |
| 撤销 / 重做 / 回到某版 | 移动 HEAD | 否 |
| 对比两版 | 生成并排或分割对比图 | 否 |
| 调强度 | 兄弟节点 | 否 |
| 评价（好 / 不好 / 一句评论） | 记在节点上，进入口味记忆 | 否 |

## 4. AI 每轮看到什么（请求）

在 v1 的基础上增加：

- `head_preview`：HEAD 的预览（主图）；`base_preview`：基线预览（让 AI 知道原片什么样）；可选 `compare`：人点名对比的另一版。
- `path`：从根到 HEAD 的每一步摘要（谁做的、prompt、意图、手动改了哪些字段），按时间顺序。人手动改过的内容明确写出：“用户在你的计划之后把 tone.exposure_ev 从 0.2 改成 0.5”。
- `locks`：锁定字段列表。
- `feedback`：人对之前节点的评价、没选中的方向（“用户没选紫色调的方向 v2”）。
- `taste`：口味记忆摘要。
- `request_kind`：`edit`（默认）、`variants`（要 N 个方向）、`refine`（自检）。

## 5. AI 的回答（答案信封 v2）

```json
{
  "version": "lumora.answer/2",
  "kind": "plan" | "variants" | "clarify",
  "message": "给人看的一两句话：我看到什么、改了什么、下一步可以试什么",
  "plan": { ...EditPlan，可带 stages... },
  "variants": [ {"label": "冷调蓝色时刻", "plan": {...}}, ... ],
  "clarify": {"question": "要保留日落的橙色，还是整体偏冷？", "options": ["保留橙色", "整体偏冷"]},
  "suggestions": ["天空再压暗一点", "试试反转片风格"]
}
```

- `plan`：一轮一个结果（可分阶段）。
- `variants`：2–4 个方向，各自校验，生成兄弟节点。
- `clarify`：AI 觉得 prompt 有歧义时可以先问，而不是瞎猜；不产生节点，人的回答作为下一轮 prompt。
- `message` 和 `suggestions`：给人看的说明和下一步建议，界面或对话里直接显示（可点选作为下一句 prompt）。
- 旧的裸 `EditPlan` JSON 仍然接受，视为 `kind: "plan"`。

校验在 v1 基础上增加：不能改锁定字段；`variants` 数量 2–4；每个 variant 单独过 `apply_plan`。

## 6. 三种使用场景下的样子

**对话里（场景 1，现在）**

1. 你：“帮我修这张，偏冷一点。” → 我 `lumora ai prepare`，看预览，写计划（分阶段），`submit`。
2. 我把每个阶段的预览和最终对比图贴到对话里，附一句说明和 2–3 个建议。
3. 你：“第二步之后那版最好，在那上面把天空的紫色去掉。” → 我 `checkout` 到那个节点，再来一轮。
4. 你：“曝光自己加 0.3。” → `lumora ai tweak tone.exposure_ev=+0.3`，自动锁定曝光。
5. 你：“给我三个方向。” → variants + 拼图；你说“第二个” → `select`。

**Claude Code / MCP**：同样的工具（`edit_session_*`），图片直接作为 MCP 图片返回。

**以后的 app**：节点树就是界面上的历史面板；HEAD 预览是主画面；阶段节点是进度条；variants 是并排卡片；锁定是参数旁边的锁；app 调云端模型时发的就是同一个请求、收同一个答案信封。

## 7. 存储

```
<照片目录>/.lumora/sessions/<文件名>/
  session.json        节点树、HEAD、锁定、评价
  nodes/<id>/preview.jpg      ≤2048px 预览（发给 AI 时再缩到 ≤1024px）
  nodes/<id>/thumb.jpg        缩略图（历史面板）
  nodes/<id>/compare.jpg      与父节点的前后对比
  requests/<id>/...           发给 AI 的请求文件夹（同 v1）
```

预览按需生成并缓存；参数是真相，图片可随时重新渲染。原片从不修改。

设置 `LUMORA_HOME`（或 `lumora --state-dir 目录`）后，上面整个 `.lumora/` 的内容（会话、请求、口味笔记、文件夹配置）改放到 `$LUMORA_HOME/folders/<文件夹名>-<路径哈希>/`，照片文件夹里一个文件都不写，适合只读、同步盘或读卡器上的照片（`lumora.core.state`）。

## 8. 接口

Python（核心，CLI/MCP/app 都调它）：

```python
s = EditSession.open("IMG_001.ARW")
req = s.prepare(prompt="偏冷一点", kind="edit", from_node=None)  # 绑定 HEAD（或 from_node）
res = s.submit(req, answer, by="claude-chat")    # 新节点、预览、前后对比、message、suggestions
res = s.run("偏冷一点", providers=["claude"])     # 无人值守：内置 provider，规则兜底
s.checkout("n3"); s.select("n7"); s.undo(); s.redo()
s.tweak({"tone.exposure_ev": "+0.3"})             # 人手动（字符串 +/- 为相对值），自动锁定
s.lock("white_balance"); s.unlock("white_balance")
s.strength("n4", 0.6)                              # 兄弟节点
s.rate("n4", good=True, note="天空刚好")
s.preview("n4"); s.compare("n4", "n2"); s.render(out, "n4")
s.log(); s.tree_text()
s.add_node("merge", by="merge_hdr", extra=state)  # 多图工具的结果
```

旧请求（2026-12-12，yi 确认）：prepare 之后摄影师又改了（HEAD 变了），AI 的答案仍挂在 prepare 时的状态下作为分支（`branched: true` 并给出 warning），按**当前**的锁校验，HEAD 留在摄影师的状态上。一个请求只能回答一次，再次提交会被拒绝，要重新 prepare。

CLI：`lumora ai prepare/submit`（加 `--from NODE`、`--kind variants`、`--n`），新增 `log`、`checkout`、`select`、`redo`、`tweak`、`lock`、`unlock`、`strength`、`rate`、`preview`、`compare`；`history` 显示根到 HEAD 的路径，`render --node` 渲染任意状态。

MCP：沿用 `prepare_edit`（加 `from_node`、`kind`、`n_variants`）、`submit_edit`、`edit_history`、`undo_edit`，新增 `edit_log`、`edit_checkout`、`edit_select`、`edit_redo`、`edit_tweak`、`edit_lock`、`edit_strength`、`edit_rate`、`edit_compare`；结果里的预览以图片形式返回。

请求与节点绑定：提交时如果父节点已经不是请求时的那个状态（例如人在这期间手动改了），不再直接拒绝，而是把答案作为那个旧节点的子节点（一个新分支），并提示人。

## 9. 对工具层的要求（给“实现 Lumora 工具层”线程）

- 每个执行类工具接受 `preview: {max_side}`，返回 `preview_path`（sRGB JPEG）和 `state` 记录：`{tool, inputs, params, decided_by, plan, outputs}`。
- 多图工具的结果写成会话的一个节点（同一个 `session.json` 结构，`kind: "merge"`），后续调色在其上继续。
- 渲染要可增量：同一张图、同一参数的预览缓存；分阶段预览不重复解码 RAW。

## 10. 实现顺序

1. `EditSession` 节点树 + 迁移旧历史 + 预览缓存（无 AI 变化）
2. 答案信封 v2（plan/variants/clarify、message、suggestions）+ 锁定校验
3. 分阶段计划与阶段预览
4. CLI / MCP 新命令
5. 多图工具接入节点（和工具层线程配合）
6. 评价与口味记忆

## 11. 已定的点（yi，2026-12-12）

1. 分阶段由 AI 自己决定；界面默认只展示最终结果，可展开看阶段。
2. AI 可以反问（`clarify`），每轮最多一个问题，必须给 2–4 个可点选的选项。
3. 手动改过的字段自动锁定，人可以随时解锁。

## 12. 实现说明（与上文的差异）

- 节点 id 是短编号 `n0`、`n1`…，方便在对话里说“回到 n3”。根节点是“中性 + 每图自动曝光”的起点；多图工具可以用 `EditSession.add_node("merge", ...)` 写入合成节点，后续调色接在它下面。
- 撤销 = HEAD 移到父节点；重做 = HEAD 移到最新的子节点；不需要额外的重做栈。
- 每个状态的预览按 `nodes/<id>/preview_<边长>.jpg` 缓存；对比图和变体拼图在 `compare/`。
- 手动修改：Python/MCP 里 `"+0.3"`、`"-0.2"` 字符串是相对值；命令行写 `tone.exposure_ev+=0.3`（相对）或 `tone.exposure_ev=0.5`（绝对）。
- 锁定路径可以是分组（`white_balance`）、字段（`tone.exposure_ev`）或 `local`（局部调整）。规则兜底会先去掉锁定字段再应用，所以没有 AI 时也不会改锁定的内容。
- 强度：对某个阶段节点调强度，会按强度重新应用“到这个阶段为止”的计划，生成起点下的兄弟节点。
- 第 5 步（多图工具写节点）：工具层的 PR #40 已在每个执行类工具里返回 `state` 和预览；`record_tool_result(输出文件, state)` 把它记成输出文件会话里的 `merge` 节点。重新合成会开一棵新树（参数归零，因为旧的调色是给旧像素的）。
- 并发：每次修改都在锁文件下进行，并且先从磁盘重新读取会话，所以对话里的 agent、以后的界面和批处理可以同时操作同一张图，不会丢状态或撞编号。预览在释放锁之后渲染。崩溃留下的旧锁（超过 2 分钟）自动清理。
- 口味记忆（第 6 步）：给状态打分或写评语时，同时追加到照片文件夹的 `.lumora/taste.md`；这个文件夹里之后每一轮 AI 都能看到最新的笔记。`lumora ai taste 文件夹 --add "天空不要发紫"` 或 MCP `taste_notes` 手动添加。
- 无人值守的轮次（`run`）把每个 provider 的尝试（成功/失败、耗时、错误）记在节点的 `extra.attempts` 里，方便以后评估（#30）。
- 发给模型的“拍摄信息”里有相机原始白平衡（`as_shot_temperature_k` / `as_shot_tint`，JPEG/TIFF 标注为假定 5500K），绝对白平衡有起点；说明里写明基础渲染是中性偏平的、对比度和黑白场由 AI 决定，以及“天空/地景”只是地平线渐变、精确时用渐变 ∩ 亮度蒙版（场景 1 的发现，#48）。
- 用哪个模型由配置决定：用户级配置文件 + 照片文件夹的 `.lumora/config.toml` + `LUMORA_GRADER`（见 ai-core.md）；`allow_remote = false` 时预览绝不离开本机。
