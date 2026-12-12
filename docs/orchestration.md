# 编排：谁来做决定

2026-12-12 yi 定下的范围：**Lumora 这个 repo 只做工具本身，并且设计成让 AI 能直接使用这些工具去修图。** 图形界面 app（拖入照片、自动调用云端模型，可能用 Swift 写）以后放在单独的 repo，把 Lumora 当引擎用。

## 1. 使用场景

| 场景 | 谁是大脑 | 怎么接入 | 现在 |
| --- | --- | --- | --- |
| 1. 在 Claude 对话里修图：“这些照片帮我用 Lumora 修一下” | 对话里的 Claude | 命令行 `lumora ai prepare/submit`（Claude 读预览图、写计划） | **优先** |
| 1b. Claude Code / Claude Desktop / 其他 agent | 外部 agent | MCP（`lumora mcp`：`prepare_edit`、`submit_edit` 等工具，预览图以图片形式返回）或命令行 | 已支持 |
| 2. 以后的 app：拖入照片，自动调用云端模型 | app 调用的云端模型 | app 调 Lumora 引擎准备请求，把说明和预览发给模型，再把答案提交回来 | 单独 repo |
| 批处理、离线 | 内置 provider 或规则 | `lumora ai auto`（Claude API、OpenAI 兼容接口、Ollama 等），都不可用时规则兜底 | 已支持 |

所有场景走同一条路：**Lumora 之外的某个大脑看图做决定，Lumora 准备材料、校验、记录、执行。**

## 2. 三层

```
大脑（不在本 repo 里规定）   对话里的 Claude / Claude Code / 以后的 app + 云端模型 / 内置 provider / 规则
          │   读：instructions.md + message.md + image_*.jpg + schema.json
          │   写：符合 schema 的 JSON 答案
          ▼
AI 接口层（lumora/ai）       AITask 契约：说明、输入、答案 schema、校验、规则兜底
                             external.prepare / submit：请求文件夹，任何 AI 都能回答
                             edit.py：编辑计划 → apply_plan（白名单、夹紧、蒙版）→ EditParams
                             每张图的编辑会话 .lumora/sessions/<文件名>/：状态树、谁决定的、计划、理由，可撤销/分支
          │
工具层                       渲染器、蒙版、合成、叠加、延时、导出；工具注册表 → CLI 和 MCP
```

## 3. 规则

- 不管决定来自哪里（对话里的 AI、外部 agent、app、内置 provider、规则），都经过同一个任务的 `parse/check` 和 `apply_plan`，写进同一份历史，并记录决策者。
- AI 只看到缩小的预览、统计、参数和 EXIF 摘要；不拿原片、GPS、文件路径控制权、LUT 文件路径、镜头/几何控制权。
- 请求和当前编辑状态绑定：编辑在准备之后又变了，提交会被拒绝，需要重新准备，防止覆盖别人的修改。
- 内置 provider（Claude、OpenAI 兼容）是可选组件，只用于无人值守/批处理，也给以后的 app 当参考实现；本 repo 不做界面、不做完整的内置对话编排。

## 4. 代码

| 模块 | 内容 |
| --- | --- |
| `lumora/ai/task.py` | `AITask`、`run_task`、任务注册表 |
| `lumora/ai/external.py` | 请求文件夹：`prepare`、`load`、`submit`、`describe`（任意任务） |
| `lumora/ai/session.py` | 编辑会话：状态树、HEAD、阶段/变体节点、手动修改与锁定、强度、评价、预览与对比（docs/ai-contract.md） |
| `lumora/ai/answer.py` | `edit` 任务与答案信封 `lumora.answer/2`（plan / variants / clarify） |
| `lumora/ai/edit.py` | 单次调用封装：`prepare_edit`、`submit_edit`、`edit_with_providers`、`undo_edit`、`render_current`；v1 历史格式（只用于迁移） |
| `lumora/ai/providers/` | 可选内置 provider：Claude、OpenAI 兼容、规则 |
| `lumora/cli.py` | `lumora ai tasks / spec / prepare / submit / auto / log / history / checkout / select / undo / redo / tweak / lock / unlock / strength / rate / preview / compare / render` |
| `lumora/agent/tools.py` | MCP 工具：`prepare_edit`、`submit_edit`、`auto_edit`、`edit_log`、`edit_history`、`edit_checkout`、`edit_select`、`undo_edit`、`edit_redo`、`edit_tweak`、`edit_lock`、`edit_strength`、`edit_rate`、`edit_compare`、`review_meteors`… |
