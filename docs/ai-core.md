# AI 核心：模型做判断 → 结构化答案 → 确定性工具执行

2026-12-12 起这是 Lumora 的核心方向（yi 决定）：**Lumora 是一个背靠 AI 的新一代摄影后期工具。** 凡是需要“判断”的环节，单图调色、银河、流星雨、星空叠加、选片、HDR/景深/全景、延时，都通过同一个 AI 接口交给模型。模型看懂画面，给出结构化的决定；Lumora 校验后用确定性工具执行。用户随时可以用一句话 prompt 让模型做风格化、定制化修改。没有配置模型或模型不可用时，每个环节都回退到规则化的默认做法。

## 0. 一个接口，覆盖所有环节

模式统一：**确定性算法负责测量和执行，模型负责判断，规则负责兜底。**

```python
class AITask(Generic[Req, Out]):     # lumora/ai/task.py
    name: str                         # "grading", "meteor_review", ...
    output: type[Out]                 # pydantic 模型 = 答案的 JSON schema
    def system(self) -> str           # 任务说明
    def message(self, req) -> (text, images)
    def check(self, req, out)         # 额外校验，失败时让模型修复
    def fallback(self, req) -> Out    # 规则兜底，离线可用

run_task(task, req)                   # 按配置的模型链依次尝试，最后走 fallback
```

任何视觉语言模型（Claude、GPT、Gemini、本地 Qwen-VL……）只要实现一次 `complete()` 就能跑所有任务；专用模型（自训练的分类器、参数回归）声明自己支持哪些任务。

| 环节 | AI 任务 | 模型决定什么 | 规则兜底 | 状态 |
| --- | --- | --- | --- | --- |
| 单图调色 | `grading` | 场景、问题、全局参数、局部蒙版；按 prompt 风格化 | auto_tone + 轻微校色 | 已实现 |
| 多轮编辑（人在回路） | `edit` | 一轮的答案信封 `lumora.answer/2`：计划（可分阶段）、2–4 个方向或一个澄清问题，附说明和建议；遵守锁定字段 | 规则调色（去掉锁定字段） | 已实现，见 [ai-contract.md](ai-contract.md) |
| 流星雨 | `meteor_review` | 每条亮线是流星、飞机、卫星还是噪点，是否属于该流星雨 | 出现帧数、频闪、直线度、辐射点夹角 | 已实现 |
| 流星合成 | `meteor_composite_plan` | 选哪些流星、按辐射点重新定位、亮度与混合 | 保留全部判定为流星的 | 计划（#12） |
| 银河 | `milky_way_plan` | 去光污染强度、星点缩小、银河核心增强、天空/地景分别怎么调 | 固定流程 | 计划 |
| 星空叠加 | `stack_plan` | 剔除有云、飞机、抖动的帧，选参考帧，天地分离方式 | 星点质量阈值 | 计划（#10） |
| 选片 | `cull_judgement` | 审美、构图、主体、相似组里挑最好的 | 技术分 | 计划（#5） |
| 分组 | `grouping_review` | 包围、景深、全景、延时判定模糊时裁决 | EXIF 规则 | 计划（#4） |
| HDR / 景深 / 全景 | `merge_plan` | 合成方法与参数、鬼影区域、投影方式 | 默认参数 | 计划（#9、#12） |
| 延时 | `timelapse_plan` | 关键帧位置、每段调色意图、区段 prompt、去闪烁区域 | 每 N 帧一个关键帧 | 计划（#16、#11） |
| 成片自检 | `qa_review` | 光晕、色带、过度处理、偏色 | 无 | 计划 |

谁来回答这些任务（对话里的 AI、外部 agent、以后的 app、内置 provider、规则）见 [orchestration.md](orchestration.md)。多轮编辑（状态树、中间状态、人插话、锁定）见 [ai-contract.md](ai-contract.md)。下面第 1–9 节以单图调色（`grading`）为例说明完整设计，其它任务沿用同样的校验、回退和隐私规则。

## 1. 分工：大脑和手

| 层 | 做什么 | 代码 |
| --- | --- | --- |
| 大脑（可替换的模型） | 看预览图 + 统计信息 + 当前参数 + 用户 prompt，输出**编辑计划**（场景分析、要改的参数、局部蒙版、理由、置信度） | `lumora/ai/providers/` |
| 校验层（固定） | 只允许白名单字段，越界值夹紧，未知字段丢弃并记录，语义蒙版落地，失败时让模型修复一次，再失败换下一个 provider | `lumora/ai/plan.py`, `lumora/ai/grader.py` |
| 手（确定性算子） | `EditParams` + `render()`：白平衡、曝光、曲线、HSL、调色轮、清晰度/去雾、局部调整…… 结果可复现、可撤销、可插值 | `lumora/core/params.py`, `lumora/single/` |

原则不变：**AI 改参数，不改像素**。模型的每个决定都落在 `EditParams` 里，可以看、可以改、可以撤销，也能用于延时关键帧插值。

## 2. 三种模式

| 模式 | 输入 | 用途 |
| --- | --- | --- |
| `auto` | 图像（已套中性基线 + 每图自动曝光） | 导入后自动给出基础调色：判断场景（银河、蓝调、雪景、森林、日落……）和问题（偏色、暗部死黑、高光溢出），给出参数 |
| `prompt` | 当前编辑状态 + 用户一句话 + 之前几轮对话 | “更冷一点，像北欧冬天”“天空压暗，地景提亮”“做成胶片感”。在当前状态上修改，多轮可迭代 |
| `refine`（自检） | 按计划渲染后的预览 + 刚才的计划 | 模型看一眼结果，自己纠偏（例如去雾过度、肤色/雪地偏色）。`rounds=N` 控制轮数，默认 0 |

## 3. 数据流

```
原图 ─ load ─► 线性 float32
                │
                ├─ 基线：EditParams() + auto_tone（规则，每图自适应）
                │
                ▼
     GradingRequest：≤1024px sRGB JPEG 预览（按当前参数渲染）、直方图/亮度/色偏统计、
                     EXIF 摘要、当前 EditParams、可用蒙版名、用户 prompt、对话历史、偏好笔记
                │
                ▼
     Provider 链：[用户配置的模型…] → rule（兜底，永远成功）
                │  每个 provider 返回 EditPlan（JSON）
                ▼
     校验 + 夹紧 + 蒙版落地 → 新 EditParams（强度 strength 可在 0–1 之间缩放）
                │
                ▼
     render()（确定性）→ 预览 / 16-bit TIFF；EditPlan 与参数写入项目历史（可撤销）
```

## 4. 编辑计划（EditPlan，版本 `lumora.edit_plan/1`）

模型只需要写**它要改的字段**，没写的保持当前值。

```json
{
  "version": "lumora.edit_plan/1",
  "scene": {
    "genre": "milky_way",
    "subjects": ["milky way core", "mountain ridge", "lake"],
    "time_of_day": "night",
    "lighting": "moonless, light pollution low on the horizon",
    "mood": "quiet, cold",
    "issues": ["warm light-pollution cast near horizon", "foreground almost black"],
    "horizon_y": 0.62,
    "description": "Milky Way arching over a ridge reflected in a lake."
  },
  "intent": "Neutral-cool night sky, keep stars white, lift foreground gently.",
  "adjustments": {
    "white_balance": {"temperature_k": 3900, "tint": 8},
    "tone": {"highlights": -0.2, "shadows": 0.35, "blacks": -0.1},
    "presence": {"dehaze": 0.15, "clarity": 0.2},
    "hsl": {"orange": {"saturation": -0.3}}
  },
  "local": [
    {"target": "foreground", "adjustments": {"tone": {"exposure_ev": 0.6}}, "reason": "Recover the ridge."},
    {"mask": {"components": [{"shape": {"type": "linear", "y0": 0.75, "y1": 0.55}}]},
     "adjustments": {"color": {"temperature_shift": -0.2}}, "reason": "Neutralise horizon glow."}
  ],
  "remove_local": [],
  "rationale": "Light pollution warms the lower sky; the foreground is 3 stops under.",
  "confidence": 0.7
}
```

- `adjustments` 是 `EditParams` 的部分字段。模型可写：`white_balance`, `tone`, `curve`, `presence`, `color`, `hsl`, `grading`, `detail`, `effects`, `film`（只限 stock/strength/grain/halation）。镜头校正、裁切、几何和 LUT 文件路径不让模型直接改。
- `local[]` 每项二选一：`target`（语义：sky、foreground、subject、water…）或 `mask`（参数化 `MaskSpec`：渐变、径向、亮度范围、颜色范围、笔刷）。语义目标优先用已有 AI 蒙版（BiRefNet 等，#10）；没有天空/地景模型时，用模型给出的 `horizon_y` 生成渐变近似；其它语义目标没有蒙版就丢弃并记录。
- `remove_local` 按序号删除当前已有的局部调整（prompt 模式下“去掉刚才那个天空压暗”）。
- 字段说明（范围、含义）由 `EditParams` 的 pydantic 定义自动生成给模型，参数改动后提示词自动同步。

## 5. Provider 接口（模型无关）

```python
class GradingProvider(ABC):
    name: str
    remote: bool            # 会不会把预览图发到网络
    def propose(self, request: GradingRequest) -> EditPlan: ...

class VisionLanguageProvider(GradingProvider):
    # 只需实现一次“发图 + 文本 → 文本”，提示词、JSON 解析、修复重试由基类负责
    def complete(self, system: str, text: str, images: list[bytes]) -> str: ...
```

- 视觉语言模型（Claude、GPT、Gemini、Qwen-VL、本地 Ollama/LM Studio/vLLM）实现 `complete()` 即可，几十行。
- 自己训练的模型（参数回归、自适应 3D LUT，#14）直接实现 `propose()`，不走提示词。
- 注册表：`register_provider("name", factory)`，第三方包可用 entry point `lumora.grading_providers` 自动注册。
- 用字符串选模型：`claude:claude-opus-5-5`、`openai:gpt-5`、`openai-compat:qwen2.5vl@http://localhost:11434/v1`（Ollama）、`rule`。命令行 `--provider`，环境变量 `LUMORA_GRADER`（逗号分隔即回退顺序），或配置文件（用户级 + 照片文件夹的 `.lumora/config.toml`：模型链、每种 provider 的选项、`allow_remote`；`lumora ai config` 查看实际生效的链，`--init` 生成模板；密钥只放环境变量）。每个 AI 任务可以有自己的模型（#75）：`[ai.tasks.meteor_review] model = "haiku"` 把链里每个 Claude 规格换成该档（`haiku`/`sonnet`/`opus`/`fable`；别的名字则换掉每个规格的模型），或 `chain = [...]` 给整条链；分类和检查类任务一般不需要最强的模型。命令行或工具里显式给的 provider 原样使用。
- 首批内置：`claude`（Anthropic 官方 SDK）、`openai` / `openai-compat`（OpenAI SDK，覆盖 OpenAI、Gemini 的 OpenAI 兼容端点、Ollama、LM Studio、vLLM 等本地服务）、`rule`（规则兜底）、`scripted`（测试用，返回预设计划）。

## 6. 兜底与失败处理

1. 按顺序尝试配置的 provider；缺 SDK、缺密钥、网络错误、超时、输出不是 JSON 或校验失败（修复一次后）都算失败，换下一个。
2. 链尾永远是 `rule`：中性基线 + `auto_tone` 每图曝光/高光/阴影 + 轻微白平衡建议，离线可用、结果确定。
3. 结果里记录：用了哪个 provider、每次失败原因、校验警告（被夹紧/丢弃的字段），界面和 agent 都能看到。

## 7. 隐私与成本

- 只发送 ≤1024px 的 sRGB JPEG 预览（由数组重新编码，不带原始 EXIF/GPS）、统计数字、参数和 EXIF 摘要（机身、焦距、ISO、快门、时间）。永不上传原片。
- 云端模型只有在用户显式配置时才会被调用；`remote=True` 的 provider 在界面上标明。
- 完全离线：用 Ollama 等本地视觉模型（`openai-compat`），或只用 `rule`。

## 8. 质量评估

- 确定性部分（校验、夹紧、蒙版落地、兜底链、提示词生成）按 TDD 写测试，用 `scripted` provider，不需要网络。
- 模型本身的效果用固定评估集（#2 的样片 + yi 的修后成片）比较：与参考成片的 ΔE / 亮度分布差、校验失败率、人工 A/B 打分。每换一个模型或提示词版本都跑一遍，记录在 `docs/eval/`。

## 9. 与其它模块的关系

- **PR #23（基础编辑）**：提供“手”。本设计不改它的算子，只在上面加大脑。
- **#14 学习型调色模型**：变成一个 `GradingProvider`，和 VLM 并列，可互为兜底，或 VLM 判断场景 + 本地模型出参数。
- **#15 Agent**：prompt 模式就是 agent 的调色入口；`plan_edit` 注册为工具，经 MCP 暴露，外部 agent（Claude Desktop 等）也能用。
- **#16 延时**：对关键帧分别 `auto`，中间帧用 `EditParams.lerp` 插值；区段 prompt = 对一段关键帧做 `prompt` 模式。
- **#17 胶片模拟**：模型通过 `film.stock` 选择胶片风格。
- **蒙版（#10 等）**：AI 蒙版产出命名蒙版，自动出现在请求的“可用蒙版”里，模型即可用 `target` 引用。
