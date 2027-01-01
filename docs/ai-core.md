# AI core: the model decides, Lumora validates and executes

Owner decision (2026-12-12): every step that needs judgement goes through one AI
interface. The model reads the picture and returns a structured decision; Lumora validates
it and runs deterministic tools. A one-line prompt can restyle an edit at any time. With no
model configured or reachable, every step falls back to a rule-based default.

**Deterministic code measures and executes, models decide, rules are the fallback.**

## 1. The task contract

```python
class AITask(Generic[Req, Out]):      # lumora/ai/task.py
    name: str                          # "edit", "meteor_review", ...
    output: type[Out]                  # pydantic model = JSON schema of the answer
    def system(self) -> str            # instructions
    def message(self, req) -> (text, images)
    def check(self, req, out)          # extra validation; failures go back to the model once
    def fallback(self, req) -> Out     # rule default, works offline

run_task(task, req)                    # tries the configured model chain, then the fallback
```

Any vision-language model (Claude, GPT, Gemini, local Qwen-VL, …) implements `complete()`
once and can answer every task. Dedicated models (a trained parameter regressor, #14)
implement `propose()` for the tasks they support.

| Task | The model decides | Rule fallback |
| --- | --- | --- |
| `grading`, `edit` | scene, issues, global + local adjustments, prompt-driven style; staged plans, 2–4 variants or one clarifying question | `auto_tone` + light colour correction, locked fields removed |
| `framing` | straighten angle, crop box and aspect | straighten when the measurement is confident and within 10°, no crop |
| `blemishes` | which of the spots found on a face to heal (each shown enlarged, numbered) | heal what the detector is sure of; keep moles and doubtful spots |
| `hdr`, `focus`, `panorama` | merge mode, reference, deghosting, frames to drop, projection, crop | EXIF-based defaults |
| `film_grain` | which areas of a film scan are smooth enough to measure grain | slow variation fits grain |
| `film_look` | what is in the photos of a film roll: light, greys, sky, leaves | names nothing |
| `astro_stack`, `star_trails` | frames to reject (with reasons), reference, sky/ground split, horizon, gap filling | star-quality and exposure thresholds |
| `milky_way`, `background`, `emission_nebulae` | sky-only gradient and dome removal, star reduction, H-alpha strength, next grading prompt | thresholds on measured gradient, dome and SNR |
| `meteor_review`, `meteor_composite` | meteor vs plane / satellite / noise, shower membership, which meteors to composite | frame count, blinking, taper, radiant angle |
| `timelapse` | keyframes, per-segment prompts, day-to-night ramp, deflicker, passing lights, reference area, limits, white balance, stabilisation | 3–9 even keyframes |
| `grouping_review`, `cull_group`, `cull_picks` | what an unsure group is; keep / rating / reason per frame; the best N of a shoot | time, exposure and overlap; technical scores |
| `review` | whether the result beats the camera's picture, what is wrong with it, the corrections | metrics and checks |

`tests/test_task_conformance.py` requires an example request for every task and checks
any-VLM answering with repair, the external round trip, a valid fallback and that only
small metadata-free JPEG previews leave the machine.

## 2. Brain and hands

| Layer | Does | Code |
| --- | --- | --- |
| Brain (replaceable) | reads preview + statistics + current params + prompt, writes an edit plan | outside the repo, or `lumora/ai/providers/` |
| Validation (fixed) | whitelist, clamp, drop unknown fields with a warning, resolve masks, refuse locked fields, one repair round | `ai/plan.py`, `ai/answer.py` |
| Hands (deterministic) | `EditParams` + `render()`: white balance, exposure, curves, HSL, colour grading, clarity/dehaze, detail, local adjustments, stars, heal, film | `core/params.py`, `single/` |

**AI changes parameters, not pixels.** Every decision lands in `EditParams`, so it can be
inspected, tweaked, undone, exported as a LUT and interpolated across timelapse keyframes.

## 3. Edit plan (`lumora.edit_plan/1`)

The model writes only the fields it changes; everything else keeps its current value.

```json
{
  "version": "lumora.edit_plan/1",
  "scene": {"genre": "milky_way", "subjects": ["milky way core", "ridge", "lake"],
            "time_of_day": "night", "issues": ["warm light pollution near horizon"],
            "horizon_y": 0.62},
  "intent": "Neutral-cool sky, white stars, lift the foreground gently.",
  "adjustments": {
    "white_balance": {"temperature_k": 3900, "tint": 8},
    "tone": {"highlights": -0.2, "shadows": 0.35},
    "hsl": {"orange": {"saturation": -0.3}}
  },
  "local": [
    {"target": "foreground", "adjustments": {"tone": {"exposure_ev": 0.6}}},
    {"mask": {"components": [{"shape": {"type": "linear", "y0": 0.75, "y1": 0.55}}]},
     "adjustments": {"color": {"temperature_shift": -0.2}}}
  ],
  "stages": [],
  "remove_local": [],
  "rationale": "Light pollution warms the lower sky; the foreground is 3 stops under.",
  "confidence": 0.7
}
```

- Writable groups: `white_balance`, `tone`, `curve`, `presence`, `color`, `hsl`, `grading`,
  `detail`, `effects`, `stars`, `film` (stock/strength/grain/grain_film/look_film/look_cast/halation/softness only). Lens, geometry
  (except through `framing`) and LUT file paths are never model-controlled.
- `local[]` uses either a semantic `target` (sky, foreground, water, vegetation, subject, …,
  resolved from `compute_masks`; without a model the sky/ground split is a gradient at
  `horizon_y`), the name of a mask the AI cut out with `segment_object`, or a parametric `mask` (`MaskSpec`: gradients, radial, luminance/colour
  range, brush, combined). `smooth` judges the ranges on a slightly softened copy, so that
  noise does not speckle the mask.
- `palette` draws the photo's own light together into two colours (warm toward one hue, cool
  toward another) by one smooth function of the colour. Greys, greens and lightness stay.
  A white thing in blue light is blue to it and turns as well. `shade` turns warm colour in the
  shade cool, so that only what the sun lights stays gold.
- A plan's strength (and the way between timelapse keyframes) mixes hues the short way round,
  mixes curves, and fades a look in or out by its amount (`lumora.core.mix`).
- `stages` splits a plan into ordered steps, each a node with its own preview.
- Field docs (ranges, meaning) are generated from the `EditParams` pydantic models.

## 4. Multi-turn editing: the session tree

```
EditSession (one photo, or one merge output)
  n0  the starting look, see below (or a merge node from a tool)
   ├─ n1  AI: base grade
   │   ├─ n2  AI: "darker sky"
   │   │   └─ n3  user: exposure +0.3 (locks tone.exposure_ev)
   │   │       └─ n4  AI: "less purple"      ← HEAD
   │   └─ n5  AI: "back to n1, warmer"       (branch)
   └─ v1 v2 v3  variants waiting for a pick
```

The starting look keeps what the photographer saw and the exposure they chose:

- RAW: tone curve and colour matrix fitted to the camera's own JPEG inside the file
  (`single/camera_look.py`, stored in `base` as profile `camera`), all sliders at 0. When
  that look would make colour grain stronger than in the camera's JPEG, fine colour is
  smoothed before it (`base.calm`, measured; lightness stays sharp). Without
  a JPEG, or when it does not look like the RAW: a general camera curve and half the
  automatic exposure.
- JPEG, HEIC, PNG: the picture as it is.
- TIFF (a merge, a stack): neutral with automatic exposure (`auto_tone`).
- With a face that is more than half a stop off, exposure moves up to one stop towards it.

White without detail (the sun, the moon) stays white when exposure or highlights go down.

| Concept | Meaning |
| --- | --- |
| Node | immutable snapshot: full `EditParams` (or merge state), parent, who made it, prompt, plan, rationale, preview |
| HEAD | the node the person sees and the next prompt applies to; undo = parent, redo = newest child, nothing is deleted |
| Lock | fields the person set by hand (auto-locked) or locked explicitly; the AI cannot change them, the rule fallback removes them first |
| Learned habits | `lumora.ai.habits`: what the photographer's finished photos have in common against the camera's picture. Photos taken together have one vote, and each kind of scene named by the person or an AI is learned apart. A natural finish sees the general habits with how far the edit is (`GradingRequest.habits`) and one line for each kind (`scene_habits`); once `scene.genre` or the hint names a learned kind, only that kind counts. For these edits the rule fallback takes over the usual light, being as dark as usual raises no warning, and the final check knows them. A crafted finish does not see them |
| Rating | good/bad + note on a node; also appended to the folder's `.lumora/taste.md`, which every later turn sees |

How far an edit goes is the person's choice per turn: finish `natural` (default) or `crafted`,
which rebuilds the light from a written `light_design`. It is stored on the node and inherited
along the branch; see "Two finishes" in docs/tools.md.

What the AI sees each turn: the HEAD preview, the base preview, optionally a comparison
node, the path from root to HEAD (who changed what, including manual changes), locks,
feedback on earlier nodes and unchosen variants, taste notes, and the request kind
(`edit`, `variants`, `refine`).

Answer envelope (`lumora.answer/2`, `ai/answer.py`):

```json
{"version": "lumora.answer/2", "kind": "plan | variants | clarify",
 "message": "one or two sentences for the person",
 "plan": {...}, "variants": [{"label": "cool blue hour", "plan": {...}}],
 "clarify": {"question": "Keep the sunset orange?", "options": ["keep", "cooler"]},
 "suggestions": ["darker sky", "try a slide-film look"]}
```

A bare `EditPlan` is still accepted as `kind: "plan"`. Owner decisions (2026-12-12): the AI
chooses whether to stage; the UI shows only the final result by default; at most one
clarifying question per turn with 2–4 options; manual edits auto-lock.

Python API (CLI and MCP call the same code):

```python
s = EditSession.open("IMG_001.ARW")
req = s.prepare(prompt="cooler", kind="edit", from_node=None)
res = s.submit(req, answer, by="claude-chat")   # nodes, previews, before/after, message
res = s.run("cooler", providers=["claude"])      # unattended, rules as fallback
s.checkout("n3"); s.select("n7"); s.undo(); s.redo()
s.tweak({"tone.exposure_ev": "+0.3"})            # "+/-" strings are relative; auto-locks
s.lock("white_balance"); s.strength("n4", 0.6); s.rate("n4", good=True, note="sky right")
s.compare("n4", "n2"); s.render(out, "n4")
s.add_node("merge", by="merge_hdr", extra=state) # multi-image tool results
```

Storage: `<photo dir>/.lumora/sessions/<file name>/session.json` plus cached
`nodes/<id>/preview_<side>.jpg` and `compare/`. Parameters are the truth; images can always
be re-rendered; originals are never modified. Every change runs under a lock file and
re-reads the session from disk, so a chat agent, a UI and a batch job can work on the same
photo; stale locks (> 2 min) are cleared.

## 5. Token budget (#70)

The AI loop is designed to read little:

- `prepare_*` returns a `spec_id`; instructions and schema are fetched once per
  conversation with `get_task_spec` (#71).
- MCP `images: auto` inlines each image once per server process and none on navigation
  (`edit_checkout`, `edit_select`, `edit_undo`); skipped images are listed in
  `unchanged_images` (#72).
- Executing tools return `metrics` and `checks` (#73); numbers do not replace
  looking: after every turn the AI reviews before/after close-ups and repairs what it finds,
  until nothing is left (owner rule, 2026-12-22).
- `tests/e2e/test_token_budget.py` measures a 3-turn grade (about 5k tokens today, down
  from 24k).

### Guidance: from the person's intent to tools

No built-in agents and no orchestration layer (owner decision, 2026-12-17): the person
states the direction, the AI picks the tools. To make that cheap, MCP lists only the core
editing tools and indexes the rest (`list_tools`, #163), and `guide` serves composable
fragments that map an intent to ordered steps, tools, grading hints and pitfalls (#165, see
tools.md). The chosen fragments' grading hints go into every grading request of that photo;
MCP serves a `lumora_start` prompt and the fragments as resources, and `lumora skill export`
writes the same content as a Claude Skill (#167). Scenarios and a scorer in
`tests/guidance/` measure step coverage and tokens.

## 6. Providers and configuration

```python
class GradingProvider(ABC):
    name: str
    remote: bool                       # does the preview leave the machine?
    def propose(self, request) -> EditPlan: ...

class VisionLanguageProvider(GradingProvider):
    def complete(self, system: str, text: str, images: list[bytes]) -> str: ...
```

- Built in: `claude` (Anthropic SDK), `openai` / `openai-compat` (OpenAI, Gemini's
  compatible endpoint, Ollama, LM Studio, vLLM), `rule`, `scripted` (tests). Others register
  with `register_provider` or the `lumora.grading_providers` entry point.
- Spec strings: `claude:claude-opus-5-5`, `openai:gpt-5`,
  `openai-compat:qwen2.5vl@http://localhost:11434/v1`, `rule`.
- Chain: `--provider`, `LUMORA_GRADER` (comma-separated), or user + folder
  `.lumora/config.toml` (chain, provider options, `allow_remote`, per-task model tier such
  as `[ai.tasks.meteor_review] model = "haiku"`). `lumora ai config` shows the effective
  chain; `--init` writes a template. Keys only in environment variables.
- Failures (missing SDK or key, network, timeout, invalid JSON after one repair) move to the
  next provider; `rule` always ends the chain. Each attempt is recorded in the node's
  `extra.attempts`.

## 7. Privacy

- Only a ≤1024 px sRGB JPEG re-encoded from pixels (no EXIF, no GPS), statistics,
  parameters and an EXIF summary (camera, focal length, ISO, shutter, time, as-shot white
  balance) are sent.
- Faces (`[privacy] faces` in the user's config file, or `$LUMORA_FACES`): `send` (default)
  leaves previews as they are and mentions the option once; `blur` makes every face
  unrecognisable in pictures for remote providers, request folders and MCP image replies;
  `local-only` gives a picture with a face only to a provider on this machine (otherwise the
  rules decide). The last two fetch the face detector (230 KB); without it nothing is sent.
  Very small, turned-away or covered faces can be missed, and preview files on disk stay as
  they are: an agent that opens those files itself sees them.
- Cloud models are called only when the user configured them; `allow_remote = false`
  keeps previews on the machine. Fully offline works with a local model or rules only.

## 8. Evaluation

- Deterministic parts (validation, clamping, masks, fallback chain, prompts) are tested
  with the `scripted` provider, no network.
- Model quality is compared on a fixed sample set (#2, #30): ΔE and tone distribution
  against the owner's edits, validation failure rate, blind A/B. Rerun on every model or
  prompt change.
