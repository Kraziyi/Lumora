# Tools

Every Lumora capability is a tool in the registry (`lumora/agent/registry.py`, tools in `tools_*.py`): JSON in, JSON
out (paths, parameters, statistics, scores), never raw pixels. Three entry points share the
registry:

| Entry point | Use |
| --- | --- |
| Python | `from lumora.agent.tools import run_tool; run_tool("render_image", {...})` |
| CLI (Claude in a chat uses this) | `lumora tool list`, `lumora tool schema NAME`, `lumora tool run NAME '{"...": ...}'` or `lumora tool run NAME @args.json` |
| MCP (Claude Code / Desktop / other agents) | `lumora mcp` |

## Lazy tool loading (#163)

Listing every tool with its full input schema cost ~37k tokens before the agent saw a photo.
`lumora mcp` therefore lists only the core editing tools in full (`prepare_edit`,
`submit_edit`, `edit_log`, `edit_checkout`, `edit_tweak`, `edit_undo`, `edit_render`,
`list_tools`, `guide`, about 3.6k tokens). The description of `list_tools` indexes
every other tool in one line each, grouped by category. The agent calls `list_tools` with
`names` (or `category`) for full schemas, or calls any tool by name directly; arguments are
validated either way. A wrong tool, argument, parameter, state, task or guide id gets the
closest right name and, where there is one, the tool that lists them (`lumora/core/names.py`). `list_tools` with no
arguments returns the short index. Set `LUMORA_MCP_TOOLS=all` for clients that need every
tool listed up front. The core set lives in `lumora/agent/disclosure.py`; a new tool needs
nothing extra, its index line is the first sentence of its description (`prepare_x -> y` for a
tool that only gathers what the AI needs before calling `y`).

## Guide (#165)

The person always says what they want ("portrait close-up, natural skin", "流星雨合成"). The
`guide` tool turns that into Lumora steps without loading every tool or any classifier:

1. `guide {}`: one line per fragment (`astro/meteor-shower: Meteor shower composite / 流星雨合成`), ~350 tokens.
2. `guide {query: "<the person's words>"}`: ranked fragment ids from English and Chinese
   aliases, plus a suggested selection (the best match and matched fragments that go
   with it, e.g. `look/film` with `landscape/snow`). Optional; the AI may pick ids itself.
   Jobs named in the words ("去痘", "black and white", "crop") come back as `tasks`: the tools
   to call, the plan fields to set and one line of advice, from
   `src/lumora/playbooks/tasks.toml`. An entry without a tool for the job says so. When nothing
   matches, `next` lists the known jobs and points to `list_tools`.
3. `guide {ids: [...]}`: the fragments and everything they include (`base/every-photo`,
   `base/night`, …) merged into one ordered step list (`must` / `should` / `optional`, the
   tools of each step), grading hints, pitfalls; steps whose tools do not exist yet are only
   listed under `planned`. Typically 250–650 tokens.

Fragments are TOML files in `src/lumora/playbooks/library/<area>/<name>.toml` (format in
`lumora/playbooks/__init__.py`). A file with the same id in `<config dir>/lumora/playbooks/`
or in the photo folder's `.lumora/playbooks/` (pass `folder`) replaces the built-in one. Adding
a sub-genre is adding a file; no genre appears in code (`tests/test_guide.py`). Guidance is
advice: the AI decides. `tests/guidance/` checks that a scripted agent following the guide
gets every scenario right, in English and Chinese, at a fraction of the full tool list.

The same fragments reach every client (#167):

- `prepare_edit {guide: [ids]}` (`lumora ai prepare --guide ids`, and `auto_edit`) remembers the ids in the photo's session;
  every grading request then carries the fragments' grading hints and pitfalls (≤ ~300
  tokens). Without ids, a `genre_hint` such as "流星雨" is looked up the same way.
- MCP: prompt `lumora_start` (how to begin any job) and one Markdown resource per fragment,
  `lumora://guide/<id>`.
- Claude Skill: `lumora skill export DIR` writes `SKILL.md` (the start text + fragment index)
  and `guide/<area>-<name>.md`, generated from the TOML files; use it with Claude in a chat
  that drives the CLI.

## Rules

- Tools are deterministic and never call a model. Where a judgement is needed the tool
  declares an **AI decision point**: what is decided, which AI task answers it
  (`lumora ai tasks`) and the rule used when nobody decides. `lumora tool list` shows them.
- Every new capability is registered as a tool with a `category` and, if it has one, a
  `decision`. `tests/test_tools.py` checks that every tool is listed in this file.
- Multi-image results default to **linear float32 TIFF** (`write_output`, tagged
  `lumora:linear-working-space`), keeping highlight headroom and reading back losslessly
  for grading (`prepare_edit` / `render_image`). Pass `"linear": false` for a 16-bit sRGB
  TIFF for Photoshop/Lightroom; `.jpg/.png` are previews.
- Originals are never overwritten; input paths are read-only; GPS is never sent to a model.
- Argument errors are one clear line: missing arguments, unknown arguments (including
  nested paths such as `params.tone.exposur`, with the closest name suggested) and
  out-of-range values. Unknown arguments are always an error.

## The multi-image pattern

Each multi-image capability is a pair of tools:

1. `prepare_<x>`: reads the files, measures on downscaled copies, writes a request folder
   (thumbnails, helper images, measurements, answer schema) for the AI to look at.
2. `<x>`: executes a plan that comes from (a) `request` + `plan` (the AI's answer, checked by
   the task), (b) a `plan` given directly, (c) a built-in `provider`, or (d) the task's rule
   fallback. The result states `decided_by` and the final plan; an invalid plan returns
   `{"rejected": true, "reason": ...}` so the AI can correct it.

Read `checks` before opening a preview. Inspect the image for warnings or final review.
HDR and focus report residual shifts on aligned analysis copies and the rejected share.
HDR also estimates moving area, even with deghosting disabled. Panorama seam cost is
mean absolute linear luminance disagreement along the small graph-cut boundaries before
gain correction. Geometry reports remaining tilt and frame loss. Mask diagnostics check
all masks and list the most uncertain ones first within the response budget.

Merge results are then graded with `prepare_edit` / `submit_edit` as usual.

Meteor review packs up to 72 candidates into at most two numbered crop sheets. Numeric
hints replace obvious strobes and persistent uniform streaks. Return every verdict,
including hinted candidates. The single crops stay in the request folder (`original_*.jpg`).

Meteors take two decisions: `detect_meteors` → AI review (`meteor_review`) →
`prepare_meteor_composite` → AI composite plan (`meteor_composite`) →
`composite_meteors`. Any step left unanswered uses its rule.

Timelapse: `prepare_timelapse` → AI plan → `plan_timelapse` (keyframes and prompts) → AI
grades each keyframe with `prepare_edit` / `submit_edit` → `render_timelapse` (reads each
keyframe's edit and interpolates).

Sky/ground seams in `stack_astro` (#66): the blend follows the real skyline. A thin band
above the horizon (`band_px`, default 1 % of the long side) and dark objects standing on the
ground (trees, poles, buildings, connected to the ground, searched up to 15 % of the long
side above the skyline) come from the untracked layer, then blend smoothly into the
star-registered sky, so wind-blown trees do not smear and no bright edge appears. The
ground below the mask is the untracked stack, bit for bit; a horizon in the plan still wins.
The star-registered sky leaves out what a moved frame brings along: its own land (a shadow of
the ridge up in the sky, which a handful of frames cannot clip away) and the strip past its
edge. The other frames stand in there, at the level the moved frame would have had; what only
the reference shows stays as grainy as one frame (crop it, or shoot the sky a little wider).
The result's `skyline` reports `horizon_step_px`, `band_px`, `occluder_pct` and
`seam_contrast_pct` (near 0 = no seam). Ground seams and exposure matching in panoramas are
not done yet.

From RAW files to one picture of a night landscape: `run_pipeline` with `night_landscape` takes
the files or folders of one evening, in any mix. `night_sets` sorts them (sky frames, the land by
focus position with its bracket, darks, flats; name a folder `darks` or `flats` when in doubt),
then: equal exposures are averaged, each focus position is merged with `merge_hdr` to the same
reference exposure, `stack_focus` joins the positions aligned on the land only, `stack_astro`
stacks the sky registered on the stars (`sky_only`: no separate ground, land ignored), and
`join_sky` puts it behind the land. The result has `sets` (what each file was used for) and
`matte_path` (white = sky) for sky-only edits. `remove_background` and `process_milky_way` run
only with a plan or a provider, because no rule can tell a town's glow from the Milky Way; both
take the matte as `mask_path`. With frames of the sky only, the land comes from them and a
warning says so. A file that was sorted wrongly: `prepare_night_sets`, then pass your answer as
`plans.night_sets`.

What to shoot from one tripod position: 10 or more tracked (or 20 or more untracked) sky frames;
tracker off, the land at each focus position with 2 or 3 exposures two stops apart; 10 darks
with the settings of the sky frames; 10 flats at the same aperture.

Dark and flat frames: `prepare_hdr` / `merge_hdr`, `prepare_focus` / `stack_focus` and
`prepare_astro_stack` / `stack_astro` take `calibration: {darks: [...], flats: [...]}` (RAW
files only). They are applied to the sensor data before demosaicing (`lumora/core/calibrate.py`):
darks remove dark current, amplifier glow and hot pixels, flats remove corner shading and dust
without changing colour or dimming clipped stars. Darks need the exposure time and ISO of the
photos (and the same evening's temperature), flats the lens, aperture and focal length; frames
that do not fit are not used and `warnings` says so. Darks of another exposure time or ISO still
locate the hot pixels, and their glow is scaled to photos of up to 8 times their time x ISO;
darks of the same settings are better. Several sets may be given at once, each photo finds its
own. Leave the camera's long-exposure noise reduction off when darks are given (both would
subtract the same thing twice), and do not also divide out vignetting later. Bias
frames are not needed. The result reports `calibration` (`darks_used`, `flats_used`,
`hot_pixels`).

A tracked sky and its own foreground: `stack_astro` (sky) and, if bracketed, `merge_hdr` /
`stack_focus` (land), then `join_sky`. What it cannot do: a different focal length or crop for
the two; land that is as bright as the sky behind it (the skyline then follows the given mask);
thin bright things on lit rock may soften. Sky the smeared land covered nearly all the time is
filled in without stars and reported (`filled_pct`). Stars in water stay those of the foreground.

## Looks of your own

Film looks (`film_stock`), colour looks (`colour_look`) and portrait looks (`portrait_look`) are
files, one per look: the built-in ones in `src/lumora/library/<kind>/`, your own in
`library/<kind>/` beside your config file (`lumora doctor` prints the folders and what could not
be read). To add one, copy a built-in file, change `id` (also the file's name), `about` and the
values. It is offered to the AI at once. An own file with a built-in id takes its place; ids in
`replaces` keep older edits working.

```toml
# library/colour_look/plum_amber.toml
id = "plum_amber"
about = "late dusk: plum shade, amber light"
zh = "梅子琥珀"

[palette]
warm_hue_deg = 45
cool_hue_deg = 310
shade = 0.5
```

## Tools

<!-- tools: written by python -m lumora.agent.tool_table, do not edit -->

| Category | Tool | What it does | AI decision point (task, fallback) |
| --- | --- | --- | --- |
| meta | `ai_config` | Built-in model chain in order, whether previews may leave the machine, which config files apply; calls no model. | — |
| meta | `check_film_version` | Check a version of a film before it is sent in ([film-data](../film-data/README.md)): valid, publishable, grade per reading with reasons, the most confidence it may claim, where the file belongs, same scans already in the library. | — |
| meta | `prepare_film_grain` | Start measuring film grain: the smoothest areas in the scans of one roll, numbered, with their contrast raised; `usable: false` when compression, clipping or scene detail leaves no grain. | Which areas are really smooth (sky, wall) and which are cloud, water, skin or cloth / `film_grain`, fallback: areas whose slow variation fits grain; low confidence |
| meta | `submit_film_grain` | Measure grain in the chosen areas (power in 9 bands of cycles/mm, correlation of the colours, by lightness) and write it with a description as a version into the person's own film library, named scene-light-scanner, usable at once as `film.grain_film`; publishable only with consent. | Which areas are really smooth / `film_grain`, fallback: rule plan |
| meta | `prepare_film_look` | Start measuring a film's tone and colour: the finished photos of one roll, small, for the AI to say the light and mark things whose colour in life is known. | What is grey in life, what is sky or leaves, and in which light / `film_look`, fallback: names nothing; only lightness is read |
| meta | `submit_film_look` | Read lightness, cast of greys and colour of things (CIELAB) and write them as a version, or add them to one from the same roll (`add_to`); usable at once as `film.look_film`; answers which greys and colours it could read and whose curve the contrast starts from. | What the photos show / `film_look`, fallback: rule plan |
| meta | `get_task_spec` | Instructions, answer schema and `spec_id` of an AI task (read once per conversation, refresh when the id changes). All `prepare_*` tools support `include_spec: true` for the original full schema, as does `lumora ai prepare --full`. Request folders retain both compact `schema.json` and `schema.full.json`. | — |
| meta | `list_ai_tasks` | Decisions that can be handed to an AI. | — |
| meta | `list_tools` | Short index of every tool; full schema, category and decision point for `names` or a `category`. | — |
| meta | `guide` | How to process a kind of shot: fragment index, `query` (the person's words) → suggested ids, `ids` → ordered steps with tools, grading hints, pitfalls (see below) | — |
| meta | `list_film_stocks` | Film simulations: id → what it looks like (`rvp` slide film, negatives, black and white) | — |
| meta | `list_film_grains` | Films whose grain (`film.grain_film`) or tone and colour (`film.look_film`) can be used: built-in ones, measured or estimated, with the source, and the versions of the film library with light, look and confidence; `film` narrows to one film, a version's id shows all about it. | — |
| cull | `cull_scan` | Group a folder (burst, near duplicate, bracket, focus stack, panorama, astro stack, timelapse, single) from time, exposure, how the view moves and whether focus travels; measure every photo (sharpness where it matters, motion blur, exposure, eyes open and smile per face, stars and clouds at night). Incremental; `use_ratings` takes existing XMP ratings as the person's locked choices. | What an unsure group is (focus stack, panorama, burst, ...) / `grouping_review`, fallback: time, exposure, overlap and moving focus |
| cull | `prepare_grouping_review` | One small sheet per unsure group (or the `groups` you name); the answer sets each group's kind and survives a rescan. | What an unsure group is / `grouping_review`, fallback: time, exposure, overlap and moving focus |
| cull | `review_grouping` | Set group kinds: the answer to prepare_grouping_review. | — |
| cull | `prepare_cull_group` | Contact sheet of the next undecided groups (≤ 24 frames), faces close up on a second sheet, measurements per frame, taste notes, the person's choices so far; file names are not sent. | Which frames of each group to keep, how to rate them, whether to merge / `cull_group`, fallback: best technical score per burst, whole sets for merges, only spoiled frames rejected |
| cull | `cull_group` | Submit that answer, or decide every undecided group with a provider or the rules. `people` reports for each group photo the frames where all eyes are open and each person's best frame. | Which frames of each group to keep, how to rate them, whether to merge / `cull_group`, fallback: best technical score per burst, whole sets for merges, only spoiled frames rejected |
| cull | `prepare_cull_picks` | Choose the best `target` photos among the kept ones (5 stars) | Which kept photos deserve a careful edit / `cull_picks`, fallback: highest technical score |
| cull | `cull_picks` | Set the shortlist (5 stars): submit the answer for prepare_cull_picks, or let a provider or the rules choose the best `target` of a folder's kept photos. | Which kept photos deserve a careful edit / `cull_picks`, fallback: highest technical score |
| cull | `cull_set` | The person keeps, rates or labels photos by hand; locked until `unlock`. | — |
| cull | `cull_undo` | Take back the last culling change. | — |
| cull | `cull_status` | Groups, decisions with who and why, what is left. | — |
| cull | `cull_write` | Write ratings, labels and group keywords to XMP sidecars; existing ratings stay unless `overwrite_ratings`. | — |
| cull | `cull_plan` | Ready-to-run jobs for the kept photos: `prepare_edit`, `prepare_hdr`, `prepare_focus`, `prepare_panorama`, `prepare_astro_stack`, `prepare_timelapse` with their arguments. | — |
| single | `measure_level` | Tilt from the horizon and verticals: straighten angle (`rotate_deg` convention), basis, confidence, horizon height; `upright`: the rotation and `perspective_v` that make converging verticals parallel, how many lines agree; measures only. | — |
| single | `lens_profile` | Correct distortion, corner darkening and lateral colour with the lens's measured profile (lensfun, `lens` extra), found by camera, lens, focal length and aperture; `lens` names it when EXIF does not, `remove` takes it off; `note` says what was done or why nothing was. | — |
| single | `measure_fringing` | Purple and green fringes along high-contrast edges: share of edges, chroma, worst places; measures only. | — |
| single | `compute_masks` | Semantic masks (sky, water, vegetation, mountains, foreground, subject) and depth (0 near, 1 far), one 16-bit PNG each, marked as model or rule; without downloaded models, rules give sky, foreground and depth; a photo without sky has neither sky nor foreground. A starry sky with the Milky Way also gets `milky_way` (rule, `lumora.masks.milky_way`): 1 in its star clouds, little in dust lanes, about 0 in plain sky, so a local edit can lift the band and leave the lanes dark. Photos with faces also get portrait masks (face, skin, eyes, brows, under_eyes, smile_lines (nasolabial folds), nose, lips, teeth, cheekbones, jaw, forehead, and person / background / hair / clothes, `lumora.masks.person`: the detected person holding the face cut out by EfficientSAM when `detect_objects` and `segment_object` weights are cached, otherwise a face-seeded GrabCut split) built from YuNet's five landmarks and the face's own skin colour (the brows follow the dark band the photo shows, out to the tail; the face reaches over the temples) (`lumora.masks.portrait`; round the face, skin in hard sun that runs toward white counts too); `faces` lists the boxes and `face_detection` says whether detection ran and why there are no faces. On profiles the face-shaped masks are kept on the head (skin colour plus features). YuNet (230 KB, MIT) is downloaded with `models: true` and used whenever cached; without it there are no portrait masks. | — |
| single | `detect_objects` | People, birds, animals, vehicles and everyday objects with label, score, box and the main subject; `birds` adds the eye, head and which way each bird looks. YOLOX-s, 36 MB, downloaded with `models: true`. | — |
| single | `segment_object` | Cut out whatever the AI points at (a lake, a ridge, one building) as a named mask of this photo, then usable as a local target. `points` are joined, `exclude` points left out, or a `box`; coordinates are those of the picture `prepare_edit` shows, also after straightening and cropping. Returns the photo with the rest darkened, and a warning when the points took in more than 80 % of it (often what lies around the thing). EfficientSAM, 41 MB, downloaded with `models: true`. | — |
| single | `measure_portrait_tone` | Portrait tone numbers: skin zone p5/p50/p95, lighting ratio and key side, shine (clipped %, largest hotspot), skin unevenness vs. texture (scaled to the face), subject/background separation, skin colour (CIELAB hue, chroma, green/magenta lean), warnings; `null` without a face, with `reason`. The same block goes into AI requests as `stats.portrait` when the photo has portrait masks. | — |
| single | `detect_blemishes` | Blemishes (acne, red marks, small dark spots) on each face (and, with `body`, the other skin), found at the face's scale (round, 2-12 % of the eye distance, darker or redder than the skin around) on the edit's own frame and masks; moles listed apart and kept. Also finds raised skin-coloured bumps (a highlight beside a shadow) and patches of dense acne. Blemish heals rebuild the mark in place from the skin round it (its light fall-off and colour), keeping the skin's own pores; nothing is pasted. A doubtful spot (rim not plain skin of the colour round it, on a shadow's edge, near an inner eye corner) is left alone and listed under `doubtful` with why, for the AI to look at and heal with plan `heal` points: each mark once, re-centred and sized on the full-resolution image (`heal_radius` takes in a bright head's glow and a closed red halo, but not a cheek's broad flush, and stays within twice the detected size and 8 % of the eye distance; `contrast`), bumps of a dense patch listed one by one, strongest contrast first. A heal across a hard edge of light rebuilds each side from its own side of the ring and keeps the edge; an AI `heal` spot by an edge of light on a small, round, dark dot is cut down to the dot's own size (what a closing of its radius takes away; a glint with its glow, a strand or a faint stain keeps the AI's reach) and copied from further along the edge where the edge runs on straight enough to match its ring, else rebuilt in place, so no disc evens out the edge round a small mole; an AI `heal` spot on the skin whose patch reaches the hair mask is dropped with a warning, and one by an edge of light or hair that would darken its patch out to the rim (lit skin rebuilt at the shade's level, hair pulled in) is left undone, with a warning. Returns the spots and the heal entries `retouch.blemish_removal` at this sensitivity would add. | Which spots to heal: the AI's pick or the photographer / `blemishes`, fallback: nothing is removed unless someone asks |
| single | `detect_stray_hairs` | Stray hairs (flyaways): thin strands over a plain backdrop around each head and across the skin, found with a fine-scale ridge filter (thinner than creases, standing out from a median-filtered copy); hair masses, brows and lashes left alone. Returns strands and heal strokes. | Which strands to remove: the AI's plan (retouch.stray_hair_removal, extra heal strokes) or the photographer / `edit`, fallback: nothing is removed unless a plan or the photographer asks |
| single | `render_image` | Render edit parameters onto an image and write a new file. | — |
| single | `detect_sensor_dust` | Sensor dust: dark spots fixed in position across a batch (smooth areas such as sky only); with 5 or more frames also faint ones of 1-3 %; returns `EditParams.heal` entries (`by: detect`) to confirm and apply to the batch. | — |
| single | `auto_tone` | Exposure, highlights and shadows from the histogram. | — |
| ai | `prepare_edit` | Prepare an AI grading turn: instructions, edit path (manual changes, locks, feedback), previews of the current state and the base, answer schema; `from_node` branches from an older state, `kind: variants` asks for directions; `finish: natural / crafted` chooses how far to go (see Two finishes) | How to edit this photo (scene, issues, look, prompt) / `edit`, fallback: rule-based grade |
| ai | `submit_edit` | Submit an answer: validate (including locks), one node per stage or variant, previews and before/after. Saturation guard (#63): if the plan raised saturation and clipping per channel > 0.1 % or gamut-edge pixels > 1 % got worse, raised saturation fields are scaled back into range, reported in `clamped` with a warning; locked fields are untouched. HSL hue shifts (global + local) total at most 20° per band (or the largest single source, up to ±30°) | — |
| ai | `auto_edit` | Grade with the built-in provider chain. | How to edit this photo, by a built-in provider / `edit`, fallback: rule-based grade |
| ai | `edit_history` | Each state from root to HEAD: who, prompt, intent, changed fields. | — |
| ai | `edit_undo` | Move HEAD to the parent (nothing is deleted) | — |
| ai | `taste_notes` | Read or add the folder's taste notes; ratings add to them automatically and every later turn sees them. `learn_from` a folder of finished versions: pairs them with the originals in `folder` by name, lays each over the camera's picture (crops and straightening included) and measures light, deep tones, highlights, contrast, colour, warmth and tint (a cast is what darkening, contrast and colour strength do not explain), the last two also for light and dark areas apart; what at least 75 % of 5 or more occasions share (photos taken together count once) guides natural edits in every folder. `scenes` names the kind of scene of the originals (`{"IMG_1": "snow peak, blue hour"}`; the person or the AI looks and decides, Lumora does not guess; one photo names the others taken with it): each kind is then learned apart, and an edit follows the kind its `genre_hint` or plan `scene.genre` names. Landscapes and portraits apart (`kind`); numbers, capture times and scene names only, in the user configuration folder; `forget_learned` deletes them. | — |
| ai | `edit_preview` | Preview of a state (default HEAD) | — |
| ai | `edit_batch` | One plan per scene for many photos. First call: `files` and an optional `prompt`; photos taken within a minute of each other that show about the same picture are one scene (or name the `scenes` yourself, as lists of indices), and each scene's middle photo gets an `edit` request. Second call: the same `files` with `answers: [{request, answer}]`; nothing is written when a photo changed in between. The rest of a scene takes the look and the local edits that find their place by themselves (sky, foreground, brightness ranges, gradients); photos that show the same picture also get their exposure and white balance fitted to it by measurement (at most 2 EV and 0.25), other views keep their own light. Drawn, circled or cut-out areas stay behind and are listed in `local_left_out`. Returns one numbered sheet, checks per photo and `review`: the photos that need a look of their own. | Grade each representative / `edit`, fallback: External plans required |
| ai | `edit_sync` | Sync settings: copy one photo's current grade (by group) to others, each gets a `sync` state; framing, lens and local masks are not synced by default; heal spots are added to the target's own: sensor dust always, spots on the scene (wires, clutter) only with `only: [heal]` and only to photos of the same view, moved to match; locked fields on the targets are kept; `match_skin` then fine-tunes each target's white balance shifts so the skin matches the source's colour (same person across a set) | — |
| ai | `edit_looks` | Colour looks for landscapes and cities (`violet_gold`, `rose_blue`, `gold_teal`, `coral_blue` or two hues of your own) in up to four strengths, one state each beside the current edit (or `from_node`), on one labelled sheet; HEAD stays; several photos are fitted to each other so that they read as one evening. | — |
| ai | `edit_log` | The whole tree: all states, HEAD, locks, pending question. | — |
| ai | `edit_checkout` | Move HEAD to any state; the next prompt continues from there. | — |
| ai | `edit_select` | Pick one of the AI's variants; the others are recorded as feedback. | — |
| ai | `edit_redo` | Move HEAD to the newest child. | — |
| ai | `edit_tweak` | Manual parameter change (`'+0.3'` is relative), new state, auto-locked; a `film.lut` that cannot be read is rejected and nothing is saved. | — |
| ai | `edit_lock` | Lock/unlock fields or groups; the AI is refused if it changes them. | — |
| ai | `edit_strength` | Re-apply a state's plan at 0–1 strength as a sibling. | — |
| ai | `edit_rate` | Rate or comment on a state; later turns see it as feedback. | — |
| ai | `edit_compare` | Side-by-side of two states (default HEAD vs parent) | — |
| ai | `prepare_framing` | Prepare a framing decision: measured tilt and converging verticals, current geometry, user-locked fields, the original with detected lines and a straightened version with thirds; `upright: true` when the person wants vertical buildings. | Rotation and crop (aspect, box); user-set fields stay locked / `framing`, fallback: level by a confident measurement within 10 deg; no crop |
| ai | `submit_framing` | Submit a framing plan: check locks, crop inside the frame, aspect matches pixels; recorded as a state (a branch if the edit moved on) | — |
| ai | `auto_framing` | Framing in one step from a given plan, a built-in provider or the rule; `upright` as above. | Rotation and crop (aspect, box); user-set fields stay locked / `framing`, fallback: level by a confident measurement within 10 deg; no crop |
| ai | `set_geometry` | The user straightens, corrects perspective or crops by hand; recorded as a manual state and locked in the session (`geometry.rotate_deg`, `perspective_v`, `perspective_h`, `crop`) until `unlock`. | — |
| ai | `prepare_defringe` | Prepare a decision on colour fringes: the measurement and enlarged looks at the worst edges. | How much purple and green edge fringing to remove, optionally only inside a mask; user-set amounts stay locked / `defringe`, fallback: amounts from the measured fringe strength; none when invisible |
| ai | `submit_defringe` | Submit a defringe plan; recorded as a state. | — |
| ai | `auto_defringe` | Defringe in one step from a given plan, a built-in provider or the rule. | How much purple and green edge fringing to remove, optionally only inside a mask; user-set amounts stay locked / `defringe`, fallback: amounts from the measured fringe strength; none when invisible |
| ai | `portrait_looks` | Editorial portrait recipes (high-key beauty, low-key dramatic, matte editorial, clean commercial, B&W editorial; cleanup natural / commercial / refined): partial plan adjustments plus target ranges for `measure_portrait_tone`; starting points, never renderer defaults. | — |
| ai | `prepare_blemishes` | Show every spot found on the faces (acne, marks, bumps, freckles, moles), enlarged and numbered on sheets, as the photo has it before healing; `sure: false` marks those the rules would leave alone, with why. At most 216 at a time, the rest in the next round. A person's own `retouch.blemish_removal` (edit_tweak) still heals all sure spots at once. | Which spots to heal and which belong to the person / `blemishes`, fallback: heal what the detector is sure of; keep moles and doubtful spots |
| ai | `submit_blemishes` | Heal the picked spots as a state of the edit (a branch if the edit moved on). Spots not picked stay, also when they are found again at another strength; a picked mole goes in `retouch.mole_heal`, a picked doubtful spot becomes an AI heal point. | — |
| ai | `edit_face_closeups` | Close-up of each face of a state (default HEAD) at up to `max_side` px, to check skin, blemishes, eyes and teeth; `mark` circles every heal spot; `view: light` shows lightness only, `view: uneven` exaggerates blotches and hard shadow edges; `view: heals` is one sheet of every heal spot enlarged, before / after, numbered as in the returned `spots`, 24 to a sheet (tiles about 0.4 x `max_side`, 320 px by default), to find discs, rims and smears and put them in `retouch.heal_skip`; `view: masks` is the look before any skin step: red is the skin mask those steps follow (after `retouch.not_face`), blue the eyes, brows, lips, teeth and hair outside it, on the state without its retouching, made anew each time; hair or a hand in red would be smoothed. | — |
| ai | `prepare_review` | The close look after every turn and before export: the camera's picture beside the result, enlarged before/after pairs of the places that changed worst (rims, blotches, colour), metrics and checks; the sun or moon and up to two faces (healed spots circled) always get an enlarged look. | Is the result better than the camera's picture, what is damaged, and which small corrections repair it / `review`, fallback: every check that fires is an issue; only rims, grain, banding and clipping are repaired |
| ai | `submit_review` | Submit a review: the verdict (`good`, `fix`, `worse_than_start`) is kept with the state, a repair plan becomes a new state through the usual guards and locks, with its own metrics. | — |
| ai | `auto_review` | Check and repair in one step by a built-in provider or the rule. | Is the result better than the camera's picture, what is damaged, and which small corrections repair it / `review`, fallback: every check that fires is an issue; only rims, grain, banding and clipping are repaired |
| ai | `prepare_script` | Hand the photo out for a script the AI writes itself, when no tool does what this one photo needs: a full-size 16-bit sRGB TIFF of the state after its repairs and before the grade, written beside the edit (only the latest one is kept). `step` makes an adopted step anew. Lumora never runs the script. | whether this photo needs a script, and what the script does, fallback: none: without an AI there is no script |
| ai | `submit_script` | Take in what the script changed (`result_path`: 16-bit TIFF or PNG, same size and framing), inside `mask` or `mask_path`, as `EditParams.scripted` under the grade. Untouched pixels keep every bit. Refused: another size, no change, JPEG, invalid numbers, repairs that changed meanwhile. Warned about: changes outside the mask, more than 80 % of the photo, 8 bits, new edges, fine detail that does not match the surroundings, new clipping. Answers with the place before and after, enlarged. Without `result_path` it changes the `strength` (0 = out) or the mask. PSD export gives each step its own layer; `edit_sync` never copies it. | — |
| multi | `prepare_frame_blend` | Prepare a blend of several frames of one tripod view (#129): the numbered frames, capture times, brightness of sky and ground, areas that can be named. | Which frame or combination (mean, max, median, the light of some frames with the detail of all) each area comes from / `frame_blend`, fallback: same light: the mean of all frames; else land from the frame nearest middle grey, sky from the brightest one that does not clip it |
| multi | `blend_frames` | Blend per plan: `mean` = one long exposure (water, clouds), `max` = trails, `median` = moving people vanish, `{"light": [frames]}` = the light of these frames with the detail of the whole burst (below), or an area (sky, foreground, water, subject, polygon, a mask cut with `segment_object` on the base) from one frame. Frames are aligned to the base; a frame of another view is refused, so no foreign skies. Edges mix over about 0.8 % of the long side. | Which frame or combination (mean, max, median, the light of some frames with the detail of all) each area comes from / `frame_blend`, fallback: same light: the mean of all frames; else land from the frame nearest middle grey, sky from the brightest one that does not clip it |
| multi | `prepare_hdr` | Prepare an HDR decision: per-frame thumbnails + motion map, exposure, clipped/crushed and motion fractions. | Merge mode, reference frame, deghosting and frames to exclude / `hdr`, fallback: radiance if EXIF exposures, middle exposure as reference, deghost when motion is found |
| multi | `merge_hdr` | Merge a bracket per plan (radiance merge or exposure fusion, deghosting), linear TIFF or preview. | Merge mode, reference frame, deghosting and frames to exclude / `hdr`, fallback: rule plan |
| multi | `prepare_focus` | Prepare a focus-stack decision: thumbnails + focus map (which frame each pixel comes from), coverage, sharpness, magnification (breathing), alignment quality; optional `areas` (see below) stored in the request and reused; a frame that supplies a whole area cannot be dropped. | Reference frame, frames to exclude, whether to align / `focus`, fallback: drop frames soft everywhere or misaligned; most magnified frame as reference |
| multi | `stack_focus` | Affine alignment (focus breathing) + sharpness map + pyramid blend, no hard seams or halos. Night stacks with different sky, light or people per frame use `areas`; if the alignment area does not align, the result is `rejected` and nothing is written. | Reference frame, frames to exclude, whether to align / `focus`, fallback: rule plan |
| multi | `prepare_panorama` | Prepare a panorama decision: estimated cameras (which frames connect, total field of view, pairwise confidence), a numbered contact sheet and a quick stitch per candidate projection (green box = auto crop) | Projection, frames to drop, wave correction, blend, exposure compensation and crop / `panorama`, fallback: plane up to 75 degrees, cylindrical for a wide row, else spherical; automatic crop |
| multi | `stitch_panorama` | Linear float stitch: rotation-only camera model (SIFT, bundle adjustment, wave correction), chosen projection, linear gain compensation, graph-cut seams, multi-band or feather blend, crop; `skyline: true` in the plan keeps seams from running along the skyline and matches ground and sky brightness apart when they differ (`ground_gains`); optional downscaled output and coverage mask. | Projection, frames to drop, wave correction, blend, exposure compensation and crop / `panorama`, fallback: rule plan |
| multi | `prepare_night_sets` | Prepare sorting an evening's files for `run_pipeline` `night_landscape`: contact sheet and per frame time, settings, brightness, detail, stars, whether the focus moved. | Which frames are the sky, the foreground (per focus position), darks and flats, and which are left out / `night_sets`, fallback: by settings, brightness, detail, stars and whether the focus moved |
| multi | `run_pipeline` | The technical steps of a multi-image job in one call: `hdr`, `focus`, `panorama`, `milky_way` (stack, light pollution, sky clean-up), `night_panorama`, `star_trails`, `night_landscape` (all files of an evening, see below); writes a linear TIFF ready for `prepare_edit`. Reports per step who decided, confidence and checks; an image only when something fired. `plans` gives your plan for single steps. | — |
| astro | `prepare_astro_stack` | Prepare an astro-stack decision: stretched contact sheet, reference frame + auto sky mask, per-frame stars / FWHM / elongation / background / noise, how many pixels a rigid registration misses in the centre, edges and corners (`registration`, on the frames that moved most), and checks (#83): `exposure_ev` (sky vs sequence median), `ground_shift_px` (tripod bumped), `ground_ev` / `glare_pct` (car lights, headlamps). `frame_masks` mask parts of single frames; the request lists which frames have masks. | Frames to reject, reference, rejection method, sky/ground split, horizon and sky registration / `astro_stack`, fallback: reject outlier frames; sigma clip; automatic sky mask; wide-angle registration when the rigid one misses the corners by 1 px |
| astro | `stack_astro` | Sky registered on stars (phase correlation + ECC, sky only) + sigma-clipped stack, ground stacked untracked, feathered blend; wide lenses (#78): one rotation and shift cannot align the corners, so with `registration: wide` in the plan the rotation is found on the star sphere through the lens (`lens`, default from EXIF, crop factor included) plus a smooth field of local shifts (refraction, distortion; needs `lumora[astro]`), and `registration` returns the worst star offsets before and after; optional separate sky/ground layers and the soft sky mask (`matte_path`, usable as `mask_path` of sky-only steps). Frames are held as float16 and computed in float32 strips, so memory does not grow with frame count. Uses the GPU by default when there is one (`device`: auto/cpu/cuda/mps, default `LUMORA_DEVICE`, else auto) and returns the `device` used. `frame_masks: [{frame, polygons: [[[x, y], ...]] (0..1) or mask_path}]` removes an area from one frame only: each overlap pattern is re-stacked without the masked frames and pasted back, identical to stacking without that frame inside the area and unchanged outside; at most 8 patterns; the reference cannot be masked. Masks use that frame's pixel coordinates; draw them a little larger in the sky. | Frames to reject, reference, rejection method, sky/ground split, horizon and sky registration / `astro_stack`, fallback: rule plan |
| astro | `align_sky` | Align frames of different cameras and lenses (rectilinear or fisheye, tracked or not) onto one sky by star patterns: per frame the refined lens (projection, focal length in pixels, distortion k1) and the rotation into the reference camera, written as JSON; frames sharing no stars with the rest are marked unsolved. Measures only; projection and focal length are inputs. | — |
| astro | `prepare_star_trails` | Prepare a star-trails decision: numbered contact sheet + a straight lighten of the whole sequence (sky tinted), per-frame sky background / stars / streaks, star motion between frames vs arc length per frame (gaps), hours and degrees captured. | Frames to drop, gap filling, levelling, fade (comet look), foreground source and horizon / `star_trails`, fallback: drop bright-sky frames; fill gaps when arcs do not join; level; median foreground |
| astro | `stack_star_trails` | Sky lighten stack: fills gaps with the rotation measured from stars, removes per-frame sky brightness changes, optional fade; ground from median / lighten / one chosen frame (light painting); each frame read once; optional growing-trails sequence for timelapse; `turned` = hours and degrees captured, `target_degrees` adds the shooting time a wanted angle needs. | Frames to drop, gap filling, levelling, fade (comet look), foreground source and horizon / `star_trails`, fallback: rule plan |
| astro | `review_meteors` | Judge candidates with a built-in model (no request folder) | Which detected streaks are meteors / `meteor_review`, fallback: length/straightness/frames rules |
| astro | `detect_meteors` | Find streaks in a sequence (each frame minus the median of its neighbours, long straight components); measure length / width / straightness / light curve / frames present; write a `meteor_review` request (stretched crops on numbered sheets). Full resolution in tiles by default, keeping only a few frames of luminance in memory; a second matched-filter pass finds faint thin meteors a few sigma above noise. Any sequence length (2+ frames use neighbours, a single frame needs `background_path`, e.g. a stack); the sky mask is relaxed by `horizon_margin` (default 3 % of height) so meteors at the horizon reach review. `detection` reports resolution, per-frame noise, candidates per pass and the `device`. The `device` argument overrides `LUMORA_DEVICE`; auto selects CUDA for frame medians when available and CPU otherwise. MPS can be requested explicitly. Optional radiant (#79): `plate_solve: true` sends a downscaled, sky-only, metadata-free 16-bit FITS stack to the user's own ASTAP or astrometry.net `solve-field` (subprocess), or pass `wcs_path`; the shower catalogue (IMO major showers, `shower` or chosen by capture date, with daily drift) places the radiant, and each candidate gets `radiant_offset_deg` and `direction_ok`. Without a solve, the intersection of streak lines (≥ 3 agreeing) is used, with a note in `radiant.warnings`. Each candidate also has `snr` and `taper` (ends dimmer than the middle: satellites ~0, meteors ≥ 0.3). `frame_masks` (as in `stack_astro`): streaks centred in a frame's mask are listed in `masked_out` and never composited. | What each streak is: meteor, plane, satellite or noise / `meteor_review`, fallback: length/straightness/frames/blink rules |
| astro | `prepare_meteor_composite` | Validate the AI's review (or apply the rule), draw all numbered candidates on the base image, measure how far a rigid registration misses in the corners, prepare the composite decision; each candidate has `snr`, `flux`, `radiant_offset_deg`, `direction_ok`. User `filters` are stored in the request and shown to the model as locked. | Which meteors to composite, blend mode, brightness and sky registration / `meteor_composite`, fallback: all meteors reviewed with confidence >= 0.5, lighten, brightness 1; wide-angle registration when the rigid one misses the corners by 1 px |
| astro | `composite_meteors` | Register selected meteors onto the base (usually the `stack_astro` result) by stars and add only the meteor itself (the frame minus its neighbours' median, original pixels inside the measured streak; nothing drawn), not that frame's sky or stars. Each frame is scaled to the base exposure by sky brightness, keeping meteors' relative brightness; the plan sets one global brightness; per-meteor `meteor_gains` are user-only and unaffected by it. Returns per-meteor measured and output flux. Wide-angle frames can go through the lens (`registration: wide`, as in `stack_astro`), scaled by the local change of area so each meteor keeps its total light. Filters (#62): `filters: {shower_only, radiant_tolerance_deg (default 10), min_length_px, min_snr, max_count (brightest N by flux), exclude_labels}` filter the plan's selection; user values are locked (`locked_filters`); `include_ids` / `exclude_ids` force keep / drop. Every dropped meteor has a reason in `dropped` (`off_radiant`, `wrong_direction`, `too_short`, `too_faint`, `label`, `max_count`, `user_excluded`); with an unknown radiant `shower_only` does nothing and says so. Nothing is filtered by default. | Which meteors to composite, blend mode, brightness and sky registration / `meteor_composite`, fallback: rule plan |
| astro | `prepare_milky_way` | Prepare a Milky Way decision: stretched photo with detected sky in red + the background to be subtracted, gradient strength (% of sky brightness), horizon dome strength `glow_pct`, `sky_source` (auto / all_sky / none), star count / density / FWHM. | Dome and gradient removal (degree, strength), star reduction, horizon and the prompt for the grading step / `milky_way`, fallback: remove gradient above 10 %; remove 70 % of a dome above 25 %; reduce stars 0.3 when dense; nothing without a sky |
| astro | `process_milky_way` | Sky only (#77): sky from the plan's horizon or detected (stars + brightness, per column); removes the local dome first (anisotropic model, smoothed treeline, cubic natural-sky fit by height, subtracted in the dome's own colour), then the overall gradient (robust polynomial), optional star reduction: all stars equally, or with `keep_bright_stars` > 0 (0..0.2 of detected stars, typically 0.01) the brightest stay as they are with a smooth falloff and the rest dim by `star_reduction`, only within each star's footprint (scaled by brightness and measured FWHM); sky between stars is bit-identical (part of #95). Optional `soft_star_glow` diffuses compact stars ranked by flux. Set `glow_strength`, `small_star_fade`, `bright_fraction`, `taper` and `flux_preserving` in the plan. Default off. The feather goes only into the ground, scaled by sky fraction; ground beyond it is bit-identical; with no sky found nothing changes and `warnings` says so. Returns `sky`, `foreground` (mean change %, chroma shift), `star_reduction`, `warnings`, optional background/star/mask layers, and `next`: `prepare_edit` with the plan's prompt. | Dome and gradient removal (degree, strength), star reduction, horizon and the prompt for the grading step / `milky_way`, fallback: rule plan |
| astro | `separate_stars` | Star separation (#65): classic white top-hat (no model) splits a night image into starless + stars, starless + stars == input; for viewing or exporting layers. To grade nebulae without touching stars, set `stars.separate` in the edit (`prepare_edit` / `submit_edit`): colour, HSL, grading and local adjustments then act on the starless layer, stars follow global tone and curve with their own `brightness`, `saturation`, `reduction`, and are added back. Returns both layer paths and the stars' share of light. | — |
| astro | `prepare_background` | Prepare a background extraction decision (#64) for any linear night image (`stack_astro`, `stitch_panorama`, `composite_meteors` outputs): stretched image with sampled sky in red + the surface to subtract, `residual_pct`, `vignette_estimate_pct`, sky fraction, empty-border fraction (panoramas); optional sky `mask_path`. | Whether and how strongly to remove the background, vignetting to divide out, areas never sampled (Milky Way core), smoothness, horizon / `background`, fallback: remove above 10 % residual; no vignetting division; nothing without a sky |
| astro | `remove_background` | Sky only: the sky is cut into a grid; each cell takes a star-rejected median (empty borders, ground and excluded polygons are not sampled); cells clearly above their neighbours (small nebulae, bright clouds) are replaced from neighbours; lightly smoothed, linearly extrapolated to the corners and bicubically upscaled, so it follows a dome into a corner. Vignetting is a separate multiplicative term (cos⁴ radial, robust lower-envelope fit per radius; corner domes are not vignetting), divided before subtracting. Ground beyond the feather and empty borders are bit-identical. Returns `residual_gradient_pct` before/after, `vignette_pct` removed, `warnings`; `save_layers` writes `<out>_background` and `<out>_mask.png`. | Whether and how strongly to remove the background, vignetting to divide out, areas never sampled, smoothness, horizon / `background`, fallback: rule plan |
| astro | `prepare_emission_nebulae` | Prepare an H-alpha decision (optional, off by default): stretched photo + denoised red-excess map (inside the guide only), its `snr`, guide source (none / file / survey), continuum fit R = aG + bB + c. | H-alpha strength (0 = off .. 8) / `emission_nebulae`, fallback: off without a guide or below SNR 3, else 4 |
| astro | `enhance_emission_nebulae` | Boost only the photo's own red excess (#84): continuum fitted on a ~1/4-size starless proxy by noise-whitened total least squares (warm nebulae, light pollution and residual domes go to 0), denoise radius grows with strength, weighted by the guide, sky mask (`mask_path` or `horizon`) and a height gate (`exclude_low`); added to R with a little G/B (deep red, not magenta/orange). The guide only says where: survey data (e.g. Finkbeiner 2003, user-downloaded, HEALPix NESTED galactic, `.npy` or `.fits`) is reprojected with a plate solution (`plate`) into a 0..1 weight and never written into pixels. Use after `process_milky_way`, before grading and meteor compositing. Returns strength, `snr`, `clip_pct` per channel, hue of the boost, `warnings` (strength > 6.5 or beyond the SNR looks painted); optional added layer. | H-alpha strength (0 = off .. 8) / `emission_nebulae`, fallback: off without a guide or below SNR 3, else 4 |
| astro | `prepare_sky_join` | Prepare joining a stacked (tracked) sky to a foreground shot on its own: both pictures, the detected sky in red, a first join, how far the camera moved, exposure difference, reach of the smeared land. | Where the sky sits, its brightness and colour against the land, the skyline when it is not found, and the crop / `sky_join`, fallback: place by the ridge seen in both, sky at the level of the foreground's own sky (held back when that lifts it by more than 3 stops), crop to where the sky reaches |
| astro | `join_sky` | One picture from `sky_path` (`stack_astro` with `separate_ground: false`, or its `<out>_sky` layer) and `ground_path` (one frame, `merge_hdr` or `stack_focus` output; same camera and lens, same size). Finds the camera's move from the ridge seen in both, follows the skyline to the pixel (trees included), removes the smeared land above it and gives the stars there their light back, brings the sky to the level of the foreground's own sky. Land away from the skyline is bit-identical. Writes `<out>_matte.png` (share of the new sky) for sky-only steps; `join` reports `moved_px`, `match_ev`, `reach_px`, `background_error_pct`, `filled_pct`, `uncovered_pct`, `crop`. | Where the sky sits, its brightness and colour against the land, the skyline when it is not found, and the crop / `sky_join`, fallback: place by the ridge seen in both, sky at the level of the foreground's own sky (held back when that lifts it by more than 3 stops), crop to where the sky reaches |
| timelapse | `prepare_timelapse` | Prepare a timelapse decision: sampled contact sheet + brightness/exposure curves, exposure jumps (`rounded_exposure_steps`: noted in EXIF but not in the pixels), jumps of the automatic white balance, EV range, camera shake. | Keyframes and range prompts, how much of the day-to-night change to keep, deflicker window, stabilisation / `timelapse`, fallback: even keyframes; keep half of a holy-grail ramp; stabilise on jitter |
| timelapse | `plan_timelapse` | Validate and save the plan; return keyframe files and their grading prompts (grade them with `prepare_edit` / `submit_edit`) | — |
| timelapse | `render_timelapse` | Interpolate keyframe grades across frames + exposure smoothing (deflicker / holy grail) + stabilisation; numbered frames, optional ffmpeg encode. Returns `exposure`: largest brightness jump and flicker before/after, burnt-out share, `warnings` with frame numbers, a chart and the curves (`exposure_check.jpg` / `.json` in the output folder); and `video`: size, fps, length and codec read from the finished file. See [Even light](#even-light-in-a-timelapse). `device` selects the shared render and brightness backend. Auto uses OpenCV translations; an explicit GPU also moves stabilisation warps to that device. | Keyframes, brightness ramp, deflicker window, stabilisation / `timelapse`, fallback: rule plan |
| export | `edit_render` | Render a state (default HEAD) as a full-size 16-bit TIFF or JPG/PNG. Options of the file, never of the edit: `color_space` (srgb, display-p3, adobe-rgb, rec2020; matching ICC profile, gamut mapped), `max_side`, `upscale` 2/4 (Lanczos held within its neighbours, marked in the file), `sharpen` for screen / glossy / matte, `hdr` (JPEG with an Ultra HDR / ISO 21496-1 gain map; the normal picture is unchanged), `strip_gps`. The position is kept unless the words of the photo name a nest, a den, an endangered species, ... or it lies in a private area of the config; `notes` says so. | — |
| export | `edit_export_many` | Export the current edit of many photos into a folder (`<name>.<format>`); one failure does not stop the rest. Same options as `edit_render`; `recipes` writes several versions at once (`<name>_<recipe>`): built-in `web`, `wide`, `print`, or `[export.recipes.*]` in `config.toml`. The whole batch reuses one render context (`device` overrides `LUMORA_DEVICE`, default auto) | — |
| export | `edit_export_layers` | A state as a layered 16-bit PSD for Photoshop: the photo before the edit, the global edit, each local adjustment with its mask (group "Local adjustments"), and `regions` (sky, foreground, any named mask) as cut-outs of the finished picture. Left as it is, the stack shows the finished picture. Needs the `psd` extra; `composite_meteors` writes one with `layers_path`, every meteor on its own layer. | — |
| export | `prepare_caption` | Suggest a title, caption and keywords from the preview; the suggestion is kept, not written. | Title, caption and keywords for the file; nothing is written before the user agrees / `caption`, fallback: no suggestion |
| export | `submit_caption` | Submit the suggestion for a prepare_caption request. It is kept, not written: show it to the user, then call set_caption. | — |
| export | `set_caption` | The words the user gave or agreed to; every later export carries them (XMP), with the author, copyright and contact of `[export]` in `config.toml`. | — |
| export | `soft_proof` | Colours of an edit a printer cannot reproduce (its ICC profile): share of the picture and a marked image; needs the `proof` extra. | — |
| export | `make_film_strips` | Join 1-72 finished photos into strips of 35 mm film (`rows`): holes, frame gaps, numbers, bar code and edge print of the film named (`films`: one, or one per strip; 28 films), and its colour and grain where the film library has them; `colour` in the result says how far to trust it. Wide photos give level strips, upright ones strips that run down, or level ones with `half_frame`. The person picks the film; the AI picks and orders the photos and says where to crop (`centres`). CLI: `lumora filmstrip` | — |
| export | `export_look_lut` | Bake the colour part into a .cube LUT. | — |

<!-- /tools -->

## Even light in a timelapse

`render_timelapse` measures every frame, wants a smooth curve and gives each frame the
exposure that puts it there, in linear light and before the grade.

- **Exposure steps.** With known exposures the scene's own light is the measured brightness
  plus the exposure; `keep_brightness_change` says how much of its change stays (the request's
  `camera_keep` is the value that follows the frames as shot). A camera in
  aperture priority changes its shutter without steps but writes thirds of a stop into the
  EXIF. Each noted step is compared with the pixels: a real one is used as noted, a rounded
  one becomes a gradual change. This check is always on.
- **`ignore_passing_lights`** follows the change of the typical pixel instead of the median
  of the frame, so headlamps or a cloud over part of the frame do not darken the rest.
  `reference_area` (`[left, top, right, bottom]`, fractions) measures one part only.
- **`limit_corrections`**: a correction does not push highlights over white and does not
  lift by more than two stops. It never darkens below the captured level, and it does not
  judge the grade; the check does.
- **`smooth_white_balance`**: every keyframe keeps the white it was graded with, and frames
  in between move gradually from one to the next. RAW files only (a JPEG does not say which
  white the camera used). An edit that sets `white_balance.temperature_k` is left alone.
- **The check** measures the rendered frames. What is burnt out in the file stays burnt out;
  the warning names the frames. It also says when the whole result stays dark, as RAW files
  without an edited keyframe do.

Off unless the plan asks for them, except in the rule plan. **Size and speed**: `max_side`
sets the size of the frames, `preset` the size of the video (`h265-4k` is 3840 wide,
`h264-1080` 1920 wide, the ProRes presets keep the frames' size; the height follows the
photos, 3:2 stays 3:2), `fps` the speed (default 25). Length = frames / fps.

## Star trail acceleration

`blend_frames` with a source `{"light": [i, ...]}` is for tripod bursts whose light changes from
frame to frame (a lamp moving through a night scene, passing clouds), where a mean would mix the
light. Every small patch is described by the few pictures all frames share; the chosen frames
decide how much of each is used, so their brightness, colour and shadows stay while noise, which
fits none of them, drops out. The noise is learned from the burst itself. `borrowed` reports
`noise_lowered` (times less grain), `own_pct` (share taken from the chosen frames directly because
only they show something there) and `stuck_pixels` (repaired). It needs 3 frames, better 8 or
more. A person who is only in the chosen frame normally comes out whole. If rock shines through
them, add their area from that frame, drawn tight: it keeps the grain of one frame. The moving sky
belongs in its own area with one frame as the source. About 4 s per megapixel for 54
frames on a 10-core CPU; frames are held as half floats (6 bytes per pixel each).

The automatic sky follows where stars pass (`sky: "stars"`), so trails also show through an arch
and stop at a steep rock, which one horizon per column cannot do. Colour and edges of the static
picture place the border. It needs at least 3 frames and dense stars; with fewer stars, or when a
large part of the sky has none (a cloud bank), the horizon of `sky_mask_from_motion` is used, as
with `sky: "horizon"`. A drawn `horizon` always wins. The same mask tells the levelling what the
sky is, so lamps on the ground do not change its brightness.

`turned` comes from the capture times: the sky turns 15.04 degrees an hour, so 110 degrees need
7.3 hours. It is left out when a frame has no capture time.

`stack_star_trails` reports the device used. Select it with `device`, then
`LUMORA_DEVICE`, or leave both unset for automatic GPU selection. Use `cpu`
for the NumPy reference implementation.

## Longer star trails than photographed

`stack_star_trails` with `extend_to_degrees: 110` writes a second picture next to the real one,
`<output>_extended_110deg`. The real stack at `output_path` stays as it is. Use it only when
the person asks for longer trails, and tell them that this picture is extended.

What is real: the stars, their colours and brightness, the circles they follow (lens and pole
are fitted from the stars), the sky glow and the ground. What is not: the added length. Where
the camera never saw a part of the circle, stars from another part at the same distance from
the pole are used again. Star cores that are burnt out in the photos take the blue or gold of
their own halo, so that long bright trails are not plain white. Trails stop at the skyline seen
in the ground picture, also when the sky mask has a soft edge. The result's `extended` says so
in numbers:

| Field | Meaning |
| --- | --- |
| `label` | the sentence to show with the picture. It is also written into the file's XMP and goes on into every export made from it |
| `photographed_degrees`, `extended_to_degrees` | what the camera recorded, and the drawn angle |
| `own_stars_pct`, `repeated_stars_pct` | share of the trail length drawn from stars the camera saw in that place of the sky, and from repeated ones |
| `exposure_ev` | how much the whole picture, ground included, was darkened so that long trails do not burn out |
| `lens_fit` | `residual_px`: median distance between predicted and found stars; `stars_found_again_pct`, `focal_px`, `pole_xy` |

Needs capture times, a camera that did not move, at least 2 degrees of turning and a
straight-line lens (no fisheye). The focal length is read from EXIF and otherwise found by the
fit. When the fit is poor, stars are too few, the angle is already reached, or more than 80 %
of the trails would be repeated stars, `extended` is `{"rejected": true, "reason": ...}` and
only the real stack is written. `fade` has no effect here: extended trails fade at both ends.
Up to 42 frames are read a second time.

The lens fit (`multi/sky_turn.py`) is small and kept apart, so that the lens model of the
multi-camera sky alignment can take its place later.

## Night focus stacks (`areas`)

Two frames taken minutes apart differ: the stars move, a headlamp lights only one, a person
may be in only one. `prepare_focus` and `stack_focus` take `areas` as mask images (white =
the area, same aspect as the photo, `invert: true` uses the black part). Every key is
optional; without `areas` the result is bit-identical to before.

| Key | Effect |
| --- | --- |
| `align: {path, invert}` | measure alignment only here, on what does not move in any frame (the ground). Patches inside are matched with local brightness and contrast removed, a translation + rotation + scale is fitted, and checked on the other half of the patches. If fewer than 60 % land within 1 px (at 2048 px long side), the stack is rejected |
| `exposure: {path, invert}` | measure per-channel gains here to match each frame to the reference; choose an area lit the same in every frame. Sharpness is then measured relative to local brightness, so lit areas are not mistaken for sharper ones |
| `take: [{frame, path, invert}]` | take this area whole from frame `frame` (index in `files`), drawn on that frame, with no blending; later entries win where they overlap |

`align` and `exposure` are read in reference-frame pixels; frames a few pixels apart can be
drawn on either. Nothing finds people automatically: masks come from the user or another
tool (e.g. `process_milky_way`'s `<out>_mask.png` is a sky mask; `invert` gives the ground).
The sky is also chosen per pixel and stars would double, so usually put the sky in `take`
from one frame:

```json
{"files": ["far.tif", "near.tif"], "output_path": "out.tif",
 "areas": {"align": {"path": "sky.png", "invert": true},
           "exposure": {"path": "unlit_hill.png"},
           "take": [{"frame": 0, "path": "sky.png"}, {"frame": 1, "path": "person.png"}]}}
```

The result adds `alignment` (per frame `residual_px` median check error, `agree_pct`,
`patches`, `scale`, `dx`, `dy`, `gain`) and `warnings` (the exposure area was not lit the
same; without `align`, whole-frame correlation below 0.8). `align: false` skips alignment
and the check.

## Culling a shoot (#50)

`cull_scan` → (`prepare_grouping_review` → `review_grouping`) → `prepare_cull_group` →
`cull_group`, repeated until `remaining` is 0 → `prepare_cull_picks` → `cull_picks` →
`cull_plan` / `cull_write`. The state is one file, `cull/catalog.json` in the folder's state
directory, so any AI or the person can stop and continue. Every decision records who made it
and why; `cull_undo` steps back.

- Technical scores are evidence, not the verdict: the rule fallback rejects only frames that
  are black, blown or without any focus. The AI may keep a softer frame for its moment.
- With faces, exposure and focus are judged on the faces, so a backlit portrait with a blown
  sky is not marked down (#183). Eyes are measured only when a face is large enough.
- With a bird (detector downloaded), its eye, head and body are measured at full resolution:
  `eye`, `body`, `sharp_part` (share of the bird that is sharp), blown feathers. The sheet shows
  the heads. By rule a sharp eye on a blurred body never wins a burst (#119).
- Photos the person decided are never changed; a model answer that contradicts one is
  refused with the frame named.
- `lumora cull FOLDER` runs the same steps by rule (or `--provider`) and prints one line per
  photo; `--write-xmp`, `--picks N` and `--plan` cover the rest.

## Previews and state records

Executing tools (`merge_hdr`, `stack_focus`, `stitch_panorama`, `stack_astro`,
`stack_star_trails`, `composite_meteors`, `process_milky_way`, `remove_background`,
`render_timelapse`) take `preview: {max_side, stretch}` (default 1600 px; night tools stretch
for viewing only), write `<output>_preview.jpg` next to the output (sRGB, no metadata; a
keyframe contact sheet `preview.jpg` for timelapse) and return `preview_path`, `images`
(shown directly by MCP clients) and `state`: `{tool, inputs, params, decided_by, plan,
outputs}`. The state is also recorded as a `merge` node in the output's session
(`record_tool_result`; `session_node` in the result), so grading the output continues from
it, and when the person gives a new prompt after seeing the intermediate result the AI
decides again from this record (see [ai-core.md](ai-core.md)). Timelapse outputs a folder
and has no session. `preview: null` writes no preview.

Over MCP every tool takes `images`: `auto` (default: images already sent in this server
process are not inlined again; `edit_checkout` / `edit_select` / `edit_undo` send none),
`none`, or `all`. Images not sent are listed by path in `unchanged_images` (#72). Images are also smaller:
`submit_edit` returns a 512 px look at each new state (full size in `preview_paths`);
`prepare_edit` sends 1024 px on the first look at a photo and 512 px after that (`max_side`
changes it), the same file the last `submit_edit` returned, so it is not sent again; the
starting point is the image from the first look. `edit_preview` takes `crop` (x, y, w, h in
0..1) to look at one region only; a crop outside the frame is rejected.

## Lens, perspective and fringes (#131, #127)

**Profile.** The edit of a RAW file starts with the lens's profile when the `lens` extra is
installed and the lens is in the lensfun database; cameras correct their own JPEGs, so other
files get one only through `lens_profile`. The search is strict: focal range, aperture and
generation of the name must match, otherwise nothing is applied and `note` says why. The
numbers are stored in the edit (`lens.profile`), so it renders the same on a computer without
the database. The AI cannot change lens corrections.

**Perspective.** `geometry.perspective_v` / `perspective_h` (-1..1, after rotation, before the
crop) undo converging lines; the frame is zoomed so no empty corners appear. Leaning trees look
like converging verticals to a measurement, so the rule corrects perspective only when asked.

**Fringes.** `lens.defringe_purple` / `defringe_green` (0..1) take the colour out of thin
purple or green bands beside strong edges, lightness kept. Anything wider than a fringe (a
flower, a leaf) and anything away from an edge is spared; `purple_hue_deg` / `green_hue_deg` set the
hue ranges and `defringe_mask` limits it to a named mask.

## Framing people (#139)

When a photo has faces, `prepare_framing` lists `people`: head box, which way the face is
turned, and where neck, elbows, wrists, knees and ankles would be for an upright adult
(estimated from the head size, there is no body model). A crop that goes through a whole face
is refused. `submit_framing`, `auto_framing` and `set_geometry` return `checks` for too little
or too much space above the head, a lower edge at a joint, and a turned face with little room
in front; these are advice, not errors. A crop set by hand stays locked as before.

## Dense bump clusters on the skin

Heals leave a dense field of bumps or pits alone: healed one by one it reads mottled. A plan
marks such a field in `retouch.skin_rebuild` (up to 8 areas, `{x, y, radius}` in 0..1, radius at
most 0.06 of the width, optional `strength`).

- On the skin only, the light under the field is made again from the skin round the bumps: an
  edge of light through it keeps its place and hardness, pores and hairs stay, and a bump's
  redness goes. Colour is rebuilt only under the bumps and spots of colour, and the texture
  is clipped to the clean skin at its own light level, so a sunlit side's sparkle keeps its
  whiteness and grain (e0e73: rebuilt everywhere, it left a flat grey disc).
- The area fades out over its outer third. It runs with the heals, on the whole frame.
- Mark only the field. Never cover an eye, a brow, the lips or the hairline.
- The session names, largest first (at most 16), the AI heals and the rebuild areas that lie on
  an edge of light ("look closely: ..."). There a heal or a rebuild can leave a round print: a
  disc evened out or with its own rim. No measure tells those from good ones (190 real heals
  measured), so look at exactly these enlarged with raised contrast, and move, shrink or drop
  any that shows.

## Light hair over the forehead

A fringe the colour of the lit skin (a blond fringe in warm light) was taken for skin, and the
skin steps blurred it. Hair over the forehead is found by its texture: many straight strands
running down the face, of the skin's colour, in a band at least 0.6 of the eye distance wide,
above the eyes, and everything above them to the hairline. It leaves the skin, face and
forehead masks and joins the hair mask. Dark hair is no skin already; lines across a bare
forehead and short hair at the temple are not a fringe.

## Pores and skin grain

`retouch.skin_refine` evens only skin rougher than the face's own, so a face that is coarse all
over keeps its pores. `retouch.pore_refine` (0..1, off by default) presses the pore band itself:
pores' dark holes and bright glints, and the speckle of oily glare.

- Only detail between about 1 px and 0.8 % of the face size is pressed. The face's light and
  shade, the glow of a cheek and the nose tip's highlight are coarser and stay. The skin's
  finest grain is finer and stays too, so the skin reads clear, not blurred.
- Line-like edges that stand out of the pores round them (the side of the nose, a crease) keep
  their band. So does what stands far out of the pores' usual spread (a highlight, a mole).
- Pore-sized colour dots fade toward the skin round them. `pore_refine_regions` sets the
  strength per region, apart from `skin_refine_regions`: on 9477 the nose tip's highlight lost
  13 % to skin_refine and 2 % to pore_refine, so the nose can keep skin_refine low and its
  pores pressed.

`retouch.skin_grain` (0..1) lays a fine, even luminance grain on the face's skin only. It gives a
smoothed or rebuilt patch back a clear texture. The grain is drawn from whole-image
coordinates, so tiles agree.

## Spots: look first, then heal

Finding a spot is measuring; whether it goes is a judgement. So a plan of an AI that turns
`retouch.blemish_removal` up heals nothing new: the result says how many spots wait, and
`prepare_blemishes` shows each one enlarged and numbered, as the photo has it. Those named in
`submit_blemishes` are healed as a state of their own; the others are remembered as left alone,
also when the spots are found again at another strength.

- A plan may still take heals back (a lower strength, 0, `heal_skip`).
- A built-in provider (`auto_edit`) is asked to pick in the same run; when none can, the rule
  heals what the detector is sure of.
- A person's own change (`edit_tweak`), synced settings and the rule heal at once, as before.
- More than 216 spots are picked in rounds.

The strengths of the face cleanup levels stand only in `lumora/library/portrait_look/cleanup_*`;
the AI's instructions quote those files.

## Kept moles

Heals leave a kept mole alone (`keep_moles`), but the skin steps (skin_refine, pore_refine,
micro dodge and burn, colour evening, skin_rebuild) still fade it: on 9476 a mole the
photographer wanted kept went from 44 to 37 levels. `retouch.keep_marks` (up to 32
`[x, y, radius]`, 0..1 of the width, radius at most 0.02) cuts a soft hole at each mark in the
face, skin and face-part masks, so those steps leave it as it is. Use the moles of
prepare_blemishes (or detect_blemishes' `kept_moles`) for the points.

## A hand on the face

The face and skin masks take a hand or finger lying over the face for face, so the face's
retouch would run over it (a greyish nail tip on 9362). A plan draws an outline round the part
on the face in `retouch.not_face` (up to 4 outlines of 3-16 points, x, y in 0..1).

- The outline is snapped to the hand's own edge, within 3 % of the face size of the line
  drawn (GrabCut on the area round it, at most 512 px, so previews and the full size agree).
- What it holds, nails included, leaves the face, the skin and the face's parts.

## Birds (#118-#121)

Once the object detector is there (`detect_objects` with `models: true`), a photo with a bird
has the local targets `bird`, `bird_head`, `bird_eye` and `background`. The eye is found without
a model; when no spot is convincing there is no head or eye mask, and `segment_object` with the
name `bird_eye` sets it by hand.

- `protect.feathers` (1 on photos with a bird) keeps feather hues within 10 degrees of their own,
  white feathers untinted and highlights below clipping; a plan may set it to 0 for a look.
- `deblur.amount` takes a slight, even movement (3-25 px) out of the bird. Length and direction
  are measured on the photo; a longer or unclear one is refused in `warnings`.
- Sharpening in a local adjustment never overshoots an edge by more than 7 % of its height.
- `prepare_framing` lists the bird's box, eye and gaze; `checks` tell when it has too little room
  in front. The rule crops only when the eye can go on a third with the whole bird in the frame.

## Clean sand and snow (part of #123)

`ground` takes tracks and marks off open ground that is too trodden to heal spot by spot.

- `ground.clean` (0..1) removes tyre tracks, footprints, stains and broken crust. The light on
  the ground, fine ripples, large dark things and their shadows stay, without a pale rim.
- `ground.debris` (0..1) also fills small dark bits. It takes small plants too, so use it only
  where there are none, or leave them out of the mask.
- `ground.mask` is the bare ground: a mask name (default `foreground`) or a drawn mask. Dunes with
  large ripples, plants and buildings are best left out. A plan may set it too: cut out boards,
  poles and branches with `segment_object` and subtract them: `{components: [{shape: {type:
  named, name: foreground}}, {op: subtract, shape: {type: named, name: board}}]}`.
- A warning lists the places where something that stood out went, and `prepare_review` enlarges
  the largest three (`close_why`: `removed`). It cannot tell a stain from a thing, and faint
  tracks go unlisted: look at each place.
- Photos over 2600 px are cleaned on a smaller copy and the change is carried over, so an export
  matches its preview.
- Real ground is replaced by made-up ground. The state's `warnings` say `ground rebuilt`: tell the
  photographer, because many contests and all documentary work forbid it.

## Two finishes: natural and crafted (part of #125)

The person says how far an edit goes; nothing guesses it from the photo.

- `finish: natural` (default): the photo keeps its own look and light. Few and small changes;
  every comparison with the camera's picture is checked.
- `finish: crafted` (`lumora ai prepare --finish crafted`, guide fragment `landscape/crafted`):
  a heavy, elaborate finish. The plan must start from a `light_design` (`light`, `first_look`,
  `quiet`, `depth`, `colour`) and may shape light. Differences from the camera that a look makes
  on purpose (darker, less or more colour, blacks) stay in `metrics` but raise no check; flat
  contrast, clipping, halos, banding, noise, colour casts and tilt still do.

The finish is stored with the state and inherited by later turns of that branch, so one photo
can carry both: prepare the second one with `from_node` at the root. The final review is told
which finish it judges, and the light design.

Light shaping (`EditParams.light`, `single/light.py`), all off by default:

| Parameter | What it does |
| --- | --- |
| `sculpt` 0..1 | dodge and burn along the light that is there, up to 1 stop; compared with surroundings of similar brightness, so no rim appears along a skyline; hue kept, lifting fades out near white |
| `haze` 0..1 | air between near and far: distant land takes the colour of the sky at the skyline, near land stays clear; uses the masks `sky` and `depth` (`compute_masks` with `models: true` gives real distances, the rule only height in the frame) |
| `rays` (up to 4) | beams from the bright openings of the picture, spreading away from a source at `x`, `y` (may lie outside); `aim_deg`, `spread_deg` and `mask` limit them; they take the colour of the lit haze. No opening, no beam |
| `glow` 0..1 | bloom around bright areas (Orton effect); deep shade keeps its depth and colour |

A natural plan that sends `light` has it dropped with a warning; by hand (`edit_tweak`) it works
in either finish. States with any of it are listed with `relit: true`, and exports carry a note
in their metadata that names what was used ("Light reshaped: glow, rays"), because some
competitions restrict added light.

## Metrics and checks (#73)

Executing tools and `submit_edit` return `metrics` and `checks`; the AI reads the numbers
first, then looks closely with `prepare_review` after every turn: before/after pairs, cut from a
2048 px render, of the light source and of the places with the strongest rims, new grain or
blotches and moved colour. It names the faults, repairs them and looks again. Metrics
are computed deterministically on a ≤512 px analysis copy: `tone` (luminance p1/p50/p99,
highlight/shadow clipping %, mean saturation; `submit_edit` adds `delta` vs the previous
state), `geometry` (residual horizon tilt, % of frame lost to rotation + crop), `stars`
(`stack_astro`: count, FWHM, elongation, FWHM growth vs reference), `merge` (% frames
rejected), `regions` and `mask` (`process_milky_way`: sky/ground L, a*, b*, noise, sky
clipping; mask coverage, edge ratio, confidence, uncertain band), `camera` (`submit_edit`:
contrast and colourfulness lost and middle tone darkened compared with the camera's own
rendering, the photo itself or a RAW's embedded JPEG; fires at > 8 %, > 10 %, > 0.06; measured where the camera did not clip; clipping is then judged by what the edit adds to the camera's, > 1 %, and for a JPEG, white the camera clipped that was pulled to grey, > 2 %), `blown_patch_pct` (the largest hole of flat white, up to 5 % of the frame, that the edit burnt among darker tones, with its middle in `blown_patch_at`; fires at > 0.15 %; a sky or scene graded to white as a whole does not count), `colour` (`submit_edit`, against the
start of the edit, on both finishes: `colour_push_pct`, how much more colourful the picture
became, fires at > 60 %; `white_cast`, the colour that white things outside the sky took on, in
CIELAB, fires at > 8, or `white_scene_cast` when most of the frame is white, at > 1.5; then `pushed_by` names the sections that did it, strongest first),
`artifacts` (`submit_edit`, against the start of the edit: `halo`
rims along edges in display levels, `speckle` (noise that decides for itself near the limit of
a colour, channel or luminance mask without `smooth`, measured on full-size pixels; fires at > 3
levels and names `speckle_local` and `speckle_at`), `banding_pct`, `noise_gain`, `cast` of neutral tones in
CIELAB; ordinary tone, colour and moderate clarity edits score 0-2 for `halo`, limit 5). All thresholds live in
one table, `THRESHOLDS` in `lumora/ai/checks.py`: e.g. highlight clipping > 1 %, star
elongation > 1.3, alignment residual > 1 px, horizon tilt > 1°, crop loss > 30 %, mask
uncertainty > 5 %. `alignment_residual` is the phase-correlation residual after alignment,
for tools that align frames.

## AI mode and rule confidence (#74)

`[ai] mode` in `config.toml` (or `LUMORA_AI_MODE`): `off` never asks a model (rules only, no
network, empty `build_chain`); `auto` (default) runs deterministic steps by rule; `review`
is `auto` plus a `review: {task, tool, reason}` on low-confidence steps naming the
`prepare_*` tool to let the AI decide; `ai` hands every decision point to the AI as before.
Executing tools decided by rule (no plan, no provider) return `confidence` (0..1); below 0.6
they continue with the rule result and add a warning naming the task and confidence. Tasks
with a confidence: `hdr` (0.9 when EXIF exposures are known and distinct, else
0.4–0.5), `astro_stack` (0.9 when ≤ 25 % frames are rejected and kept frames' FWHM
differ ≤ 1.3×, else 0.5), `panorama` (weakest link between frames; 0.4 with an
unconnected frame), `focus` (0.4 when a kept frame is misaligned), `background` and
`milky_way` (0.4 without a sky, 0.5 close to the trigger) and `framing` (from the line
measurement).

`run_pipeline` chains these steps. In `review` mode an unsure step returns `status: "paused"`
with a prepared request for that step; the same call with the answer in `plans` goes on from
there without repeating finished steps (kept in `<output>.steps/` until the run completes).

## Planned

| Category | Tool | AI decision point |
| --- | --- | --- |
| multi | HDR comparison with enfuse (#9) | — |
