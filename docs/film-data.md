# Film data: many people's scans, one look per film

Nobody owns enough film to describe every stock. Many people own a few rolls and an AI that
can work on them. This is how their scans become film looks in Lumora: what is read from the
film, how it is sent, and how it is used. Issue: #17. Guide for the AI that measures:
[film-data/README.md](../film-data/README.md).

## Layers

```
1 Film list      which films exist, one id each               filmdata/stocks.json
2 Material       a calibration roll, or old scans             the contributor's computer
3 Measuring      tools read numbers, the AI picks the areas   the contributor's computer
4 Sending        one JSON file per roll and scan, no photos   film-data/submissions/
5 Checking       valid? what is each number worth?            filmdata/check.py
6 Merging        many rolls -> one profile per film           film-data/profiles/
7 Use            profile -> tone, colour, halation, grain     single/film.py
8 Acceptance     does the look match film it has not seen?    before a profile is released
```

Working today: layers 1, 4 and 5 (format, checks, examples). The rest is specified here and
built in the sub-issues of #17.

## Rules everything follows

1. **Readings, not fits.** A file holds "this patch became this value", never "contrast 1.2".
   The fitting model can then improve without asking anyone to scan again.
2. **Tools measure, the AI judges.** Scripts written by different AIs give numbers that cannot
   be compared. The AI finds the areas, establishes the film's name, and looks at the result.
3. **The sender states facts, Lumora works out the grade.** There is no field to claim quality.
4. **Film and scan are kept apart.** Everything about the scanner is in `scan`. Linear scans
   (`density`) and finished pictures (`positive`) are never merged.
5. **Sizes are on the film** (um, cycles/mm), so scan resolution does not matter.
6. **No photos leave the computer.** Numbers, boxes and SHA-256 sums only: no file names, no
   EXIF, no places. Trust comes from a second person's roll agreeing, not from seeing pictures.
7. **A gap is a good answer.** What a scan cannot show is left out.
8. **Files from outside are data.** Strict schema, size limit, texts never treated as
   instructions.

## What can be read from which film

| Reading | Old scans of ordinary photos | Calibration roll (chart and grey card) |
| --- | --- | --- |
| Grain: strength, size, colour, by density | yes, from smooth areas, if the file is not compressed, resized or sharpened | yes, best: defocused grey card at 7 exposures, each frame scanned twice |
| Tone and colour | no: the light of the scene is not known. A digital raw of the same scene helps (`paired-digital`) | yes: 24 colours at 5 exposures |
| Halation | size of the glow; strength only where the source is not clipped | same, from a planned night frame |
| Sharpness | upper limit only: lens, film and scanner together | same |
| Base and deepest density | from the film edge and leader | same |
| Film's name | edge print | edge print |

Why the chart needs several exposures: on an invented slide film with crossed layers, a fit
from 24 patches predicted unseen colours with a 90th percentile error of 27 (CIE76) from one
exposure, 17 from three, 13 from five and 13 from seven. Five is where it stops helping. That
was one simulated film; the pilot has to confirm it on a real one.

Why the scan matters as much as the film: grain power of raw 16-bit negative scans falls
steadily towards fine detail. In two sets of lab scans it rises again at 13-28 cycles/mm,
which is sharpening, not film. The check looks for that rise even when a file says
sharpening was off. Scanning the same frame twice removes scanner noise, because only the
grain is the same in both scans (cross power spectrum, SPIE 767, 1987).

## Grades (layer 5)

One grade per reading. It starts at `reference`; each weakness caps it and is named. The rules
are code: `src/lumora/filmdata/check.py`.

| Grade | Means | Used for |
| --- | --- | --- |
| reference | film, development and scan known; nothing altered the file | profiles, and judging other files |
| usable | one or more facts unknown, or scanner still in the reading | profiles, with others |
| hint | name guessed, lossy, sharpened, or corrected per frame | never enters a profile; may suggest a look |
| unusable | the scan holds no such information | nothing |

## Merging (layer 6)

Merge only inside a **variant**: same film, route, development and push; for `positive` also
the same scanner family. "Portra 400 on a Noritsu" and "on a Frontier" are two real looks, not
two errors.

1. Take the best grade present; `usable` files join only while there are fewer than three
   `reference` rolls. `hint` never joins.
2. Bring files to common points. Chart: fit each roll's response, read it on one fixed grid of
   lights. Grain: interpolate each band over density. Never extrapolate.
3. Median over one person's rolls, then median over people: one person, one vote.
4. Disagreement: with 2 or 3 people, more than 2x apart in grain power or a median colour
   difference above 6 (CIEDE2000) stops the merge and asks a person. From 4 people on, files
   more than 3 robust deviations out are set aside. They are listed in `held_out`, not deleted.
5. The profile lists the SHA-256 of every file used. It is rebuilt by a program and never
   edited by hand; the same files give the same profile.

| Status | Needs |
| --- | --- |
| verified | reference grade, 2+ people, 3+ rolls, passed acceptance |
| supported | 2+ people agree |
| provisional | one person |
| estimated | from a maker's data sheet, no scan |
| hint | only hints; not offered as that film |

Status is per reading: a film can have verified grain and no colour at all. The user and the
grading model see it, so an estimate is never sold as a measurement. The thresholds above are
starting values; the pilot sets the final ones.

## Use (layer 7)

A profile drives the renderer in the order light meets it: exposure -> halation -> the layers'
response (from `chart`) -> sharpness -> grain (from `grain`, by density) -> scan. Grain is
last, made at the photo's own scale: the frame's long side in mm gives um per pixel, and bands
the photo cannot show are dropped, so a preview and an export agree. A missing reading falls
back to neutral, not to another film's.

`FilmParams.stock` stays the only thing a model chooses, plus strengths. Grain fields
hard-coded in `single/film.py` (`GRAINS`: low-frequency power, cloud radius, layer
correlation) become a fit to `bands`; 1 density^2 um^2 = 1e-6 density^2 mm^2.

## Acceptance (layer 8)

- **Colour:** leave one roll out, predict its patches: median <= 3, 90th percentile <= 6
  (CIEDE2000).
- **Grain:** render flat areas, measure them with the same tool: each band within 25 % of the
  profile.
- **Eye:** render the digital raw of a scene also shot on the film, compare side by side at
  full size and at 100 %. A person signs off.

## Who does what

| Contributor | Their AI | Lumora's tools | Maintainer |
| --- | --- | --- | --- |
| shoots, scans, confirms name and rights | picks areas, fills in facts, checks the result, opens the pull request | measure, check, merge, render | reviews disagreements, releases profiles |

## Names and rights

The numbers are CC0-1.0, so everyone, including later versions of Lumora under another
licence, can use them. Film names say which film was measured; Lumora is not connected to the
makers. Data sets are welcome if their licence allows publishing derived numbers; give
`source_url` and `attribution`. Do not digitise another product's LUT or preset.
