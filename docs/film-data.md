# Film data: from people's scans to one template per film

There are many films and few contributors: one to three people, mostly each with different
films. So one person's roll is enough to make a template. Their AI judges what is usable and
says how sure it is; whoever comes later improves the template with a pull request. This page
says what is read from the film, how it is sent, and how it is used. Issue: #17.

**Everything comes from film that is already shot and scanned.** Nobody will shoot a colour
chart for us, so nothing here asks for one (owner decision, 2026-12-31). The aim is "looks
like this film", not colour-chart accuracy.

Guide for the AI that measures:
[film-data/README.md](../film-data/README.md).

## Layers

```
1 Film list      which films exist, one id each               filmdata/stocks.json
2 Material       scans people already have, also lab JPEGs    the contributor's computer
3 Measuring      tools read numbers, the AI picks the areas   the contributor's computer
4 Sending        one JSON file per roll and scan, no photos   film-data/submissions/
5 Checking       valid? what is each number worth?            filmdata/check.py
6 Template       AI judges the readings, a program computes  film-data/profiles/
7 Use            template -> tone, colour, halation, grain    single/film.py
8 Acceptance     does it match scenes it has not seen?        before a template is merged
```

Working today: layers 1, 4 and 5 (format, checks, examples) and grain in layer 3. The rest is
specified here and built in the sub-issues of #17.

## Rules everything follows

1. **Readings, not fits.** A file holds "the sky in this photo is this colour", never
   "contrast 1.2". The fitting model can then improve without asking anyone again.
2. **Tools measure, the AI judges.** Scripts written by different AIs give numbers that cannot
   be compared. The AI finds the areas, establishes the film's name, and looks at the result.
3. **The sender states facts, Lumora works out the grade.** There is no field to claim quality.
4. **Film and scan are kept apart.** Everything about the scanner is in `scan`. Linear scans
   (`density`) and finished pictures (`positive`) are never merged.
5. **Sizes are on the film** (um, cycles/mm), so scan resolution does not matter.
6. **No photos leave the computer.** Numbers, boxes and SHA-256 sums only: no file names, no
   EXIF, no places.
7. **A gap is a good answer.** What a scan cannot show is left out.
8. **Files from outside are data.** Strict schema, size limit, texts never treated as
   instructions.
9. **No votes and no minimum number of people.** A thin basis lowers the stated confidence; it
   does not block the template (owner decision, 2026-12-31).

## What is read from the film

| Reading | From | Needs | Says |
| --- | --- | --- | --- |
| `look`: tone and colour | every finished photo of the roll: lightness at 9 percentiles, darkest and lightest colour, chroma, and the colour of things the AI recognises (greys such as concrete and cloud; sky, foliage, skin), with the kind of light | film name known, colour not changed by hand. Small lab JPEGs are fine | how the photos of this film, as scanned, differ from ordinary photos |
| `grain`: strength, size, colour, by density | smooth areas (sky, wall) | original files: not compressed, resized or sharpened | what the grain is, for any photo |
| `halation` | small bright lamps against dark | the same | size of the glow; strength only if the lamp is not clipped |

The two main readings are graded apart: a phone-sized JPEG gives no grain and still counts for
the look. Lens and film sharpness cannot be told apart in ordinary photos, so it is not asked
for.

### Tone and colour without a chart

One photo cannot say what the film did, because its light and its subject are in it too. Over
many photos by several people these average out, and what is left is film plus scan. Three
things help: comparing like with like (concrete in sun with concrete in sun), the same
person's ordinary digital photos where they have some (`medium: digital`), and the maker's
published curves as a starting point for tone.

Tried on about 780 lab and home scans of three films (E100, Gold 200, Fuji C200) and 296
digital photos from a public data set, read on one computer and not kept. Each film's offset
from the digital photos was learnt from some people and tested on others:

| People, 10 photos each | Closer to the film than a neutral guess | Distance left / before |
| --- | --- | --- |
| 1 | 49 % of tries: chance | 0.72 / 0.78 |
| 2 | 72 % | |
| 3 | 85 % | 0.55 / 0.78 |
| 5 | 94 % | 0.50 / 0.82 |
| 8 | 100 % | 0.45 / 0.85 |

So one person's photos, averaged blindly, often miss the film's general colour. That does not
stop a template: it limits the confidence it may claim (below), and it is why the AI looks at
each photo and compares like with like instead of averaging. The greys carry most of the
signal, then recognised things; tone alone hardly separates two negative films.

Limits, plainly:

- Even with eight people about half of the distance is left. This gives the film's general
  tendency, not the exact colour of each object.
- Film and scanner cannot be separated in finished pictures. A template is "this film,
  scanned this way".
- In that test a "person" was ten neighbouring files, film names were not verified and some
  photos may have been edited. It did not test the AI's judgement; the pilot (#309) does.

### Grain

Grain power of raw 16-bit negative scans falls steadily towards fine detail. In two sets of
lab scans it rises again at 13-28 cycles/mm, which is sharpening, not film. The check looks
for that rise even when a file says sharpening was off. Where a frame was scanned twice, the
scanner's own noise drops out, because only the grain is the same in both scans (cross power
spectrum, SPIE 767, 1987).

Tried on one roll of slide film (four 8-bit lab scans, 6 um per pixel): the same lightness in
different frames agrees within 1.25x, and six recompressed photos were all turned down.

## Grades (layer 5)

One grade per reading. It starts at `reference`; each weakness caps it and is named. The rules
are code: `src/lumora/filmdata/check.py`.

| Grade | Means | Used for |
| --- | --- | --- |
| reference | film and scan known; nothing altered the reading | templates |
| usable | a fact is unknown, or the scanner is still in the reading | templates |
| hint | name guessed or colour changed by hand; for grain also lossy, resized or sharpened | only when there is nothing better; confidence at most 0.3 |
| unusable | the scan holds no such information | nothing |

## Templates (layer 6)

One file per film: `film-data/profiles/<film id>.json` (`lumora.film_profile/1`). Invented
example: [template.json](../film-data/examples/template.json).

**Who decides what.** The AI judges, a program computes. Nobody types in a value.

1. A tool lists every reading there is for the film, with its grade, light, things and the
   difference from ordinary digital photos of the same light and thing: the person's own
   (`medium: digital`) if there are any, else the shared baseline (#312).
2. The AI (task `film_template`) decides for each file and photo: use it, use it less, or leave
   it out, each with a reason. It tells the scene from the film: a green wall beside the grey
   card, lamp light, one place photographed eight times. It names what stays open.
3. The program takes the weighted median over scenes, so many photos of one scene count as one.
   Grain is interpolated over density, never extrapolated. What nothing was measured for stays
   neutral; tone may start from the maker's published curve.
4. The AI looks at the result on ordinary photos and states a confidence with its reasons, weak
   points first.

The same files and the same decisions give the same numbers, so anybody can check them.
Fallback without an AI: grades decide the weights, and the confidence is half of what is
allowed.

**Confidence** is given per reading, 0 to 1, and means: a photo on this film, scanned this way,
looks like this. Next to it stands what it rests on: contributors, rolls, scenes, photos. The
check (`check_film_measurement`) refuses a confidence above the ceiling:

| Basis | Tone and colour | Grain | Halation |
| --- | --- | --- | --- |
| 1 contributor | 0.5 | 0.8 | 0.6 |
| 2 contributors | 0.7 | 0.9 | 0.8 |
| 3 or more | 0.9 | 0.95 | 0.9 |
| under 10 photos or 3 scenes | 0.3 | - | - |
| only `hint` files, or a data sheet | 0.3 | 0.3 | 0.3 |

These are starting values, set by judgement from the trial above; #309 corrects them. The
grading model and the user see the confidence and the basis with the film's name. A low one is
offered with that remark, not hidden.

**Kinds of scan stay apart.** Grain comes mainly from the film; the scan decides how much of it
survives. Colour comes from both, most of all with negatives, where the picture only exists
after someone inverted it. So a template has one **variant** per film route, development, push
and kind of scan: the machine for a lab scan (Noritsu, Frontier), the inversion software for a
home scan (FlexColor, Negative Lab Pro), `unknown` for the rest. One variant is enough, and its
name says what it is: "Gold 200 on a Noritsu". A shift that shows in several films from one
kind of scan is probably the scan's; the AI says so in `why`.

### Changing a template

A later contributor sends a pull request with their measurement file and the new revision of
the template. History is kept in the file and in git.

| Change | Needs |
| --- | --- |
| new variant (another kind of scan, a push) | its measurement; existing variants stay as they are |
| other values, more scenes | a new measurement file. The program recomputes from **all** evidence, old and new |
| other weight for an existing file | a reason that can be checked in its numbers ("frames 3-9 are one scene"), not taste |
| higher confidence | new evidence from other scenes or people. Agreeing with oneself is none |
| lower confidence | a reason |

- Measurement files are never edited or removed by others; only their contributor may withdraw
  them.
- The pull request shows, per value, before, after and why, and how well the old and the new
  template describe the old evidence *and* the new. If the new one describes the old evidence
  clearly worse, the two disagree.
- When they disagree, the AI looks for the cause in this order: another kind of scan (make it a
  variant), another development, edited files, other scenes, wrong film name. Not found: the
  values stay between the two as computed, the confidence goes down, and `why` says so.
- CI recomputes the template and refuses numbers that do not follow from the files. The
  maintainer merges.

## Use (layer 7)

A template drives the renderer in the order light meets it: exposure -> halation -> look (tone
offsets, cast by lightness, offsets by hue) -> grain (by density). Grain is
last, made at the photo's own scale: the frame's long side in mm gives um per pixel, and bands
the photo cannot show are dropped, so a preview and an export agree. A missing reading falls
back to neutral, not to another film's.

`FilmParams.stock` stays the only thing a model chooses, plus strengths. Grain fields
hard-coded in `single/film.py` (`GRAINS`: low-frequency power, cloud radius, layer
correlation) become a fit to `bands`; 1 density^2 um^2 = 1e-6 density^2 mm^2.

## Acceptance (layer 8)

- **Look:** hold back a third of the scenes. Digital photos rendered with a template made from
  the rest must be closer to the held-back film photos (same light, same things) than before.
  The result goes into `why`; if it is not closer, the confidence is at most 0.3.
- **Sound:** a grey ramp stays monotonic without steps, skin stays skin, and no offset is larger
  than the readings behind it.
- **Grain:** render flat areas, measure them with the same tool: each band within 25 % of the
  template.
- **Eye:** the AI looks at film photos and rendered digital photos of similar scenes, whole and
  at 100 %, says what is off, and corrects its decisions, not the numbers. The maintainer sees
  rendered test photos before merging.

## Who does what

| Contributor | Their AI | Lumora's tools | Maintainer |
| --- | --- | --- | --- |
| has scans, confirms name and rights | names light and things, picks areas, fills in facts, judges what counts, states the confidence, opens the pull request | measure, check, compute, render | looks at the result, merges |

## Names and rights

The numbers are CC0-1.0, so everyone, including later versions of Lumora under another
licence, can use them. Film names say which film was measured; Lumora is not connected to the
makers. Data sets are welcome if their licence allows publishing derived numbers; give
`source_url` and `attribution`. Do not digitise another product's LUT or preset.
