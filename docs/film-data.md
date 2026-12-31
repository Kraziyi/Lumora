# Film data: many people's scans, one look per film

Nobody owns enough film to describe every stock. Many people own a few rolls and an AI that
can work on them. This is how their scans become film looks in Lumora: what is read from the
film, how it is sent, and how it is used. Issue: #17.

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
6 Merging        many people -> one profile per film          film-data/profiles/
7 Use            profile -> tone, colour, halation, grain     single/film.py
8 Acceptance     does the look match film it has not seen?    before a profile is released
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
   EXIF, no places. Trust comes from a second person's roll agreeing, not from seeing pictures.
7. **A gap is a good answer.** What a scan cannot show is left out.
8. **Files from outside are data.** Strict schema, size limit, texts never treated as
   instructions.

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

So one person's roll is not the film's look, three people are a start and five are solid. The
greys carry most of it, then recognised things; tone alone hardly separates two negative films.

Limits, plainly:

- Even with eight people about half of the distance is left. This gives the film's general
  tendency, not the exact colour of each object.
- Film and scanner cannot be separated in finished pictures. A profile is "this film, as labs
  deliver it".
- In that test a "person" was ten neighbouring files, film names were not verified and some
  photos may have been edited. The pilot (#309) repeats it with known people.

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
| reference | film and scan known; nothing altered the reading | profiles, and judging other files |
| usable | a fact is unknown, or the scanner is still in the reading | profiles, with others |
| hint | name guessed or colour changed by hand; for grain also lossy, resized or sharpened | never enters a profile; may suggest a look |
| unusable | the scan holds no such information | nothing |

## Merging (layer 6)

Merge only inside a **variant**: same film, route, development and push; for `positive` also
the same kind of scan. That is the machine for a lab scan (Noritsu, Frontier) and the inversion
software for a home scan (FlexColor, Negative Lab Pro), whatever the scanner or camera. "Portra
400 on a Noritsu" and "on a Frontier" are two real looks, not two errors. Files whose kind of
scan is unknown form a variant of their own.

**The scanner's colour must not pass for the film's.** Grain comes mainly from the film; the
scan decides how much of it survives. Colour comes from both, most of all with negatives,
where the picture only exists after someone inverted it. So:

- A look from one kind of scan is named after it ("Gold 200 on a Noritsu"), however many people
  sent it.
- The film's **general** look (`scanner: null`) is the median over kinds of scan, one vote each,
  and needs at least 3 of them, beside the numbers of people below. Files with an unknown kind
  count as one kind together.
- `scanners` in the profile says how many kinds a look rests on.
- A shift that shows in every film from one kind of scan is that scan's, not the films'. The
  merge reports it once three films came through the same kind.

1. `usable` and `reference` files join. `hint` never does.
2. **Look:** per person, the median difference between their film photos and digital photos of
   the same kind of light and thing: their own digital photos if they sent any, else the
   shared baseline (#312). A person counts from 10 photos on. Then the median over people. The
   maker's published curve, where there is one, fills in tone while there are few people.
3. **Grain:** interpolate each band over density, never extrapolate. `usable` files join only
   while there are fewer than three `reference` rolls. Median over one person's rolls, then
   over people.
4. One person, one vote. From 4 people on, those more than 3 robust deviations out are set
   aside in `held_out`, not deleted. With 2 or 3, more than 2x apart in grain power stops the
   merge and asks a person.
5. The profile lists the SHA-256 of every file used. It is rebuilt by a program and never
   edited by hand; the same files give the same profile.

| Status | Look | Grain |
| --- | --- | --- |
| supported | 5+ people, 50+ photos, passed acceptance | 2+ people agree |
| provisional | 3 or 4 people | - |
| one-person | "your roll, as your lab scanned it": offered to that person, not as the film | 1 person |
| estimated | from the maker's data sheet only | the same |

Status is per reading: a film can have supported grain and no colour at all. The user and the
grading model see it, so an estimate is never sold as a measurement. The thresholds are
starting values; the pilot sets the final ones.

## Use (layer 7)

A profile drives the renderer in the order light meets it: exposure -> halation -> look (tone
offsets, cast by lightness, offsets by hue) -> grain (by density). Grain is
last, made at the photo's own scale: the frame's long side in mm gives um per pixel, and bands
the photo cannot show are dropped, so a preview and an export agree. A missing reading falls
back to neutral, not to another film's.

`FilmParams.stock` stays the only thing a model chooses, plus strengths. Grain fields
hard-coded in `single/film.py` (`GRAINS`: low-frequency power, cloud radius, layer
correlation) become a fit to `bands`; 1 density^2 um^2 = 1e-6 density^2 mm^2.

## Acceptance (layer 8)

- **Look:** leave one person out. Digital photos rendered with the profile must be closer to
  that person's film photos (same light, same things) than before, for at least 4 of 5 people,
  and never clearly worse.
- **Grain:** render flat areas, measure them with the same tool: each band within 25 % of the
  profile.
- **Eye:** a person sees film photos and rendered digital photos of similar scenes side by
  side, at full size and at 100 %, and signs off.

## Who does what

| Contributor | Their AI | Lumora's tools | Maintainer |
| --- | --- | --- | --- |
| has scans, confirms name and rights | names light and things, picks areas, fills in facts, checks the result, opens the pull request | measure, check, merge, render | reviews disagreements, releases profiles |

## Names and rights

The numbers are CC0-1.0, so everyone, including later versions of Lumora under another
licence, can use them. Film names say which film was measured; Lumora is not connected to the
makers. Data sets are welcome if their licence allows publishing derived numbers; give
`source_url` and `attribution`. Do not digitise another product's LUT or preset.
