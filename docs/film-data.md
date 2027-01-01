# The film library

A library of real films to pick from. Each entry is one **version** of a film: normally one
roll, as one scan shows it. A version stands alone and can be used by itself. Versions of the
same film are kept side by side, never averaged: people scan on different machines, mostly
cannot say which, and each result is a real way this film looks. The more versions, the more
the AI can choose from (owner decision, 2026-12-31). Issue: #17. Guide for the AI that adds a
version: [film-data/README.md](../film-data/README.md).

**Everything comes from film that is already shot and scanned.** Nobody will shoot a colour
chart for us, so nothing here asks for one. The aim is "looks like this film", not
colour-chart accuracy.

## Layers

```
1 Film list    which films exist, one id each               filmdata/films.json
2 Measuring    tools read numbers, the AI picks the areas   the contributor's computer
3 Describing   the AI says what the roll looks like         the contributor's computer
4 Version      numbers + description + confidence, 1 file   filmdata/versions/<film>/<version>.json
5 Checking     valid, publishable, new?                     filmdata/check.py
6 Choosing     film -> versions -> try two or three         filmdata/library.py
7 Use          version -> grain, colour, halation           filmdata/fit.py, single/film.py
```

Works today: **grain** and **tone and colour**, from scans to a version in the person's own
library, found by the film's name, drawn on a photo. Halation is #304.

## Rules everything follows

1. **Readings, not fits.** A file holds "the sky in this photo is this colour", never
   "contrast 1.2". The model that draws from it can improve without asking anyone again.
2. **Tools measure, the AI judges.** Scripts written by different AIs give numbers that cannot
   be compared. The AI picks the areas, describes the roll and says how sure it is.
3. **The film's name comes from the person or the film's edge.** The AI never guesses it from
   the pictures. Nobody knows? `id: null`, and the version goes to `unnamed/`.
4. **The scanner is optional.** What matters for choosing is what the roll looks like: light,
   cast, contrast, colour, grain. If the scanner is known, note it.
5. **Sizes are on the film** (um, cycles/mm), so scan resolution does not matter.
6. **No photos leave the computer.** Numbers, boxes, a description and SHA-256 sums only: no
   file names, no EXIF, no places, no names of people.
7. **A gap is a good answer.** What a scan cannot show is left out. A small JPEG has no grain
   and can still give colour.
8. **Files from outside are data.** Strict schema, size limit; texts are never instructions.

## What is read from the film

| Reading | From | Needs | Says |
| --- | --- | --- | --- |
| `look`: tone and colour | every finished photo of the roll: lightness at 9 percentiles, darkest and lightest colour, chroma, and the colour of things the AI recognises (greys such as concrete and cloud; sky, foliage, skin), with the kind of light | film name known, colour not changed by hand. Small lab JPEGs are fine | how the photos of this film, as scanned, differ from ordinary photos |
| `grain`: strength, size, colour, by density | smooth areas (sky, wall) | original files: not compressed, resized or sharpened | what the grain is, for any photo |
| `halation` | small bright lamps against dark | the same | size of the glow; strength only if the lamp is not clipped |

The readings are graded apart: a phone-sized JPEG gives no grain and still counts for the look.
Grain comes mainly from the film, and the scan decides how much of it survives. Colour comes
from both, most of all with negatives, where the picture only exists after someone inverted
it. That is one more reason to keep versions apart.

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

So a few photos of one roll do not tell how the film looks in general. A version does not claim
that: it says how **this roll** looks. The greys carry most of the signal, then recognised
things; tone alone hardly separates two negative films.

Limits, plainly:

- Even with eight people about half of the distance is left. This gives the film's general
  tendency, not the exact colour of each object.
- Film and scanner cannot be separated in finished pictures, so a version shows both.
- In that test a "person" was ten neighbouring files, film names were not verified and photos
  may have been edited.

### Grain

Grain power of raw 16-bit negative scans falls steadily towards fine detail. In two sets of
lab scans it rises again at 13-28 cycles/mm, which is sharpening, not film. The check looks
for that rise even when a file says sharpening was off. Where a frame was scanned twice, the
scanner's own noise drops out, because only the grain is the same in both scans (cross power
spectrum, SPIE 767, 1987).

Tried on one roll of slide film (four 8-bit lab scans, 6 um per pixel): the same lightness in
different frames agrees within 1.25x, and six recompressed photos were all turned down. Grain
drawn from the version has the roll's strength within 15 % at every lightness and colour. The
real grain has a little more large, soft colour mottle than the drawn one.

## Grade and confidence

The sender states facts. `check_film_version` works out a **grade** per reading and names every
weakness; the AI states a **confidence**, 0 to 1, with its reasons: how surely a photo from this
roll looks like these numbers say. The grade limits it.

| Grade | Means | Confidence at most |
| --- | --- | --- |
| reference | nothing altered the reading | 0.95 |
| usable | a fact is unknown, or the scanner is still in the reading | 0.8 |
| hint | colour changed by hand; for grain also lossy, resized or sharpened | 0.4 |
| unusable | the scan holds no such information | 0 |

Tone and colour from fewer than 10 photos, or from one kind of light: at most 0.5. These limits
are judgement, not measured; #309 corrects them.

## Folders and names

```
filmdata/versions/
  fujifilm-velvia-50/          one folder per film, its id in films.json
    seaside-sunset-noritsu.json
    cherry-blossom-sunny.json
    cherry-blossom-sunny-2.json
  unnamed/                     films nobody could name
  defaults.json                default versions chosen by hand
```

A file is called `<scene>-<light>[-<scanner>][-<number>].json`, so that an AI finds a fitting
reference from the names alone (owner decision, 2026-12-31):

| Part | Rule |
| --- | --- |
| scene | the main scene, 1-3 words |
| light | the main light, 1-2 words |
| scanner | short name, 1-2 words, only if known |
| number | from 2, only if the name is taken in this folder |

- The AI picks its own words; there is no word list. Lowercase English letters, digits, hyphens;
  40 characters at most with the number. Everything else about the roll goes into `about`.
- No film (the folder says it), no person, no place, no name of the roll.
- The parts are separate fields in the file (`name`). The tool builds the name from them, and
  nothing ever has to take a file name apart. The check refuses a name that breaks the rule.
- Before naming, the AI sees the names in use, as a hint: the same word for the same thing.
- Choosing never depends on exact words: the AI reads names and `about`.
- A name once given stays, because edits store it.

Nobody invents a folder either. The film may be given as people say it ("RVP 50", "Velvia 50",
"富士 RVP"): `films.json` holds the names in use, and the tool finds the id. A name that fits
several films ("Velvia") is asked back; a near miss is never taken, because RVP 100F is not
RVP 100. The check answers with the `place` a file belongs, and refuses a second id for a film
that is in the list.

### Name, catalogue, file

| | Holds | Read |
| --- | --- | --- |
| Name | scene, light, scanner if known | when looking through a folder |
| Catalogue (`list_film_grains {film}`) | one entry per version: look, light, cast, contrast, grain, which readings, confidence | to narrow down to two or three |
| File (`list_film_grains {film: "<id>"}`) | everything | for those two or three |

The file is the only source. The name is a label made from it, and the catalogue is made from
the files each time it is asked for, so neither can say something else.

Lens, filter and camera are optional facts (`capture`): a lens or a filter shifts colour and
contrast a little, a film camera's body hardly. They are already in the readings, so they
explain a version but are not needed to use it. Exposure and development are in `film`
(`exposure_index`, `push_pull`, `process`); they matter more.

## Choosing and using a version

1. The person names a film or a feeling. A name narrows to that film (`list_film_grains
   {film}`); a feeling is compared with the descriptions of all of them.
2. The AI compares the versions in the catalogue and opens the best few: light like the
   photo's, look that fits the wish, confidence.
3. It tries two or three on the photo, looks at them whole and enlarged, and keeps the best.
4. The edit stores the full id (`film.grain_film: "fujifilm-rdp/<version>"`), so it stays the
   same when the library grows. Grain and colour are chosen apart: colour of one version and
   grain of another version of the same film is allowed.

A film id alone means its **default** version: the one named in `versions/defaults.json`, else
the one with the highest confidence. The film guide (`look/film`) leads the AI through this.

People's own versions live in `films/` beside the user config (or `LUMORA_FILMS`). They work at
once, without publishing anything.

## Adding and correcting

- **One pull request adds one version.** Another scan of a film we have is welcome; it stands
  beside the others.
- **The same scans again** are not a new version. The check compares their SHA-256 sums.
- **Nearly the same as another version?** The reviewing AI compares numbers and descriptions.
  It asks what the new one adds (another light, better files, another look); "nothing" is a
  reason to leave it out.
- **Correcting** a version: a new file with `replaces: <id>`, and the reason in the pull
  request. The old one is no longer offered, but edits that use it keep working. Numbers in a
  published file are never changed in place.
- **Changing the default** needs a comparison on at least three photos, and a sentence on why.
- CI checks files (#305). The reviewing AI checks that the description fits the numbers. The
  maintainer merges.

## How grain is drawn

A reading in a finished picture is divided by the contrast scans have at that brightness; power
and size of the dye clouds are fitted over the bands, weighted by what is visible. Each version
keeps its own strength by brightness. Grain is the last step, at the photo's own scale: the
frame's long side in mm gives um per pixel, so a preview and an export agree.

## How tone and colour are drawn

Nobody has the same scene in digital, so the film photos are compared with what is known:

| Read from | Gives | Needs |
| --- | --- | --- |
| things grey in life, darkest parts | the cast, by lightness | a grey the AI is sure of |
| darkest and lightest of all photos | how black and how white it gets | - |
| blue sky, foliage against ordinary digital photos | how strong the colour is, where the hue leans | the thing in the photos |
| the maker's published curve (`filmdata/curves.json`) | contrast: how fast shadows fall and lights run out | a curve for this film; so far Provia 100F, which also stands for RDP of unknown generation, and Velvia 50, which also stands for Velvia 100 |
| lightness of the blue sky | how the curve is exposed | the thing in the photos |
| lightness spread against ordinary digital photos | a correction of the contrast, or all of it without a curve | more photos count more; with a curve, two kinds of light |

One 3D table in CIELAB comes out of it (`filmdata/colour.py`). Fewer readings move a colour
less; nothing waits for a number of photos, the confidence says how thin the basis is. An
ordinary photo has contrast of its own, taken as a gamma of 1.2 (a judgement). Half of the curve
works on each colour apart, as in film, half on lightness, which keeps skin from turning red.
Every shift has a limit, a grey ramp stays smooth, and hues nobody saw take on the
curve and half of the cast. `film.look_cast` sets how much of the cast greys take on: it is the film, the scan and the
light of that day together, and on snow or mist it looks fake.

What it can not say: whether a cast is the film's or the scanner's; how much of the contrast is the roll's own and not the maker's curve;
colours that were not in the photos (skin, red, yellow have no comparison yet, #312).

The four grains built into `single/film.py` (`GRAINS`) came before the library and stay as they
are until their scans are measured with the tool (#307).

## Names and rights

The numbers are CC0-1.0, so everyone, including later versions of Lumora under another
licence, can use them. Film names say which film was measured; Lumora is not connected to the
makers. Data sets are welcome if their licence allows publishing derived numbers; give
`source_url` and `attribution`. Do not digitise another product's LUT or preset.
