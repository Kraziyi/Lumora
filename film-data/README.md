# Add your film to Lumora

You have film scans and an AI. Give your AI this page. It measures one roll, describes it, and
makes a **version** of that film: one small file. You can use it on your own photos at once.
If you like, send it in, and others can choose it too. **Your photos stay on your computer.**

Design and reasons: [docs/film-data.md](../docs/film-data.md). Films we know:
[films.json](../src/lumora/filmdata/films.json).

## What you need

Film you have **already shot and had scanned**. No chart, no special roll, no new scan.

| Your files | Give |
| --- | --- |
| Lab JPEGs, also small ones | tone and colour |
| Original TIFF, or large JPEGs straight from the scanner | tone and colour; from TIFF also grain |
| Raw or linear scans of negatives | grain, the best kind |
| Screenshots, photos from a chat app, photos you graded yourself | nothing useful |

Say which film it is: from the edge print, the box, the lab's note, or because you are sure.
If you do not know, say so; it is welcome without a name. One roll is enough. For tone and
colour, ten photos or more in different light are much better than three, and the whole roll is
better than the best pictures.

You do not need to know the scanner. If you do, or if you know the software that turned the
negative into a picture, say so.

## Instructions for the AI

1. **Establish the facts, ask the person what you cannot see.** Film name and how it is known,
   development, age, whether anyone changed the colours afterwards; scanner, lens and filter if
   known. Leave out or write `unknown` when nobody knows. Give the film's name as the person says it; the tool
   finds the id, and asks when the name fits several films. **Never guess the film from its
   look**: then `id` is `null` and `identity` is `unknown`.
2. **Ask whether it may be published.** For their own use nothing is needed. To send it in, the
   person has the right to use these scans and agrees to publish the numbers under CC0-1.0:
   `rights_confirmed: true`. Never assume it. A public handle is only for those who want credit.
3. **Look at the scans at 100 %** before measuring. Blocky or smeared smooth areas mean there
   is no grain left to measure. Say so and stop; that is a good result.
4. **Tone and colour:** for each photo say what the light was, and mark
   things whose colour is known in life: concrete, asphalt, white paint, cloud; blue sky,
   foliage, skin. Only what you are sure of. Do not leave out photos because they look wrong.
   **Grain:** keep only areas that are smooth and evenly lit: clear sky, a wall, a defocused
   background. Not cloud, water, mist, skin or cloth. No dust or scratches. Best are dark,
   middle and light areas, each from two frames or more.
5. **Measure with Lumora's tools only.** Do not correct, round off or fill in numbers. Grain:

   ```bash
   lumora tool run prepare_film_grain '{"files": ["01.tif", "02.tif"]}'
   lumora tool run submit_film_grain @facts.json
   ```

   Tone and colour of the same roll go into the same version, with its id in `add_to`:

   ```bash
   lumora tool run prepare_film_look '{"files": ["01.tif", "02.tif"]}'
   lumora tool run submit_film_look '{"request": "...", "plan": {...}, "add_to": "<id>"}'
   ```

   The files must be of the same kind. A small JPEG set makes a version of its own (`film`
   instead of `add_to`). `reads` in the answer says what the photos could tell.

   `prepare_film_grain` answers with pictures of numbered areas and a request folder.
   `facts.json` holds
   `request`, `film` and `plan`: `{"keep": [ids], "reason", "about", "name",
   "confidence"}`.
   `usable: false` means the scans hold no grain: a good answer, stop there.
6. **Describe the roll** in `about`, for an AI that chooses among several: what sets it apart,
   the light, cast, contrast, colour, grain. Only what the pictures show. Give a `confidence`
   with the weak points as `reason`. Then the file's `name`: `scene` in 1-3 words, `light` in
   1-2, your own plain English words. The tool makes `seaside-sunset-noritsu.json` of it. No
   film, place, person or name of the roll.
7. **Try it** on two or three photos (`film.grain_film`, `film.look_film`), whole and
   enlarged. Does it look like the scans? If not, look at the areas again.
8. **Check** before sending: `lumora tool run check_film_version '{"path": "..."}'`. Tell the
   person the grades and reasons. Fix wrong facts, never facts that are true but lower a grade.

Never put in the file: photos or crops, file names, folder paths, places, people, camera
serial numbers, names of the roll, a real name the person did not choose to publish.

## The file

One file = one version = one roll in one scan. The same roll scanned twice in different ways is
two versions.

| Part | Holds |
| --- | --- |
| `name` | scene, light, scanner if known: what the file is called |
| `film` | id, how the name is known, format, development, age |
| `capture` | lens, filter, camera, if known; no serial numbers |
| `scan` | route, bit depth, um per pixel; scanner and settings if known |
| `sources` | SHA-256 of each scan, to notice duplicates |
| `measurements` | any of `look`, `grain`, `halation` |
| `about` | what the roll looks like, for choosing |
| `confidence` | per reading: 0 to 1, and why |
| `replaces` | the version this one corrects, if any |
| `provenance` | tool version, licence, consent; a public handle if wanted |

- `scan.um_per_px`: frame width in mm x 1000 / pixels across the *film frame*
  (35 mm film: 36000 / long side).
- `scan.route`: `density` = linear scan, values are -log10(transmittance); `positive` = a
  finished picture, values 0..1.
- Everything else: [schema](schema/film_version-1.schema.json).

Two examples, both invented: [lab-tiff.json](examples/lab-tiff.json) (tone, colour and grain),
[small-jpeg.json](examples/small-jpeg.json) (small files: tone and colour only).

## Send it

**Pull request:** add one file,
`src/lumora/filmdata/versions/<film id>/<scene>-<light>[-<scanner>].json` (`unnamed/` for an
unknown film),
and nothing else. The check says the exact name (`place`); do not invent one. For a film missing
from `films.json`, add its line too, with the other names people use for it. In the text, say what
this version adds to those already there.

To correct a version, send a new file with `replaces` and say what was wrong. Do not change
somebody else's file.

**No git?** Open an issue with the
[film version form](https://github.com/Kraziyi/Lumora/issues/new?template=film-version.yml)
and paste the JSON.

## What happens next

CI checks the file, a reviewer looks whether the description fits the numbers and whether the
library has nearly the same already, and the version is offered to everyone beside the others
of this film. It is not averaged with them.

## Licence

The data in `versions/` is dedicated to the public domain under
[CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/). Code is Apache-2.0.
