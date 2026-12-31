# Measure your film for Lumora

You have film scans and an AI. Give your AI this page. The result is one small JSON file of
numbers per roll, and from it a template for that film. **Your photos stay on your computer.**

Design and reasons: [docs/film-data.md](../docs/film-data.md). Films we know:
[stocks.json](../src/lumora/filmdata/stocks.json).

> **Status:** grain can be measured now (`prepare_film_grain`, `submit_film_grain`). The tool
> for tone and colour is being built (#303). Until then do not send tone and colour numbers
> from a script of your own, they cannot be compared with others'. The tool that makes
> templates follows (#306); send measurements alone until then.

## What you need

Film you have **already shot and had scanned**. No chart, no special roll, no new scan.

| Your files | Give |
| --- | --- |
| Lab JPEGs, also small ones | tone and colour |
| Original TIFF, or large JPEGs straight from the scanner | tone and colour; from TIFF also grain |
| Raw or linear scans of negatives | grain, the best kind |
| Screenshots, photos from a chat app, photos you graded yourself | nothing useful |

You need to know which film it is: from the edge print, the box, the lab's note, or because
you are sure. **You alone are enough** to start a film's template. Ten photos or more, from at
least three different places or lights, make it much better; the whole roll is better than the
best pictures.

It helps, and is never required: the scanner's name (ask the lab), and for scans you made
yourself also the software that turned the negative into a picture, because that decides much
of the colour. If you do not know, write that. Also some of your ordinary digital photos from
the same trips, not graded: they show what is your light and taste, and what is the film.

## Instructions for the AI

1. **Establish the facts, ask the person what you cannot see.** Film name and how it is known,
   development, age, scanner or camera, inversion software, whether anyone changed the
   colours afterwards. Write `unknown` or `null` when nobody knows. A folder name, or how the
   picture looks, is `guess`.
2. **Ask for consent.** The person has the right to use these scans and agrees to publish the
   numbers under CC0-1.0, with a public handle they choose.
3. **Look at the scans at 100 %** before measuring. Blocky or smeared smooth areas mean there
   is no grain left to measure. Say so and stop; that is a good result.
4. **Tone and colour** (when #303 is in): for each photo say what the light was, and mark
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

   The first answers with pictures of numbered areas and a request folder. `facts.json` holds
   `request`, `plan` (`{"keep": [ids]}`), `film`, `scan`, `contributor`, `roll`,
   `rights_confirmed` and `output_path`. `usable: false` means the scans hold no grain: a good
   answer, stop there.
6. **Check:**
   `lumora tool run check_film_measurement '{"path": "measurement.json"}'`
   Tell the person each grade and its reasons. Fix wrong facts, never facts that are true but
   lower a grade.
7. **Make or improve the template** (when #306 is in). Read `profiles/<film id>.json` first if
   it exists. Decide for each file and photo whether it says something about the film or only
   about the scene, with a reason. Give a confidence, weak points first; the check refuses more
   than the basis allows. Never type in a value: change a decision, and let the tool compute.
   Rules for changing somebody else's template:
   [Changing a template](../docs/film-data.md#changing-a-template).
8. **Send** it (below).

Never put in the file: photos or crops, file names, folder paths, places, people, camera
serial numbers, a real name the person did not choose to publish.

## The file

One file = one roll through one way of scanning. The same roll scanned at home and by a lab
is two files with the same `roll`.

| Part | Holds |
| --- | --- |
| `film` | id, how the name is known, format, development, age |
| `scan` | scanner, route, bit depth, um per pixel, what was switched on |
| `sources` | SHA-256 of each scan, to notice duplicates |
| `measurements` | any of `look`, `grain`, `halation` |
| `provenance` | handle, roll, tool version, licence, consent |

- `scan.um_per_px`: frame width in mm x 1000 / pixels across the *film frame*
  (35 mm film: 36000 / long side).
- `scan.route`: `density` = linear scan, values are -log10(transmittance); `positive` = a
  finished picture, values 0..1.
- Everything else: [schema](schema/film_measurement-1.schema.json).

Two examples, both invented: [lab-tiff.json](examples/lab-tiff.json) (tone, colour and grain),
[small-jpeg.json](examples/small-jpeg.json) (small files: tone and colour only).
A template looks like this: [template.json](examples/template.json).

## Send it

**Pull request:** add `film-data/submissions/<film id>/<date>-<handle>-<roll>.json`, and once
#306 is in the new revision of `film-data/profiles/<film id>.json`. For a film missing from
`stocks.json`, add its line too. In the text, say what changed in the template and why.

**No git?** Open an issue with the
[film measurement form](https://github.com/Kraziyi/Lumora/issues/new?template=film-measurement.yml)
and paste the JSON.

## What happens next

The template carries your confidence and what it rests on, and people can use it with that
remark. If somebody else has the same film later, their AI recomputes it from your numbers and
theirs. Your measurement file stays as you sent it.

## Licence

The data in `submissions/` and `profiles/` is dedicated to the public domain under
[CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/). Code is Apache-2.0.
