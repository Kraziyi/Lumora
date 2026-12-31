# Measure your film for Lumora

You have film scans and an AI. Give your AI this page. The result is one small JSON file of
numbers per roll. **Your photos stay on your computer.**

Design and reasons: [docs/film-data.md](../docs/film-data.md). Films we know:
[stocks.json](../src/lumora/filmdata/stocks.json).

> **Status:** the file format and the check work now. The measuring tools are being built (see
> #17). Until they are in, shoot and scan as described and keep the files; do not send numbers
> from a script of your own, they cannot be compared with others'.

## Two ways to help

### A. Old scans

Good for grain, halation and the film's edge. **Not for colour**: nobody knows what light was
in front of the camera.

A roll is worth measuring if you know the film's name from the edge print, the box or the
lab's note, and the scans are original files: not from a chat app or website, not resized.
TIFF is best. Ask the lab for "no sharpening, no grain reduction".

### B. A calibration roll (the one that gives colour)

One fresh roll, one sunny hour, and a 24-patch colour chart, a grey card, a tripod and a
digital camera that shoots raw. 29 frames:

| Frames | What | How |
| --- | --- | --- |
| 10 | colour chart, in focus | -2, -1, 0, +1, +2 stops, each twice. Direct sun, no colour nearby, chart fills half the frame |
| 14 | grey card, **out of focus** | -3 to +3 stops, each twice. Fills the frame, evenly lit |
| 2 | small bright lamps against dark | at night: halation |
| 2 | a sharp black/white edge, slightly tilted | best aperture, tripod: sharpness |
| 1 | lens cap on | unexposed film |

- Change shutter speed, not aperture. Note frame number and stops.
- Next to every chart frame, take one digital raw in the same light.
- Use the other 7 frames for ordinary scenes, each with a digital raw beside it. They test
  the finished look.
- Develop normally, no push. Keep the film edges and the leader.

**Scan** flat and linear, 16-bit TIFF or raw, at 4000 dpi or more, with sharpening, noise
reduction, dust removal and automatic exposure and colour **off**. Same settings for every
frame. Scan each frame twice without moving the film. Lab scans are welcome as a second file:
same roll, `route: positive`.

## Instructions for the AI

1. **Establish the facts, ask the person what you cannot see.** Film name and how it is known,
   development, age, scanner, software settings. Write `unknown` or `null` when nobody knows.
   A folder name, or how the picture looks, is `guess`.
2. **Ask for consent.** The person has the right to use these scans and agrees to publish the
   numbers under CC0-1.0, with a public handle they choose.
3. **Look at the scans at 100 %** before measuring. Blocky or smeared smooth areas mean there
   is no grain left to measure. Say so and stop; that is a good result.
4. **Choose areas for grain.** Smooth and evenly lit: clear sky, a wall, a defocused
   background. Not cloud, water, mist, skin or cloth. No dust or scratches. No channel at its
   lowest or highest value. At least 1.5 mm on the film each. From dark, middle and light
   parts, each from two frames or more: if they differ more than twofold, one was not flat.
5. **Measure with Lumora's tools only.** Do not correct, round off or fill in numbers.
6. **Check:**
   `lumora tool run check_film_measurement '{"path": "measurement.json"}'`
   Tell the person each grade and its reasons. Fix wrong facts, never facts that are true but
   lower a grade.
7. **Send** it (below).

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
| `measurements` | any of `chart`, `grain`, `halation`, `sharpness`, `base` |
| `provenance` | handle, roll, tool version, licence, consent |

- `scan.um_per_px`: frame width in mm x 1000 / pixels across the *film frame*
  (35 mm film: 36000 / long side).
- `scan.route`: `density` = linear scan, values are -log10(transmittance); `positive` = a
  finished picture, values 0..1.
- Everything else: [schema](schema/film_measurement-1.schema.json).

Copy one of these and replace the numbers. Both are invented:
[calibration-roll.json](examples/calibration-roll.json),
[old-scans.json](examples/old-scans.json).

## Send it

**Pull request:** add `film-data/submissions/<film id>/<date>-<handle>-<roll>.json` and nothing
else. For a film missing from `stocks.json`, add its line too. CI checks the file.

**No git?** Open an issue with the
[film measurement form](https://github.com/Kraziyi/Lumora/issues/new?template=film-measurement.yml)
and paste the JSON.

## What happens next

Files for the same film, route, development and scanner are merged: median per person, then
over people. One person makes a film `provisional`, two that agree make it `supported`.
Profiles in [profiles/](profiles) are built by a program; do not edit them.

## Licence

The data in `submissions/` and `profiles/` is dedicated to the public domain under
[CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/). Code is Apache-2.0.
