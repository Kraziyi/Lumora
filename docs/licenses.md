# Third-party licences

As of 2026-12-13. Engineering judgement, not legal advice; have a lawyer confirm before any
release.

Lumora itself is Apache-2.0 (see LICENSE and NOTICE in the repository root). The table lists
the third-party components it uses. GPL code cannot be merged into an Apache-2.0 project
(GPL-2.0 is incompatible with Apache-2.0), so GPL engines are only ever called as separate
processes.

| Component | Use | Licence | Commercial closed-source product |
| --- | --- | --- | --- |
| numpy, OpenCV, tifffile, pydantic, typer | foundations | BSD / Apache / MIT | yes |
| OpenCV SIFT (main package, panorama features) | panorama | Apache-2.0 (patent expired 2020) | yes |
| rawpy / LibRaw | RAW decoding | MIT / LGPL-2.1 or CDDL | yes (dynamic linking) |
| astropy, photutils, ccdproc | astronomy | BSD-3 | yes |
| astroalign | star registration | MIT | yes |
| SciPy (optional `astro`) | residual field of the wide-angle sky registration (smoothing thin-plate spline, `lumora.multi.skywarp`) | BSD-3 | yes |
| ASTAP (optional, external program) | plate solving (`detect_meteors` `plate_solve`) | MPL-2.0 | yes; separate process, installed by the user (needs a star database) |
| astrometry.net `solve-field` (optional, external program) | plate solving | BSD-3-Clause (a few files GPL-2+/GPL-3+) | yes; separate process, installed by the user (needs index files) |
| IMO meteor shower calendar (2023 working list) | shower maxima, activity, radiants and drift (`lumora.multi.radiant`, numbers only) | factual data, cite the source | yes |
| BlueNeg data set (Tien-Tsin Wong, huggingface.co/datasets/ttgroup/blueneg-release) | film grain of Kodak Gold 400, Gold 100 and Fujicolor NPH 400: nine numbers per film measured from its scans (`lumora.single.film.GRAINS`: strength, cloud size and relation of the layers) | own licence: academic and commercial use allowed with the credit "Copyrighted by Tien-Tsin Wong" | yes, with that credit; no image or crop is copied into this repo |
| DigitalFilm data set (huggingface.co/datasets/Richards-Sheehy-sudo/DigitalFilm_dataset), its ordinary phone photos | fifteen numbers: median lightness spread, blue sky and foliage of 296 photos (`lumora.filmdata.colour`) | MIT, as its publisher states | yes; only medians, no image is copied into this repo |
| Fujifilm data sheet AF3-036E (Provia 100F) | characteristic curve: 15 points read off the printed graph (`lumora/filmdata/curves.json`) | facts from a published data sheet, source given; no text or picture copied | yes |
| Fujifilm Research & Development 49 (2004), fig. 2, and the Velvia 50 data sheet | the `rvp` film look: strength and turn of six hues fitted to chart colours, and the characteristic curve (7 points, `lumora/filmdata/curves.json`) | facts from published papers, source given; no text or picture copied | yes |
| NegativeConverter (github.com/lexluthor0304/NegativeConverter, commit c29c803), its film edge data and drawn letters | what 28 films print on their edge and where (`lumora/library/film_edge/`), the shapes of the letters (`lumora.multi.film_letters`) and the size of a strip's small irregularities (`lumora.multi.filmstrip`), rewritten in Python | MIT, Copyright (c) 2025 lex; notice below the table | yes, with the notice |
| lensfun library through lensfunpy (optional `lens`) | lens profiles by EXIF | lensfun LGPL-3, lensfunpy MIT | yes (dynamic linking) |
| lensfun lens database (inside lensfunpy) | distortion, lateral colour, vignetting measurements | CC-BY-SA-3.0 | yes: credit the lensfun project; not copied into this repo, an edit stores only the few numbers of the lens used |
| sep | source extraction | LGPL-3 + BSD | yes (dynamic linking) |
| psd-tools | PSD | MIT | yes |
| Finkbeiner (2003) all-sky H-alpha map (NASA LAMBDA `lambda_halpha_fwhm06_0512.fits`, optional) | guide for `enhance_emission_nebulae` (only a "where is H-alpha" weight, never written into pixels) | public research data (free from NASA LAMBDA, cite Finkbeiner 2003, ApJS 146, 407) | yes; not shipped, downloaded by the user |
| Pillow / LittleCMS (optional `proof`) | print soft proof with a printer profile | MIT-CMU / MIT | yes |
| pillow-heif / libheif / libde265 / x265 (optional `heif`) | read HEIC/HEIF/HIF | BSD-3 / LGPL-3 / LGPL-3 / GPL-2 (x265 encodes only; Lumora only decodes) | yes (dynamic linking; when shipping binaries note the GPL x265 encoder and use a build without it if needed) |
| anthropic (Python SDK, optional) | Claude grading provider | MIT | yes (model use under Anthropic's terms) |
| openai (Python SDK, optional) | OpenAI / OpenAI-compatible providers (GPT, Gemini compatible endpoint, Ollama, LM Studio, vLLM) | Apache-2.0 | yes (each connected model has its own licence/terms; check local open models one by one) |
| PyTorch (optional `ml`) | GPU acceleration (CUDA / MPS / ROCm), model inference | BSD-3 (CUDA runtime under NVIDIA's licence, installed by the user) | yes |
| BiRefNet | matting | MIT | yes |
| SAM 2 | segmentation | Apache-2.0 | yes |
| SAM 3 | text-prompted segmentation | Meta SAM License | yes, with export-control terms |
| Depth Anything V2 Small | depth (`lumora[masks]`, ONNX weights onnx-community/depth-anything-v2-small, downloaded to `~/.cache/lumora` on first use) | Apache-2.0 | yes |
| ONNX Runtime (optional `masks`, `masks-cuda` or `masks-dml`) | mask / depth model inference | MIT | yes |
| ADE20K semantic segmentation models (sky / water / vegetation / mountains) | semantic masks | depends on the model | no default weights yet: check the model card and register it here first; users can point `LUMORA_SEG_MODEL` at their own ONNX file. Official SegFormer weights are NVIDIA-licensed (non-commercial): **no** |
| Depth Anything V2 Base/Large | depth | CC BY-NC 4.0 | **no** |
| MetDetPy | meteors | MPL-2.0 | yes; modified files must stay open |
| MediaPipe | faces / people | Apache-2.0 | yes |
| YOLOX-s (Megvii `yolox_s.onnx`, release 0.1.1rc0, COCO classes) | objects, birds, main subject (`lumora.masks.objects`, run by OpenCV's DNN module, downloaded to `~/.cache/lumora` when asked, sha256 checked) | Apache-2.0 | yes |
| EfficientSAM-Ti (ONNX export by labelme, release `onnx-models-20231225`) | cut out what is pointed at, sky, subject (`lumora.masks.segment`, same delivery) | Apache-2.0 | yes |
| YuNet face detector (OpenCV Zoo `face_detection_yunet_2023mar.onnx`) | face boxes and five landmarks for portrait masks (`lumora.masks.portrait`, run by OpenCV's `FaceDetectorYN`, downloaded to `~/.cache/lumora` on first use, sha256 checked) | MIT | yes |
| SpeciesNet (cameratrapai) | species | Apache-2.0 | yes |
| focus-stack | focus stacking | MIT | yes |
| Siril, darktable, RawTherapee, GraXpert code | external engines | GPL-3.0 | separate processes only, installed by the user |
| enfuse / Hugin | external engines | GPL-2.0 | same |
| ffmpeg | video | LGPL or GPL (depends on build options) | use an LGPL build |
| GraXpert AI models | gradient / denoise | CC BY-NC-SA 4.0 | **no** |
| pyiqa (IQA-PyTorch) | quality scores | PolyForm Noncommercial | **no** |
| InsightFace pretrained models | faces | non-commercial | **no** |
| Ultralytics YOLO | detection | AGPL-3.0 | **enterprise licence needed** |
| StarNet v2 | star removal | closed binary | **author's permission needed** |

## NegativeConverter's notice

MIT License, Copyright (c) 2025 lex

Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
