"""Masks: sky, ground, subject, people, depth, luminance/color ranges.

Model choices and licences (see docs/licenses.md):
- BiRefNet (MIT) for high-quality foreground/sky matting
- SAM 2 (Apache-2.0) for click-to-refine and video tracking (timelapse)
- Depth Anything V2 Small (Apache-2.0) only; Base/Large are non-commercial
- MediaPipe (Apache-2.0) for faces/people
"""
