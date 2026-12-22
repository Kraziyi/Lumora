"""Masks: sky, ground, subject, people, depth, luminance/color ranges.

Model choices and licences (see docs/licenses.md):
- EfficientSAM-Ti (Apache-2.0) cuts out what is pointed at, the sky and the subject
- YOLOX-s (Apache-2.0) finds the subject: people, birds, animals, vehicles, objects
- Depth Anything V2 Small (Apache-2.0) only; Base/Large are non-commercial
- YuNet (MIT) for faces
"""
