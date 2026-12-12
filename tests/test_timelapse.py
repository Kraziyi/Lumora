import numpy as np

from lumora.core.params import EditParams, ToneParams
from lumora.timelapse.deflicker import apply_gains, deflicker_gains, frame_brightness
from lumora.timelapse.holygrail import detect_steps
from lumora.timelapse.keyframes import Keyframe, pick_keyframes, propagate
from lumora.timelapse.render import ffmpeg_cmd


def test_deflicker_reduces_jitter(scene, rng):
    frames = [scene * 2 ** rng.normal(0, 0.2) for _ in range(40)]
    before = np.std(np.diff(frame_brightness(frames)))
    fixed = apply_gains(frames, deflicker_gains(frames, window=9))
    after = np.std(np.diff(frame_brightness(fixed)))
    assert after < before * 0.5


def test_detect_steps():
    ev = np.array([10, 10, 10, 9.67, 9.67, 9.33, 9.33])
    assert detect_steps(ev) == [3, 5]


def test_keyframe_propagation():
    keys = [Keyframe(0, EditParams(tone=ToneParams(exposure_ev=0))),
            Keyframe(10, EditParams(tone=ToneParams(exposure_ev=1)))]
    seq = propagate(keys, 11)
    assert seq[5].tone.exposure_ev == 0.5 and len(seq) == 11
    assert pick_keyframes(100, 40) == [0, 40, 80, 99]


def test_ffmpeg_cmd():
    cmd = ffmpeg_cmd("f/%05d.tif", "out.mov", 24, "prores422hq")
    assert "prores_ks" in cmd and cmd[-1] == "out.mov"
