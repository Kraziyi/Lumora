"""Colour of the encoded timelapse video: BT.709 matrix, sRGB values, and tags that say so."""

import re
import shutil
import subprocess

import numpy as np
import pytest

from lumora.timelapse.render import PRESETS, encode, ffmpeg_cmd


def _options(preset: str) -> dict[str, str]:
    """Output options of the command (what follows the input), as option -> value."""
    cmd = ffmpeg_cmd("f/%05d.tif", "out.mov", 24, preset)
    out = cmd[cmd.index("-i") + 2:-1]
    assert len(out) % 2 == 0 and len(set(out[::2])) == len(out) // 2  # nothing given twice
    return dict(zip(out[::2], out[1::2], strict=True))


def _filters(preset: str) -> dict[str, list[str]]:
    """The -vf chain as filter name -> its arguments, in order."""
    chain = (f.partition("=") for f in _options(preset)["-vf"].split(","))
    return {name: args.split(":") for name, _, args in chain}


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_every_preset_converts_to_bt709(preset):
    scale = _filters(preset)["scale"]
    assert "out_color_matrix=bt709" in scale and "out_range=tv" in scale


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_every_preset_is_tagged_as_what_it_holds(preset):
    opts = _options(preset)
    assert opts["-colorspace"] == opts["-color_primaries"] == "bt709"
    assert opts["-color_trc"] == "iec61966-2-1"  # sRGB: the frames' own curve, not re-encoded
    assert opts["-color_range"] == "tv"
    # The options alone are not enough: ffmpeg 7 and later take the tags from the frames.
    filters = _filters(preset)
    assert list(filters) == ["scale", "setparams"]  # tags describe the converted frames
    assert set(filters["setparams"]) == {"colorspace=bt709", "color_primaries=bt709",
                                         "color_trc=iec61966-2-1", "range=tv"}


def test_presets_keep_their_size():
    size = {p: _filters(p)["scale"][:2] for p in PRESETS}
    assert size["h265-4k"] == ["3840", "-2"] and size["h264-1080"] == ["1920", "-2"]
    for p in ("prores422hq", "prores4444"):  # as large as the frames
        assert all("=" in a for a in size[p])


# ---- real encodes ----------------------------------------------------------------------------
# ffmpeg is an external program, not a Python dependency, and CI does not install it. The round
# trip is therefore only defined where ffmpeg can run it, with the encoders that build has (LGPL
# builds have no x264/x265). The command tests above run everywhere.

PATCHES = {"black": (0, 0, 0), "grey": (128, 128, 128), "white": (255, 255, 255),
           "sky": (110, 160, 215), "orange": (240, 120, 20), "red": (220, 30, 30),
           "green": (40, 170, 60), "blue": (30, 50, 200), "yellow": (240, 220, 40)}
W, H = 192, 108  # 3 x 3 patches


def _presets_ffmpeg_can_encode() -> list[str]:
    if not shutil.which("ffmpeg"):
        return []
    listed = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True,
                            text=True, encoding="utf-8", errors="replace").stdout.split()
    return [p for p, args in sorted(PRESETS.items()) if args[args.index("-c:v") + 1] in listed]


def _write_patches(folder, suffix: str, enlarge: int = 1) -> str:
    from lumora.core.color import srgb_to_work
    from lumora.core.image import srgb_to_linear
    from lumora.core.io import write_output

    tiles = np.array(list(PATCHES.values()), np.float32).reshape(3, 3, 3) / 255
    patch = np.ones((H // 3 * enlarge, W // 3 * enlarge, 1), np.float32)
    img = srgb_to_work(srgb_to_linear(np.kron(tiles, patch)))
    first = write_output(img, folder / f"00000.{suffix}", linear=False)
    for i in range(1, 8):  # x265 sometimes fails on a clip of two frames ("pts/dts pair")
        shutil.copy(first, folder / f"{i:05d}.{suffix}")
    return str(folder / f"%05d.{suffix}")


def _played_as_bt709(video) -> dict[str, np.ndarray]:
    """Patch colours a player shows that takes the video for BT.709, whatever its tags say."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-frames:v", "1", "-vf",
         f"setparams=colorspace=bt709:range=tv,scale={W}:{H}:in_color_matrix=bt709:in_range=tv:"
         "flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp,format=rgb24",
         "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    img = np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(float)
    th, tw = H // 3, W // 3
    centre = (slice(th // 3, -(th // 3)), slice(tw // 3, -(tw // 3)))
    return {name: img[r * th:(r + 1) * th, c * tw:(c + 1) * tw][centre].mean((0, 1))
            for name, (r, c) in zip(PATCHES, np.ndindex(3, 3), strict=True)}


ENCODABLE = _presets_ffmpeg_can_encode()
if ENCODABLE:
    @pytest.mark.parametrize("suffix", ["tif", "jpg"])
    @pytest.mark.parametrize("preset", ENCODABLE)
    def test_colours_survive_the_encode_and_the_file_says_so(tmp_path, preset, suffix):
        video = encode(_write_patches(tmp_path, suffix), tmp_path / "out.mov", 25, preset)
        seen = _played_as_bt709(video)
        off = {name: np.abs(rgb - PATCHES[name]).max() for name, rgb in seen.items()}
        assert max(off.values()) <= 2.5, off  # of 255; with the BT.601 matrix red is off by 18
        info = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(video)], capture_output=True,
                              text=True, encoding="utf-8", errors="replace").stderr
        stream = re.search(r"Video: .*", info).group(0)
        assert "bt709/bt709/iec61966-2-1" in stream, stream  # matrix/primaries/transfer

    if "h264-1080" in ENCODABLE:
        def test_grey_stays_neutral_when_frames_are_not_resized(tmp_path):
            frames = _write_patches(tmp_path, "jpg", enlarge=10)  # as wide as the preset
            seen = _played_as_bt709(encode(frames, tmp_path / "out.mov", 25, "h264-1080"))
            for name in ("black", "grey", "white"):
                assert np.ptp(seen[name]) <= 1, (name, seen[name])
