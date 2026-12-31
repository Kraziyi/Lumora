"""What wrote the file (a phone app, a film scanner, an editor) helps the model tell a film
scan, a camera and a phone photo apart (yi 2026-12-29): each wants another retouch."""

import numpy as np
from PIL import Image

from lumora.ai.request import exif_summary
from lumora.core.exif import read_exif


def test_the_software_that_wrote_the_file_reaches_the_model(tmp_path):
    p = tmp_path / "scan.jpg"
    exif = Image.Exif()
    exif[0x010F], exif[0x0110], exif[0x0131] = "NORITSU KOKI", "EZ Controller", "EZ Controller"
    Image.fromarray(np.full((16, 16, 3), 128, np.uint8)).save(p, exif=exif)
    ex = read_exif(p)
    assert ex["software"] == "EZ Controller" and ex["make"] == "NORITSU KOKI"
    assert exif_summary(ex)["software"] == "EZ Controller"


def test_no_software_tag_leaves_it_out(tmp_path):
    p = tmp_path / "plain.jpg"
    Image.fromarray(np.full((16, 16, 3), 128, np.uint8)).save(p)
    assert "software" not in read_exif(p)
