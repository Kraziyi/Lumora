import cv2

from lumora.core.image import Frame
from lumora.cull.scoring import tech_score


def test_blur_scores_lower(scene):
    sharp = tech_score(Frame(scene))
    blurred = tech_score(Frame(cv2.GaussianBlur(scene, (0, 0), 3)))
    assert sharp.sharpness > blurred.sharpness
    assert sharp.overall() >= blurred.overall()


def test_clipping_detected(scene):
    s = tech_score(Frame(scene * 20))
    assert s.clipped_highlights > 0.3


# --- XMP sidecars: merge into what Lightroom / darktable already wrote -----------------------

LR_SIDECAR = """<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    {rating}
    crs:Exposure2012="+0.35"
    crs:HasCrop="True">
   {rating_el}<dc:subject>
    <rdf:Bag>
     <rdf:li>alpenglow</rdf:li>
    </rdf:Bag>
   </dc:subject>
   <crs:ToneCurvePV2012>
    <rdf:Seq>
     <rdf:li>0, 0</rdf:li>
     <rdf:li>255, 255</rdf:li>
    </rdf:Seq>
   </crs:ToneCurvePV2012>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""


def _sidecar(tmp_path, rating_attr="", rating_el=""):
    photo = tmp_path / "IMG_1.CR3"
    photo.write_bytes(b"raw")
    side = tmp_path / "IMG_1.xmp"
    side.write_text(LR_SIDECAR.format(rating=rating_attr, rating_el=rating_el), encoding="utf-8")
    return photo, side


def _read(side):
    from lumora.cull.xmp import read_sidecar

    return read_sidecar(side)


def test_new_sidecar_has_rating_and_keywords(tmp_path):
    from lumora.cull.xmp import write_rating

    photo = tmp_path / "a.dng"
    photo.write_bytes(b"raw")
    side = write_rating(photo, 3, label="Green", keywords=["lumora"])
    info = _read(side)
    assert info["rating"] == 3 and info["label"] == "Green" and info["keywords"] == ["lumora"]


def test_existing_sidecar_keeps_develop_settings_and_user_rating(tmp_path):
    from lumora.cull.xmp import write_rating

    photo, side = _sidecar(tmp_path, rating_attr='xmp:Rating="4"')
    write_rating(photo, 2, keywords=["lumora"])
    text = side.read_text(encoding="utf-8")
    info = _read(side)
    assert info["rating"] == 4  # the photographer's rating wins by default
    assert info["keywords"] == ["alpenglow", "lumora"]
    assert 'Exposure2012="+0.35"' in text and "HasCrop" in text and "ToneCurvePV2012" in text
    assert "crs:" in text and "ns0:" not in text  # prefixes Lightroom expects are kept
    assert text.lstrip("﻿").startswith("<?xpacket") and text.rstrip().endswith("?>")


def test_existing_rating_replaced_only_when_asked(tmp_path):
    from lumora.cull.xmp import write_rating

    photo, side = _sidecar(tmp_path, rating_el="<xmp:Rating>5</xmp:Rating>\n   ")
    write_rating(photo, 1, overwrite_rating=True)
    info = _read(side)
    assert info["rating"] == 1
    assert side.read_text(encoding="utf-8").count("Rating") == 1


def test_unrated_existing_sidecar_gets_rating(tmp_path):
    from lumora.cull.xmp import write_rating

    photo, side = _sidecar(tmp_path)
    write_rating(photo, 3)
    assert _read(side)["rating"] == 3
    assert 'Exposure2012="+0.35"' in side.read_text(encoding="utf-8")


def test_unreadable_sidecar_is_left_alone(tmp_path):
    import pytest

    from lumora.cull.xmp import write_rating

    photo = tmp_path / "b.dng"
    photo.write_bytes(b"raw")
    side = tmp_path / "b.xmp"
    side.write_text("<not xml", encoding="utf-8")
    with pytest.raises(ValueError, match="b.xmp"):
        write_rating(photo, 3)
    assert side.read_text(encoding="utf-8") == "<not xml"
