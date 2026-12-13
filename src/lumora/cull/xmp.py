"""Write ratings / color labels / keywords to XMP sidecars that Lightroom and darktable read.

An existing sidecar is updated in place, never replaced: develop settings, crops, labels and
every other field another app wrote are kept, keywords are merged, and a rating the
photographer already gave stays unless `overwrite_rating` is set.
"""

from __future__ import annotations

import io
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

NS = {
    "x": "adobe:ns:meta/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "xmp": "http://ns.adobe.com/xap/1.0/",
    "dc": "http://purl.org/dc/elements/1.1/",
}
RATING = f"{{{NS['xmp']}}}Rating"
LABEL = f"{{{NS['xmp']}}}Label"
DESCRIPTION = f"{{{NS['rdf']}}}Description"
LI = f"{{{NS['rdf']}}}li"

TEMPLATE = """<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmp:Rating="{rating}"{label}>
{keywords}  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


def sidecar_path(photo: Path) -> Path:
    return Path(photo).with_suffix(".xmp")


def _parse(path: Path) -> tuple[str, ET.Element, str]:
    """(text before the root element, root, text after it); namespaces registered so the
    prefixes other apps wrote (crs:, lr:, darktable:) survive a rewrite."""
    text = path.read_text(encoding="utf-8-sig")
    try:
        for _, (prefix, uri) in ET.iterparse(io.StringIO(text), events=("start-ns",)):
            if prefix and not re.fullmatch(r"ns\d+", prefix):
                ET.register_namespace(prefix, uri)
        root = ET.fromstring(text)
    except ET.ParseError as e:
        raise ValueError(f"{path.name}: not a readable XMP sidecar ({e}); left unchanged") from e
    start = re.search(r"<(?![?!])", text)
    head = text[: start.start()] if start else ""
    tail = re.search(r"(?:\s*<\?[^>]*\?>)*\s*$", text).group(0)  # trailing <?xpacket end?>
    return head, root, tail


def _description(root: ET.Element) -> ET.Element:
    if root.tag == DESCRIPTION:
        return root
    descs = list(root.iter(DESCRIPTION))
    for d in descs:  # prefer the one that already carries xmp: fields
        if any(k.startswith(f"{{{NS['xmp']}}}") for k in d.attrib) or d.find(RATING) is not None:
            return d
    if descs:
        return descs[0]
    rdf = root if root.tag == f"{{{NS['rdf']}}}RDF" else root.find(f"{{{NS['rdf']}}}RDF")
    if rdf is None:
        rdf = ET.SubElement(root, f"{{{NS['rdf']}}}RDF")
    return ET.SubElement(rdf, DESCRIPTION, {f"{{{NS['rdf']}}}about": ""})


def _get(desc: ET.Element, key: str) -> str | None:
    if key in desc.attrib:
        return desc.attrib[key]
    el = desc.find(key)
    return el.text.strip() if el is not None and el.text else None


def _set(desc: ET.Element, key: str, value: str) -> None:
    for el in desc.findall(key):
        desc.remove(el)
    desc.set(key, value)


def _keywords(desc: ET.Element) -> list[str]:
    subj = desc.find(f"{{{NS['dc']}}}subject")
    return [li.text or "" for li in subj.iter(LI)] if subj is not None else []


def _add_keywords(desc: ET.Element, keywords: list[str]) -> None:
    have = _keywords(desc)
    new = [k for k in keywords if k not in have]
    if not new:
        return
    subj = desc.find(f"{{{NS['dc']}}}subject")
    if subj is None:
        subj = ET.SubElement(desc, f"{{{NS['dc']}}}subject")
    bag = subj.find(f"{{{NS['rdf']}}}Bag")
    if bag is None:
        bag = ET.SubElement(subj, f"{{{NS['rdf']}}}Bag")
    for k in new:
        ET.SubElement(bag, LI).text = k


def read_sidecar(path: Path) -> dict:
    """Rating, label and keywords of a sidecar (None / [] where absent)."""
    _, root, _ = _parse(Path(path))
    desc = _description(root)
    rating = _get(desc, RATING)
    return {"rating": int(float(rating)) if rating not in (None, "") else None,
            "label": _get(desc, LABEL), "keywords": _keywords(desc)}


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".lumora-tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def update_sidecar(photo: Path, rating: int, label: str | None = None,
                   keywords: list[str] | None = None,
                   overwrite_rating: bool = False) -> tuple[Path, int | None]:
    """Create the sidecar of PHOTO or merge into the existing one.

    Returns (sidecar path, the existing rating that was kept, or None when RATING was
    written). A rating of 0 counts as unrated, as in Lightroom.
    """
    if not -1 <= rating <= 5:
        raise ValueError("rating must be -1 (reject) .. 5")
    out = sidecar_path(photo)
    if not out.exists():
        kw = ""
        if keywords:
            items = "".join(f"     <rdf:li>{escape(k)}</rdf:li>\n" for k in keywords)
            kw = f"   <dc:subject>\n    <rdf:Bag>\n{items}    </rdf:Bag>\n   </dc:subject>\n"
        lbl = f'\n    xmp:Label="{escape(label, {chr(34): "&quot;"})}"' if label else ""
        _write_atomic(out, TEMPLATE.format(rating=rating, label=lbl, keywords=kw))
        return out, None
    for prefix, uri in NS.items():
        ET.register_namespace(prefix, uri)
    head, root, tail = _parse(out)
    desc = _description(root)
    old = _get(desc, RATING)
    old_rating = int(float(old)) if old not in (None, "") else 0
    kept = old_rating if old_rating != 0 and not overwrite_rating else None
    if kept is None:
        _set(desc, RATING, str(rating))
    if label and (_get(desc, LABEL) is None or overwrite_rating):
        _set(desc, LABEL, label)
    if keywords:
        _add_keywords(desc, keywords)
    body = ET.tostring(root, encoding="unicode")
    _write_atomic(out, head + body + tail)
    return out, kept


def write_rating(photo: Path, rating: int, label: str | None = None,
                 keywords: list[str] | None = None, overwrite_rating: bool = False) -> Path:
    """Write RATING (and label/keywords) to PHOTO's sidecar; see `update_sidecar`."""
    return update_sidecar(photo, rating, label, keywords, overwrite_rating)[0]
