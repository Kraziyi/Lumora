"""Write ratings / color labels / keywords to XMP sidecars that Lightroom and darktable read."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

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


def write_rating(photo: Path, rating: int, label: str | None = None,
                 keywords: list[str] | None = None) -> Path:
    """Create or overwrite a minimal sidecar. TODO(phase-1): merge into existing sidecars."""
    if not -1 <= rating <= 5:
        raise ValueError("rating must be -1 (reject) .. 5")
    kw = ""
    if keywords:
        items = "".join(f"     <rdf:li>{escape(k)}</rdf:li>\n" for k in keywords)
        kw = f"   <dc:subject>\n    <rdf:Bag>\n{items}    </rdf:Bag>\n   </dc:subject>\n"
    lbl = f'\n    xmp:Label="{escape(label)}"' if label else ""
    out = sidecar_path(photo)
    out.write_text(TEMPLATE.format(rating=rating, label=lbl, keywords=kw))
    return out
