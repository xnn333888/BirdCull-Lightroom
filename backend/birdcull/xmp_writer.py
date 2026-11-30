"""Non-destructive Adobe XMP sidecar writer (compatible with both Lightroom & Lightroom Classic)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List

from .config import PhotoCullResult

NS = {
    "x": "adobe:ns:meta/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "xmp": "http://ns.adobe.com/xap/1.0/",
    "dc": "http://purl.org/dc/elements/1.1/",
    "lr": "http://ns.adobe.com/lightroom/1.0/",
}

for prefix, uri in NS.items():
    ET.register_namespace(prefix, uri)


def _q(prefix: str, tag: str) -> str:
    return f"{{{NS[prefix]}}}{tag}"


def _empty_xmp_tree() -> ET.ElementTree:
    xmpmeta = ET.Element(_q("x", "xmpmeta"))
    rdf = ET.SubElement(xmpmeta, _q("rdf", "RDF"))
    ET.SubElement(rdf, _q("rdf", "Description"), {_q("rdf", "about"): ""})
    return ET.ElementTree(xmpmeta)


def _merge_bag(desc: ET.Element, parent_tag: str, new_values: List[str]) -> None:
    if not new_values:
        return
    container = desc.find(parent_tag)
    if container is None:
        container = ET.SubElement(desc, parent_tag)
    bag = container.find(_q("rdf", "Bag"))
    if bag is None:
        bag = ET.SubElement(container, _q("rdf", "Bag"))

    existing = {li.text for li in bag.findall(_q("rdf", "li")) if li.text}
    for val in new_values:
        if val not in existing:
            li = ET.SubElement(bag, _q("rdf", "li"))
            li.text = val
            existing.add(val)


def write_xmp_sidecar(result: PhotoCullResult) -> Path:
    """
    Create or non-destructively update `<photo_stem>.xmp` next to the photo.
    Never modifies the original RAW/JPEG bytes; preserves any existing Lightroom edits in the XMP.
    """
    photo_path = Path(result.path)
    xmp_path = photo_path.with_suffix(".xmp")

    if xmp_path.exists():
        tree = ET.parse(xmp_path)
        root = tree.getroot()
        rdf = root.find(_q("rdf", "RDF"))
        if rdf is None:
            rdf = ET.SubElement(root, _q("rdf", "RDF"))
        desc = rdf.find(_q("rdf", "Description"))
        if desc is None:
            desc = ET.SubElement(rdf, _q("rdf", "Description"), {_q("rdf", "about"): ""})
    else:
        tree = _empty_xmp_tree()
        desc = tree.getroot().find(f".//{_q('rdf', 'Description')}")

    assert desc is not None

    # Rating: -1 represents Rejected in Adobe XMP convention when rejected, otherwise 0..5
    xmp_rating = -1 if result.pick_status == -1 and result.rating <= 1 else result.rating
    desc.set(_q("xmp", "Rating"), str(xmp_rating))

    # Hierarchical keywords (`lr:hierarchicalSubject` uses `|` delimiter) + flat `dc:subject`
    hier_subjects = [kw.replace(">", "|") for kw in result.keywords]
    flat_subjects = []
    for kw in result.keywords:
        for part in kw.split(">"):
            part = part.strip()
            if part and part not in flat_subjects:
                flat_subjects.append(part)

    _merge_bag(desc, _q("lr", "hierarchicalSubject"), hier_subjects)
    _merge_bag(desc, _q("dc", "subject"), flat_subjects)

    ET.indent(tree, space="  ")
    tree.write(xmp_path, encoding="utf-8", xml_declaration=True)
    return xmp_path
