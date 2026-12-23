"""Ink in 3D eligibility: does a training region touch the 3D Ink Detection Prize's reserved region?

The 3D Ink Detection Prize (https://scrollprize.org/prizes, section "3D Ink Detection Prize",
announced in https://scrollprize.substack.com/p/ink-in-3d-a-150k-prize-for-the-holiday) evaluates
on "the highest-z third of each 8-9 um scroll volume listed under the 2027 Grand Prize (the highest
1/3 of that listed volume's z-voxel range), plus any other scan, at any resolution, covering the
same physical region". No data from those regions may be used for training in any form, and no model
trained on them may be used as a teacher, an initialisation or a component (DINOVOL and ATLAS-15k
outside the reserved regions are the stated exceptions). Submissions must "list every volume and
region used in training, with coordinates".

This module answers two questions, as metadata only (it reads no scroll data and changes no map):

* ``check_regions`` -- for a training-region list (scroll, volume, segment, z-range or bounding
  box in level-0 voxels of a named volume), is any region inside a reserved z-range?
* ``check_profile`` -- for an ink-sdk profile, does any model in its lineage (fine-tuned from)
  or among its declared teachers train on a Grand Prize scroll, and if so, where?

Each answer has ``status`` True (overlap), False (clear) or None (unknown), like the training-overlap
flag. Rules (first that applies):

* **overlap** -- a region's level-0 z-range, in the listed volume's voxel frame (directly, or through a
  published volume registration), reaches the reserved range ``z >= floor(2 * Z / 3)``.
* **clear** -- the region is on a known scroll that is not a Grand Prize scroll, or its z-range ends below
  the reserved range in the listed volume's frame.
* **unknown** -- everything else: a Grand Prize scroll without coordinates, coordinates on another
  volume of that scroll with no published registration to the listed volume (for example a 2.4 um
  rescan), a scroll name that is not a known scroll (a typo or another spelling) when the volume id is
  not a listed Grand Prize volume, an unread or partial training list, unidentified start weights.

The scroll is the one of the region's ``volume_id`` when that is one of the 13 listed Grand Prize
volumes, whatever the scroll name says. Otherwise it is named by ``scroll``; a name is known when it
is a sample of the public open-data catalog or a Grand Prize scroll (``KNOWN_SCROLLS``).

Limits, stated plainly:

* The reserved start ``floor(2 * Z / 3)`` is a conservative reading of "the highest 1/3 of the z-voxel
  range" (a voxel that straddles the boundary counts as reserved). The organisers' own boundary is
  authoritative.
* "Any other scan covering the same physical region" is only checked where the public catalog
  publishes a registration (``volume_transforms``) between that scan and the listed volume; pass the
  catalog with ``catalog=``. Without one, the region is unknown, never clear. Registrations are affine
  and only as accurate as published.
* A region is checked by its z-range only (the reserved region spans the full x/y extent).
  A bounding box from a tifxyz ``meta.json`` covers the whole mesh, so it is conservative for labels
  drawn on part of it.
* The built-in volume table is coordinate metadata read from the public open-data bucket on
  2026-12-10 (``<volume>.zarr/0/.zarray``); the list of volumes follows the prize page on that date.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Iterable, Mapping

from .training_overlap import BUILTIN, lineage, norm_scroll

RULES_URL = "https://scrollprize.org/prizes"
RULES_SECTION = "3D Ink Detection Prize"
ANNOUNCEMENT_URL = "https://scrollprize.substack.com/p/ink-in-3d-a-150k-prize-for-the-holiday"
OPEN_DATA = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
CATALOG_URL = OPEN_DATA + "metadata.min.json"

STATUS_LABEL = {True: "overlap (reserved region)", False: "clear", None: "unknown"}

# ---------- the listed volumes ----------
# (scroll, volume id, pixel size um, level-0 shape z, y, x, zarr path). Volume ids and the list are from the
# prize page (2027 Grand Prize, "Eligible scroll volumes (13)"); shapes from <path>0/.zarray in the public bucket.
_GP = [
    ("PHerc0125", "20250821151825", 9.362, (20840, 8387, 8387), "PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/"),
    ("PHerc0191", "20250821151635", 9.362, (18977, 8387, 8387), "PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked.zarr/"),
    ("PHerc0211", "20250821151803", 9.362, (19416, 7948, 7948), "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/"),
    ("PHerc0257", "20250821151750", 9.362, (18872, 8388, 8388), "PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/"),
    ("PHerc0268", "20251110183117", 8.640, (14833, 12145, 12145), "PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr/"),
    ("PHerc0358", "20250821151737", 9.362, (14744, 7783, 7783), "PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr/"),
    ("PHerc0800", "20250521135224", 8.640, (24298, 9867, 9867), "PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/"),
    ("PHerc0813", "20250821151723", 9.362, (16993, 7947, 7947), "PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr/"),
    ("PHerc0826", "20250821151701", 9.362, (16920, 8169, 8169), "PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr/"),
    ("PHerc1203", "20250820131727", 9.362, (18977, 6844, 6844), "PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/"),
    ("PHerc1218", "20250521120456", 8.640, (23247, 7593, 7593), "PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked.zarr/"),
    ("PHerc1447", "20250521151220", 8.640, (24297, 8343, 8343), "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/"),
    ("PHerc1545", "20250821151648", 9.362, (20961, 7506, 7506), "PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/"),
]


def reserved_start(z_size: int) -> int:
    """First reserved z index: floor(2 * Z / 3), so the reserved range [start, Z) holds at least Z / 3 slices."""
    return (2 * int(z_size)) // 3


VOLUMES: dict[str, dict] = {
    norm_scroll(scroll): {
        "scroll": scroll,
        "volume_id": vid,
        "pixel_size_um": um,
        "shape_zyx": list(shape),
        "reserved_z": [reserved_start(shape[0]), shape[0]],
        "source": OPEN_DATA + path + "0/.zarray (read 2026-12-10); volume list: " + RULES_URL,
    }
    for scroll, vid, um, shape, path in _GP
}

# ---------- known scroll and sample names ----------
# The sample names of the public open-data catalog (the keys of "samples" in metadata.min.json,
# https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.min.json, read 2026-12-23),
# plus the 13 Grand Prize scrolls above. A region whose scroll name is not one of these (after
# norm_scroll, so "PHerc. 813" or "pherc0813" match "PHerc0813") is not taken as a non-Grand-Prize
# scroll: it is unknown, unless its volume_id is a listed Grand Prize volume.
KNOWN_SCROLLS_SOURCE = CATALOG_URL + " (sample names, read 2026-12-23); the 13 Grand Prize scrolls of " + RULES_URL
_KNOWN = [
    "PHerc0009B", "PHerc0115", "PHerc0125", "PHerc0139", "PHerc0172", "PHerc0175A",
    "PHerc0175B", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268", "PHerc0306B",
    "PHerc0332", "PHerc0343", "PHerc0343P", "PHerc0358", "PHerc0483A", "PHerc0483B",
    "PHerc0490A", "PHerc0490B", "PHerc0500P2", "PHerc0525", "PHerc0608p", "PHerc0800",
    "PHerc0802", "PHerc0803", "PHerc0804", "PHerc0813", "PHerc0814", "PHerc0826",
    "PHerc0841", "PHerc0842", "PHerc0846A", "PHerc0846B", "PHerc1203", "PHerc1212",
    "PHerc1218", "PHerc1299", "PHerc1447", "PHerc1451", "PHerc1455", "PHerc1482p",
    "PHerc1542", "PHerc1545", "PHerc1585p", "PHerc1592p", "PHerc1667", "PHerc1667Cr1Fr3",
    "PHerc1756p", "PHerc51Cr4Fr8", "PHercMAN5", "PHercMANB", "PHercMANBp", "PHercParis1Fr34",
    "PHercParis1Fr39", "PHercParis2Fr143", "PHercParis2Fr47", "PHercParis3", "PHercParis4", "cass94snumero",
]
KNOWN_SCROLLS: frozenset[str] = frozenset(norm_scroll(n) for n in _KNOWN) | frozenset(VOLUMES)

# listed Grand Prize volume id -> its entry in VOLUMES
VOLUMES_BY_ID: dict[str, dict] = {v["volume_id"]: v for v in VOLUMES.values()}

# Models the prize page names as allowed ("popular team and community models are allowed"), by registry key.
ORGANISER_ALLOWED = {
    "ink_9um-s42": "ink_9um",
    "ink_9um-s43": "ink_9um",
    "reader-v3": "reader-v3",
    "reader-v4": "reader-v4",
}
ORGANISER_NOTE = (
    f"{RULES_URL} ({RULES_SECTION}, Judging): 'popular team and community models are allowed, alongside DINOVOL: "
    "for example reader-v3, reader-v4, ink_9um and the m7 surface prediction model'"
)

LIMITS = [
    "reserved start is floor(2*Z/3) of the listed volume's level-0 z size, a conservative reading of 'the highest "
    "1/3 of that listed volume's z-voxel range'; the organisers' boundary is authoritative",
    "another scan of the same physical region is only checked through a published catalog registration; "
    "without one the region is unknown",
    "regions are compared by z only; a tifxyz meta.json bbox covers the whole mesh",
    "profile checks rely on published training lists; 'clear' means no Grand Prize scroll (or no reserved "
    "z-range) in the documented data, not an audit of the weights",
]


def grand_prize_volume(scroll) -> dict | None:
    """The listed 8-9 um volume of a Grand Prize scroll, or None when the scroll is not one."""
    return VOLUMES.get(norm_scroll(scroll) or "")


def known_scroll(scroll) -> bool:
    """Whether a scroll name is a sample of the public catalog or a Grand Prize scroll (KNOWN_SCROLLS)."""
    return (norm_scroll(scroll) or "") in KNOWN_SCROLLS


# ---------- registrations ----------
def _affine(rows) -> list[list[float]]:
    if len(rows) != 3 or any(len(r) != 4 for r in rows):
        raise ValueError(f"expected a 3x4 matrix, got {rows!r}")
    return [[float(v) for v in r] for r in rows]


def _invert(m: list[list[float]]) -> list[list[float]]:
    import numpy as np

    full = np.eye(4)
    full[:3, :] = np.asarray(m, dtype=float)
    return np.linalg.inv(full)[:3, :].tolist()


def _apply(m: list[list[float]], p: Iterable[float]) -> list[float]:
    x, y, z = p
    return [r[0] * x + r[1] * y + r[2] * z + r[3] for r in m]


def load_catalog(path) -> dict:
    """The public open-data catalog (metadata.json or metadata.min.json), read from a local file."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def registration(catalog: Mapping | None, scroll, from_volume: str, to_volume: str) -> list[list[float]] | None:
    """Level-0 [x, y, z] of `from_volume` -> level-0 of `to_volume`, from the catalog's
    `volume_transforms` (rows of [R | t] on column vectors [x, y, z, 1], as vc_reader reads them), or the
    inverse of the reverse registration. None when the two volumes are not registered."""
    if not catalog:
        return None
    samples = catalog.get("samples", catalog)
    wanted = norm_scroll(scroll)
    sample = next((v for k, v in samples.items() if norm_scroll(k) == wanted), None)
    if not sample:
        return None
    groups = ((sample.get("sample") or {}).get("properties") or {}).get("volume_transforms") or []
    for forward in (True, False):
        src, dst = (from_volume, to_volume) if forward else (to_volume, from_volume)
        for group in groups:
            if str(group.get("from_volume_id")) != src:
                continue
            for t in group.get("transforms") or []:
                if str(t.get("to_volume_id")) == dst and t.get("matrix"):
                    m = _affine(t["matrix"])
                    return m if forward else _invert(m)
    return None


# ---------- regions ----------
_REGION_KEYS = ("scroll", "volume_id", "segment", "z_range", "bbox_xyz", "level", "tifxyz_meta", "note", "source")


def _volume_from_text(text) -> str | None:
    """A volume id in a name such as '...-on-20250521151220-8.64um.tifxyz' or '...-volume-20250521151220.zarr'."""
    m = re.search(r"(?:-on-|volume-)(\d{14})(?!\d)", str(text or ""))
    return m.group(1) if m else None


def _floats(value, n: int, what: str) -> list[float]:
    if isinstance(value, str):
        value = [v for v in re.split(r"[,\s:;]+", value.strip("[]() ")) if v]
    values = [float(v) for v in value]
    if len(values) != n:
        raise ValueError(f"{what} needs {n} numbers, got {value!r}")
    return values


def normalise_region(raw: Mapping, base: Path | None = None) -> dict:
    """One training region with its coordinates read.

    Accepted keys: `scroll` (or a `volume_id` that is a listed Grand Prize volume), `volume_id`, `segment`,
    `note`, `source`, and one of `z_range` ([z0, z1), half-open), `bbox_xyz` ([[x0, y0, z0], [x1, y1, z1]], inclusive, as in a tifxyz
    meta.json) or `tifxyz_meta` (path to a tifxyz meta.json; its volume id is read from the folder name
    `...-on-<volume id>-...` when not given). `level` (default 0) is the OME-Zarr level the coordinates
    are in; level L is scaled by 2**L. The result adds the level-0 z interval `z0` <= z < `z1` (None
    without coordinates) and the box corners.
    """
    region = {k: raw.get(k) for k in _REGION_KEYS if raw.get(k) not in (None, "")}
    meta_path = region.get("tifxyz_meta")
    bbox = raw.get("bbox_xyz") or None
    if meta_path:
        p = Path(meta_path)
        if base is not None and not p.is_absolute():
            p = base / p
        meta = json.loads(p.read_text(encoding="utf-8"))
        bbox = meta.get("bbox")
        if bbox is None:
            raise ValueError(f"{p}: tifxyz meta.json has no bbox")
        region.setdefault("volume_id", _volume_from_text(meta_path))
    if not region.get("volume_id"):
        region.pop("volume_id", None)
        found = _volume_from_text(raw.get("segment"))
        if found:
            region["volume_id"] = found
    if region.get("volume_id") is not None:
        region["volume_id"] = str(region["volume_id"]).strip()
    level = int(raw.get("level") or 0)
    factor = 2 ** level
    corners = None
    if bbox is not None:
        if isinstance(bbox, str):
            bbox = json.loads(bbox)
        lo = [v * factor for v in _floats(bbox[0], 3, "bbox_xyz[0]")]
        hi = [v * factor for v in _floats(bbox[1], 3, "bbox_xyz[1]")]
        corners = [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        zmin, zmax = min(lo[2], hi[2]), max(lo[2], hi[2])
        # inclusive box: voxels floor(zmin) .. floor(zmax), and a coarse voxel spans `factor` level-0 slices
        z0, z1 = math.floor(zmin), math.floor(zmax) + factor
    elif raw.get("z_range") not in (None, ""):
        a, b = _floats(raw["z_range"], 2, "z_range")
        if not b > a:
            raise ValueError(f"z_range must be z0 < z1 (half-open), got {raw['z_range']!r}")
        z0, z1 = math.floor(a * factor), math.ceil(b * factor)
    else:
        z0 = z1 = None
    region.update(level=level, z0=z0, z1=z1, corners=corners)
    return region


def _verdict(status, note, region, **extra) -> dict:
    return {
        "status": status,
        "flag": STATUS_LABEL[status],
        "note": note,
        "region": {k: region.get(k) for k in _REGION_KEYS if region.get(k) is not None},
        **extra,
    }


def check_region(region: Mapping, catalog: Mapping | None = None) -> dict:
    """Eligibility verdict for one region (raw or from :func:`normalise_region`)."""
    if "z0" not in region:
        region = normalise_region(region)
    scroll = region.get("scroll")
    # A listed Grand Prize volume id identifies the scroll whatever the name says (a typo or a variant
    # such as "PHerc0813_v2" must not hide a reserved region).
    gp = VOLUMES_BY_ID.get(str(region.get("volume_id") or ""))
    by_volume = gp is not None
    if gp is None:
        if not scroll:
            return _verdict(None, "no scroll name: cannot check", region)
        gp = grand_prize_volume(scroll)
    if gp is None:
        if not known_scroll(scroll):
            return _verdict(None, f"{scroll} is not a known scroll name and the volume id is not a listed Grand "
                                  "Prize volume: cannot tell whether it is a Grand Prize scroll",
                            region, known_scrolls=KNOWN_SCROLLS_SOURCE)
        return _verdict(False, f"{scroll} is not a Grand Prize scroll: no reserved region", region)
    listed = gp["volume_id"]
    mismatch = ""
    if by_volume and scroll and norm_scroll(scroll) != norm_scroll(gp["scroll"]):
        mismatch = f"; volume {listed} is the listed volume of {gp['scroll']}, not of {scroll}"
    start, z_size = gp["reserved_z"]
    common = {"grand_prize_volume": listed, "reserved_z": [start, z_size]}
    if region.get("z0") is None:
        return _verdict(None, f"{gp['scroll']} is a Grand Prize scroll and the region has no coordinates: "
                              "treat it as reserved until its z-range is given" + mismatch, region, **common)
    vol = region.get("volume_id")
    if not vol:
        return _verdict(None, f"{gp['scroll']}: coordinates without a volume id; pass volume_id "
                              f"(the listed volume is {listed})", region, **common)
    z0, z1, frame = region["z0"], region["z1"], "listed volume"
    if vol != listed:
        m = registration(catalog, scroll, vol, listed)
        if m is None:
            why = "no catalog was given" if not catalog else "the catalog publishes no registration between them"
            return _verdict(None, f"coordinates are on volume {vol}, not the listed volume {listed}, and {why}: "
                                  "the same physical region in another scan needs a registration", region, **common)
        if region.get("corners") is None:
            return _verdict(None, f"volume {vol} is registered to {listed}, but a z_range alone cannot be mapped "
                                  "through a registration (x and y matter): give bbox_xyz", region, **common)
        zs = [_apply(m, c)[2] for c in region["corners"]]
        z0, z1 = math.floor(min(zs)), math.floor(max(zs)) + 2 ** int(region.get("level") or 0)
        frame = f"registered from {vol} (catalog volume_transforms)"
    out = {**common, "z_in_listed_volume": [z0, z1], "frame": frame}
    if z1 > start:
        n = min(z1, z_size) - max(z0, start)
        note = f"z {z0}..{z1 - 1} reaches the reserved range z >= {start} of {listed}"
        if n <= 0:
            note += f" (but lies entirely beyond the volume's z range 0..{z_size - 1}: check the coordinates)"
        return _verdict(True, note + mismatch, region, overlap_slices=max(n, 0), **out)
    note = f"z {z0}..{z1 - 1} leaves {start - z1} slices before the reserved range z >= {start} of {listed}"
    if z0 < 0 or z1 > z_size:
        note += f" (outside the volume's z range 0..{z_size - 1}: check the coordinates)"
    return _verdict(False, note + mismatch, region, margin_slices=start - z1, **out)


def read_regions(path) -> list[dict]:
    """Training regions from a JSON list (or {"regions": [...]}) or a CSV with a header row."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".csv":
        rows = list(csv.DictReader(text.splitlines()))
    else:
        data = json.loads(text)
        rows = data.get("regions", []) if isinstance(data, dict) else data
    return [normalise_region(row, base=p.parent) for row in rows]


def summarise(verdicts: list[dict]) -> dict:
    """Overlap if any overlaps, else unknown if any is unknown (or there is nothing), else clear."""
    statuses = [v["status"] for v in verdicts]
    status = True if True in statuses else (None if None in statuses or not statuses else False)
    return {
        "status": status,
        "flag": STATUS_LABEL[status],
        "counts": {STATUS_LABEL[s]: statuses.count(s) for s in (True, None, False)},
    }


def check_regions(regions: Iterable[Mapping], catalog: Mapping | None = None) -> dict:
    """Verdicts for a training-region list, with a summary, the rules URL and the limits."""
    verdicts = [check_region(r, catalog) for r in regions]
    return {**summarise(verdicts), "regions": verdicts, "rules": RULES_URL, "limits": LIMITS}


# ---------- profiles ----------
def _scroll_list(entry: Mapping) -> tuple[list[str], bool, str | None]:
    ts = entry.get("training_scrolls") or {}
    scrolls = list(ts.get("scrolls") or [])
    for key in ("in_sample", "selection"):
        for spec in entry.get(key) or []:
            if spec.get("scroll") and spec["scroll"] not in scrolls:
                scrolls.append(spec["scroll"])
    return scrolls, bool(ts.get("complete")), ts.get("source")


def _entry_check(entry: Mapping, role: str, catalog) -> dict:
    scrolls, complete, source = _scroll_list(entry)
    verdicts = [check_region(r, catalog) for r in entry.get("ink3d_regions") or []]
    gp_scrolls = [s for s in scrolls if grand_prize_volume(s)]
    covered = {norm_scroll(v["region"].get("scroll")) for v in verdicts}
    missing = [s for s in gp_scrolls if norm_scroll(s) not in covered]
    verdicts += [check_region({"scroll": s}, catalog) for s in missing]
    allowed = ORGANISER_ALLOWED.get(entry.get("key"))
    notes = []
    if any(v["status"] is True for v in verdicts):
        status = True
    elif allowed:
        status = False
        notes.append(f"named as allowed on the prize page ({allowed})")
    elif any(v["status"] is None for v in verdicts):
        status = None
    elif not complete:
        status = None
        notes.append("training list not published, or not read in full")
    else:
        status = False
        notes.append("trains on " + ", ".join(gp_scrolls) + " outside the reserved z-range" if gp_scrolls
                     else "no Grand Prize scroll in the documented training data")
    return {
        "model": entry.get("model"),
        "key": entry.get("key"),
        "role": role,
        "status": status,
        "flag": STATUS_LABEL[status],
        "training_scrolls": scrolls,
        "list_complete": complete,
        "grand_prize_scrolls": gp_scrolls,
        "regions": verdicts,
        "organiser_allowed": bool(allowed),
        "note": "; ".join(notes) or None,
        "source": (ORGANISER_NOTE + "; " if allowed else "") + (source or entry.get("source") or ""),
    }


def check_profile(profile_id, registry=None, catalog: Mapping | None = None) -> dict:
    """3D-prize eligibility of a profile's checkpoint: every model in its lineage and, recursively,
    every declared teacher. Overlap if any model overlaps, unknown if any is unknown, else clear."""
    reg = BUILTIN if registry is None else registry
    by_key = {e["key"]: e for e in reg if e.get("key")}
    chain = lineage(profile_id, reg)
    base = {"profile_id": profile_id, "rules": RULES_URL, "limits": LIMITS}
    if not chain:
        return {**base, "status": None, "flag": STATUS_LABEL[None], "models": [],
                "note": "profile not in the training-overlap table: eligibility unknown"}
    models: list[dict] = []
    seen: set = set()
    todo = [(e, "checkpoint" if i == 0 else "base model (fine-tuned from)") for i, e in enumerate(chain)]
    notes = []
    while todo:
        entry, role = todo.pop(0)
        if entry.get("key") in seen:
            continue
        seen.add(entry.get("key"))
        models.append(_entry_check(entry, role, catalog))
        for teacher in entry.get("teachers") or []:
            if teacher in by_key:
                todo.append((by_key[teacher], f"teacher of {entry.get('model')}"))
            else:
                notes.append(f"teacher {teacher} of {entry.get('model')} is not in the table")
    last = chain[-1]
    if last.get("fine_tuned_from"):
        notes.append(f"base model {last['fine_tuned_from']} is not in the table")
    if str(last.get("start_weights") or "").startswith("unidentified") and not ORGANISER_ALLOWED.get(last.get("key")):
        notes.append(f"start weights of {last.get('model')} are unidentified")
    statuses = [m["status"] for m in models]
    status = True if True in statuses else (None if None in statuses or notes else False)
    return {**base, "status": status, "flag": STATUS_LABEL[status], "models": models,
            "note": "; ".join(notes) or None}


def profile_rows(results: Iterable[Mapping]) -> list[dict]:
    """One flat row per (profile, model in its lineage or teachers), for tables."""
    rows = []
    for r in results:
        for m in r.get("models") or [{}]:
            rows.append({
                "profile": r["profile_id"], "profile_flag": r["flag"], "model": m.get("model"),
                "role": m.get("role"), "model_flag": m.get("flag"),
                "grand_prize_scrolls": ",".join(m.get("grand_prize_scrolls") or []), "note": m.get("note"),
            })
    return rows
