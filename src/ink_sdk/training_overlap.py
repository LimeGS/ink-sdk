"""Known training overlap: was this checkpoint, or a model it was fine-tuned from, trained on this segment?

A map on a segment the checkpoint (or its base) was trained on measures fit, not
generalisation. This module keeps a small, sourced registry of profile/segment
pairs and answers

  lookup_profile(profile_id, scroll, segment, paths=...) -> dict

with ``status`` True (in-sample), False (held out) or None (unknown). It is
metadata only: it never changes a probability map, a liveness verdict or an exit
code.

Rules (first that applies):

* **in-sample** -- the segment is in the training list of the checkpoint itself
  (``seen_by: "checkpoint"``) or of a model it was fine-tuned from
  (``seen_by: "base model"``, ``inherited: True``). The whole lineage is
  walked; every hit is listed under ``evidence``.
* **held out** -- only when a held-out record with an accepted ``basis`` covers
  every model in the lineage: ``stated`` (the author's card or training code
  says so) or ``complete list`` (not in a training list whose whole chain of
  start weights is published and read; by definition this covers the lineage).
* **unknown** -- everything else: a profile or segment that is not listed, a
  model whose start weights are not identified, a held-out record whose basis
  is only a later segment timestamp (``after upload``) or a near-identical id or
  re-render of the same sheet, a segment used for checkpoint selection, and an
  ambiguous input (conflicting scroll / segment ids). "Not listed" is never
  evidence of held out.

Segments are named three ways and all are matched: the public 14-digit segment
id (20250108000005), the public w-number in a segment folder name
(20250108000005-w030_2025010818 -> w030), and the case name of the
scrollprize/ink_9um label dataset (pherc0139-w017). The label dataset uses its
own w-numbers, which do not follow the public ones, so a label case name is
only matched as a label case name. Matching is by segment key only: a
neighbouring wrap or another segment over the same area is not caught.

Scroll and segment identifiers are resolved once, from the ORIGINAL input
(surface volume, mesh, CT, segment id) plus the optional ``--scroll`` /
``--segment`` overrides, with :func:`resolve_input`. The battery resolves them
before it writes its temporary depth windows and hands the result to every
cell, so a single ``infer`` and a battery cell report the same status. Only
identifiers live here; no scroll data.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Mapping

# ---------- sources ----------
JO_TUD_2349 = (
    "jo-tud, ScrollPrize/villa#2349 "
    "(https://github.com/ScrollPrize/villa/pull/2349#issuecomment-6548401630): "
    "model x labelled-set table for ink_9um s42/s43, ink9um-dense-native and v8-in on PHerc0139 and 0343P"
)
JO_TUD_17 = (
    "jo-tud, LimeGS/ink-sdk#17 (https://github.com/LimeGS/ink-sdk/issues/17#issuecomment-6876506166): "
    "lineage and training lists read from embedded configs, meta.json files and model cards"
)
INK9_CARD = (
    "scrollprize/ink_9um model card @7109667e (https://huggingface.co/scrollprize/ink_9um), 'Training data': "
    "PHerc0139 (9), Scroll 1667 (6), PHerc Paris 4 (8), PHerc0814 (1) plus 5 native 0139 segments; "
    "one config, the two runs differ only by seed"
)
DENSE_CONFIG = (
    "Nieuwlaar/ink9um-dense-native @b894a049, training/configs/train_dense_native.json "
    "(https://huggingface.co/Nieuwlaar/ink9um-dense-native)"
)
V8IN_LIST = (
    "v8-in training list = patch pack segments.json [train]; v8-in starts from Kinetics video weights "
    "(no CT start checkpoint), per " + JO_TUD_17
)
TRACE_CARD = (
    "TRACE v3B model card, Jashann/vesuvius-scrolling @4f4997ad MODEL_CARD.md "
    "(https://github.com/Jashann/vesuvius-scrolling/blob/4f4997adcccaa9124ab5af02605233f7e3388c69/MODEL_CARD.md)"
)
AHN_CARD = (
    "A-hn model card and checkpoints/hn4_s{0,1,2}_final/meta.json, Prodigle/pherc0306b-ink-ahn @e57c4d54 "
    "(https://huggingface.co/Prodigle/pherc0306b-ink-ahn)"
)

V8IN_CARD = (
    "v8-in model card, YoussefMoNader/ink-8um-v8in (https://huggingface.co/YoussefMoNader/ink-8um-v8in): "
    "'v8 patch pack ... 16 segments across Scroll 1, Scroll 5, PHerc. 1667, PHerc. 0139, PHerc. 0814, "
    "PHerc. 0500P2 and a fragment'"
)
READER_V2_CARD = (
    "Reader v2 model card and train_config.json, domenicor046/reader-v2 (https://huggingface.co/domenicor046/reader-v2): "
    "init reader-v2-init-ft12k.pth (an ink9um-dense checkpoint fine-tuned 12k steps at 116 keV); the config's corpus "
    "('29 representations across 4 scrolls') is not read here"
)
READER_V3_CARD = (
    "Reader V3 model card, domenicor046/reader-v3 (https://huggingface.co/domenicor046/reader-v3): "
    "names neither its training list nor its start weights"
)
READER_V4_CARD = (
    "Reader V4 model card, domenicor046/reader-v4 (https://huggingface.co/domenicor046/reader-v4), 'How it was trained': "
    "from scratch, labels built from Reader V3's training corpus (not listed)"
)
ARGUS_V2_CARD = (
    "Argus V2 model card, ruiconte/argus-v2 (https://huggingface.co/ruiconte/argus-v2): start Reader V3; data a 30 % "
    "block share of the 70 native segments of domenicor046/reader-v2-labels (PHerc0139, 0814, 0500P2, 0009B, 0343P, "
    "0172); 'Never used for training or selection: PHerc0841 and PHerc1447'"
)
ARGUS_V3_CARD = (
    "Argus V3 model card, ruiconte/argus-v3 (https://huggingface.co/ruiconte/argus-v3): weight average of four Reader V3 "
    "fine-tunes on random 30 % block shares of the 70 native segments; the fourth run also used the authors' 2.4 um "
    "renders (PHerc0139, 1667, Paris 4, 0814); 'Never used for training or selection: PHerc0841 and PHerc1447'"
)
RECTINA_M4_CARD = (
    "Rectina m4 card, evilaliv3/rectina m4/README.md (https://huggingface.co/evilaliv3/rectina/tree/main/m4): "
    "'87 training segments from 8 scrolls (0139 30, 0500P2 16, 0009B 9, Paris4 8, 0814 8, 1667 6, 0343P 6, 0172 4)'; "
    "0343, 0841 and 1447 are control units"
)
RECTINA_M6_CARD = (
    "Rectina m6 card, evilaliv3/rectina m6/README.md (https://huggingface.co/evilaliv3/rectina/tree/main/m6, "
    "revision 237afe2): 'a checkpoint of the same training chain as m3 and m4: m6 is the final stage of the "
    "chain'; 'm6 is the checkpoint at the end of stage 4 of its chain and was trained on 87 segments of the scrolls "
    "PHerc. 0139, 0500P2, 0009B, Paris 4, 0814, 1667, 0343P and 0172'; the training paths and segment names of the "
    "embedded configuration are removed"
)
STUDIO_README = (
    "Studio README, priyankaranke/vesuvius-studio-multiscroll-cpt "
    "(https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt): epoch 9 trained on PHerc0814, PHerc0841 and "
    "PHerc0009B ('No PHerc0211, Scroll 1 or pretrained data was used'); continued on 'twelve other scroll groups' "
    "(Expanded9 rows incl. Scroll 1, Scroll 5, PHerc0139, PHerc1667, PHerc0500P2, PHercMAN5 and fragments; "
    "reader-v2 labels from PHerc0139, 0500P2, 0343P and 0172); 'PHerc0211 is excluded from training'"
)
JEFF_CARD = (
    "jeff's PHerc. 0846A Submission 8 card, pscamillo/jeff-0846a-submission-8 "
    "(https://huggingface.co/pscamillo/jeff-0846a-submission-8): Reader V3 '1000 steps on ten native 9.36 um scrolls, "
    "PHerc. 0846A weighted 4x' (the other nine are not named); v8in fine-tuned from Prodigle/pherc0306b-ink-ahn; "
    "studio from the Studio multi-scroll repository (file not named)"
)
READER_V3_CONFIG = (
    "training config embedded in domenicor046/reader-v3 reader-v3.pth (sha256 ea405417..., the "
    "ink_9um@reader-v3 pin): 13 dataset groups, 99 segments; its 70 native segments are exactly the manifest of "
    "domenicor046/reader-v2-labels. Its start checkpoint (v2ctx_v2_256_long256/train/ckpt_030000.pth) is not public"
)
ARGUS_PREP = (
    "ruiconte/ink-swarm @0adb666f, native_v2_prep.py (https://github.com/ruiconte/ink-swarm): VAL = "
    "20260302000001-w050, 20250511200236, 20250925212701; 'keep = [b for b in blocks if rng.random() < frac] or "
    "blocks[:1]', so every other segment with supervised blocks gives at least one training block"
)
JEFF_CONFIG = (
    "training config embedded in pscamillo/jeff-0846a-submission-8 readerv3_001000.pth (sha256 7b78270e..., the "
    "ink_9um@jeff-0846a-sub8 pin): 10 dataset groups, 150 segments on PHerc0846A, 0343, 0009B, 1447, 0841, 0172, "
    "0139, 0500P2 and 0306B"
)
STUDIO_CPT_README = (
    "Studio multi-scroll CPT README, priyankaranke/vesuvius-studio-multiscroll-cpt studio-multiscroll-cpt-20261023 "
    "(https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt): 'Evaluation | every 2,000 updates: PHerc0211 "
    "held-out AP'; 'at peak LR 1e-4 the step-2,000 evaluation dipped (PHerc0211 0.795, holdout 0.734) ... so from "
    "update 2,167 the peak LR is 6e-5 with an EMA'; 'No PHerc0211 pixel was used for training'"
)
STUDIO_SOFTLOSS_README = (
    "Studio soft-loss README, priyankaranke/vesuvius-studio-multiscroll-cpt studio-softloss-20261023 "
    "(https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt): 'evaluation every 1,000', PHerc0211 AP at "
    "1k/2k/3k; 'without losing PHerc0211 ranking'"
)
PHERC1447_META = (
    "public tifxyz meta.json bbox of PHerc1447 20260928183143-w058 and 20260928183144-w060 on volume 20250521151220 "
    "(https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/segments/<id>-<w>/mesh/"
    "<id>-on-20250521151220-8.64um.tifxyz/meta.json, read 2026-12-10); matched to the card's 'PHerc. 1447 team labels "
    "(w058, w060)' by w-number"
)

# ---------- vocabulary ----------
USE_TRAINING = "training"
USE_SELECTION = "checkpoint selection"
BASIS_STATED = "stated"
BASIS_COMPLETE = "complete list"
BASIS_AFTER_UPLOAD = "after upload"
#: held-out bases that establish held out on their own; anything else stays unknown
ACCEPTED_HELD_OUT_BASES = (BASIS_STATED, BASIS_COMPLETE)

LABEL = {True: "in-sample (training overlap)", False: "held out", None: "unknown"}

# ---------- built-in table ----------
# PHerc0139: public w-number -> (public segment id, ink_9um label case name or None).
# Case -> segment from the label .zattrs (source_surface_volume), per jo-tud on villa#2349.
# The label case numbers do NOT follow the public ones: label pherc0139-w016 is public
# w029, pherc0139-w028 is public w044, pherc0139-w029 is public w045.
_P0139 = {
    "w029": ("20250108000004", "pherc0139-w016"),
    "w030": ("20250108000005", "pherc0139-w017"),
    "w033": ("20260219000000", None),
    "w035": ("20260317000000", "pherc0139-w035"),
    "w039": ("20260302000000", "pherc0139-w039"),
    "w040": ("20250831000000", "pherc0139-w040"),
    "w041": ("20260108000000", "pherc0139-w041"),
    "w043": ("20260112000000", "pherc0139-w043"),
    "w044": ("20260115000000", "pherc0139-w028"),
    "w045": ("20260126000000", "pherc0139-w029"),
}


def _seg(w, **extra):
    sid, case = _P0139[w]
    spec = {"scroll": "PHerc0139", "segment_id": sid, "public_w": w}
    if case:
        spec["label_case"] = case
    return {**spec, **extra}


_INK9_CASES = ["w029", "w030", "w035", "w039", "w040", "w041", "w043", "w044", "w045"]
_ZATTRS = "label case in the ink_9um training config; case -> segment from .zattrs source_surface_volume"
_INK9_0139_TRAIN = [_seg(w, evidence=_ZATTRS) for w in _INK9_CASES]
_INK9_0139_TRAIN[0]["note"] = "part of public w029 is the ink_9um online-validation region"
_INK9_HELD = [
    {
        "scroll": "PHerc0343P",
        "segment_id": "*",
        "basis": BASIS_COMPLETE,
        "note": "ink_9um trains on PHerc0139, Scroll 1667, Paris 4 and PHerc0814 only, from no start checkpoint; "
                "0343P is a separately scanned fragment (no shared voxel with PHerc0343)",
        "source": INK9_CARD + "; " + JO_TUD_2349 + "; " + JO_TUD_17,
    }
]

# dense-native: the nine label cases, w033, and native-scan config entries read as public
# w-numbers (only the w-number is known for those, so they match on it alone).
_DENSE_CONFIG_ONLY = ["w032", "w034", "w046", "w049", "w050"]
_DENSE_TRAIN = (
    [_seg(w, evidence=_ZATTRS) for w in _INK9_CASES]
    + [_seg("w033", evidence="native-scan config entry read as public w033 (jo-tud)")]
    + [
        {
            "scroll": "PHerc0139",
            "public_w": w,
            "evidence": "native-scan config entry read as public w-number; mapping not checked",
        }
        for w in _DENSE_CONFIG_ONLY
    ]
)

_CANVAS = "patch pack 0139_<w>v* has exactly the canvas size of the public 9.362 um segment (not a byte check)"
_V8IN_TRAIN = [_seg(w, evidence=_CANVAS) for w in ("w033", "w035", "w041", "w044")]
_V8IN_HELD = [
    _seg(w, basis=BASIS_COMPLETE, source=JO_TUD_2349 + "; " + V8IN_LIST)
    for w in ("w029", "w030", "w039", "w040", "w043", "w045")
] + [
    {
        "scroll": "PHerc0343P",
        "segment_id": "20250511003658",
        "basis": BASIS_COMPLETE,
        "note": "0343P ir-truth-9um",
        "source": JO_TUD_2349 + "; " + V8IN_LIST,
    }
]

# TRACE v3B used these for checkpoint selection (card, 'Checkpoint selection (disclosure)').
_TRACE_SELECTION = [
    _seg("w043", evidence="scored every 1000-1500 steps; best mean AUC kept", source=TRACE_CARD),
    {"scroll": "PHerc0841", "segment_id": "20260220213127", "public_w": "w00",
     "evidence": "PHerc0841 w00; 'never trained on, not never looked at'", "source": TRACE_CARD + "; " + JO_TUD_17},
    {"scroll": "PHerc0841", "segment_id": "20260220214732",
     "evidence": "one of the card's ag144 / ag174; segment id per jo-tud", "source": TRACE_CARD + "; " + JO_TUD_17},
    {"scroll": "PHerc0841", "segment_id": "20260221022814",
     "evidence": "one of the card's ag144 / ag174; segment id per jo-tud", "source": TRACE_CARD + "; " + JO_TUD_17},
]

_AHN_ANCHORS = [
    {"scroll": "PHerc1447", "public_w": w, "evidence": "meta.json data.anchor (PHerc1447 team labels)"}
    for w in ("w058", "w060")
]

# PHerc1447 is a Grand Prize scroll: the z-ranges of A-hn's team-label windings, on its listed 8.64 um volume.
_AHN_1447_REGIONS = [
    {"scroll": "PHerc1447", "volume_id": "20250521151220", "segment": f"{sid}-{w}", "bbox_xyz": box,
     "source": PHERC1447_META}
    for sid, w, box in (
        ("20260928183143", "w058", [[2170.705322265625, 2186.465087890625, 11004.916015625],
                                    [5485.2587890625, 4541.685546875, 14497.900390625]]),
        ("20260928183144", "w060", [[2149.599609375, 2162.91796875, 11006.662109375],
                                    [5549.029296875, 4589.97509765625, 14498.3583984375]]),
    )
]

def _held_scroll(scroll, basis, note, source):
    return {"scroll": scroll, "segment_id": "*", "basis": basis, "note": note, "source": source}


_NEVER = "'Never used for training or selection' (card)"
HELD_0841_A2 = _held_scroll("PHerc0841", BASIS_STATED, _NEVER, ARGUS_V2_CARD)
HELD_1447_A2 = _held_scroll("PHerc1447", BASIS_STATED, _NEVER, ARGUS_V2_CARD)
HELD_0841_A3 = _held_scroll("PHerc0841", BASIS_STATED, _NEVER, ARGUS_V3_CARD)
HELD_1447_A3 = _held_scroll("PHerc1447", BASIS_STATED, _NEVER, ARGUS_V3_CARD)
_CONTROL = "control unit; not among the card's 8 training scrolls"
HELD_0841_R = _held_scroll("PHerc0841", BASIS_STATED, _CONTROL, RECTINA_M4_CARD)
HELD_1447_R = _held_scroll("PHerc1447", BASIS_STATED, _CONTROL, RECTINA_M4_CARD)
HELD_0211_S = _held_scroll("PHerc0211", BASIS_STATED, "'PHerc0211 is excluded from training' (README)", STUDIO_README)


# Reader V3 training list: the 13 dataset groups (99 segments) of the config embedded in reader-v3.pth.
# The 70 native segments of groups 7-12 are exactly the manifest of domenicor046/reader-v2-labels.
# The PHerc0139 label cases are mapped to public segments through _P0139 (label w016 = public w029,
# w017 = w030, w028 = w044, w029 = w045). The aligned 1667 / Paris 4 / 0814 cases carry their label
# case names and the public segment ids from the scrollprize/ink_9um dataset card (via khj1222 on #72);
# the 1667 cases also carry the public w-number of their public folder.
_RV3_ALIGNED = "label case in the Reader V3 embedded training config (aligned ink_9um labels)"
_RV3_PSEUDO = "label case in the Reader V3 embedded training config (pseudo-label group)"
_RV3_NATIVE9 = "native 9 um PHerc0139 entry in the Reader V3 embedded training config"
_RV3_V2LABELS = "native segment in the Reader V3 embedded training config (= domenicor046/reader-v2-labels manifest)"
_READER_V3_TRAIN = [
    # group 0: 0139, 6 segments, ink9um/labels/aligned-scrollprizeorg-21slices
    _seg("w029", evidence=_RV3_ALIGNED),
    _seg("w035", evidence=_RV3_ALIGNED),
    _seg("w039", evidence=_RV3_ALIGNED),
    _seg("w040", evidence=_RV3_ALIGNED),
    _seg("w041", evidence=_RV3_ALIGNED),
    _seg("w043", evidence=_RV3_ALIGNED),
    # group 1: 0139, 3 segments, pseudo/aligned-scrollprizeorg-21slices
    _seg("w030", evidence=_RV3_PSEUDO),
    _seg("w044", evidence=_RV3_PSEUDO),
    _seg("w045", evidence=_RV3_PSEUDO),
    # group 2: 1667, 4 segments, ink9um/labels/aligned-scrollprizeorg-21slices
    {"scroll": "PHerc1667", "segment_id": "20240304141531", "label_case": "pherc1667-w013", "public_w": "w013", "evidence": _RV3_ALIGNED},
    {"scroll": "PHerc1667", "segment_id": "20240304144031", "label_case": "pherc1667-w018", "public_w": "w018", "evidence": _RV3_ALIGNED},
    {"scroll": "PHerc1667", "segment_id": "20240304161941", "label_case": "pherc1667-w023", "public_w": "w023", "evidence": _RV3_ALIGNED},
    {"scroll": "PHerc1667", "segment_id": "20251223230000", "label_case": "pherc1667-w031", "public_w": "w031", "evidence": _RV3_ALIGNED},
    # group 3: 1667, 2 segments, pseudo/aligned-scrollprizeorg-21slices
    {"scroll": "PHerc1667", "segment_id": "20251208130119", "label_case": "pherc1667-w028", "public_w": "w028", "evidence": _RV3_PSEUDO},
    {"scroll": "PHerc1667", "segment_id": "20251212185248", "label_case": "pherc1667-w029", "public_w": "w029", "evidence": _RV3_PSEUDO},
    # group 4: Paris4, 8 segments, ink9um/labels/aligned-scrollprizeorg-21slices
    {"scroll": "PHercParis4", "segment_id": "20231016151002", "label_case": "phercparis4-w00", "evidence": _RV3_ALIGNED},
    {"scroll": "PHercParis4", "segment_id": "20230702185753", "label_case": "phercparis4-w01", "evidence": _RV3_ALIGNED},
    {"scroll": "PHercParis4", "segment_id": "20231031143852", "label_case": "phercparis4-w02", "evidence": _RV3_ALIGNED},
    {"scroll": "PHercParis4", "segment_id": "20231106155351", "label_case": "phercparis4-w03", "evidence": _RV3_ALIGNED},
    {"scroll": "PHercParis4", "segment_id": "20231012184424", "label_case": "phercparis4-w05", "evidence": _RV3_ALIGNED},
    {"scroll": "PHercParis4", "segment_id": "20231210121321", "label_case": "phercparis4-w06", "evidence": _RV3_ALIGNED},
    {"scroll": "PHercParis4", "segment_id": "20231007101619", "label_case": "phercparis4-w07", "evidence": _RV3_ALIGNED},
    {"scroll": "PHercParis4", "segment_id": "20230929220926", "label_case": "phercparis4-w09", "evidence": _RV3_ALIGNED},
    # group 5: 0814, 1 segments, pseudo/aligned-scrollprizeorg-21slices
    {"scroll": "PHerc0814", "segment_id": "20260226000000", "label_case": "pherc0814-46527", "evidence": _RV3_PSEUDO},
    # group 6: 0139, 5 segments, ink9um/labels/native9-scrollprizeorg-21slices
    _seg("w035", evidence=_RV3_NATIVE9),
    _seg("w039", evidence=_RV3_NATIVE9),
    _seg("w040", evidence=_RV3_NATIVE9),
    _seg("w041", evidence=_RV3_NATIVE9),
    _seg("w044", evidence=_RV3_NATIVE9),
    # group 7: 0009B, 14 segments, p009b/labels
    {"scroll": "PHerc0009B", "segment_id": "20250510172804", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250511200236", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250919064353", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250919123506", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250919124722", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250919124917", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250919125302", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250919125605", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250919130642", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250919131352", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250919131642", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250919132115", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250919135433", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0009B", "segment_id": "20250919135915", "evidence": _RV3_V2LABELS},
    # group 8: 0139, 20 segments, v2/0139/labels
    {"scroll": "PHerc0139", "segment_id": "20250108000000", "public_w": "w025", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20250108000001", "public_w": "w026", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20250108000002", "public_w": "w027", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20250108000003", "public_w": "w028", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20250108000005", "public_w": "w030", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20250223000000", "public_w": "w059", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20251226000000", "public_w": "w055", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260112000000", "public_w": "w043", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260115000001", "public_w": "w056", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260126000000", "public_w": "w045", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260127000000", "public_w": "w057", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260130000000", "public_w": "w031", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260203000000", "public_w": "w032", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260206000000", "public_w": "w042", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260206000002", "public_w": "w054", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260210000000", "public_w": "w058", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260219000000", "public_w": "w033", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260219000001", "public_w": "w048", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260227000000", "public_w": "w052", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0139", "segment_id": "20260302000001", "public_w": "w050", "evidence": _RV3_V2LABELS},
    # group 9: 0814, 8 segments, v2/0814/labels
    {"scroll": "PHerc0814", "segment_id": "20250925161630", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0814", "segment_id": "20250925182632", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0814", "segment_id": "20250925204843", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0814", "segment_id": "20250925212701", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0814", "segment_id": "20250925222237", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0814", "segment_id": "20250926051122", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0814", "segment_id": "20250926165636", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0814", "segment_id": "20250926203608", "evidence": _RV3_V2LABELS},
    # group 10: 0500P2, 18 segments, v2/0500P2/labels
    {"scroll": "PHerc0500P2", "segment_id": "20250609204953", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611132918", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611133823", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611134135", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611153340", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611153346", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611153347", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611154256", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611161023", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611161415", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611170257", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611171318", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611171745", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611172135", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250611173014", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250628074500", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250716055227", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0500P2", "segment_id": "20250716055228", "evidence": _RV3_V2LABELS},
    # group 11: 0343P, 6 segments, v2/0343P/labels
    {"scroll": "PHerc0343P", "segment_id": "20250511003658", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0343P", "segment_id": "20250902170435", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0343P", "segment_id": "20250902170441", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0343P", "segment_id": "20250902170447", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0343P", "segment_id": "20250902171202", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0343P", "segment_id": "20250902171204", "evidence": _RV3_V2LABELS},
    # group 12: 0172, 4 segments, v2/0172/labels
    {"scroll": "PHerc0172", "segment_id": "20250917143559", "public_w": "w062", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0172", "segment_id": "20250926112011", "public_w": "w078", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0172", "segment_id": "20250926113336", "public_w": "w079", "evidence": _RV3_V2LABELS},
    {"scroll": "PHerc0172", "segment_id": "20250926114310", "public_w": "w080", "evidence": _RV3_V2LABELS},
]


# Studio multi-scroll CPT mixture (mixture.json, 116 rows): the 70 distinct segment ids that are in the
# open-data bucket, per khj1222 on #72. The other rows are not recorded by segment: 27 older ids from
# dl.ash2txt.org (Paris 4 14, PHerc0172 13; four Paris 4 ids differ from a bucket id only in the last
# digit and may be the same surfaces) and 7 rows without a segment id (exposed fragments 1, 2, 3, 5, 6,
# official-0500p2, official-man5). A segment that is not listed stays unknown.
_STUDIO_MIXTURE_SEGMENTS = [
    # PHerc0139, 26 segments
    {"scroll": "PHerc0139", "segment_id": "20250108000004", "public_w": "w029", "label_case": "pherc0139-w016"},
    {"scroll": "PHerc0139", "segment_id": "20250108000005", "public_w": "w030", "label_case": "pherc0139-w017"},
    {"scroll": "PHerc0139", "segment_id": "20260115000000", "public_w": "w044", "label_case": "pherc0139-w028"},
    {"scroll": "PHerc0139", "segment_id": "20260126000000", "public_w": "w045", "label_case": "pherc0139-w029"},
    {"scroll": "PHerc0139", "segment_id": "20260317000000", "public_w": "w035", "label_case": "pherc0139-w035"},
    {"scroll": "PHerc0139", "segment_id": "20260302000000", "public_w": "w039", "label_case": "pherc0139-w039"},
    {"scroll": "PHerc0139", "segment_id": "20250831000000", "public_w": "w040", "label_case": "pherc0139-w040"},
    {"scroll": "PHerc0139", "segment_id": "20260108000000", "public_w": "w041", "label_case": "pherc0139-w041"},
    {"scroll": "PHerc0139", "segment_id": "20260112000000", "public_w": "w043", "label_case": "pherc0139-w043"},
    {"scroll": "PHerc0139", "segment_id": "20250108000000", "public_w": "w025"},
    {"scroll": "PHerc0139", "segment_id": "20250108000001", "public_w": "w026"},
    {"scroll": "PHerc0139", "segment_id": "20250108000002", "public_w": "w027"},
    {"scroll": "PHerc0139", "segment_id": "20250108000003", "public_w": "w028"},
    {"scroll": "PHerc0139", "segment_id": "20250223000000", "public_w": "w059"},
    {"scroll": "PHerc0139", "segment_id": "20251226000000", "public_w": "w055"},
    {"scroll": "PHerc0139", "segment_id": "20260115000001", "public_w": "w056"},
    {"scroll": "PHerc0139", "segment_id": "20260127000000", "public_w": "w057"},
    {"scroll": "PHerc0139", "segment_id": "20260130000000", "public_w": "w031"},
    {"scroll": "PHerc0139", "segment_id": "20260203000000", "public_w": "w032"},
    {"scroll": "PHerc0139", "segment_id": "20260206000000", "public_w": "w042"},
    {"scroll": "PHerc0139", "segment_id": "20260206000002", "public_w": "w054"},
    {"scroll": "PHerc0139", "segment_id": "20260210000000", "public_w": "w058"},
    {"scroll": "PHerc0139", "segment_id": "20260219000000", "public_w": "w033"},
    {"scroll": "PHerc0139", "segment_id": "20260219000001", "public_w": "w048"},
    {"scroll": "PHerc0139", "segment_id": "20260227000000", "public_w": "w052"},
    {"scroll": "PHerc0139", "segment_id": "20260302000001", "public_w": "w050"},
    # PHerc1667, 6 segments
    {"scroll": "PHerc1667", "segment_id": "20240304141531", "public_w": "w013", "label_case": "pherc1667-w013"},
    {"scroll": "PHerc1667", "segment_id": "20240304144031", "public_w": "w018", "label_case": "pherc1667-w018"},
    {"scroll": "PHerc1667", "segment_id": "20240304161941", "public_w": "w023", "label_case": "pherc1667-w023"},
    {"scroll": "PHerc1667", "segment_id": "20251208130119", "public_w": "w028", "label_case": "pherc1667-w028"},
    {"scroll": "PHerc1667", "segment_id": "20251212185248", "public_w": "w029", "label_case": "pherc1667-w029"},
    {"scroll": "PHerc1667", "segment_id": "20251223230000", "public_w": "w031", "label_case": "pherc1667-w031"},
    # PHercParis4, 11 segments
    {"scroll": "PHercParis4", "segment_id": "20231016151002", "label_case": "phercparis4-w00"},
    {"scroll": "PHercParis4", "segment_id": "20230702185753", "label_case": "phercparis4-w01"},
    {"scroll": "PHercParis4", "segment_id": "20231031143852", "label_case": "phercparis4-w02"},
    {"scroll": "PHercParis4", "segment_id": "20231106155351", "label_case": "phercparis4-w03"},
    {"scroll": "PHercParis4", "segment_id": "20231012184424", "label_case": "phercparis4-w05"},
    {"scroll": "PHercParis4", "segment_id": "20231210121321", "label_case": "phercparis4-w06"},
    {"scroll": "PHercParis4", "segment_id": "20231007101619", "label_case": "phercparis4-w07"},
    {"scroll": "PHercParis4", "segment_id": "20230929220926", "label_case": "phercparis4-w09"},
    {"scroll": "PHercParis4", "segment_id": "20231005123336"},
    {"scroll": "PHercParis4", "segment_id": "20231022170901"},
    {"scroll": "PHercParis4", "segment_id": "20231221180251"},
    # PHerc0172, 4 segments
    {"scroll": "PHerc0172", "segment_id": "20250917143559", "public_w": "w062"},
    {"scroll": "PHerc0172", "segment_id": "20250926112011", "public_w": "w078"},
    {"scroll": "PHerc0172", "segment_id": "20250926113336", "public_w": "w079"},
    {"scroll": "PHerc0172", "segment_id": "20250926114310", "public_w": "w080"},
    # PHerc0343P, 5 segments
    {"scroll": "PHerc0343P", "segment_id": "20250511003658"},
    {"scroll": "PHerc0343P", "segment_id": "20250902170435"},
    {"scroll": "PHerc0343P", "segment_id": "20250902170441"},
    {"scroll": "PHerc0343P", "segment_id": "20250902170447"},
    {"scroll": "PHerc0343P", "segment_id": "20250902171202"},
    # PHerc0500P2, 18 segments
    {"scroll": "PHerc0500P2", "segment_id": "20250609204953"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611132918"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611133823"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611134135"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611153340"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611153346"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611153347"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611154256"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611161023"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611161415"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611170257"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611171318"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611171745"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611172135"},
    {"scroll": "PHerc0500P2", "segment_id": "20250611173014"},
    {"scroll": "PHerc0500P2", "segment_id": "20250628074500"},
    {"scroll": "PHerc0500P2", "segment_id": "20250716055227"},
    {"scroll": "PHerc0500P2", "segment_id": "20250716055228"},
]
_STUDIO_EVIDENCE = "segment id in the Studio multi-scroll CPT mixture.json (open-data bucket id)"
for _s in _STUDIO_MIXTURE_SEGMENTS:
    _s.setdefault("evidence", _STUDIO_EVIDENCE)

# jeff's Reader V3 fine-tune: the 10 dataset groups (150 segments) of the config embedded in readerv3_001000.pth.
# PHerc0846A (16 + 121 segments) stays covered by the scroll-wide entry from the card.
_JEFF_READER_SEGMENTS = [
    # group 0: 0846A, 16 segments
    ("PHerc0846A", "20260927134931"), ("PHerc0846A", "20261012073246"), ("PHerc0846A", "20261012065813"), ("PHerc0846A", "20261012065817"), ("PHerc0846A", "20261012065819"), ("PHerc0846A", "20261012065821"),
    ("PHerc0846A", "20261012065823"), ("PHerc0846A", "20261029120001"), ("PHerc0846A", "20261029120002"), ("PHerc0846A", "20261029120003"), ("PHerc0846A", "20261029120004"), ("PHerc0846A", "20261029130001"),
    ("PHerc0846A", "20261029130002"), ("PHerc0846A", "20260921094415"), ("PHerc0846A", "20261118030001"), ("PHerc0846A", "20261118030002"),
    # group 1: 0343, 1 segments
    ("PHerc0343", "20261007000000"),
    # group 2: 0009B, 4 segments
    ("PHerc0009B", "20250919125754"), ("PHerc0009B", "20250919132115"), ("PHerc0009B", "20250919130642"), ("PHerc0009B", "20250510172639"),
    # group 3: 1447, 1 segments
    ("PHerc1447", "20260930144760"),
    # group 4: 0841, 2 segments
    {"scroll": "PHerc0841", "segment_id": "20260220213127", "public_w": "w00"},
    ("PHerc0841", "20260221022814"),
    # group 5: 0172, 1 segments
    {"scroll": "PHerc0172", "segment_id": "20251112000002", "public_w": "w087"},
    # group 6: 0139, 1 segments
    {"scroll": "PHerc0139", "segment_id": "20260108000000", "public_w": "w041"},
    # group 7: 0500P2, 2 segments
    ("PHerc0500P2", "20250825181859"), ("PHerc0500P2", "20250825181917"),
    # group 8: 0306B, 1 segments
    ("PHerc0306B", "20261104000001"),
    # group 9: 0846Ax, 121 segments
    ("PHerc0846A", "20261118010001"), ("PHerc0846A", "20261118010002"), ("PHerc0846A", "20261118010003"), ("PHerc0846A", "20261118010004"), ("PHerc0846A", "20261118010005"), ("PHerc0846A", "20261118010006"),
    ("PHerc0846A", "20261118010007"), ("PHerc0846A", "20261118010008"), ("PHerc0846A", "20261118010009"), ("PHerc0846A", "20261118010010"), ("PHerc0846A", "20261118010011"), ("PHerc0846A", "20261118010012"),
    ("PHerc0846A", "20261118010013"), ("PHerc0846A", "20261118010014"), ("PHerc0846A", "20261118010015"), ("PHerc0846A", "20261118010016"), ("PHerc0846A", "20261118010017"), ("PHerc0846A", "20261118010018"),
    ("PHerc0846A", "20261118010019"), ("PHerc0846A", "20261118010020"), ("PHerc0846A", "20261118010021"), ("PHerc0846A", "20261118010022"), ("PHerc0846A", "20261118010023"), ("PHerc0846A", "20261118010024"),
    ("PHerc0846A", "20261118010025"), ("PHerc0846A", "20261118010026"), ("PHerc0846A", "20261118010027"), ("PHerc0846A", "20261118010028"), ("PHerc0846A", "20261118010029"), ("PHerc0846A", "20261118010030"),
    ("PHerc0846A", "20261118010031"), ("PHerc0846A", "20261118010032"), ("PHerc0846A", "20261118010033"), ("PHerc0846A", "20261118010034"), ("PHerc0846A", "20261118010035"), ("PHerc0846A", "20261118010036"),
    ("PHerc0846A", "20261118010037"), ("PHerc0846A", "20261118010039"), ("PHerc0846A", "20261118010040"), ("PHerc0846A", "20261118010041"), ("PHerc0846A", "20261118010042"), ("PHerc0846A", "20261118010043"),
    ("PHerc0846A", "20261118010044"), ("PHerc0846A", "20261118010045"), ("PHerc0846A", "20261118010046"), ("PHerc0846A", "20261118010047"), ("PHerc0846A", "20261118010048"), ("PHerc0846A", "20261118010049"),
    ("PHerc0846A", "20261118010050"), ("PHerc0846A", "20261118010051"), ("PHerc0846A", "20261118010052"), ("PHerc0846A", "20261118010053"), ("PHerc0846A", "20261118010054"), ("PHerc0846A", "20261118010055"),
    ("PHerc0846A", "20261118020001"), ("PHerc0846A", "20261118020002"), ("PHerc0846A", "20261118020003"), ("PHerc0846A", "20261118020004"), ("PHerc0846A", "20261118020005"), ("PHerc0846A", "20261118020006"),
    ("PHerc0846A", "20261118020007"), ("PHerc0846A", "20261118020008"), ("PHerc0846A", "20261118020009"), ("PHerc0846A", "20261118020010"), ("PHerc0846A", "20261118020011"), ("PHerc0846A", "20261118020012"),
    ("PHerc0846A", "20261118020013"), ("PHerc0846A", "20261118020014"), ("PHerc0846A", "20261118020015"), ("PHerc0846A", "20261118020016"), ("PHerc0846A", "20261118020017"), ("PHerc0846A", "20261118020018"),
    ("PHerc0846A", "20261118020019"), ("PHerc0846A", "20261118020020"), ("PHerc0846A", "20261118020021"), ("PHerc0846A", "20261118020022"), ("PHerc0846A", "20261118020023"), ("PHerc0846A", "20261118020024"),
    ("PHerc0846A", "20261118020025"), ("PHerc0846A", "20261118020026"), ("PHerc0846A", "20261118020027"), ("PHerc0846A", "20261118020028"), ("PHerc0846A", "20261118020029"), ("PHerc0846A", "20261118020030"),
    ("PHerc0846A", "20261118020031"), ("PHerc0846A", "20261118020032"), ("PHerc0846A", "20261118020033"), ("PHerc0846A", "20261118020034"), ("PHerc0846A", "20261118020035"), ("PHerc0846A", "20261118020036"),
    ("PHerc0846A", "20261118020037"), ("PHerc0846A", "20261118020038"), ("PHerc0846A", "20261118020039"), ("PHerc0846A", "20261118020040"), ("PHerc0846A", "20261118020041"), ("PHerc0846A", "20261118020042"),
    ("PHerc0846A", "20261118020043"), ("PHerc0846A", "20261118020044"), ("PHerc0846A", "20261118020045"), ("PHerc0846A", "20261118020046"), ("PHerc0846A", "20261118020047"), ("PHerc0846A", "20261118040001"),
    ("PHerc0846A", "20261118040002"), ("PHerc0846A", "20261118040003"), ("PHerc0846A", "20261118040004"), ("PHerc0846A", "20261118040005"), ("PHerc0846A", "20261118040006"), ("PHerc0846A", "20261118040007"),
    ("PHerc0846A", "20261118040008"), ("PHerc0846A", "20261118040009"), ("PHerc0846A", "20261118040010"), ("PHerc0846A", "20261118040011"), ("PHerc0846A", "20261118040012"), ("PHerc0846A", "20261118040013"),
    ("PHerc0846A", "20261118040014"), ("PHerc0846A", "20261118040015"), ("PHerc0846A", "20261118040016"), ("PHerc0846A", "20261118040017"), ("PHerc0846A", "20261118040018"), ("PHerc0846A", "20261118040019"),
    ("PHerc0846A", "20261118040020"),
]
_JEFF_READER_TRAIN = [
    {"scroll": "PHerc0846A", "segment_id": "*", "evidence": "PHerc. 0846A weighted 4x (card)"},
] + [
    s if isinstance(s, dict) else {"scroll": s[0], "segment_id": s[1]}
    for s in _JEFF_READER_SEGMENTS
]
for _s in _JEFF_READER_TRAIN[1:]:
    _s.setdefault("evidence", "segment in the training config embedded in readerv3_001000.pth")

# Exact ink-sdk profile ids only. ``fine_tuned_from`` names the ``key`` of the entry whose
# weights the checkpoint started from; ``start_weights`` says what is known about the start
# when there is no such entry. ``complete`` is True only when the training list of this model
# and of every model before it is published and read in full.
BUILTIN: list[dict] = [
    {
        "key": "ink_9um-s42",
        "training_scrolls": {"scrolls": ["PHerc0139", "PHerc1667", "PHercParis4", "PHerc0814"], "complete": True,
                             "source": INK9_CARD},
        "model": "scrollprize ink_9um seed 42",
        "profiles": ["ink_9um@scrollprize-seed42-step75000"],
        "fine_tuned_from": None,
        "start_weights": "none (trained from scratch; the embedded config names no start checkpoint)",
        "in_sample": _INK9_0139_TRAIN,
        "held_out": _INK9_HELD,
        "source": JO_TUD_2349 + "; " + INK9_CARD,
        "note": "all nine labelled 0139 cases are ink_9um training cases, so ink_9um has no held-out labelled "
                "0139 segment",
    },
    {
        "key": "ink_9um-s43",
        "training_scrolls": {"scrolls": ["PHerc0139", "PHerc1667", "PHercParis4", "PHerc0814"], "complete": True,
                             "source": INK9_CARD},
        "model": "scrollprize ink_9um seed 43",
        "profiles": ["ink_9um@scrollprize-seed43-step75000"],
        "fine_tuned_from": None,
        "start_weights": "none (same config as seed 42, only the seed differs)",
        "in_sample": _INK9_0139_TRAIN,
        "held_out": _INK9_HELD,
        "source": JO_TUD_2349 + "; " + INK9_CARD,
        "note": "all nine labelled 0139 cases are ink_9um training cases, so ink_9um has no held-out labelled "
                "0139 segment",
    },
    {
        "key": "dense-native",
        "training_scrolls": {"scrolls": ["PHerc0139"], "complete": False, "source": DENSE_CONFIG},
        "model": "Nieuwlaar/ink9um-dense-native",
        "profiles": ["ink_9um@dense-native-step016000"],
        "fine_tuned_from": None,
        "start_weights": "unidentified (config 'checkpoint': /workspace/job/init.pth); its training list is not read",
        "in_sample": _DENSE_TRAIN,
        "held_out": [],
        "source": JO_TUD_2349 + "; " + DENSE_CONFIG,
        "note": "trains on the nine 0139 label cases plus native-scan 0139 entries; held out stays unknown "
                "because the start weights are not identified",
    },
    {
        "key": "v8-in",
        "training_scrolls": {
            "scrolls": ["PHercParis4", "PHerc0172", "PHerc1667", "PHerc0139", "PHerc0814", "PHerc0500P2", "fragment"],
            "complete": True,
            "source": V8IN_CARD + " (Scroll 1 = PHercParis4, Scroll 5 = PHerc0172)",
        },
        "model": "YoussefMoNader/ink-8um-v8in",
        "profiles": ["v8in@ink-8um-v8in"],
        "fine_tuned_from": None,
        "start_weights": "Kinetics video weights (no CT data)",
        "complete": True,
        "in_sample": _V8IN_TRAIN,
        "held_out": _V8IN_HELD,
        "source": JO_TUD_2349 + "; " + JO_TUD_17,
        "note": "only v8-in's PHerc0139 entries are recorded here; other scrolls stay unknown",
    },
    {
        "key": "trace-v3b",
        "training_scrolls": {
            "scrolls": ["PHerc0139", "PHerc0814", "PHerc0009B", "PHerc0343P", "PHerc0500P2"],
            "complete": True,
            "source": TRACE_CARD + " ('Training data': v1 and v3)",
        },
        "model": "TRACE v3B",
        "profiles": ["ink_9um@trace-v3b-step5000"],
        "fine_tuned_from": "ink_9um-s42",
        "in_sample": [],  # TRACE's own fine-tuning manifests are not recorded here
        "selection": _TRACE_SELECTION,
        "held_out": [],
        "source": TRACE_CARD + " ('Base model': ink_9um hybrid_3d2d-seed42/step-075000.pth); " + JO_TUD_17,
        "note": "only the lineage and the checkpoint-selection segments are recorded; TRACE's own fine-tuning "
                "list is not, so nothing is held out here",
    },
    {
        "key": "a-hn",
        "training_scrolls": {"scrolls": ["PHerc1447", "PHerc0306B"], "complete": True,
                             "source": AHN_CARD + " ('Training', data row)"},
        "ink3d_regions": _AHN_1447_REGIONS,
        "teachers": ["v8-in", "reader-v3", "trace-v3b", "reader-v2"],
        "model": "A-hn s0-s2",
        "profiles": ["v8in@pherc0306b-ahn-s0", "v8in@pherc0306b-ahn-s1", "v8in@pherc0306b-ahn-s2"],
        "fine_tuned_from": "v8-in",
        "in_sample": _AHN_ANCHORS,  # the PHerc0306B pseudo-label surfaces are not recorded here
        "held_out": [],
        "source": AHN_CARD + " (start: v8-in, init_sha256 3b94548d... = the v8in@ink-8um-v8in pin); " + JO_TUD_17,
        "note": "only the lineage and the PHerc1447 anchor labels are recorded; the 0306B pseudo-label surfaces "
                "are not, so nothing is held out here. Teacher models (distillation) are not lineage.",
    },
    {
        "key": "reader-v3",
        "model": "domenicor046/reader-v3",
        "profiles": ["ink_9um@reader-v3"],
        "fine_tuned_from": None,
        "start_weights": "unidentified (the start checkpoint v2ctx_v2_256_long256/train/ckpt_030000.pth is not public)",
        "training_scrolls": {"scrolls": ["PHerc0139", "PHerc1667", "PHercParis4", "PHerc0814", "PHerc0009B",
                                         "PHerc0500P2", "PHerc0343P", "PHerc0172"], "complete": False,
                             "source": READER_V3_CONFIG},
        "in_sample": _READER_V3_TRAIN,
        "held_out": [],
        "source": READER_V3_CONFIG,
        "note": "lineage root for Argus and jeff's reader; the list of this stage is recorded, but its start "
                "checkpoint is not public, so a segment that is not listed stays unknown",
    },
    {
        "key": "reader-v4",
        "model": "domenicor046/reader-v4",
        "profiles": ["ink_9um@reader-v4"],
        "fine_tuned_from": None,
        "start_weights": "none (trained from scratch, per the card)",
        "training_scrolls": {"scrolls": [], "complete": False, "source": READER_V4_CARD},
        "in_sample": [],
        "held_out": [],
        "source": READER_V4_CARD,
        "note": "labels come from Reader V3's training corpus, which is not listed",
    },
    {
        "key": "reader-v2",
        "model": "domenicor046/reader-v2",
        "profiles": ["ink_9um@reader-v2-step040000"],
        "fine_tuned_from": None,
        "start_weights": "reader-v2-init-ft12k.pth (an ink9um-dense checkpoint; its own training list is not read)",
        "training_scrolls": {"scrolls": [], "complete": False, "source": READER_V2_CARD},
        "in_sample": [],
        "held_out": [],
        "source": READER_V2_CARD,
    },
    {
        "key": "argus-v2",
        "model": "ruiconte/argus-v2",
        "profiles": ["ink_9um@argus-v2"],
        "fine_tuned_from": "reader-v3",
        "training_scrolls": {"scrolls": ["PHerc0139", "PHerc0814", "PHerc0500P2", "PHerc0009B", "PHerc0343P",
                                         "PHerc0172"], "complete": True, "source": ARGUS_V2_CARD},
        "in_sample": [],
        "selection": [
            {"scroll": "PHerc0139", "public_w": "w050", "evidence": "checkpoint selection (card)"},
            {"scroll": "PHerc0009B", "segment_id": "20250511200236", "evidence": "checkpoint selection (card)"},
            {"scroll": "PHerc0814", "segment_id": "20250925212701", "evidence": "checkpoint selection (card)"},
        ],
        "held_out": [
            HELD_0841_A2,
            HELD_1447_A2,
        ],
        "source": ARGUS_V2_CARD,
        "note": "the fine-tune's own segments are a random block share and are not listed one by one",
    },
    {
        "key": "argus-v3",
        "model": "ruiconte/argus-v3",
        "profiles": ["ink_9um@argus-v3"],
        "fine_tuned_from": "reader-v3",
        "training_scrolls": {"scrolls": ["PHerc0139", "PHerc0814", "PHerc0500P2", "PHerc0009B", "PHerc0343P",
                                         "PHerc0172", "PHerc1667", "PHercParis4"], "complete": True,
                             "source": ARGUS_V3_CARD},
        "in_sample": [],
        "selection": [
            {"scroll": "PHerc0139", "public_w": "w050", "evidence": "checkpoint selection (VAL in native_v2_prep.py)",
             "source": ARGUS_PREP},
            {"scroll": "PHerc0009B", "segment_id": "20250511200236",
             "evidence": "checkpoint selection (VAL in native_v2_prep.py)", "source": ARGUS_PREP},
            {"scroll": "PHerc0814", "segment_id": "20250925212701",
             "evidence": "checkpoint selection (VAL in native_v2_prep.py)", "source": ARGUS_PREP},
        ],
        "held_out": [
            HELD_0841_A3,
            HELD_1447_A3,
        ],
        "source": ARGUS_V3_CARD,
        "note": "four fine-tunes on random block shares of the native segments, the fourth also on 2.4 um renders; "
                "segments are not listed one by one. VAL is a module constant shared by all runs, so the three "
                "selection segments are the same as Argus V2's; all 70 native segments are in the Reader V3 list",
    },
    {
        "key": "rectina-m4",
        "model": "evilaliv3/rectina m4",
        "profiles": ["ink_9um@rectina-m4"],
        "fine_tuned_from": None,
        "start_weights": "none (trained from scratch through the m3 lineage, per the card)",
        "training_scrolls": {"scrolls": ["PHerc0139", "PHerc0500P2", "PHerc0009B", "PHercParis4", "PHerc0814",
                                         "PHerc1667", "PHerc0343P", "PHerc0172"], "complete": True,
                             "source": RECTINA_M4_CARD},
        "in_sample": [],
        "held_out": [
            HELD_0841_R,
            HELD_1447_R,
        ],
        "source": RECTINA_M4_CARD,
        "note": "87 training segments on 8 scrolls; the segments themselves are not recorded here",
    },
    {
        "key": "rectina-m6",
        "model": "evilaliv3/rectina m6",
        "profiles": ["ink_9um@rectina-m6"],
        "fine_tuned_from": None,
        "start_weights": "unidentified (the m6 card calls it the final stage of the m3/m4 chain, which the m4 card "
                         "starts from scratch, but does not name the checkpoint m6 starts from)",
        "training_scrolls": {"scrolls": ["PHerc0139", "PHerc0500P2", "PHerc0009B", "PHercParis4", "PHerc0814",
                                         "PHerc1667", "PHerc0343P", "PHerc0172"], "complete": True,
                             "source": RECTINA_M6_CARD},
        "in_sample": [],
        "held_out": [],
        "source": RECTINA_M6_CARD,
        "note": "87 training segments on 8 scrolls; the segment names are removed from the published configuration, "
                "so they are not recorded here. The card states no held-out or control scrolls for m6",
    },
    {
        "key": "studio-epoch9",
        "model": "paranke Studio epoch 9 (PHerc0814 / 0841 / 0009B)",
        "profiles": [],
        "fine_tuned_from": None,
        "start_weights": "none (random initialisation, per the README)",
        "training_scrolls": {"scrolls": ["PHerc0814", "PHerc0841", "PHerc0009B"], "complete": True,
                             "source": STUDIO_README},
        "in_sample": [],
        "held_out": [HELD_0211_S],
        "source": STUDIO_README,
    },
    {
        "key": "studio-softloss",
        "model": "Studio multi-scroll CPT + soft loss (2026-10-23)",
        "profiles": ["studio@softloss-20261023", "studio@softloss-20261023-s32"],  # -s32: same checkpoint, stride 32
        "fine_tuned_from": "studio-epoch9",
        "training_scrolls": {"scrolls": ["PHerc0814", "PHerc0841", "PHerc0009B", "PHercParis4", "PHerc0172",
                                         "PHerc0139", "PHerc1667", "PHerc0500P2", "PHercMAN5", "PHerc0343P"],
                             "complete": False, "source": STUDIO_README},
        "in_sample": _STUDIO_MIXTURE_SEGMENTS,
        "selection": [
            {"scroll": "PHerc0211", "segment_id": "*",
             "evidence": "evaluated every 2,000 updates (CPT) and every 1,000 updates (soft loss); no PHerc0211 pixel "
                         "was used for training, but the PHerc0211 evaluation motivated the LR/EMA change at update 2,167",
             "source": STUDIO_CPT_README + "; " + STUDIO_SOFTLOSS_README},
        ],
        "held_out": [],
        "source": STUDIO_README,
        "note": "'twelve other scroll groups': the README names only some of them, so the list is partial. "
                "The segments recorded are the 70 open-data bucket ids of mixture.json; 27 older "
                "dl.ash2txt.org ids and 7 rows without a segment id are not recorded, so an unlisted segment "
                "stays unknown. "
                "PHerc0211 was excluded from training but used for evaluation during training (development use), "
                "so it is recorded as selection, not held out",
    },
    {
        "key": "jeff-0846a-reader",
        "model": "jeff PHerc. 0846A Submission 8 Reader V3 fine-tune",
        "profiles": ["ink_9um@jeff-0846a-sub8"],
        "fine_tuned_from": "reader-v3",
        "training_scrolls": {"scrolls": ["PHerc0846A", "PHerc0343", "PHerc0009B", "PHerc1447", "PHerc0841",
                                         "PHerc0172", "PHerc0139", "PHerc0500P2", "PHerc0306B"],
                             "complete": False, "source": JEFF_CONFIG},
        "in_sample": _JEFF_READER_TRAIN,
        "held_out": [],
        "source": JEFF_CONFIG + "; " + JEFF_CARD,
        "note": "the embedded config names all ten groups; PHerc1447 20260930144760, PHerc0306B 20261104000001 and "
                "PHerc0343 20261007000000 are not in the open-data bucket or the catalog, so only their scroll is "
                "known. Its start checkpoint is jeff's own mix28_ps6_s1 run, which is not public",
    },
    {
        "key": "jeff-0846a-v8in",
        "model": "jeff PHerc. 0846A Submission 8 v8-in fine-tune",
        "profiles": ["v8in@jeff-0846a-sub8"],
        "fine_tuned_from": "a-hn",
        "training_scrolls": {"scrolls": [], "complete": False, "source": JEFF_CARD},
        "in_sample": [],
        "held_out": [],
        "source": JEFF_CARD,
        "note": "its own fine-tuning data is not stated",
    },
    {
        "key": "jeff-0846a-studio",
        "model": "jeff PHerc. 0846A Submission 8 Studio fine-tune",
        "profiles": ["studio@jeff-0846a-sub8", "studio@jeff-0846a-sub8-s32"],  # -s32: same checkpoint, stride 32
        "fine_tuned_from": None,
        "start_weights": "unidentified (a Studio multi-scroll checkpoint; the card links the repository, not a file)",
        "training_scrolls": {"scrolls": [], "complete": False, "source": JEFF_CARD},
        "in_sample": [],
        "held_out": [],
        "source": JEFF_CARD,
    },
]

_ID_KEYS = ("scroll", "segment_id", "public_w", "label_case", "label_w")
_CONFLICT_KEYS = ("scroll", "segment_id", "public_w", "label_case")


# ---------- identifiers ----------
def norm_scroll(s) -> str | None:
    """'PHerc0139', 'pherc0139', 'PHerc. 139', '0139' -> '139'; 'PHerc0343P' -> '343p' (fragment != scroll 343)."""
    if not s:
        return None
    t = re.sub(r"[^a-z0-9]", "", str(s).lower()).removeprefix("pherc")
    m = re.fullmatch(r"0*(\d+)([a-z0-9]*)", t)
    return (m.group(1) + m.group(2)) if m else t


def _scroll_from_part(part: str) -> str | None:
    """Accept a path component as a scroll name only when it looks like PHerc..., not a bare number."""
    m = re.match(r"pherc[ ._]*((?:paris)?[0-9]+[a-z]?[0-9]?)(?![0-9a-z])", str(part or "").lower())
    return norm_scroll(m.group(1)) if m else None


def _blank() -> dict:
    return dict.fromkeys(_ID_KEYS)


def segment_ids(segment, scroll=None, *, anywhere: bool = True) -> dict:
    """Identifiers in one name: {'scroll', 'segment_id', 'public_w', 'label_case', 'label_w'} (None if absent).

    With ``anywhere=False`` (path components) a 14-digit id only counts at the start of the
    name, as in a segment folder (``20250108000005-w030_...``), so a volume file named
    ``...-volume-20250728140407.zarr`` is not read as a segment id.
    """
    s = str(segment or "").strip()
    out = _blank()
    out["scroll"] = norm_scroll(scroll)
    m = re.fullmatch(r"(pherc[0-9a-z]+)-(w\d+)", s.lower())
    if m:  # ink_9um label case name
        out.update(label_case=m.group(0), label_w=m.group(2))
        out["scroll"] = out["scroll"] or norm_scroll(m.group(1))
        return out
    pattern = r"(?<!\d)(\d{14})(?!\d)" if anywhere else r"^(\d{14})(?!\d)"
    m = re.search(pattern, s)
    if m:
        out["segment_id"] = m.group(1)
    m = re.search(r"(?<![a-z0-9])(w\d{2,3})(?![0-9])", s.lower())
    if m:
        out["public_w"] = m.group(1)
    out["scroll"] = out["scroll"] or _scroll_from_part(s)
    return out


def resolve_input(*paths, scroll=None, segment=None) -> dict:
    """Resolve scroll/segment identifiers once, from the original input paths plus explicit overrides.

    Returns the identifier dict plus ``from`` (the inputs read) and ``ambiguous`` (keys
    whose path components disagree, e.g. two different scrolls). Explicit ``scroll`` /
    ``segment`` values settle their keys. An ambiguous input looks up as unknown.
    """
    seen: dict[str, set] = {k: set() for k in _ID_KEYS}
    used: list[str] = []
    for raw in paths:
        if raw is None or raw == "":
            continue
        text = str(raw)
        used.append(text)
        p = Path(text)
        names = [part for part in p.parts if part not in ("/", "\\")]
        if p.suffix and p.stem not in names:
            names.append(p.stem)
        for name in names:
            ids = segment_ids(name, anywhere=False)
            for key in _ID_KEYS:
                if ids.get(key):
                    seen[key].add(ids[key])
    merged = _blank()
    ambiguous = []
    for key in _ID_KEYS:
        values = sorted(seen[key])
        if len(values) == 1:
            merged[key] = values[0]
        elif len(values) > 1 and key in _CONFLICT_KEYS:
            ambiguous.append(key)
    if segment:
        override = segment_ids(segment, scroll=scroll or merged.get("scroll"))
        if any(override.get(k) for k in ("segment_id", "public_w", "label_case")):
            for key in ("segment_id", "public_w", "label_case", "label_w"):
                merged[key] = override.get(key)
            ambiguous = [k for k in ambiguous if k == "scroll"]
        if override.get("scroll") and not merged.get("scroll"):
            merged["scroll"] = override["scroll"]
    if scroll:
        merged["scroll"] = norm_scroll(scroll)
        ambiguous = [k for k in ambiguous if k != "scroll"]
    merged["from"] = used + ([f"--scroll {scroll}"] if scroll else []) + ([f"--segment {segment}"] if segment else [])
    merged["ambiguous"] = ambiguous
    return merged


def segment_paths(segment) -> list:
    """The original-input paths of a Segment that identify it (not render outputs or windows)."""
    if segment is None:
        return []
    return [
        getattr(segment, "surface_volume", None),
        getattr(segment, "surface_mesh", None),
        getattr(segment, "ct", None),
    ]


# ---------- matching ----------
def _spec_matches(spec: dict, ids: dict) -> str | None:
    if ids.get("scroll") is None or norm_scroll(spec.get("scroll")) != ids["scroll"]:
        return None
    if spec.get("segment_id") == "*":
        return f"{spec['scroll']} (all segments)"
    if spec.get("segment_id") and spec["segment_id"] == ids.get("segment_id"):
        return spec["segment_id"]
    if spec.get("label_case") and ids.get("label_case") and spec["label_case"].lower() == ids["label_case"]:
        return spec["label_case"]
    # a public w-number only counts when there is no public id to contradict it
    if (
        spec.get("public_w")
        and spec["public_w"] == ids.get("public_w")
        and not (spec.get("segment_id") and ids.get("segment_id"))
    ):
        return spec["public_w"]
    return None


def _contradicts(spec: dict, ids: dict) -> bool:
    """A known segment id whose recorded w-number differs from the input's w-number."""
    return bool(
        ids.get("scroll") is not None
        and norm_scroll(spec.get("scroll")) == ids["scroll"]
        and spec.get("segment_id") not in (None, "*")
        and spec.get("segment_id") == ids.get("segment_id")
        and spec.get("public_w")
        and ids.get("public_w")
        and spec["public_w"] != ids["public_w"]
    )


def _basis(spec: dict) -> str | None:
    raw = str(spec.get("basis") or spec.get("confidence") or "").strip().lower()
    for basis in (BASIS_STATED, BASIS_COMPLETE, BASIS_AFTER_UPLOAD):
        if raw.startswith(basis):
            return basis
    return raw or None


# ---------- registry ----------
def _lookup_failed(profile_id=None, exc: BaseException | None = None, ids=None) -> dict:
    """Unknown flag used when a lookup raises: metadata must not abort a run."""
    message = f"{type(exc).__name__}: {exc}" if exc is not None else "lookup failed"
    if len(message) > 500:
        message = message[:200] + " [...] " + message[-200:]
    return {**_empty(profile_id, ids or {}), "note": f"training-overlap lookup failed ({message})"}


def _profiles_of(entry: dict) -> set[str]:
    names = list(entry.get("profiles") or [])
    if entry.get("profile"):
        names.append(entry["profile"])
    return {str(name) for name in names if name}


def lineage(profile_id, registry=None) -> list[dict]:
    """The registry entry for ``profile_id`` followed by the entries it was fine-tuned from."""
    reg = BUILTIN if registry is None else registry
    by_key = {e["key"]: e for e in reg if e.get("key")}
    chain: list[dict] = []
    entry = next((e for e in reg if profile_id in _profiles_of(e)), None)
    while entry is not None and entry not in chain:
        chain.append(entry)
        parent = entry.get("fine_tuned_from")
        entry = by_key.get(parent) if parent else None
    return chain


def _lineage_known(chain: list[dict]) -> bool:
    """Every link resolves to an entry (no dangling fine_tuned_from)."""
    if not chain:
        return False
    last = chain[-1].get("fine_tuned_from")
    return not last


def _public_input(ids: Mapping) -> dict:
    return {k: ids.get(k) for k in (*_ID_KEYS, "from", "ambiguous")}


def _empty(profile_id=None, ids: Mapping | None = None) -> dict:
    return dict(
        status=None,
        flag=LABEL[None],
        profile_id=profile_id,
        model=None,
        seen_by=None,
        inherited=False,
        lineage=[],
        matched=None,
        basis=None,
        confidence=None,
        source=None,
        note=None,
        evidence=[],
        input=_public_input(ids or {}),
    )


def _evidence(entry: dict, depth: int, use: str, spec: dict, hit: str) -> dict:
    return {
        "model": entry.get("model"),
        "relation": "checkpoint" if depth == 0 else "base model (fine-tuned from)",
        "use": use,
        "matched": hit,
        "basis": _basis(spec) if use == "held out" else None,
        "evidence": spec.get("evidence") or spec.get("confidence"),
        "note": spec.get("note"),
        "source": spec.get("source") or entry.get("source"),
    }


def lookup_ids(profile_id, ids: Mapping, registry=None) -> dict:
    """Training-overlap status for one (profile id, resolved identifier dict)."""
    base = _empty(profile_id, ids)
    if not profile_id:
        return base
    chain = lineage(profile_id, registry)
    if not chain:
        return {**base, "note": "profile not in the training-overlap table: training status unknown"}
    out = {
        **base,
        "model": chain[0].get("model"),
        "lineage": [e.get("model") for e in chain],
        "source": chain[0].get("source"),
    }
    if ids.get("ambiguous"):
        keys = ", ".join(ids["ambiguous"])
        return {**out, "note": f"ambiguous input (conflicting {keys} in the paths): pass --scroll / --segment"}
    if ids.get("scroll") is None:
        return {**out, "note": "no scroll name in the input: pass --scroll / --segment"}

    evidence: list[dict] = []
    for depth, entry in enumerate(chain):
        for key, use in (("in_sample", USE_TRAINING), ("selection", USE_SELECTION), ("held_out", "held out")):
            for spec in entry.get(key) or []:
                if _contradicts(spec, ids):
                    return {**out, "note": f"segment id {spec['segment_id']} is {spec['public_w']}, "
                                           f"not {ids.get('public_w')}: ambiguous input"}
                hit = _spec_matches(spec, ids)
                if hit:
                    evidence.append(_evidence(entry, depth, use, spec, hit))
                    break
    out["evidence"] = evidence
    trained = [e for e in evidence if e["use"] == USE_TRAINING]
    if trained:
        first = trained[0]
        own = first["relation"] == "checkpoint"
        selection = [e for e in evidence if e["use"] == USE_SELECTION]
        conflict = [e for e in evidence if e["use"] == "held out"]
        note = first.get("note")
        extra = []
        if not own:
            extra.append(f"inherited: {first['model']} (a model this checkpoint was fine-tuned from) trained on it")
        if selection:
            extra.append("this checkpoint also used it for checkpoint selection")
        if conflict:
            extra.append("a held-out record for it is overridden by the training list")
        return {
            **out,
            "status": True,
            "flag": LABEL[True] if own else "in-sample (inherited from base model)",
            "seen_by": "checkpoint" if own else "base model",
            "inherited": not own,
            "matched": first["matched"],
            "confidence": first.get("evidence"),
            "source": first["source"],
            "note": "; ".join([n for n in (note, *extra) if n]) or None,
        }
    if any(e["use"] == USE_SELECTION for e in evidence):
        return {**out, "matched": evidence[0]["matched"],
                "note": "used for checkpoint selection (not training): neither in-sample nor a clean held out"}

    held = [e for e in evidence if e["use"] == "held out"]
    accepted = [e for e in held if e["basis"] in ACCEPTED_HELD_OUT_BASES]
    if not held:
        return {**out, "note": "model known, segment not listed: training status unknown"}
    if not accepted:
        return {**out, "matched": held[0]["matched"], "basis": held[0]["basis"],
                "note": f"held-out record with basis {held[0]['basis']!r} does not establish held out: unknown"}
    covered = {e["model"] for e in accepted}
    complete_at_top = any(e["relation"] == "checkpoint" and e["basis"] == BASIS_COMPLETE for e in accepted)
    whole_chain = _lineage_known(chain) and all(e.get("model") in covered for e in chain)
    if not (complete_at_top or whole_chain):
        missing = [e.get("model") for e in chain if e.get("model") not in covered]
        return {**out, "matched": accepted[0]["matched"], "basis": accepted[0]["basis"],
                "note": "held out by part of the lineage only; no held-out evidence for "
                        + ", ".join(m or "?" for m in missing)}
    top = accepted[0]
    return {
        **out,
        "status": False,
        "flag": f"held out ({top['basis']})",
        "matched": top["matched"],
        "basis": top["basis"],
        "confidence": top["basis"],
        "source": top["source"],
        "note": top.get("note"),
    }


def lookup_profile(profile_id, scroll=None, segment=None, *, paths: Iterable[Any] = (), registry=None) -> dict:
    """Look up training overlap by exact profile id, original input paths and optional overrides."""
    ids = resolve_input(*tuple(paths), scroll=scroll, segment=segment)
    return lookup_ids(profile_id, ids, registry=registry)


def resolve_for(segment=None, ctx=None) -> dict:
    """The resolved identifiers for a run: ``ctx.overlap_input`` when the caller (the battery)
    already resolved them from the original input, else from the segment's input paths."""
    pre = getattr(ctx, "overlap_input", None) if ctx is not None else None
    if pre:
        return dict(pre)
    scroll = getattr(ctx, "scroll", None) if ctx is not None else None
    segment_name = getattr(ctx, "segment", None) if ctx is not None else None
    return resolve_input(*segment_paths(segment), scroll=scroll, segment=segment_name)


def lookup_segment(profile_id, segment=None, ctx=None, *, registry=None) -> dict:
    """Look up training overlap for a Segment and a RunContext (single ``infer`` / ``inspect``)."""
    return lookup_ids(profile_id, resolve_for(segment, ctx), registry=registry)


def short_flag(overlap: dict | None) -> str:
    """Compact label for tables: in-sample / in-sample (inherited) / held out / unknown."""
    if not overlap:
        return "unknown"
    status = overlap.get("status")
    if status is True:
        return "in-sample (inherited)" if overlap.get("inherited") else "in-sample"
    if status is False:
        return "held out"
    return "unknown"
