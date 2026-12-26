# ink-sdk

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python ≥3.11](https://img.shields.io/badge/python-%E2%89%A53.11-blue)](pyproject.toml)

Standalone inference for Vesuvius ink models. Give it an already rendered surface volume, or a `tifxyz`
mesh plus a local OME-Zarr CT. It writes a probability map, a preview, a receipt and a liveness verdict.
Hecate can also write a 3D zarr.

**Inference only.** No training, fine-tuning, OCR or scientific evaluation.

![ink-sdk on PHerc0841 w00](docs/img/sdk_0841_w00.png)

*One real run on public data Reader V3 was not trained on (PHerc0841 w00, Reader V3; the official ink
label is shown for reference only, on the 1024 px crop with the most labelled ink). The same model sees the letters
in one depth order and is blind in the other, and both maps pass the liveness gate, so the depth direction matters.*

## Quick start

```bash
git clone https://github.com/LimeGS/ink-sdk.git
cd ink-sdk
python -m pip install -e '.[all]'

ink-sdk fetch --profile hecate@2.4um    # or `ink-sdk fetch` for all of them
ink-sdk doctor
```

Run on an already rendered surface volume:

```bash
ink-sdk infer \
  --profile hecate@2.4um \
  --surface-volume /data/segments/PHercParis4/surface-volumes/2.4um.zarr \
  --pixel-um 2.4 \
  --out runs/hecate-2.4
```

Or render from a mesh + CT first:

```bash
ink-sdk infer \
  --profile hecate@2.4um \
  --tifxyz /data/segments/PHercParis4/mesh \
  --ct /data/ct/PHercParis4/level0.zarr \
  --voxel-um 2.4 \
  --normal outward \
  --out runs/hecate-2.4
```

`ink-sdk fetch` is opt-in: inference never downloads weights. `ink-sdk doctor` marks each checkpoint
`verified`, `missing` or `present-but-unverified`.

### Docker

The published image (Linux x86-64) holds ink-sdk, VILLA at the revision the 9 µm profiles pin, in
its own environment, and the official `vc_render_tifxyz` renderer, already configured. The default
image has GPU support (CUDA 12.8). Mount your working directory at `/work` and a volume for the
weights at `/models`:

```bash
ink() { docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD:/work" \
  -v ink-sdk-models:/models ghcr.io/limegs/ink-sdk:latest "$@"; }

ink fetch --profile ink_9um@reader-v3
ink ct-copy --tifxyz mesh --out ct.zarr          # only the CT the mesh needs
ink infer --profile ink_9um@reader-v3 --tifxyz mesh --ct ct.zarr --out runs/reader-v3
```

Without an NVIDIA GPU (CI, quick checks, troubleshooting) use the CPU variant: the same tag with
`-cpu`, without `--gpus all`.

| Tag | Image | Cadence | Published when |
| --- | --- | --- | --- |
| `<version>` | CUDA | Stable | the git tag `v<version>` is pushed; never overwritten |
| `latest` | CUDA | Stable | moves to each new release |
| `<version>-cpu` | CPU | Stable | the same tag push; never overwritten |
| `cpu` | CPU | Stable | moves to each new release |
| `edge-cpu` | CPU | Rolling | every push to `main` whose image passes its checks |
| `sha-<commit>-cpu` | CPU | Rolling | the same pushes; one exact build |

The CUDA image is built and checked on a GPU only for releases, so there is no rolling GPU image.
Paths are relative to `/work`, and `--user` writes the results as you rather than root; any UID
works. Build it yourself with `docker build -t ink-sdk:cpu .`, or add
`--build-arg TORCH_BACKEND=cu128` for the GPU image.

## Use from Python

The CLI is a thin layer over `ink_sdk.InkSDK`; everything it does is available from Python.

```python
from pathlib import Path
from ink_sdk import InkSDK

sdk = InkSDK(villa=Path("~/villa").expanduser())          # the villa checkout the 9 um profiles need
profile = "ink_9um@reader-v3"
segment = sdk.segment(profile=profile, surface_volume=Path("segment/surface_volume.zarr"), voxel_um=9.366)
print(sdk.inspect(segment, profile))                      # scale and run plan, no weights loaded

result = sdk.infer(segment, profile, out_dir=Path("out"),
                   python="/path/to/villa/ink-detection/.venv/bin/python")   # the env with `vesuvius` installed
for name, m in result.maps.items():                       # "forward", "reverse", "mean" for the 9 um profiles
    print(name, m.shape, m.pixel_um)                      # m.array is the probability map (numpy)
print(result.primary, result.receipt_path)
```

`sdk.models()` lists the profiles, `sdk.render(...)` renders a `tifxyz` mesh from a local CT, and `sdk.doctor()`
runs the same checks as `ink-sdk doctor`.

## Models

| Profile | Scale | Depth | Output | Notes |
|---|---:|---:|---|---|
| `ink_9um@scrollprize-seed42-step75000` | 9.6 ± 0.5 µm | 17 | 2D | VILLA; both directions |
| `ink_9um@scrollprize-seed43-step75000` | 9.6 ± 0.5 µm | 17 | 2D | VILLA; both directions |
| `ink_9um@reader-v2-step040000` | 9.6 ± 0.5 µm | 17 | 2D | VILLA; both directions |
| `ink_9um@reader-v3` | 9.362 ± 0.75 µm | 17 | 2D | VILLA; both directions |
| `ink_9um@reader-v4` | 9.362 ± 0.75 µm | 17 | 2D | Reader V4 (trained from scratch with positive-unlabeled learning on centreline labels); VILLA; both directions |
| `ink_9um@argus-v2` | 9.362 ± 0.75 µm | 17 | 2D | Argus V2 (Reader V3 fine-tuned on native scans); VILLA; both directions; 384 px inference tiles |
| `ink_9um@argus-v3` | 9.362 ± 0.75 µm | 17 | 2D | Argus V3 (average of 4 Reader V3 fine-tunes on native scans); VILLA; both directions; 384 px inference tiles |
| `ink_9um@dense-native-step016000` | 9.362 ± 0.75 µm | 17 | 2D | VILLA; both directions; checkpoint rebuilt by `fetch` |
| `canonical_2um@r152-3ddec-v2-l5-epoch13` | 2.399 ± 0.05 µm | 62 | 2D | forward only |
| `hecate@2.4um` | 2.4 ± 0.048 µm | 64 | 2D / 3D | 3D with `--output-3d` |
| `hecate@9.6um` | 9.6 ± 0.192 µm | 16 | 2D / 3D | 3D with `--output-3d` |
| `timesformer@gp-scroll1` | 7.91 ± 0.1 µm | 26 | 2D | Grand Prize Scroll 1; experimental transfer |
| `timesformer@large-scroll1` | 7.91 ± 0.1 µm | 26 | 2D | Large Scroll 1; experimental transfer |
| `timesformer@scroll5` | 7.91 ± 0.1 µm | 26 | 2D | Scroll 1 pretrained, PHerc172 fine-tuned; experimental transfer |
| `ink_9um@trace-v3b-step5000` | 9.362 ± 0.1 µm | 17 | 2D | TRACE v3B; VILLA; both directions; GitHub release |
| `ink_9um@rectina-m4` | 9.362 ± 0.75 µm | 17 | 2D | Rectina m4; VILLA; both directions; standard lane, not the card's 7-start reader |
| `ink_9um@rectina-m6` | 9.362 ± 0.75 µm | 17 | 2D | Rectina m6 (preview; final stage of the m4 chain); VILLA; both directions; standard lane, not the author's slow protocol |
| `v8in@ink-8um-v8in` | 8.64 ± 0.75 µm | 24 | 2D | v8-in (PHerc. 1447 first letters); both directions |
| `v8in@pherc0306b-ahn-s0` / `-s1` / `-s2` | 8.64 ± 0.75 µm | 24 | 2D | A-hn seeds (PHerc. 0306B claim); both directions |
| `studio@softloss-20261023` | 9.362 ± 0.75 µm | 16 | 2D | Studio (PHerc. 0211 submission model); both directions; stride 64 + Hann; GitHub release |
| `studio@softloss-20261023-s32` | 9.362 ± 0.75 µm | 16 | 2D | the same with stride 32: no 64 px grid, 4x the windows |
| `ink_9um@jeff-0846a-sub8` | 9.362 ± 0.75 µm | 17 | 2D | jeff's PHerc. 0846A Submission 8: Reader V3 fine-tune (0846A weighted 4x); VILLA; both directions |
| `studio@jeff-0846a-sub8` | 9.362 ± 0.75 µm | 16 | 2D | jeff's 0846A Submission 8: Studio fine-tune on the forward depth order; stride 64 + Hann; his claim map is `combine --mode product` with the reader |
| `studio@jeff-0846a-sub8-s32` | 9.362 ± 0.75 µm | 16 | 2D | the same with stride 32: no 64 px grid, 4x the windows |
| `v8in@jeff-0846a-sub8` | 8.64 ± 0.75 µm | 24 | 2D | jeff's 0846A Submission 8: v8-in fine-tune; needs the v8-in code like A-hn |

`ink-sdk models` lists them; `ink-sdk models --json` also shows checkpoint paths and SHA-256 values.

Reader V2, V3 and V4 are by Domenico Russo (KLAVIS), all MIT. Reader V4 ([DomRusso2/reader-v4](https://github.com/DomRusso2/reader-v4), weights at [domenicor046/reader-v4](https://huggingface.co/domenicor046/reader-v4)) is the first 9 µm reader trained from scratch with positive-unlabeled learning on 3-pixel centreline labels, using his [ScribblePU](https://github.com/DomRusso2/scribble-pu); it is a drop-in for Reader V3. Its no-ink floor (0.25) is read from the checkpoint's training config, not declared by the author.

Argus V2 and V3 are by Louis De Puyfontaine (ruiconte; [ruiconte/argus-v2](https://huggingface.co/ruiconte/argus-v2), [ruiconte/argus-v3](https://huggingface.co/ruiconte/argus-v3), MIT): Reader V3 fine-tuned on native scans; V3 is the average of four such fine-tunes. v8-in is by YoussefMoNader ([YoussefMoNader/ink-8um-v8in](https://huggingface.co/YoussefMoNader/ink-8um-v8in), MIT), the 8.64 µm model of the PHerc. 1447 first letters; A-hn and the jeff fine-tunes below start from it.

Seed 42 and dense_native are the two models Erwin Nieuwlaar added to the public set in his PHerc0343 First
Letters recipe ([Nieuwlaar/pherc343-first-letters](https://github.com/Nieuwlaar/pherc343-first-letters)).
dense_native ([Nieuwlaar/ink9um-dense-native](https://huggingface.co/Nieuwlaar/ink9um-dense-native), MIT) is
published as weights plus training config, not as the `.pth` VILLA loads. `ink-sdk fetch` downloads both pinned
files and rebuilds the checkpoint with his recipe, which needs `torch` and `safetensors`. The pinned digest was
produced with torch 2.10; another torch version may write different bytes, and `fetch` then says so.

Rectina m4 ([evilaliv3/rectina](https://huggingface.co/evilaliv3/rectina/tree/main/m4), MIT, Giovanni
Pellerano) is an ink_9um reader trained from scratch on 87 segments of 8 scrolls (0343P among them, not the rolled
PHerc. 0343). Its card compares it with Reader v3 on 14 held-out and control units (mean AUC +0.0056, above on 10 of
14) with the author's own reader: mean over seven 17-layer windows of a 23-layer stack, two views and four shifted
lattices. `ink-sdk infer` runs it through the standard ink9um lane (one 17-layer window), so the card's numbers are
not reproduced by a default run. Rectina m6 ([m6](https://huggingface.co/evilaliv3/rectina/tree/main/m6), MIT) is the
final stage of the same chain, released as a preview on 2026-12-21; the same caveat applies.

Studio ([priyankaranke/vesuvius-studio-multiscroll-cpt](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt),
code MIT, weights CC BY-NC 4.0, Priyank Aranke) is a 223M-parameter 3D residual U-Net on 16 planes, trained on
PHerc0814/0841/0009B and continued on twelve other scroll groups; the soft-loss checkpoint is the model of his
PHerc. 0211 First Letters submission. The profile runs upstream's own `model.py` and `inference.py` (vendored
unchanged) on the central 16 planes, with the submission tiling: stride 64 and Hann blending. Upstream's library
default (stride 96, no blending) leaves a visible tile grid, and stride 64 a fainter 64 px one; the `-s32` profiles
(`studio@softloss-20261023-s32`, `studio@jeff-0846a-sub8-s32`) use stride 32, which removes it for 4x the windows.
The primary map is `reverse`, the planes deepest first, which is upstream's order for a `vc_render_tifxyz` render.
`ink-sdk fetch --profile studio@softloss-20261023` downloads the 893 MB weights from the release; inference needs
`torch` and `safetensors` (`ink-sdk[studio]`).

jeff's PHerc. 0846A Submission 8 models (Discord `jeffchen`; released by him under MIT, with studio and v8in keeping their bases' CC BY-NC 4.0) are fine-tunes of three models above: Reader V3 (1000 steps on ten native 9.36 µm scrolls, PHerc. 0846A weighted 4x), Studio and v8-in. They are hosted with his permission at [pscamillo/jeff-0846a-submission-8](https://huggingface.co/pscamillo/jeff-0846a-submission-8), whose card links his original upload. His Studio was fine-tuned on the forward depth order, so `studio@jeff-0846a-sub8` reads `forward`, unlike upstream Studio. His claim map is the product of the studio and reader runs; on a PHercParis4 crop (2.4 µm surface volume pooled 4x) both read Greek and the product is the cleanest:

```sh
ink-sdk fetch --profile ink_9um@jeff-0846a-sub8 --profile studio@jeff-0846a-sub8
ink-sdk infer -p ink_9um@jeff-0846a-sub8 --surface-volume sv.zarr --voxel-um 9.362 --villa ~/villa --out runs/reader
ink-sdk infer -p studio@jeff-0846a-sub8 --surface-volume sv.zarr --voxel-um 9.362 --out runs/studio
ink-sdk combine runs/studio runs/reader --mode product --side forward --out runs/claim
```

### The PHerc. 0306B rule: TRACE v3B × A-hn

Liam Warner and Nicola Bodill's First Letters result on PHerc. 0306B multiplies two ink maps pixel by pixel, so a
pixel shows as ink only where both models agree: TRACE v3B
([Jashann/vesuvius-scrolling](https://github.com/Jashann/vesuvius-scrolling), CC BY-NC-SA 4.0) and A-hn, the mean
of three fine-tunes of v8-in ([Prodigle/pherc0306b-ink-ahn](https://huggingface.co/Prodigle/pherc0306b-ink-ahn),
CC BY-NC 4.0; code and method in [SirProdigle/pherc0306b-first-letters](https://github.com/SirProdigle/pherc0306b-first-letters)).
On PHerc. 0841 known text their records give TRACE v3B × A-hn AUC 0.874 with 6.1 % false ink and
TRACE v3B × v8-in 0.871 / 5.9 %, against 0.840 / 12.1 % for v8-in alone.

```bash
ink-sdk fetch --profile v8in@ink-8um-v8in          # weights + predict.py + ink8um (the v8-in lane's code)
for s in 0 1 2; do ink-sdk fetch --profile v8in@pherc0306b-ahn-s$s; done
ink-sdk fetch --profile ink_9um@trace-v3b-step5000 # GitHub release asset, pinned by size and sha256

for s in 0 1 2; do ink-sdk infer -p v8in@pherc0306b-ahn-s$s --surface-volume sv.zarr --voxel-um 8.64 --out runs/ahn$s; done
ink-sdk infer -p ink_9um@trace-v3b-step5000 --surface-volume sv.zarr --voxel-um 8.64 --resample-from-um 8.64 \
  --villa ~/villa --out runs/trace
ink-sdk combine runs/ahn0 runs/ahn1 runs/ahn2 --mode mean --out runs/ahn
ink-sdk combine runs/trace runs/ahn --mode product --out runs/claim
```

The v8in lane runs the model repository's own `predict.py` (64 px tiles, stride 21, Gaussian stitch, central 24
layers); set `V8IN_CODE` to a checkout of YoussefMoNader/ink-8um-v8in to use another copy. Checked against a direct
`predict.py` run on the same 8.64 µm surface volume: both directions bit-identical. A-hn's `config.json` sets
`reverse_layers: true` while v8-in's does not; the lane always passes the order explicitly and writes both
directions, so check which one reads on your data. TRACE's authors advise it for 9.36 µm segments and report no gain
over the base model at the one known 8.64 µm ink site (PHerc. 1447); its checkpoint was selected on PHerc0841 and
PHerc0139 w043 (see their model card).

## What a run writes

| File | Meaning |
|---|---|
| `probability.npy` | Forward map, float32 `[0, 1]`, shape `(y, x)` |
| `probability_reverse.npy`, `probability_mean.npy` | Extra maps when produced |
| `probability_primary.npy` | Copy of the selected map when the primary is not forward |
| `preview.tif` | Display preview of the primary map |
| `ink_3d.zarr` | Hecate 3D output with `--output-3d` |
| `render/` | Render `0` array and `RENDER_RECEIPT.json` when rendered |
| `INK_SDK_RECEIPT.json` | Profile, checkpoint, scale, render, stats, liveness, environment, training-overlap flag |
| `LANE_NOT_USABLE` | Present when the liveness gate refuses the lane |

The receipt is the source of truth. A probability map is not evidence of ink, letters or a First Letter.

The receipt (and each battery cell) also carries a `training_overlap` flag. It is metadata only: it does
not change maps, liveness or exit codes.

- `in-sample`: the segment is in the training list of this checkpoint (`seen_by: "checkpoint"`) or of a
  model it was fine-tuned from (`seen_by: "base model"`, `inherited: true`). For example TRACE v3B on
  PHerc0139 w043 is in-sample through its seed-42 base, and the receipt also lists that TRACE used w043
  for checkpoint selection.
- `held out`: only when the evidence establishes it for the whole lineage, with its `basis`: `stated`
  (the author's card or training code) or `complete list` (not in a training list whose whole chain of
  start weights is published and read).
- `unknown`: everything else, including a segment that is not listed, a later segment timestamp, a
  re-render of the same sheet, a gap in a partial training list, a segment used only for checkpoint
  selection, and an ambiguous input (for example two different scroll names in the path).

Each flag lists its `evidence` (which model in the lineage, training or checkpoint selection, and the
source). The built-in table documents `ink_9um@scrollprize-seed42-step75000`,
`ink_9um@scrollprize-seed43-step75000`, `ink_9um@dense-native-step016000` and `v8in@ink-8um-v8in`, from
jo-tud's tables on [villa PR #2349](https://github.com/ScrollPrize/villa/pull/2349) and
[ink-sdk #17](https://github.com/LimeGS/ink-sdk/issues/17), and records the lineage of TRACE v3B
(fine-tuned from ink_9um seed 42) and the A-hn seeds (fine-tuned from v8-in). It also records, from their
model cards, Reader v2/V3/V4, Argus V2/V3 (fine-tuned from Reader V3; PHerc0841 and PHerc1447 stated as never
used), Rectina m4 and m6, Studio (PHerc0211 stated as excluded from training, but evaluated during the later stages) and
jeff's PHerc. 0846A models (fine-tuned from Reader V3, A-hn and Studio). It also records the training lists
embedded in the Reader V3 and jeff Reader V3 checkpoints. Hecate, canonical 2 µm and TimeSformer are not in the
table, so they are `unknown`.
Scroll and segment names are resolved once from the original input (surface volume, mesh,
CT), reading every path component, parent folders included: a folder such as `.../w043_tests/` can
set the public w-number and yield in-sample or unknown. When the path also has a 14-digit segment
id, a parent folder does not produce a false held-out (a conflicting w-number is ambiguous, hence
unknown). `--scroll` and `--segment` override them. The battery resolves them before it writes its
depth windows, so a battery cell and a single `infer` on the same input report the same flag.

### Ink in 3D: reserved-region check

#### Quick start for Ink in 3D entrants

```bash
ink-sdk ink3d-check --regions examples/ink3d_regions_example.json
```

The example file is illustrative only and holds public coordinate metadata, not scroll data. It prints one
line per region (the command exits 1 because the file includes an overlap on purpose):

```text
clear                      PHerc1447   20260928183143-w058          z 11004..14497 leaves 1700 slices before the reserved range z >= 16198 of 20250521151220
overlap (reserved region)  PHerc0800   20250521135224               z 17000..17499 reaches the reserved range z >= 16198 of 20250521135224
clear                      PHerc0139                                PHerc0139 is not a Grand Prize scroll: no reserved region
unknown                    PHerc1447                                PHerc1447 is a Grand Prize scroll and the region has no coordinates: treat it as reserved until its z-range is given
unknown                    PHerc1203   20260319130212               coordinates are on volume 20260319130212, not the listed volume 20250820131727, and no catalog was given: the same physical region in another scan needs a registration
```

- `clear`: the scroll is a known scroll that is not a Grand Prize scroll, or the region's z-range ends below the reserved start.
- `overlap (reserved region)`: the region's z-range reaches `z >= floor(2·Z/3)` of the listed volume.
- `unknown`: not enough information to decide (no coordinates or volume id, coordinates on another scan
  with no published registration, or a scroll name that is not a known scroll). It is never reported as `clear`.

To check your own list, copy the example file and replace its rows with one row per training region: `scroll`,
the `volume_id` the coordinates are in, and either `z_range` (`[z0, z1]`, half-open), `bbox_xyz` (as in a
tifxyz `meta.json`) or `tifxyz_meta` (the path to that `meta.json`, relative to the list file). A CSV with a
header row and the same columns works too. Add `--json` for the full report, including the limits of the check.

The [3D Ink Detection Prize](https://scrollprize.org/prizes) (section "3D Ink Detection Prize";
[announcement](https://scrollprize.substack.com/p/ink-in-3d-a-150k-prize-for-the-holiday)) evaluates on the
highest-z third of each 8–9 µm volume listed under the 2027 Grand Prize, "plus any other scan, at any
resolution, covering the same physical region". No data from those regions may be used for training in any
form, nor any model trained on them as a teacher, an initialisation or a component (the DINOVOL checkpoints and
ATLAS-15k outside the reserved regions are the stated exceptions), and a submission must
"list every volume and region used in training, with coordinates". `ink-sdk ink3d-check` checks such a list,
and the models behind a profile, against those regions. It is metadata only: it reads no scroll data.

```bash
# your training list: JSON (a list, or {"regions": [...]}) or CSV with a header row
ink-sdk ink3d-check --regions training_regions.json
# a profile: its checkpoint, every model it was fine-tuned from, and declared teachers
ink-sdk ink3d-check -p v8in@pherc0306b-ahn-s0
ink-sdk ink3d-check --all-profiles --json > ink3d.json
```

Each region names `scroll` and, for a Grand Prize scroll, the `volume_id` its coordinates are in, plus one of
`z_range` (`[z0, z1]`, half-open), `bbox_xyz` (`[[x0, y0, z0], [x1, y1, z1]]`, inclusive, as in a tifxyz
`meta.json`) or `tifxyz_meta` (a path to a tifxyz `meta.json`; the volume id is read from a folder named
`...-on-<volume id>-...`). `level` (default 0) is the OME-Zarr level of the coordinates; `segment`, `note`
and `source` are carried through.

```json
[
  {"scroll": "PHerc1447", "tifxyz_meta": "20260928183143-on-20250521151220-8.64um.tifxyz/meta.json"},
  {"scroll": "PHerc0800", "volume_id": "20250521135224", "z_range": [9000, 9256], "level": 0},
  {"scroll": "PHerc0139", "segment": "20250108000005-w030"}
]
```

| Flag | Meaning |
|---|---|
| `overlap (reserved region)` | the region's level-0 z-range, in the listed volume's frame, reaches `z >= floor(2·Z/3)` |
| `clear` | a known scroll that is not a Grand Prize scroll, or the z-range ends below the reserved start (`margin_slices` says by how much) |
| `unknown` | a Grand Prize scroll without coordinates or volume id; coordinates on another scan of it with no registration; a scroll name that is not a known scroll (a typo or another spelling such as `PHerc0813_v2` or `Scroll 813`) when `volume_id` is not a listed Grand Prize volume; for a profile, a training list that is not published or not read in full, or unidentified start weights |

If `volume_id` is one of the 13 listed Grand Prize volumes, the region is checked against that volume whatever
`scroll` says (the note says when the name disagrees), so a mistyped name cannot turn a reserved region into
`clear`. A scroll name is known when it is a sample of the public open-data catalog
(`metadata.min.json`, read 2026-12-23) or a Grand Prize scroll, ignoring case and punctuation
(`PHerc. 813` matches `PHerc0813`).

A profile is `overlap` if any model in its lineage or among its teachers is, `unknown` if any is unknown, and
`clear` otherwise. Reader V3, Reader V4 and ink_9um are `clear` because the prize page names them as allowed.
The exit code is 1 on an overlap (also on unknown with `--strict`) and 2 on bad input. `inspect` adds the
profile's verdict as `ink3d_eligibility`.

Limits:

- The reserved start `floor(2·Z/3)` is a conservative reading of "the highest 1/3 of that listed volume's
  z-voxel range"; the organisers' boundary is the one that counts. The 13 volume ids and level-0 z sizes are
  coordinate metadata from the open-data bucket (`<volume>.zarr/0/.zarray`, read 2026-12-10), cited in
  `ink3d_eligibility.py`.
- "Another scan of the same physical region" is checked only through a published registration: pass a local
  copy of the open-data catalog with `--catalog metadata.min.json` and a `bbox_xyz` on that scan; its
  `volume_transforms` map the box into the listed volume. Without a registration (for example the 2.4 µm
  PHerc1203 scan) the region is `unknown`, never `clear`. Registrations are affine and only as good as published.
- Regions are compared by z alone. A tifxyz bbox covers the whole mesh, so it is conservative for labels on
  part of it.
- A profile verdict is only as good as the published training lists it reads (sources are in each result);
  `clear` is not an audit of the weights.

---

<details>
<summary><b>Model notes</b> — 9 µm, canonical 2 µm, Hecate, TimeSformer</summary>

Most examples start from a surface volume. For a mesh, replace `--surface-volume ... --pixel-um ...` with
`--tifxyz ... --ct ... --voxel-um ...`; canonical and Hecate also require `--normal inward|outward` for a mesh.

### 9 µm: seed43 and reader-v2

```bash
export VILLA=/opt/ScrollPrize-villa

ink-sdk infer \
  --profile ink_9um@scrollprize-seed43-step75000 \
  --surface-volume /data/segments/SCROLL/surface-volumes/9.362um.zarr \
  --pixel-um 9.362 \
  --villa "$VILLA" \
  --out runs/seed43
```

Swap the profile ID for `ink_9um@reader-v2-step040000` to run reader-v2. The VILLA checkout must contain
either `ink-detection/koine_machines/inference/infer.py` (the `merge-ink-pipelines` branch) or
`vesuvius/src/vesuvius/ink_detection/inference/infer.py` (villa `main`, where the same CLI now lives), and make
`vesuvius` importable. VILLA pins zarr 2 and ink-sdk needs zarr 3, so give VILLA its own environment and
point `--python` (or `INK_SDK_PYTHON`) at its interpreter; the Docker image does this for you. `imagecodecs` is required. The receipt records which module ran as `villa_module`.
The profiles were validated with the `merge-ink-pipelines` revision pinned in each profile. villa `main`'s
`infer.py` was rewritten (new reader and normalization), so its maps may differ slightly from the validated ones.

Both profiles produce `forward`, `reverse` and `mean` maps. Use `--primary reverse` or `--primary mean` to
select a different primary map.

For an 8.64 µm CT, add `--resample-from-um 8.64` and install the `render` extra for `scipy` in addition to
`ink9um`:

```bash
ink-sdk infer \
  --profile ink_9um@scrollprize-seed43-step75000 \
  --tifxyz /data/segments/SCROLL/mesh \
  --ct /data/ct/SCROLL/level0.zarr \
  --voxel-um 8.64 \
  --resample-from-um 8.64 \
  --villa "$VILLA" \
  --out runs/seed43-8.64
```

A 2.4 µm source is pooled 4× to 9.6 µm automatically.

### Reader V3: ROI in parent-surface coordinates

Use `--villa-parent-roi` with `--roi Y0,Y1,X0,X1` to request an ROI while keeping
VILLA's tile grid and surrounding context on the parent canvas. Coordinates are
zero-based, half-open pixels at the native surface resolution. This option
supports `ink_9um@reader-v3` and its Jeff fine-tune, `ink_9um@jeff-0846a-sub8`.
To run the Jeff model, substitute its profile ID in the command below.

```bash
ink-sdk infer --profile ink_9um@reader-v3 \
  --surface-volume ./data/parent.zarr --pixel-um 9.366 \
  --villa ./villa --roi 1747,2771,2515,3539 --villa-parent-roi \
  --out ./runs/reader-v3-roi
```

By enabling the option, you declare that `--surface-volume` is the **complete,
native-resolution parent surface**, as a Zarr group with a uint8 ZYX array at
level `0`. The SDK can reject inputs marked as cropped or SDK-prepared. A Zarr
without crop metadata can still contain a crop, so completeness is the caller's
responsibility. This option requires a VILLA revision with flat `--roi` and its
ROI sidecars ([VILLA #2169](https://github.com/ScrollPrize/villa/pull/2169)).
The SDK checks the returned parent size, ROI bounds, and TIFF dimensions before
publishing maps. Without the option, full-surface inference and the SDK's
pre-cropped ROI mode work as before.

### canonical 2 µm

```bash
ink-sdk infer \
  --profile canonical_2um@r152-3ddec-v2-l5-epoch13 \
  --surface-volume /data/segments/PHAEDRUS/surface-volumes/2.399um.zarr \
  --pixel-um 2.399 \
  --out runs/canonical
```

The adapter uses 62 central layers, 256 px tiles and a Hann window. It accepts 2.399 ± 0.05 µm and has no
pooling or upsampling path. The input must have at least 62 layers. `--deterministic` enables deterministic
PyTorch algorithms.

### Hecate 2.4 µm

```bash
ink-sdk infer \
  --profile hecate@2.4um \
  --surface-volume /data/segments/PHercParis4/surface-volumes/2.4um.zarr \
  --pixel-um 2.4 \
  --output-3d \
  --out runs/hecate-2.4
```

Hecate 2.4 uses 64 layers. It does not resample. `--output-3d` adds `ink_3d.zarr`; only the evaluated depth
interval is populated. The checkpoint runs in fp32 by default; `--amp bf16` is available on CUDA.

### Hecate 9.6 µm

```bash
ink-sdk infer \
  --profile hecate@9.6um \
  --surface-volume /data/segments/SCROLL/surface-volumes/9.6um.zarr \
  --pixel-um 9.6 \
  --out runs/hecate-9.6
```

Hecate 9.6 uses 16 layers. A 2.4 µm source is pooled 4× to 9.6 µm; a native 8.64 µm source is rejected.
Add `--output-3d` for a 3D zarr.

### TimeSformer GP, Large and Scroll5

```bash
python -m pip install -e '.[timesformer,fetch]'
ink-sdk fetch --profile timesformer@gp-scroll1

ink-sdk infer \
  --profile timesformer@gp-scroll1 \
  --surface-volume /data/rendered/7.91um.zarr \
  --pixel-um 7.91 \
  --out runs/timesformer-gp
```

Swap the ID for `timesformer@large-scroll1` or `timesformer@scroll5` and fetch that profile first.
The optional extra pins `timesformer-pytorch==0.4.1`; torch ≥2.6 is required for safe checkpoint inspection.
GP and Large load safetensors. Scroll5 loads with `weights_only=True`, using inert placeholders for archived
optimizer/scheduler metadata and plain dictionaries for training-state `defaultdict`s (including on Torch 2.11+).
Unknown globals or any model-state mismatch are rejected. No remote Python code is downloaded or executed.

Inputs must be `uint8` at 7.91 ±0.1 µm on **every axis**, with at least 26 layers. The central 26 are scored
with 64×64 tiles, stride16, `clip[0,200]/200`, sigmoid before bilinear 4×4→64×64, and Hann blending. Batches
and full-resolution accumulation are bounded separately: full rasters stay on CPU. Nonzero CT intersected
with Hann support is the output mask; outer zero-weight borders are not scored. Small XY inputs are padded
and cropped back. Outputs remain fixed-scale float32 probabilities, never independently contrast-normalized.

These profiles default to **reverse depth / reverse primary**: `probability_reverse.npy`, also published as
`probability_primary.npy` for consumers such as battery visualizations.
This is a reference convention, **not a verified ink-bearing face**. Copied profiles can set direction to
`forward` or `both` (the latter also produces `mean`); keep `output.primary` consistent. Mesh inference still
requires an explicit normal/umbilicus for a single direction. There is **no implicit 8.64→7.91 resampling**
and no new renderer path: supply an already prepared 7.91 µm render, or native compatible CT.

Battery runs these profiles only at depth step 1; other steps are reported as skipped because they change Z spacing.

FP32/Hann only; TTA, mixed precision and 3D output are rejected. The physical pitch/transfer adapter remains
**experimental**, especially across scrolls or scan energies. These maps do not certify ink, letters or accuracy.

</details>

<details>
<summary><b>Battery and ensemble</b> — every profile × depth on one segment, and a z-score ensemble</summary>

`ink-sdk battery` takes one thick surface volume and runs every compatible profile at several depth centres
(`--centres`, in layers from the middle) and widths (`--steps`). The `-s32` profiles run only when named with
`--profile` (`-p`). Each cell is a normal `infer`, with the same scale checks, liveness gate and receipt. It
writes mosaics, a stability map and `index.html`, and does not pick a best cell.

```bash
ink-sdk battery \
  --surface-volume /data/segments/SCROLL/surface-volumes/9.362um.zarr --voxel-um 9.362 \
  -p ink_9um@reader-v3 -p ink_9um@scrollprize-seed43-step75000 -p ink_9um@reader-v2-step040000 \
  --centres=-4,-2,0,2,4 --steps 1 \
  --ensemble reverse \
  --villa "$VILLA" --out runs/battery
```

`--ensemble reverse|forward` also writes `ensemble/step<s>/`: per centre, the mean of the per-profile z-scores.
The value names the reading side, the direction that sees ink on this segment; you choose it. Each profile's
mean and SD are pooled over the reading side at every centre (valid pixels only, CT > 0 in every layer), and one
p1–p99.5 stretch per step is taken from the reading-side ensemble. The blind side is shown with the reading
side's statistics. 9 µm (VILLA) maps are first mapped to `clip((v − 64) / 128, 0, 1)` of their uint8 value, and
every map is resized to the surface-volume grid.

This follows Erwin Nieuwlaar's PHerc0343 recipe
([`ink/scripts/ensemble_maps.py`](https://github.com/Nieuwlaar/pherc343-first-letters), MIT). Not included:
his tile-phase merge (each map run twice with shifted tiles and the halves stitched), which is specific to his
two-part mesh. Images are in render orientation. An ensemble image is a display, not a measurement of ink.

</details>

<details>
<summary><b>Installation options</b> — extras and the external renderer</summary>

`[all]` is the easiest install. Use only the extras you need:

| Extra | Adds | Needed for |
|---|---|---|
| `render` | `scipy` | `--umbilicus`, `--resample-from-um` |
| `canonical` | `torch` | canonical 2 µm |
| `hecate` | `torch`, `scipy` | Hecate 2.4 and 9.6 |
| `timesformer` | `torch>=2.6`, `safetensors`, `timesformer-pytorch==0.4.1` | GP, Large and Scroll5 |
| `ink9um` | `torch`, `imagecodecs` | both 9 µm profiles |
| `fetch` | `huggingface_hub` | `ink-sdk fetch` |
| `remote` | `fsspec`, `aiohttp`, `requests`, `vc-delta3d` (Python 3.12+) | `ink-sdk orient --ct` with an http(s) URL or a published `*.vcd3d.zarr` volume |
| `test` | `pytest`, `pytest-cov` | the test suite |

The external `vc_render_tifxyz` binary is not installed by pip; see *Inputs* below.

If `torch.cuda.is_available()` is `False` after install, the wheel may be built for a newer CUDA than your
driver; reinstall torch from the matching index, e.g.
`pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128`.

</details>

<details>
<summary><b>Inputs</b> — surface volume, mesh + CT, renderer, ROI</summary>

### Surface volume

`--surface-volume` accepts a ZYX `uint8` array as `.npy`, 3D TIFF, numbered TIFF stack, or a Zarr group
containing array `0`. Pass `--pixel-um` unless the data carries OME/scale metadata. `--voxel-um` is the same
override for mesh renders.

### Mesh + CT

A `tifxyz` directory needs `x.tif`, `y.tif`, `z.tif` and a complete `meta.json`. The CT must be a local,
uint8 OME-Zarr v2:

```text
ct.zarr/
├── .zattrs
└── 0/
    ├── .zarray     # dtype must be |u1
    └── ...
```

Only levels that exist may be announced in the multiscale metadata. Zarr v3 CT input is not supported;
surface volumes may use v3. Rendering never downloads CT or surface volumes.

A whole scan level can be terabytes, but a mesh only touches the chunks near its surface. `ink-sdk ct-copy`
copies just those chunks from a remote (`https://`, public `s3://`) or local Zarr v2 array into a local
group with the same shape, chunking and indices, so the mesh coordinates stay valid:

```bash
ink-sdk ct-copy --tifxyz mesh --out ct.zarr \
  --source s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2 \
  --voxel-um 9.6
ink-sdk infer --profile ink_9um@reader-v3 --tifxyz mesh --ct ct.zarr --out runs/reader-v3
```

For a winding-field-cli export, `--source` and `--voxel-um` default to the CT recorded in the mesh's
`meta.json`. `--margin` (default 32 voxels) must cover half the render depth. Chunks are copied byte for
byte, an interrupted copy resumes, and chunks that were not copied read as zero. For one 1024 × 1024 tile of
PHerc. Paris 4 at 9.6 µm this is 111 chunks, about 0.2 GB, instead of a 1.3 TB level.

A winding-field-cli 2.x export is one tifxyz per connected piece; the main piece of a Paris 4 sheet needs
about 27,000 chunks (57 GB uncompressed). For a first run, cut a piece out of it with `ink-sdk crop`. The crop
keeps the mesh coordinates, so `ct-copy` and `infer` take it like any mesh:

```bash
ink-sdk crop --tifxyz mesh --size 1024 --out mesh-crop   # the 1024 x 1024 window with the most valid points
ink-sdk ct-copy --tifxyz mesh-crop --out ct.zarr --source ... --voxel-um 9.6
```

`--roi y0,y1,x0,x1` picks the window yourself, in mesh grid pixels.

The renderer is the official `vc_render_tifxyz` from volume-cartographer/VC3D, usually an AppImage `AppRun`.
Pass `--renderer /path/to/AppRun` to `infer` or `render`, or set an environment variable:

```bash
export INK_SDK_RENDERER=/path/to/AppRun
# or
export VC3D_APPRUN=/path/to/AppRun
```

Canonical and Hecate need `--normal inward|outward` (or `--umbilicus`) when rendering from a mesh; the SDK
will not guess the direction. The 9 µm profiles run both directions and may omit it.

Render once, then reuse the result:

```bash
ink-sdk render \
  --profile canonical_2um@r152-3ddec-v2-l5-epoch13 \
  --tifxyz /data/segments/PHAEDRUS/mesh \
  --ct /data/ct/PHAEDRUS/level0.zarr \
  --voxel-um 2.4 \
  --normal outward \
  --out renders/phaedrus

ink-sdk infer \
  --profile canonical_2um@r152-3ddec-v2-l5-epoch13 \
  --surface-volume renders/phaedrus/render \
  --pixel-um 2.4 \
  --out runs/canonical
```

`--roi y0,y1,x0,x1` is half-open and applies after scaling, in output-map pixels. The render is not cropped
to the ROI: the receipt records `render_crop = null` and
`render_crop_application = "not-implemented-post-render-roi"`.

`RENDER_RECEIPT.json` records VC3D's reported `canvas_rect` as
`{"x": 19, "y": 7, "width": 4721, "height": 4181}`, for example. The origin is the
top-left pixel on the full renderer canvas, before SDK transposition, flips, scaling, or ROI.
The same rectangle is in the Zarr group's `ink_sdk_render` attributes. A null or missing
field means the coordinates are unknown, including for older cached renders.

Render cache: a native render is reused when its key matches. Besides the render settings, the key covers the renderer binary, the mesh's
`x/y/z.tif`, `meta.json` and optional `mask.tif` (by content hash), the CT's `0/.zarray`, and level 0's
file identity: its resolved path plus the name, size and mtime of every file under it, not the chunk bytes.
Level 0 is walked on every render, cache hits included. Limits: a rewrite that keeps every size and mtime
(`cp -p`, `rsync -a`, `tar`, or a coarse file-system clock within one tick) and chunks inside a
symlinked folder nested under level 0 are not detected. The key is taken before the renderer starts, so do
not run `ct-copy` (or any other writer) on a CT while rendering from it. When in doubt, pass
`--no-render-cache`, which renders into a fresh temporary cache.

</details>

<details>
<summary><b>Scale and orientation</b> — what each profile accepts, and depth direction</summary>

| Source | 9 µm | canonical 2.399 | Hecate 2.4 | Hecate 9.6 |
|---|---|---|---|---|
| 2.4 µm | pool 4× → 9.6 | native | native | pool 4× → 9.6 |
| 2.399 µm | pool 4× → 9.596 | native | native | pool 4× → 9.596 |
| 8.64 µm | resample → 9.362 with flag | reject | reject | reject |
| 9.362 µm | native | reject | reject | reject |
| 9.596 µm | native | reject | reject | native |

If no row applies, the SDK rejects the source instead of stretching it. `--resample-from-um 8.64` is the
only opt-in resample: XY only, no prefilter.

Without an umbilicus, depth orientation is ambiguous. The 9 µm profiles keep both directions and mark the
orientation unverified; canonical and Hecate require `--normal` or `--umbilicus` when rendering from a mesh.
A user-declared normal is recorded as `orientation_source = "user-declared"`; reading orientation remains
unverified.

</details>

<details>
<summary><b>Profiles (templates)</b> — use by ID, copy and modify, custom directories</summary>

The TOMLs in `src/ink_sdk/profiles/` are the default profile templates. In an installed wheel, find the
packaged copies with:

```bash
python -c "import ink_sdk, pathlib; print(pathlib.Path(ink_sdk.__file__).parent / 'profiles')"
```

They are data, not code:

| Layer | Controls |
|---|---|
| adapter code | preprocessing, tiling, limits |
| renderer code | native render, orientation, cache |
| profile TOML | checkpoint, scale, depth, execution, primary output |

You normally use them by ID; no copy is needed:

```bash
ink-sdk infer --profile hecate@2.4um ...
ink-sdk inspect --profile 2.4um ...      # unique suffix also works
ink-sdk infer --profile ./my-profile.toml ...
```

`ink-sdk inspect` is a dry run: it prints the scale/render plan and does not load weights.

### Modify a template

1. Copy a TOML out of `site-packages` or the source tree. Do not edit the installed package; the next
   install overwrites it.
2. Give it a new unique `id`.
3. Keep `adapter` and `family` compatible: `ink9um` or `canonical2um` with `surface-volume-2d`, `hecate` with
   `surface-volume-3d2d`.
4. Update `checkpoint.path`, `checkpoint.upstream_path`, `checkpoint.sha256` (64 lowercase hex) and
   `checkpoint.bytes` (exact size). No checkpoint has a default.
5. Update `source.repo` and `source.revision` if you are registering a different release.
6. Validate and fetch:

```bash
ink-sdk inspect --profile ./my-profile.toml \
  --surface-volume /data/segments/PHercParis4/surface-volumes/2.4um.zarr \
  --pixel-um 2.4

ink-sdk fetch --profile ./my-profile.toml
```

To make custom profiles visible in `ink-sdk models` and `ink-sdk doctor`:

```bash
export INK_SDK_PROFILES=$HOME/ink-profiles
ink-sdk models
```

All `*.toml` files in each directory are loaded before the packaged profiles. Duplicate IDs are an error,
not an override.

### Profile fields that matter

| Field | Meaning |
|---|---|
| `input.scale_um`, `scale_tolerance_um` | Native scale and accepted tolerance |
| `input.depth` | Required layer count |
| `input.normalization`, `divisor` | Canonical uses `divisor`; Hecate and 9 µm use the checkpoint |
| `input.tile`, `stride`, `overlap`, `min_valid_ratio` | Adapter-specific tiling |
| `execution.direction` | `forward`, `reverse` or `both`; canonical is forward-only |
| `execution.amp` | Profile default; `--amp` overrides where supported |
| `output.primary` | Primary map for preview and `probability_primary.npy` |
| `output.no_ink_floor` | Recorded in the receipt; not applied as a threshold |

For a full annotated example, start from `src/ink_sdk/profiles/hecate-2.4um.toml` and change the `id`,
checkpoint and model facts. Use `--profile ./my.toml` for one-off runs.

</details>

<details>
<summary><b>Liveness and exit codes</b></summary>

The gate checks the primary map:

- `EMPTY`: no valid pixels.
- `DEGENERATE`: `p99 - p50 < 0.05`, `std < 0.02`, or more than 90% of pixels within 0.05 of 0.5.
- `ALIVE`: none of the above.

`ALIVE` means the map carries a decision, not that the decision is right: in the figure above both maps are
`ALIVE`.

`--on-degenerate fail` (default) exits 3 and keeps the map and receipt. `--on-degenerate warn` continues and
exits 0. Exit codes: `0` success, `2` validation/dependency/render error, `3` refused degenerate lane.
`battery` writes all its outputs, then exits 2 if any cell failed; `BATTERY.json` lists those cells under `failed`.
If `out/` is not empty, inference refuses to overwrite it unless `--overwrite` is passed.

</details>

<details>
<summary><b>CLI and environment variables</b></summary>

```text
ink-sdk models [--json]
ink-sdk fetch [--profile ID|TOML ...] [--models-dir PATH] [--overwrite]
ink-sdk doctor [--json] [--renderer PATH] [--models-dir PATH] [--villa PATH] [--python PATH]
ink-sdk crop --tifxyz MESH --out CROP (--size PIXELS | --roi y0,y1,x0,x1)
ink-sdk ct-copy --tifxyz MESH --out CT.zarr [--source URL|PATH] [--voxel-um UM] [--margin VOXELS]
ink-sdk inspect --profile ID|TOML (--surface-volume PATH | --tifxyz MESH --ct CT)
ink-sdk render --tifxyz MESH --ct CT [--profile ID|TOML] [--out PATH] [--dry-run]
ink-sdk infer (--surface-volume PATH | --tifxyz MESH --ct CT) --profile ID|TOML ...
ink-sdk battery --surface-volume PATH --voxel-um UM [--profile ID ...] [--ensemble reverse|forward] ...
```

Useful `infer` flags: `--roi`, `--primary`, `--device`, `--amp`, `--resample-from-um`, `--normal`,
`--umbilicus`, `--output-3d`, `--python`, `--villa`, `--renderer`, `--no-render-cache`, `--threads`,
`--max-render-gb`, `--overwrite`, `--deterministic`, `--dry-run`, `--json`, `--scroll`, `--segment`.
Use `ink-sdk infer --help` for the complete list.

| Variable | Purpose | Default |
|---|---|---|
| `INK_SDK_MODELS` | Checkpoint root | `~/.cache/ink-sdk/models` |
| `INK_SDK_CACHE` | Inference cache | `~/.cache/ink-sdk` |
| `INK_SDK_PROFILES` | Extra profile directories | packaged profiles only |
| `INK_SDK_RENDERER` | `vc_render_tifxyz` path | unset |
| `VC3D_APPRUN` | Alternative renderer path | unset |
| `VILLA` | VILLA checkout for 9 µm | unset |
| `INK_SDK_PYTHON` | Interpreter for upstream model code (VILLA's environment) when `--python` is not given | this interpreter |

Command-line options override the corresponding environment variables where the command exposes them.

</details>

<details>
<summary><b>Troubleshooting</b></summary>

- **`vc_render_tifxyz` not found**: set `--renderer`, `INK_SDK_RENDERER` or `VC3D_APPRUN`; check flags with
  `ink-sdk doctor --renderer ...`.
- **CT has no `0/.zarray`**: use OME-Zarr v2; a Zarr v3 CT is unsupported.
- **`CT has no pixel_um`**: pass `--voxel-um` or add scale metadata.
- **`needs ... um`**: check the scale table. For an 8.64 µm source and a 9 µm profile, add
  `--resample-from-um 8.64`; a 2.4 µm source pools automatically for 9 µm and Hecate 9.6.
- **`unverified-orientation`**: add `--normal inward|outward` or `--umbilicus`.
- **`missing-imagecodecs`**: install `ink-sdk[ink9um]`.
- **`missing-villa` / no `vesuvius`**: set `VILLA` or pass `--villa`; check with
  `ink-sdk doctor --villa "$VILLA"`. If VILLA has its own environment, point `--python` or
  `INK_SDK_PYTHON` at it; `doctor` checks VILLA's imports with that same interpreter.
- **Checkpoint digest mismatch**: re-run `ink-sdk fetch` or point `--models-dir` at the verified copy.
- **`DEGENERATE` / exit 3**: keep the receipt for diagnosis; `--on-degenerate warn` finishes but does not
  make the map scientifically usable.
- **CUDA requested but unavailable**: use `--device cpu`, or see the torch note under *Installation options*;
  9 µm is intended for CUDA and may be slow on CPU.
- **`codec 'vc-delta3d' is not available`**: `orient --ct` on the published `*.vcd3d.zarr` volumes needs
  `ink-sdk[remote]` (Python 3.12+).
- **Apple silicon**: `--device auto` picks CUDA, then MPS, then CPU. The 9 µm lane passes `--device` to VILLA's
  infer, which needs a VILLA checkout from main for `mps`.

</details>

<details>
<summary><b>Status and limits</b></summary>

Validated end to end on a Vast.ai CUDA host with the five pinned checkpoints:

- both 9 µm profiles on a real 8.64 µm CT and real `tifxyz`;
- canonical 2 µm on a 2.4 µm render (ALIVE on a non-ink window);
- Hecate 9.6 µm on a synthetic 9.6 µm surface volume (no real 9.6 µm mesh was available);
- Hecate 2.4 µm on a real PHercParis4 2.4 µm CT crop, including `--output-3d`.

Also run on a local RTX 5070: `ink_9um@scrollprize-seed43-step75000` on PHerc1447 w058 (8.64 µm, resample
path), label AUC 0.757 (reverse) / 0.467 (forward), matching a direct koine run of the same recipe.

Not verified:

- a real 2.4 µm `tifxyz` with along-surface geometry; the GPU test used a flat mesh inside a real surface
  volume;
- scientific correctness, calibration, ink calls or OCR;
- Hecate 2.4 µm on the synthetic 2.4 µm volume is DEGENERATE and treated as out of distribution;
- a fully inked canonical window saturates near 0.95 and the liveness gate flags it DEGENERATE.

The default tests use synthetic meshes/CT, fake model objects and a fake renderer. Real-checkpoint and GPU
runs are manual.

</details>

## Related projects

Part of the LimeGS toolchain for the [Vesuvius Challenge](https://scrollprize.org):

- [winding-field](https://github.com/LimeGS/winding-field): winding-field core and reproducible evaluation.
- [winding-field-cli](https://github.com/LimeGS/winding-field-cli): end-to-end CLI from CT to fibres, winding field, meshes and flattened charts.
- [helena-framework](https://github.com/LimeGS/helena-framework): reproducible, auditable orchestration of the volume → surface → ink → page pipeline.
- [herculaneum-legibility-index](https://github.com/LimeGS/herculaneum-legibility-index): legibility triage over the official ink maps.
- [herculaneum-legibility-v5](https://github.com/LimeGS/herculaneum-legibility-v5): corrected-label retraining of the legibility classifier.
- [vesuvius-chat](https://github.com/LimeGS/vesuvius-chat): search the Discord research archive from a web chat or an AI agent.

## Citation

If you use this work, please cite it with the metadata in [CITATION.cff](CITATION.cff) (GitHub's **Cite this repository** button reads it).

## License

MIT for this package. Vendored architecture and checkpoint provenance are in `THIRD_PARTY_NOTICES.md`;
`vc_render_tifxyz` and model weights keep their own licenses.
