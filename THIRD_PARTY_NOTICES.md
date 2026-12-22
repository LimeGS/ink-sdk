# Third-party notices

This package is MIT-licensed. The files below are vendored or derived from
MIT-licensed upstream projects. Their notices are reproduced here so the
provenance of the inference code is explicit.

## ScrollPrize/villa

- Source: <https://github.com/ScrollPrize/villa>
- Pinned revision: `3ea17f54a9b3d5fd1aaf73e1d2c8386dbaa9f30e`
- License: MIT (upstream repository)
- Vendored files:
  - `src/ink_sdk/_vendor/canonical/model_resnet3d_3d_decoder.py`
  - `src/ink_sdk/_vendor/canonical/models/resnetall.py`
- Used by: `canonical2um` and the shared Hecate feature extractor.
- The files are copied for standalone inference. The sliding-window runner,
  scale planning, receipts and liveness gate are local `ink-sdk` code, not
  upstream code.

## scrollprize/hecate

- Source: <https://github.com/scrollprize/hecate>
- Pinned revision: `9cb86e500e944b11a06a7020403cde5dffb5bcb2`
- License: MIT (upstream repository)
- Vendored file: `src/ink_sdk/_vendor/hecate.py`
- Used by: `hecate@2.4um` and `hecate@9.6um`.

## priyankaranke/vesuvius-studio-multiscroll-cpt

- Source: <https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt>
- Pinned revision: `235e3be8a06749344862c89a1e52c81d90b15e0e`
- License: MIT (code), copied in `src/ink_sdk/_vendor/studio/LICENSE`
- Vendored files, byte-identical to `studio-multiscroll-cpt-20261023/hf/`:
  - `src/ink_sdk/_vendor/studio/model.py`
  - `src/ink_sdk/_vendor/studio/inference.py`
- Used by: `studio@softloss-20261023` and `studio@softloss-20261023-s32`. The weights (GitHub release
  `studio-softloss-20261023`) are CC BY-NC 4.0 and are not redistributed; `ink-sdk fetch` downloads them from the
  release.

## Model checkpoints

The TimeSformer adapter uses the optional MIT-licensed
[`lucidrains/TimeSformer-pytorch`](https://github.com/lucidrains/TimeSformer-pytorch)
package, pinned to version `0.4.1`, rather than vendoring it. Its wrapper follows
the architecture published in the pinned ScrollPrize Hugging Face repositories
below: GP/Scroll5 use depth8,dim512,heads6; Large uses depth16,dim512,heads8.
The sliding-window, safe loading and receipt integration are local ink-sdk code.

The `profiles/*.toml` files pin checkpoint repository revisions, paths,
byte sizes and SHA-256 digests. The checkpoint repositories' model cards and
their own licenses govern the weights. `ink-sdk fetch` only downloads a
checkpoint when explicitly invoked; inference never downloads weights.

| profile | checkpoint repository | revision |
|---|---|---|
| `ink_9um@scrollprize-seed42-step75000` | `scrollprize/ink_9um` | `7109667e2607db1b90c37c8b09cb876ea7fe7bb1` |
| `ink_9um@scrollprize-seed43-step75000` | `scrollprize/ink_9um` | `7109667e2607db1b90c37c8b09cb876ea7fe7bb1` |
| `ink_9um@reader-v2-step040000` | `domenicor046/reader-v2` | `72633d8aa6d40e9e737ccea4c9928fbc624dab45` |
| `ink_9um@reader-v3` | `domenicor046/reader-v3` | `aee1d64bced4eb35546348f3d276b9e2a0b99c46` |
| `ink_9um@reader-v4` | `domenicor046/reader-v4` (MIT) | `56c942feb458384fc0c7848934f67f3c6d393aaf` |
| `ink_9um@dense-native-step016000` | `Nieuwlaar/ink9um-dense-native` (MIT; rebuilt locally) | `b894a0493ab2291cc8dc3247020c0d7cb0967a58` |
| `canonical_2um@r152-3ddec-v2-l5-epoch13` | `scrollprize/ink_canonical_2um` | `075855bc69317ef6febf39a0d9d687b27d2b7c29` |
| `hecate@2.4um` | `scrollprize/hecate` | `9cb86e500e944b11a06a7020403cde5dffb5bcb2` |
| `hecate@9.6um` | `scrollprize/hecate` | `9cb86e500e944b11a06a7020403cde5dffb5bcb2` |
| `timesformer@gp-scroll1` | `scrollprize/timesformer_GP_scroll1` (MIT) | `61b81d31ddb93c89a2b3b00c66769d18bd96ccb2` |
| `timesformer@large-scroll1` | `scrollprize/timesformer_large_scroll1_01122024` (MIT) | `7e8b37ce66b2497b4af1ad07ae3d7d8f5c5fa990` |
| `timesformer@scroll5` | `scrollprize/timesformer_scroll5_27112024` (MIT) | `396d39b9a66cbd21c9cbe453c4540d9516707020` |
| `ink_9um@rectina-m4` | `evilaliv3/rectina` (MIT; file `m4/ckpt_020000.pth`) | `d8fce155850badd262764ccb4e73889fc083144c` |
| `ink_9um@rectina-m6` | `evilaliv3/rectina` (MIT; file `m6/ckpt_020000.pth`) | `237afe255f8bc31ba10c8e8b2f751cba47ba4b70` |
| `studio@softloss-20261023` | GitHub release `priyankaranke/vesuvius-studio-multiscroll-cpt` `studio-softloss-20261023` (CC BY-NC 4.0) | `235e3be8a06749344862c89a1e52c81d90b15e0e` |
| `studio@softloss-20261023-s32` | GitHub release `priyankaranke/vesuvius-studio-multiscroll-cpt` `studio-softloss-20261023` (CC BY-NC 4.0) | `235e3be8a06749344862c89a1e52c81d90b15e0e` |
| `ink_9um@argus-v2` | `ruiconte/argus-v2` (MIT) | `a769fe54952af780448339deb59787eeeda77646` |
| `ink_9um@argus-v3` | `ruiconte/argus-v3` (MIT) | `dc8eaad65adda3722a8c57d93fb5cb98811e845b` |
| `ink_9um@trace-v3b-step5000` | `Jashann/vesuvius-scrolling` (CC BY-NC-SA 4.0; GitHub release asset) | `4f4997adcccaa9124ab5af02605233f7e3388c69` |
| `v8in@ink-8um-v8in` | `YoussefMoNader/ink-8um-v8in` (MIT) | `d89166b41a3f5fad7749b3d7c0fdd1bd3695d844` |
| `v8in@pherc0306b-ahn-s0` | `Prodigle/pherc0306b-ink-ahn` (CC BY-NC 4.0) | `e57c4d541c239e06450a98c1cf2015d3de8d887e` |
| `v8in@pherc0306b-ahn-s1` | `Prodigle/pherc0306b-ink-ahn` (CC BY-NC 4.0) | `e57c4d541c239e06450a98c1cf2015d3de8d887e` |
| `v8in@pherc0306b-ahn-s2` | `Prodigle/pherc0306b-ink-ahn` (CC BY-NC 4.0) | `e57c4d541c239e06450a98c1cf2015d3de8d887e` |
| `ink_9um@jeff-0846a-sub8` | `pscamillo/jeff-0846a-submission-8` (jeff's fine-tune, MIT; base Reader V3, MIT) | `7fe23e6968ef28292b7bfd9e25837872e299c451` |
| `studio@jeff-0846a-sub8` | `pscamillo/jeff-0846a-submission-8` (jeff's fine-tune, MIT; base weights CC BY-NC 4.0) | `7fe23e6968ef28292b7bfd9e25837872e299c451` |
| `studio@jeff-0846a-sub8-s32` | `pscamillo/jeff-0846a-submission-8` (jeff's fine-tune, MIT; base weights CC BY-NC 4.0) | `7fe23e6968ef28292b7bfd9e25837872e299c451` |
| `v8in@jeff-0846a-sub8` | `pscamillo/jeff-0846a-submission-8` (jeff's fine-tune, MIT; base weights CC BY-NC 4.0) | `7fe23e6968ef28292b7bfd9e25837872e299c451` |

## vc_render_tifxyz / volume-cartographer

`vc_render_tifxyz` is an external binary from the VC3D / volume-cartographer
project. It is not vendored here and is not redistributed by this package.
Obtain it from its upstream release, comply with its license, and point
`ink-sdk` at it with `--renderer`, `INK_SDK_RENDERER`, or `VC3D_APPRUN`.

## Python dependencies

The runtime dependencies (`numpy`, `pydantic`, `typer`, `zarr`, `tifffile`,
and optionally `scipy`, `torch`, `huggingface_hub`, `safetensors`, `timesformer-pytorch`
and its dependencies) keep their own licenses.
