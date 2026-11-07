# Package audit: MARC-TTA Seed 1 C/D package

## Scope

Prepared a reviewable package for the completed Seed 1 configuration. The full C/D-only 1600-step inference and post-run scoring are complete. No result was uploaded or pushed. The square-weight and quadratic Source Anchor variants are not part of this package.

## Frozen configuration

- A/B-GT-only Memory Pro, 108 runtime features, five-fold HGB, KEEP/SWAP.
- Original native Source Anchor fusion retained inside the MARC path: `sigmoid(4 × anatomy_score)`.
- Independent LVC / Source Anchor Pro: disabled.
- Source model: Source V2 Seed 1.
- Target stream: C/D only, 1600 steps, 800 unique cases, two visits per case; G excluded.
- Memory capacity 40, TopK 5, CCD seed 202, batch size 1.

## Training provenance

`memory_training_audit.json` records 208 A/B physical training images, 12,835 rows, five grouped folds with zero physical-image overlap, A/B-only label source, and no target-domain access. Memory Pro bundle SHA-256: `61720aa483280b6d0a652f8ac93003177230533c7ba0179e95ba74fc1496dbe7`.

## Completed run

Run: `results/runs/seed1_cd_only_1600_20261107/`  
Manifest SHA-256: `4f52a962b313c459cd0d26e254ca43f3f2255bd2a71691b4c8e516d145678afe`  
Inference receipt SHA-256: `87aa2de7ddaa24e051c46cc7c7bb7c88ca1719b9350defb297c2a46acd677705`  
Prediction SHA-256: `4045b9336b60367d5227bc7ad69de212fe5ab2b88f3e2537c46d148616890af9`

| Range | OD Dice | OC Dice | Macro Dice | Macro IoU | ASSD |
|---|---:|---:|---:|---:|---:|
| C | 0.832193 | 0.835341 | 0.833767 | 0.725125 | 4.569616 |
| D | 0.830038 | 0.829137 | 0.829588 | 0.718905 | 4.319973 |
| C/D equal-domain | 0.831115 | 0.832239 | 0.831677 | 0.722015 | 4.444795 |
| First visit | 0.828656 | 0.826951 | 0.827804 | 0.716584 | 4.486448 |
| Second visit | 0.833575 | 0.837527 | 0.835551 | 0.727446 | 4.403142 |

The stream order preserves the C/D relative order from the legacy CDG difficulty-balanced manifest, which used source-model quality. It is not described as target-label-blind. G was excluded from both manifest and inference. Target GT was only read by the separate scorer after the inference receipt and prediction hashes were validated.

## Package checks and remaining review

- Package contains no raw C/D image/GT payload or G-domain inference assets.
- Memory Pro HGB is included; LVC HGB is absent and disabled in the run config.
- Prediction, event log, inference receipt, score JSON/CSV and execution log are included.
- SHA256SUMS is regenerated for the final package contents.
- Before public upload, review redistribution permissions for the model checkpoint and bundled third-party/shared code, plus dataset/license attribution.
