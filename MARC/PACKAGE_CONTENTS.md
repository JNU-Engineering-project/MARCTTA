# Package contents

MARC-TTA Seed 1 package: A/B-only Memory Pro enabled with original native Source Anchor fusion; independent LVC / Source Anchor Pro disabled. Includes the completed C/D-only 1600-step run, score, predictions and inference receipt.

Included: Seed 1 Source V2 checkpoint, A/B-only Memory Pro five-fold HGB and training receipt, source-train/fold/target-stream manifests, runtime code snapshot, dependency source hashes, run configuration/log, prediction archive, inference receipt, per-case scores and aggregate metrics.

The CAM evaluator is distributed as a frozen model. Its A/B training receipt, fold manifest and out-of-fold predictions identify the model used for this Seed 1 run. The original per-action training rows are identified by hash in the receipt. During C/D inference the runner loads the frozen evaluator, scores KEEP/SWAP decisions and updates the online memory. The independent scorer opens C/D masks after verifying the completed predictions.

Excluded: raw C/D images and GT, G-domain inputs and inference, historical target-supervised fitting scripts, LVC HGB, other seeds, and independent baseline/ablation runners.

The C/D order preserves the C/D subsequence of the legacy CDG stream, whose ordering used source-model quality for difficulty balancing. This result is therefore not a label-blind-order evaluation. No C/D label was used by online inference; the scorer ran after the validated inference receipt was written.
