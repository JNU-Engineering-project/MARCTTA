# Package contents

MARC-TTA Seed 1 package: A/B-only Memory Pro enabled with original native Source Anchor fusion; independent LVC / Source Anchor Pro disabled. Includes the completed C/D-only 1600-step run, score, predictions and inference receipt.

Included: Seed 1 Source V2 checkpoint, A/B-only Memory Pro five-fold HGB and training receipt, source-train/fold/target-stream manifests, runtime code snapshot, dependency source hashes, run configuration/log, prediction archive, inference receipt, per-case scores and aggregate metrics.

Excluded: raw C/D images and GT, all G-domain inputs and inference, LVC HGB, other seeds, and independent baseline/ablation runners. Shared historical source files remain only where imported by the selected frozen runtime path; their presence does not enable the disabled LVC decision path.

The C/D order preserves the C/D subsequence of the legacy CDG stream, whose ordering used source-model quality for difficulty balancing. This result is therefore not a label-blind-order evaluation. No C/D label was used by online inference; the scorer ran after the validated inference receipt was written.
