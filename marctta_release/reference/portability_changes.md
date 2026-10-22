# Portability changes

The evaluation runner is a direct reconstruction of Stage151A's `run()` using the selected source checkpoint and the matching Stage92A frozen model bundles. The input order, source-style alignment, random seeds set by Stage101B, independent adapter state, five-fold map, threshold and tie-breaking, online memory selection, source-anchor step, and deferred target scoring follow the original runner.

Changes made for this package:

1. Stage88's path to Stage76-P3 points to the bundled `src` directory. Stage76-P3 points its reproduction/stream paths to generated `.runtime` manifests and its historical imports to `legacy/`.
2. Stage101B loads each seed's memory model, anchor model, schedule and threshold results from `checkpoints/seedN/`; its anatomy statistics are in `configs/`.
3. `scripts/run_flow.py` applies the same Stage151A source-text replacement that bypasses the old-source per-occurrence action assertion for the `UNSCHEDULED_DEV128` sentinel. Frozen action scoring and thresholds remain unchanged. It verifies source and policy checksums and writes predictions/metrics after the entire selected flow has run.
4. Fixed CSV manifests use paths relative to the externally supplied Fundus-doFE directory. `prepare` validates the image and mask hashes and creates absolute-path runtime copies.
5. Historical source training points at `.runtime/repro`, and the training wrapper limits the Stage149B source-V2 run to the audited 150-epoch gate. `Subset` is imported for the historical sanity branch. Full retraining and cross-fitted policy rebuild are not yet parity verified.
6. Other absolute paths used only by historical auxiliary experiments were redirected to release-relative locations; these auxiliary experiments are not part of the supported reproduction entry point.

Original, unmodified selection and freeze manifests are retained separately in `reference/`; their source paths are historical evidence and are not used to locate bundled files.
