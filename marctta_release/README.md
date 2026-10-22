# MARC-TTA + Source V2: Fundus-doFE reproduction

This directory packages the Stage151A Source V2 + Pro-2 experiment. The recorded result is **84.23959591% Macro Dice** (84.24% rounded): mean of Ring/Cup Dice, three source seeds, each evaluated on two independently reset 800-case continuous streams (C→D and D→C). It includes the exact three selected source checkpoints, the corresponding frozen five-fold memory and anchor models, stream manifests, dataset file checksums, and case-level reference metrics. Dataset images and masks are not included.

**Evaluation protocol:** the source checkpoints were selected using A+B source validation only. However, the frozen memory and anchor predictors were originally trained and calibrated using C/D target labels with case-grouped five-fold cross-fitting. During the recorded online evaluation the current case's ground truth was not used for action selection, memory updates, target backpropagation or checkpoint selection; metrics were computed after the full stream was predicted. Thus this is a fixed-dataset, cross-fitted evaluation, not evidence that those predictors were trained without target labels or generalize to an arbitrary unseen dataset.

## Status

The original Stage151A result is recorded in `reference/`. On the reference machine, a full six-flow replay in the local staging copy produced **84.23959591037034%**; all 4,800 case metrics and memory actions matched the reference exactly. After those full-flow processes started, unused copied modules were removed and auxiliary paths were made relative. The final committed worktree was separately checked on the first 25 cases, including seven memory replacements, with exact parity. See `reference/reproduction_verification.json` for the scope and environment. Run `scripts/compare_results.py` after all six flows on your machine to verify your result. From-scratch source training and rebuilding the cross-fitted decision models have not yet been validated end-to-end; the supported evaluation path loads the included frozen models.

## Dataset

Obtain the same Fundus-doFE data independently, including the original `Domain1` through `Domain4` folders and the image/mask paths listed in `manifests/`. The upstream SicTTA README describes its Fundus data source: https://github.com/HiLab-git/SicTTA. Dataset access and use are subject to the provider's terms.

`manifests/` contains relative file names in the exact source split and target stream order. `dataset_sha256.csv` contains checksums of the 2,120 individual image/mask files actually referenced by these manifests. `prepare` checks every checksum and creates local manifests with absolute paths in the ignored `.runtime/` directory. It does not copy the dataset. The original images are required to match the recorded experiment.

## Environment

Reference evaluation used Linux, Python 3.9.25, PyTorch 2.1.2+cu121, torchvision 0.16.2+cu121, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.6.1 and joblib 1.5.3. Model and joblib compatibility depends on these versions. A CUDA GPU is required. The original runs used RTX 4080 GPUs with 16 GiB each. Individual 800-case flows took roughly 40–45 minutes in the recorded run; running all six sequentially can therefore take several hours. GPU support and time on other machines need verification.

```bash
conda create -n marctta python=3.9.25 -y
conda activate marctta
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
sha256sum -c checkpoints/SHA256SUMS
sha256sum -c manifests/SHA256SUMS
python scripts/run_flow.py prepare --data-dir /path/to/Fundus-doFE
```

## Run

A short smoke test (not a complete result):

```bash
python scripts/run_flow.py run --seed 2 --flow CD --gpu 0 --limit 25
python scripts/compare_smoke.py --seed 2 --flow CD --limit 25
```

All six independently reset streams on one GPU, followed by case-by-case comparison with the original:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python scripts/run_all.py --gpu 0
```

To run flows separately on available GPUs:

```bash
python scripts/run_flow.py run --seed 1 --flow CD --gpu 0
python scripts/run_flow.py run --seed 1 --flow DC --gpu 0
# Repeat both directions for --seed 2 and --seed 3.
python scripts/compare_results.py
```

Results are written to the ignored `results/` folder. `compare_results.py` checks all 4,800 cases, flow order, memory actions, per-case metrics and the aggregate against the frozen Stage151A reference. It requires mean Dice within 1e-6, case metrics within 1e-5 and identical memory actions. Floating-point differences may arise on another GPU/software stack; investigate any failure before reporting reproduction.

## Contents and provenance

- `scripts/`: data verification, single-flow execution, six-flow runner, comparison.
- `src/`, `legacy/`: method implementation and the historical modules it actually imports. The portable runner preserves the original Stage151A dynamic Source V2 compatibility change. The additional source training scripts are preserved for provenance but not yet independently validated here.
- `checkpoints/seed{1,2,3}/`: source model and corresponding frozen policy bundles. M1/M3 use TOP3_RAW_SOUP_BN; M2 uses FORMAL_BEST.
- `configs/`: source-derived anatomy statistics and original experimental configs.
- `manifests/`: data split, stream order and image/mask checksums.
- `reference/`: untouched original selection/freeze manifests and case-level results; the original manifests retain their historical machine-specific paths and are evidence rather than runnable configuration.
- `third_party/`: required SicTTA upstream code, from repository `HiLab-git/SicTTA` commit `cc0f105e604cf845c81f54272bba65c7ef6919aa`. Check upstream licensing before redistribution.

Original run: commit `5e7582d54a8678bbfc264d28d19fa0d54a1e64c6`; see `reference/report.md`. The bundled code is an evaluation-oriented research release, not a validated clinical tool.

## Source training provenance

The historical final selection used M1 and M3 TOP3_RAW_SOUP_BN at epoch 150 and M2 FORMAL_BEST from the prior 200-epoch training. `reference/source_training_reconstruction.md`, `soup_definition.json`, the recorded selection evidence, and `src/stage149b_source_stability.py` describe these recipes. `scripts/train_source_v2.py --seed 1 --gpu 0` exposes the 150-epoch M1/M3 recipe and produces checkpoints under ignored `training/`. This training wrapper has not been run end-to-end or verified to reproduce the frozen SHA-256 values; it must not be substituted into the 84.2396% evaluation without separate validation. The original formal source training and cross-fitted policy training paths still need a complete portability and parity audit.

The selected source model can be checked on the fixed source-validation split with `python scripts/validate_source.py --seed 2 --gpu 0`. Add `--checkpoint /path/to/file.pt` to assess another checkpoint with the same per-image validation rule.

The original exact Source V2 selection used the source-validation environment with PyTorch 2.0.1+cu118. The evaluation runner used PyTorch 2.1.2+cu121. Re-running the unmodified original source evaluator on the same seed-1 weight reproduced `0.8418753720` in the former and `0.8418671453` in the latter; the portable source validator matches the unmodified evaluator in the latter. Its default absolute Dice tolerance is therefore 1e-5 and can be changed with `--tolerance`. This comparison does not replace the six-flow target evaluation.
