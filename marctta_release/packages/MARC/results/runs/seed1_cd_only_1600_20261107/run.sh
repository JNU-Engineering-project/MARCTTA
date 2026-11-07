#!/bin/bash
set -euo pipefail
cd '/home/zhaoruijin/research/ARC-SCITTA-marctta-ab-only-cd-clean/marctta_release/packages/MARC-TTA-MemoryPro-AB-Seed1'
export MARC_DATA_ROOT='/home/zhaoruijin/MOURUI/sictta_reproduction_20260827/data/extracted/Fundus-doFE'
export MARC_RUN_OUTPUT='/home/zhaoruijin/research/ARC-SCITTA-marctta-ab-only-cd-clean/marctta_release/packages/MARC-TTA-MemoryPro-AB-Seed1/results/runs/seed1_cd_only_1600_20261107/predictions'
export MARC_SCORE_OUTPUT='/home/zhaoruijin/research/ARC-SCITTA-marctta-ab-only-cd-clean/marctta_release/packages/MARC-TTA-MemoryPro-AB-Seed1/results/runs/seed1_cd_only_1600_20261107/scores'
export MARCTTA_RUNTIME='/home/zhaoruijin/research/ARC-SCITTA-marctta-ab-only-cd-clean/marctta_release/packages/MARC-TTA-MemoryPro-AB-Seed1/results/runs/seed1_cd_only_1600_20261107/runtime'
export PYTHONPATH='/home/zhaoruijin/research/ARC-SCITTA-marctta-ab-only-cd-clean/marctta_release/packages/MARC-TTA-MemoryPro-AB-Seed1/src:/home/zhaoruijin/research/ARC-SCITTA-marctta-ab-only-cd-clean/marctta_release/packages/MARC-TTA-MemoryPro-AB-Seed1/src/runtime_support:/home/zhaoruijin/research/ARC-SCITTA-marctta-ab-only-cd-clean/marctta_release/packages/MARC-TTA-MemoryPro-AB-Seed1/third_party:/home/zhaoruijin/research/ARC-SCITTA-marctta-ab-only-cd-clean/marctta_release/packages/MARC-TTA-MemoryPro-AB-Seed1/scripts:/home/zhaoruijin/research/ARC-SCITTA-marctta-ab-only-cd-clean/marctta_release/packages/MARC-TTA-MemoryPro-AB-Seed1/scripts/ab_only'
exec > >(tee -a '/home/zhaoruijin/research/ARC-SCITTA-marctta-ab-only-cd-clean/marctta_release/packages/MARC-TTA-MemoryPro-AB-Seed1/results/run_logs/seed1_cd_only_1600_20261107.log') 2>&1
echo "STARTED_AT=$(date -Is)"
echo "TMUX_SESSION=marctta_memory_seed1_cd1600_20261107"
echo "CONFIG=/home/zhaoruijin/research/ARC-SCITTA-marctta-ab-only-cd-clean/marctta_release/packages/MARC-TTA-MemoryPro-AB-Seed1/results/runs/seed1_cd_only_1600_20261107/run_config.json"
/home/zhaoruijin/miniconda3/envs/cotta/bin/python scripts/run_memory_only_cd.py --data-root '/home/zhaoruijin/MOURUI/sictta_reproduction_20260827/data/extracted/Fundus-doFE' --gpu 0 --run
/home/zhaoruijin/miniconda3/envs/cotta/bin/python scripts/score_memory_only_cd.py
echo "COMPLETED_AT=$(date -Is)"
