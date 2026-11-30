"""Shared source-model, alignment and memory helpers used by frozen CAM inference."""

from a0_exact_pool_composed_20261010 import ExactDedupQDRPool
from sictta_anatomy_v1_corrected import configure_model
from stage3_transactional import (
    align_to_source,
    anatomy_features,
    make_model,
    source_style_stats,
    to_prob,
)
from strict_runner import StrictAdapter
