"""A0: exact-content duplicate suppression on the frozen QDR pool.

The CCD and anatomy admission rules, QDR utility, SABE/SFF retrieval, and
prediction path are inherited unchanged. Only an admitted write whose
preprocessed image is byte-identical to a resident is suppressed.
"""

from __future__ import annotations

import hashlib

import torch

from strict_core import StrictMemoryPool
from strict_runner import StrictAdapter


def content_digest(image: torch.Tensor) -> str:
    array = image.detach().contiguous().cpu().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


class ExactDedupQDRPool(StrictMemoryPool):
    def __init__(self, device: torch.device):
        super().__init__(
            device=device, policy="quality_diversity_recency", max_length=40,
            quality_weight=1.0, diversity_weight=0.20,
            recency_weight=0.10, age_horizon=400.0,
            replacement_margin=0.0,
        )
        self.content_hashes: list[str] = []
        self.occurrence_counts: list[int] = []
        self.pending_digest: str | None = None
        self.last_exact_duplicate = 0
        self.last_duplicate_of = ""
        self.last_duplicate_count = 0

    def begin_case(self) -> None:
        super().begin_case()
        self.last_exact_duplicate = 0
        self.last_duplicate_of = ""
        self.last_duplicate_count = 0

    def abort_pending(self) -> None:
        super().abort_pending()
        self.pending_digest = None

    def _append(self, quality: float) -> None:
        if self.pending_digest is None:
            raise RuntimeError("missing content digest on append")
        digest = self.pending_digest
        super()._append(quality)
        self.content_hashes.append(digest)
        self.occurrence_counts.append(1)

    def _replace(self, victim: int, quality: float) -> None:
        if self.pending_digest is None:
            raise RuntimeError("missing content digest on replacement")
        digest = self.pending_digest
        super()._replace(victim, quality)
        self.content_hashes[victim] = digest
        self.occurrence_counts[victim] = 1

    def _commit_pending(self) -> None:
        if any(value is None for value in (
            self.pending_feature, self.pending_image, self.pending_mask,
            self.pending_name, self.pending_quality,
        )):
            raise RuntimeError("incomplete A0 memory transaction")
        if len(self.content_hashes) != len(self.name_list) or len(self.occurrence_counts) != len(self.name_list):
            raise RuntimeError("A0 hash bank is out of sync")
        self.pending_digest = content_digest(self.pending_image)
        try:
            duplicate_index = self.content_hashes.index(self.pending_digest)
        except ValueError:
            super()._commit_pending()
            return
        # This is an admitted write attempt. Preserve the resident and its
        # age/utility; log occurrence count without occupying another slot.
        self.last_policy_evaluated = 1
        self.last_candidate_quality = float(min(1.0, max(0.0, self.pending_quality)))
        self.last_candidate_novelty = self._novelty(self.pending_feature)
        self.last_exact_duplicate = 1
        self.last_duplicate_of = self.name_list[duplicate_index]
        self.occurrence_counts[duplicate_index] += 1
        self.last_duplicate_count = self.occurrence_counts[duplicate_index]
        self.abort_pending()

    def diagnostics(self) -> dict:
        if len(self.content_hashes) != len(self.name_list) or len(set(self.content_hashes)) != len(self.content_hashes):
            raise RuntimeError("A0 pool contains repeated content or invalid hash bank")
        values = super().diagnostics()
        values.update(
            exact_duplicate_suppressed=int(self.last_exact_duplicate),
            duplicate_of=self.last_duplicate_of,
            duplicate_occurrence_count=int(self.last_duplicate_count),
            pool_unique_content_count=len(self.content_hashes),
        )
        return values


class A0Adapter(StrictAdapter):
    def __init__(self, model, model_anchor, shape_stats_path: str, sampling_seed: int):
        super().__init__(
            model, model_anchor, shape_stats_path,
            "low_discrepancy200", "quality_diversity_recency", sampling_seed,
            1.0, 0.20, 0.10, 400.0, 0.0,
        )
        self.pool = ExactDedupQDRPool(next(model.parameters()).device)

    def diagnostics(self) -> dict:
        values = super().diagnostics()
        values["mechanism"] = "a0_exact_content_dedup"
        return values
