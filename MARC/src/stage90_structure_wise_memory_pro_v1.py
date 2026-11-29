"""Memory state and source-anchor fusion for frozen CAM inference."""
from __future__ import annotations

import math

import numpy as np
import torch

import stage76_p3_rim_anatomy_proxy as p3
from stage90_structure_memory_common import (
    CUP_FALLBACK_SUM, sff_mix_from_selection, soft_organ_embeddings,
)


class StructureWiseMemoryPool(p3.ExactDedupQDRPool):
    """Exact QDR pool with synchronized global/disc/cup retrieval keys."""

    def __init__(self, device):
        super().__init__(device)
        self.z_global_bank = torch.empty((0, 0), device=device)
        self.z_disc_bank = torch.empty((0, 0), device=device)
        self.z_cup_bank = torch.empty((0, 0), device=device)
        self.pending_z_global = None
        self.pending_z_disc = None
        self.pending_z_cup = None
        self.last_cup_fallback = False

    def abort_pending(self):
        super().abort_pending()
        self.pending_z_global = self.pending_z_disc = self.pending_z_cup = None

    def update_structure_feature_pool(self, flat_feature, spatial_feature, source_probability):
        super().update_feature_pool(flat_feature)
        zg, zd, zc, fallback = soft_organ_embeddings(
            spatial_feature, source_probability, CUP_FALLBACK_SUM)
        self.pending_z_global = zg.detach().clone()
        self.pending_z_disc = zd.detach().clone()
        self.pending_z_cup = zc.detach().clone()
        self.last_cup_fallback = fallback

    def _append_bank(self, bank, value):
        return value.clone() if bank.numel() == 0 else torch.cat((bank, value), dim=0)

    def _append(self, quality):
        values = (self.pending_z_global, self.pending_z_disc, self.pending_z_cup)
        if any(value is None for value in values):
            raise RuntimeError("missing Stage90 retrieval embedding")
        super()._append(quality)
        self.z_global_bank = self._append_bank(self.z_global_bank, values[0])
        self.z_disc_bank = self._append_bank(self.z_disc_bank, values[1])
        self.z_cup_bank = self._append_bank(self.z_cup_bank, values[2])

    def _replace(self, victim, quality):
        values = (self.pending_z_global, self.pending_z_disc, self.pending_z_cup)
        if any(value is None for value in values):
            raise RuntimeError("missing Stage90 retrieval embedding")
        super()._replace(victim, quality)
        self.z_global_bank[victim] = values[0][0]
        self.z_disc_bank[victim] = values[1][0]
        self.z_cup_bank[victim] = values[2][0]

    def assert_synchronized(self):
        size = len(self.name_list)
        banks = (self.feature_bank, self.image_bank, self.mask_bank,
                 self.z_global_bank, self.z_disc_bank, self.z_cup_bank)
        if any(int(bank.shape[0]) != size for bank in banks):
            raise RuntimeError("Stage90 memory banks out of sync")


class StructureWiseAdapter(p3.StrictAdapter):
    """Stream state for structure-aware memory retrieval."""

    def __init__(self, model, anchor, shape_stats_path, sampling_seed=202):
        super().__init__(p3.configure_model(model), anchor, shape_stats_path,
                         "legacy_stage9", "quality_diversity_recency", sampling_seed,
                         1.0, .2, .1, 400.0, 0.0)
        self.pool = StructureWiseMemoryPool(next(model.parameters()).device)

    @staticmethod
    def _flatten(feature):
        b, c, h, w = feature.shape
        return feature.reshape(b, c, 1, h, 1, w).permute(0, 2, 4, 1, 3, 5).reshape(b, -1)


def source_anchor(source, candidate, shape_stats):
    anatomy = float(p3.anatomy_features(candidate, shape_stats).get("anatomy_score", 0.0))
    weight = 1.0 / (1.0 + math.exp(-4.0 * float(np.clip(anatomy, -30, 30))))
    return weight * candidate + (1.0 - weight) * source, anatomy, weight
