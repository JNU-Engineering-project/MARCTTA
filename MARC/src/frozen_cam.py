"""Select KEEP/SWAP actions with the frozen A/B consequence evaluator."""

import numpy as np
import torch
import torch.nn.functional as F

import stage76_p3_rim_anatomy_proxy as p3
import stage90d_consequence_aware_memory_swap_v1 as cam
from stage90_structure_memory_common import reconstruct_structure_probability
from stage90_structure_wise_memory_pro_v1 import source_anchor


class FrozenCAMAdapter(cam.CAMSwapAdapter):
    def _decode_choice(self, x, shape, choice):
        if choice["images"] is None:
            return p3.to_prob(self.model_anchor(x))
        batch = torch.cat((x, choice["images"]), dim=0)
        feature = self.model.get_feature(batch, loc="med")
        feature[0:1] = choice["mixed"].reshape(1, *shape)
        return self.model.get_output(feature, loc="med")[0:1].softmax(1)

    def _memory_choices(self, flat, disc_query, cup_query):
        """Snapshot all candidate features and images from pre-update memory."""
        if not self.pool.name_list:
            choice = {"images": None, "mean_similarity": 0.0}
            return choice, choice, []

        pool = self.pool
        global_similarity = F.cosine_similarity(flat, pool.feature_bank, dim=1)
        disc_similarity = F.cosine_similarity(disc_query, pool.z_disc_bank, dim=1)
        cup_similarity = F.cosine_similarity(cup_query, pool.z_cup_bank, dim=1)
        canonical, shortlist = cam.canonical_global_pool(global_similarity, 10, 5)
        base = self._choice(flat, pool, canonical, global_similarity)

        disc = cam.global_conditioned_rerank(flat, pool.feature_bank, disc_query,
                                             pool.z_disc_bank, 10, 5)
        mixed, _, _, checked = cam.decoupled_sff_mix(
            flat, pool.feature_bank, disc["selected"], disc["selected_organ"], cam.V2)
        if not torch.allclose(checked, disc["selected_global"], atol=1e-6, rtol=1e-6):
            raise RuntimeError("STAGE90C_GLOBAL_SFF_MISMATCH")
        disc_choice = {"mixed": mixed.clone(), "images": pool.image_bank[disc["selected"]].clone()}

        actions = []
        if canonical.numel() == 5:
            for action in cam.enumerate_single_swaps(canonical, shortlist):
                selected = torch.tensor(action["selected"], device=flat.device, dtype=torch.long)
                actions.append({
                    "definition": action,
                    "choice": self._choice(flat, pool, selected, global_similarity),
                    "static": cam.static_swap_features(pool, action, global_similarity,
                                                       disc_similarity, cup_similarity, canonical),
                })
        return base, disc_choice, actions

    def _update_memory(self, x, case_id, flat, spatial, source_probability):
        before = self.ccd_pass, self.anatomy_pass, self.pool_accept
        pool_size = len(self.pool.name_list)
        threshold = pool_size / self.topk if pool_size < self.topk else self.threshold
        if self.get_fine_ccd(x, self.model_anchor.eval(), self.entropy_list, threshold=threshold):
            self.ccd_pass += 1
            anchor_prediction = self.model_anchor.eval()(x).argmax(1)
            if self.get_fine_anatomy(anchor_prediction):
                self.anatomy_pass += 1
                self.pool.update_structure_feature_pool(flat, spatial, source_probability)
                self.pool.update_image_pool(x)
                self.pool.update_mask_pool(self.model(x).softmax(1))
                self.pool.update_name_pool(case_id)
                self.pool_accept += 1
        self.strict_last["ccd_admitted"] = self.ccd_pass - before[0]
        self.strict_last["source_anatomy_admitted"] = self.anatomy_pass - before[1]
        self.strict_last["memory_admitted_counter"] = self.pool_accept - before[2]
        self.pool.abort_pending()
        self.pool.assert_synchronized()

    @torch.no_grad()
    def step_selected_gt_free(self, x, case_id, source_probability, shape_stats,
                              occurrence_id, memory_bundle, threshold, fold):
        self.case_index += 1
        self.pool.begin_case()
        spatial = self.model.get_feature(x, loc="med")
        flat = self._flatten(spatial)
        _, disc_query, cup_query, _ = cam.soft_organ_embeddings(spatial, source_probability)
        base, disc, actions = self._memory_choices(flat, disc_query, cup_query)
        self._update_memory(x, case_id, flat, spatial, source_probability)

        shape = tuple(spatial.shape[1:])
        base_branch = self._decode_choice(x, shape, base)
        # The reference stream decodes the disc context here. Preserve its
        # network forward so later SWAP decodes see the same model/RNG state.
        self._decode_choice(x, shape, disc)
        base_candidate = reconstruct_structure_probability(base_branch, base_branch)
        base_final, base_anatomy, base_weight = source_anchor(source_probability, base_candidate, shape_stats)
        base_np = cam.as_numpy(base_final)
        base_candidate_np = cam.as_numpy(base_candidate)
        source_np = cam.as_numpy(source_probability)

        best = None
        for action in actions:
            choice = action["choice"]
            branch = self._decode_choice(x, shape, choice)
            candidate = reconstruct_structure_probability(branch, branch)
            final, anatomy, weight = source_anchor(source_probability, candidate, shape_stats)
            probability = cam.as_numpy(final)
            consequence = cam.consequence_features(
                base_np, probability, source_np, base_candidate_np, cam.as_numpy(candidate),
                base_anatomy, anatomy, base_weight, weight, base["mean_similarity"], choice["mean_similarity"])
            features = {**action["static"], **consequence}
            vector = np.asarray([[float(features[name]) for name in memory_bundle["columns"]]], np.float64)
            score = float(memory_bundle["models"][fold].predict(vector)[0])
            definition = action["definition"]
            action_id = f"{occurrence_id}:g{definition['outgoing_rank']}-to-g{definition['incoming_rank']}"
            action.update(consequence=consequence, memory_score=score, probability=probability)
            if best is None or (score, action_id) > best[:2]:
                best = (score, action_id, action)

        commit = best is not None and best[0] > threshold
        return {
            "base_probability": base_np,
            "actions": actions,
            "selected": best[2] if commit else None,
            "selected_id": best[1] if commit else "KEEP",
            "selected_score": best[0] if best is not None else 0.0,
        }
