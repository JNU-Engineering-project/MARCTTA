#!/usr/bin/env python3
"""Pure FULL400 fold and composition contracts for Stage92A."""
from __future__ import annotations

import numpy as np


def contiguous_full400_folds(c_ids, d_ids, block_size=80):
    c_ids, d_ids = list(c_ids), list(d_ids)
    if len(c_ids) != 400 or len(d_ids) != 400 or len(set(c_ids + d_ids)) != 800:
        raise ValueError("requires unique C400 and D400 canonical ids")
    return {str(case_id): index // int(block_size)
            for ids in (c_ids, d_ids) for index, case_id in enumerate(ids)}


def fold_masks(case_groups, fold_map, test_fold):
    test = np.asarray([fold_map[str(group)] == int(test_fold) for group in case_groups], bool)
    return ~test, test


def lvc_action_names():
    return ("current", "source", "candidate")


def lvc_commit(scores):
    """Frozen Stage89A tie-break: KEEP, then SOURCE, then CANDIDATE."""
    values = [(0.5, "current"), (float(scores["source"]), "source"),
              (float(scores["candidate"]), "candidate")]
    return max(values, key=lambda item: (item[0], {"current": 2, "source": 1, "candidate": 0}[item[1]]))[1]


def compose_in_order(memory_candidate, lvc_apply):
    """The only legal Stage92A order is Memory Pro followed by Source Anchor Pro."""
    return lvc_apply(memory_candidate)


def confirmation_status(gain_pt):
    if gain_pt >= .5: return "STRONG_CONFIRM"
    if gain_pt >= .2: return "CONFIRMED"
    if gain_pt >= 0: return "WEAK"
    return "FAILED_TO_TRANSFER"


def composition_flags(anchor, memory, cumulative):
    best = max(float(anchor), float(memory))
    return {
        "COMPOSITION_VALUE": "YES" if cumulative > anchor and cumulative > memory else "NO",
        "COMPOSITION_STRONG": "YES" if cumulative >= best + .002 else "NO",
        "COMPOSITION_INTERFERENCE": "YES" if cumulative < best else "NO",
    }
