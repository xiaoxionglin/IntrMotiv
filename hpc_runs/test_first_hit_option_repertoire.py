"""Check the exact maxima against enumeration on two histories with the same DG."""
from itertools import product

import numpy as np
import pytest

from hpc_runs.first_hit_control.option_dispatch import Library
from hpc_runs.first_hit_control.option_repertoire import best_assignment
from hpc_runs.first_hit_control.source_conditioned_option import held_out_scores


@pytest.mark.parametrize("groups", [(0, 0), (0, 1)])
@pytest.mark.parametrize("preserve", [True, False])
def test_ceiling_matches_brute_force(groups, preserve):
    # In history one, the option commanded to reach 2 crosses 1 first.
    # In history two it goes directly to 2 while the option for 1 goes nowhere.
    t = np.array([[[0, 5, 5], [0, 2, 1], [0, 1, 2]],
                  [[0, 5, 5], [0, 5, 5], [0, 5, 1]]])
    outcome = np.where(t == 0, "initial", np.where(t <= 4, "hit", "absent_before_command_stop"))
    lib = Library([(0, 0), (0, 1)], t, outcome, np.full(t.shape, None, object), 4)
    result = best_assignment(lib, groups, preserve)
    keys = list(product(sorted(set(groups)), (1, 2)))
    candidates = []
    for values in product(range(3), repeat=len(keys)):
        table = dict(zip(keys, values))
        hits = 0
        paired_sum = 0
        lost = False
        for i, group in enumerate(groups):
            for g, c in ((1, 2), (2, 1)):
                own, other = table[group, g], table[group, c]
                hits += int(t[i, own, g] <= 4)
                lost |= bool(t[i, g, g] <= 4 and t[i, own, g] > 4)
                paired_sum += int(t[i, own, g] < t[i, own, c])
                paired_sum -= int(t[i, other, g] < t[i, other, c])
        if not (preserve and lost):
            candidates.append((paired_sum / 4, hits))
    assert (result["FIRST_lower"], result["confirmed"]) == max(candidates)


def test_held_out_history_cannot_change_its_selector_and_unseen_source_uses_direct():
    t = np.array([[[0, 5, 5], [0, 1, 5], [0, 5, 1]],
                  [[0, 5, 5], [0, 5, 1], [0, 1, 5]],
                  [[2, 0, 1], [5, 0, 5], [5, 0, 1]]])

    def assignments(times):
        outcomes = np.where(times == 0, "initial", np.where(times <= 4, "hit", "absent_before_command_stop"))
        library = Library([(0, 0), (0, 1), (1, 0)], times, outcomes, np.full(times.shape, None, object), 4)
        return held_out_scores(library, [11, 22, 11])["folds"][0]

    first = assignments(t)
    alternate = t.copy()
    alternate[0] = alternate[0, [0, 2, 1]]
    assert first == assignments(alternate)
    assert first["held_out_fold"] == 11
    assert first["source_conditioned_options"][0] == [0, 2, 1]
    assert first["source_conditioned_options"][1] == [0, 1, 2]
    assert first["training_starts_per_test_source"] == {0: 1, 1: 0}
