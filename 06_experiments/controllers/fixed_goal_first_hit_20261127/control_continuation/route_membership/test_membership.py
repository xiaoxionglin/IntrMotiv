"""Check continuation behavior at the discrete boundary and the neighbor-distance boundary."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("membership_toy", HERE / "toy.py")
toy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(toy)


class MembershipTests(unittest.TestCase):
    def test_group_disagreement_preserves_original_continuation(self):
        data = toy.bank()
        states, features = data[1], data[0][:, 0]
        # The changed trace at the fork also occurs in the bank, exclusively on
        # opposite-mapping tapes. Winner 3 and the already planned turn still hold.
        alternative = toy.FORK + 1
        states[(states == toy.FORK) & (features == 1)] = alternative
        actor = toy.MembershipRoutes(*data, toy.GOALS)
        actor.begin()
        self.assertEqual(actor.choose([0], toy.START, 2, 0, 2, 2), 2)
        self.assertEqual(actor.choose([1], alternative, 3, 0, 1, 2), 0)
        self.assertEqual(actor.stats(), dict(continuation_checks=1, comparable=0, discrete_unmatched=1,
                                           outside_radius=0, changed_action=0))
        actor.begin()
        self.assertEqual(sum(actor.stats().values()), 0)

    def test_state_only_backoff_and_inclusive_boundary_ties(self):
        data = toy.bank()
        actor = toy.MembershipRoutes(*data, toy.GOALS)
        actor.choose([0], toy.START, 2, 0, 2, 2)
        actor.previous = (999, 2)  # No bank group for the previous state/action.
        self.assertEqual(actor.continuation_status([1], toy.FORK), "outside")
        self.assertEqual(actor.continuation_status([1], 999), "discrete_unmatched")
        # All 64 rows tie at radius 0.5. Pick one outside the 32 returned indices.
        rows, tree = actor.indices[(toy.FORK,)]
        _, top = tree.query([.5], k=32)
        omitted = next(i for i in range(len(rows)) if i not in top)
        actor.cursor = int(rows[omitted])
        self.assertEqual(actor.continuation_status([.5], toy.FORK), "inside")

    def test_small_group_and_original_winner_check(self):
        data = tuple(x[:8] for x in toy.bank())
        actor = toy.MembershipRoutes(*data, toy.GOALS)
        actor.choose([0], toy.START, 2, 0, 2, 2)
        self.assertEqual(actor.continuation_status([100], toy.FORK), "inside")
        actor.choose([100], toy.FORK, 1, 0, 1, 2)
        self.assertEqual(actor.continuation_checks, 0)
        self.assertEqual(actor.retrievals, 2)

    def test_native_blind_and_goal_aware_toy(self):
        result = toy.run()["results"]
        self.assertEqual(result["informative_drift"]["membership"]["arrivals"], 4)
        self.assertEqual(result["transient_nuisance"]["membership"]["arrivals"], 0)
        for arms in result.values():
            for name in ("blind", "membership_blind"):
                for path in arms[name]["first_goal_by_start_and_command"]:
                    self.assertEqual(path[0], path[1])


if __name__ == "__main__":
    unittest.main()
