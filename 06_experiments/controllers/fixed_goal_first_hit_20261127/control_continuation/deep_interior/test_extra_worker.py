"""The supplemental bank can add one witness without changing earlier route choices."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent / "anchor_routes", HERE.parent / "branch_exploration"):
    sys.path.insert(0, str(folder))
spec = importlib.util.spec_from_file_location("native_deep", HERE / "worker.py")
native = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = native
spec.loader.exec_module(native)
import extra_worker as worker


def packet(parent, action, goals):
    d = 16
    return dict(actions=np.array([0] * d + [action] * len(goals)),
                key=np.full((d + 1 + len(goals), 16), parent, dtype=np.uint8),
                winner=np.array([16] * (d + 1) + goals))


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        goals = list(range(16))
        self.old = [packet(34, 0, goals)] * 7 + [packet(42, 0, [g for g in goals if g != 10])] * 7
        self.key = native.query_key(self.old[7])

    def test_shortest_missing_witness_with_old_actions_and_blind_tape_fixed(self):
        supplements = ([packet(42, 1, [1, 10])] * 5 + [packet(42, 2, [10, 0])] * 5 +
                       [packet(42, 3, list(range(16)))] * 2)
        enlarged = worker.make_extended_bank(self.old + supplements)
        original = native.make_bank(self.old)
        self.assertEqual(enlarged[self.key].routes[10].actions.tolist(), [2])
        for k, a in original.items():
            np.testing.assert_array_equal(enlarged[k].blind.actions, a.blind.actions)
            np.testing.assert_array_equal(enlarged[k].blind.winners, a.blind.winners)
            for g, route in a.routes.items():
                np.testing.assert_array_equal(enlarged[k].routes[g].actions, route.actions)
                np.testing.assert_array_equal(enlarged[k].routes[g].winners, route.winners)

    def test_no_witness_retains_fallback_and_foreign_key_is_rejected(self):
        supplements = [packet(42, 3, [0, 1])] * 12
        enlarged = worker.make_extended_bank(self.old + supplements)
        self.assertEqual(enlarged[self.key].missing, [10])
        self.assertEqual(enlarged[self.key].blind.actions.tolist(), [0] * 15)
        with self.assertRaisesRegex(ValueError, "approach key"):
            worker.make_extended_bank(self.old + supplements[:-1] + [packet(34, 3, [10])])


if __name__ == "__main__":
    unittest.main()
