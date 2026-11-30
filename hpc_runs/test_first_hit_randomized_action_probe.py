import unittest

import numpy as np

from hpc_runs.first_hit_control.randomized_action_probe import model_tables, score, state_codes


class RandomizedActionTest(unittest.TestCase):
    def test_codes_skip_silence_and_repeated_argmax(self):
        trace = np.zeros((3, 3, 4))
        trace[0, 1, :2] = 1
        trace[0, 2, 3] = 2
        trace[1, 0, 2] = 1
        core = np.column_stack((trace.reshape(3, -1), [99, 99, 99]))
        current, detail = state_codes(core, 3, 4)
        np.testing.assert_array_equal(current, [1, 3, 3])
        np.testing.assert_array_equal(detail, [6, 12, 15])

    def test_heldout_change_from_correct_swapped_and_blind_actions(self):
        # A decision at the silent start leads straight to the chosen winner.
        actions = np.tile([0, 1], 20)
        s = np.full(len(actions), 2)
        detailed = s * 3 + 2
        successor = actions * 3 + 2
        model = model_tables(s, detailed, actions, actions, successor, np.ones_like(s, bool),
                             2, 2, history=True, sham=False)
        episodes = np.repeat(np.arange(4), 10)
        def measure():
            return score(model, "planned_action", s, detailed, actions, actions, episodes, 2, 2)
        self.assertEqual(measure()["difference"], 1)
        self.assertEqual(measure()["per_goal_denominators"], [40, 40])
        model["planned_action"] = 1 - model["planned_action"]
        self.assertEqual(measure()["difference"], -1)
        model["planned_action"][:] = 0
        self.assertEqual(measure()["difference"], 0)

    def test_distant_goal_requires_composition_and_terminal_stops_it(self):
        # Action 0 from a silent source loops. Action 1 leads to a junction from which g=1 is accessible.
        current = np.array([2, 2, 0, 0])
        following = np.array([2, 0, 0, 1])
        action = np.array([0, 1, 0, 1])
        terminal = np.array([False, False, False, True])
        def fit():
            return model_tables(current, current*3+2, action, following, following*3+2,
                                terminal, 2, 2, history=True, sham=False)
        model = fit()
        self.assertEqual(model["one_step_action"][8, 1], 0)
        self.assertEqual(model["planned_action"][8, 1], 1)
        terminal[1] = True
        self.assertEqual(fit()["planned_action"][8, 1], 0)

    def test_unsupported_action_and_state(self):
        current = np.array([2, 2])
        detail = np.array([6, 7])
        action = np.array([0, 1])
        following = action
        model = model_tables(current, detail, action, following, action*3+2,
                             np.ones(2, bool), 2, 2, history=True, sham=False)
        self.assertEqual(model["stratum"][6], 9+2)
        self.assertEqual(model["stratum"][0], 9+3)
        with self.assertRaisesRegex(ValueError, "Missing randomized action"):
            model_tables(current, detail, action*0, following, action*3+2,
                         np.ones(2, bool), 2, 2, history=True, sham=False)


if __name__ == "__main__":
    unittest.main()
