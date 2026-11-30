import unittest

import numpy as np

from score import first_times, score_order, summarize_actions


class TestOneActionDuration(unittest.TestCase):
    def test_terminal_winner_counts_without_reset_or_false_silence_hit(self):
        # Two short episodes. Goal 2 after reset cannot count for the first one.
        actual = first_times(np.array([0, 1, 2]), np.array([3, 1, 2]),
                             np.array([False, True, True]), np.ones(3, dtype=bool),
                             np.array([0, 0, 1]), goals=3, horizon=4)
        np.testing.assert_array_equal(actual, [[5, 2, 5], [5, 1, 5], [5, 5, 1]])

    def test_unfinished_recording_and_unknown_successor(self):
        for valid, done in [(True, False), (False, True)]:
            with self.assertRaisesRegex(ValueError, "Unresolved path"):
                first_times(np.array([0]), np.array([0]), np.array([done]),
                            np.array([valid]), np.array([0]), goals=3, horizon=2)

    def test_explicit_pair_enumeration_and_action_agreement(self):
        times = np.array([[1, 2, 5, 5], [5, 2, 1, 4]])
        selected = np.array([[1, 1, 1, 1], [0, 1, 2, 1]])
        current = np.array([3, 4])
        action = np.array([1, 2])
        for horizon in (1, 4):
            eligible, own, alt = score_order(times, current, selected, action, 3, horizon)
            np.testing.assert_allclose(own[0] - alt[0], 0)
            for row in range(2):
                choices = np.flatnonzero(eligible[row])
                for g in choices:
                    rivals = [c for c in choices if c != g]
                    explicit = sum(3 * (int(selected[row, g] == action[row]) -
                                        int(selected[row, c] == action[row]))
                                   for c in rivals
                                   if times[row, g] < times[row, c] and times[row, g] <= horizon)
                    self.assertAlmostEqual(own[row, g] - alt[row, g], explicit/len(rivals))

    def test_identical_rowwise_sham_cancels_with_shared_episode_bootstrap(self):
        panel = dict(times=np.array([[1, 2, 65], [65, 4, 1]]), current=np.array([3, 3]),
                     factual_action=np.array([0, 1]), actions=2, blocks=np.array([0, 1]),
                     draws=np.array([[0, 0], [1, 1], [0, 1]]))
        selected = np.array([[0, 1, 1], [1, 1, 0]])
        for record in summarize_actions(panel, selected, selected.copy()):
            difference = record["difference_minus_sham_difference"]
            self.assertEqual(difference["difference"], 0)
            self.assertEqual(difference["episode_interval"], [0, 0])
            np.testing.assert_array_equal(difference["per_target_difference"], [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
