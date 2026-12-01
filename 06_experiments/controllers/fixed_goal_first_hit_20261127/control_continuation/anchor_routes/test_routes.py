import unittest
from routes import Anchor, Replay


class RouteSelection(unittest.TestCase):
    def test_selects_shortest_witness_and_preserves_blind_tour(self):
        bank = Anchor(0, goals=4)
        bank.observe([2, 1, 0], [1, 3, 2])
        bank.observe([4], [2])
        self.assertEqual(bank.missing, [])
        own = Replay({b"a": bank})
        self.assertEqual(own.choose(b"a", 0, 2), 4)
        self.assertTrue(own.supported)
        for g in [1, 2, 3]:
            blind = Replay({b"a": bank}, blind=True)
            self.assertEqual(blind.choose(b"a", 0, g), 2)
            self.assertEqual(blind.choose(b"b", 1, g), 1)

    def test_unseen_goal_origin_and_divergence(self):
        bank = Anchor(0, goals=4)
        bank.observe([4, 3], [1, 2])
        self.assertEqual(bank.missing, [3])
        replay = Replay({b"a": bank})
        self.assertEqual(replay.choose(b"a", 0, 3), 4)
        self.assertFalse(replay.supported)
        self.assertEqual(replay.choose(b"b", 0, 3), 1)
        self.assertTrue(replay.diverged)
        replay.begin()
        self.assertEqual(replay.choose(b"unknown", 0, 1), 0)

if __name__ == "__main__":
    unittest.main()
