"""Contract tests for train-only cue scaling, online replay parity and tape boundaries."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location("visual_route_pack", Path(__file__).with_name("pack.py"))
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)


def tape(winner, offset):
    # The last successor deliberately lies outside the origin distribution.
    sensor = np.zeros((4, 13))
    sensor[:, :2] = np.array([[0, 3], [3, 5], [2, 1], [1e6, 1e6]]) + offset
    logits = -np.ones((4, 16))
    logits[:, 0] = [-4, -2, -3, -1e6]
    logits[:, winner] = [1, 2, 3, 1e6]
    post = np.maximum(0, logits)
    return dict(actions=np.array([0, 1, 2]), unknown_terminal=False, sensor=sensor,
                logits=logits, post=post, state=np.full(4, winner * 17 + 1),
                winner=np.full(4, winner))


class TestVisualRouteBank(unittest.TestCase):
    def setUp(self):
        self.packets = [tape(1, 0), tape(2, 1)]
        self.banks = dict(pack.make_banks(self.packets))

    def test_rows_and_limits(self):
        ref = self.banks["bypass"]
        np.testing.assert_array_equal(ref["state"], [18] * 3 + [35] * 3)
        np.testing.assert_array_equal(ref["action"], [0, 1, 2] * 2)
        np.testing.assert_array_equal(ref["next_winner"], [1] * 3 + [2] * 3)
        np.testing.assert_array_equal(ref["terminal"], [0, 0, 1, 0, 0, 1])
        for bank in self.banks.values():
            for key in ("state", "action", "next_winner", "terminal"):
                np.testing.assert_array_equal(ref[key], bank[key])
            np.testing.assert_array_equal(ref["features"], bank["features"][:, :2])

    def test_training_origin_scaling_and_distances(self):
        sensor = np.concatenate([p["sensor"][:-1, :2] for p in self.packets])
        z = (sensor - sensor.mean(axis=0)) / sensor.std(axis=0)
        ref = self.banks["bypass"]["features"]
        np.testing.assert_allclose(ref, z / np.sqrt(2), rtol=1e-6)
        np.testing.assert_allclose(((ref - ref[:1]) ** 2).sum(1),
                                   ((z - z[:1]) ** 2).mean(1), atol=1e-6)
        for mode, source in (("raw", "logits"), ("rectified", "post")):
            x = np.concatenate([p[source][:-1] for p in self.packets])
            bank = self.banks[mode]
            active = x.std(axis=0) > 1e-8
            np.testing.assert_array_equal(bank["visual_active"], active)
            x = x[:, active]
            expected = (x - x.mean(0)) / x.std(0) / np.sqrt(x.shape[1])
            np.testing.assert_allclose(bank["features"][:, 2:], expected, atol=1e-6)
        self.assertTrue(self.banks["raw"]["visual_active"][0])
        self.assertFalse(self.banks["rectified"]["visual_active"][0])

    def test_serialized_live_query_matches_its_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode, source in pack.VISUAL_SOURCE.items():
                path = Path(tmp) / (mode + ".npz")
                np.savez_compressed(path, **self.banks[mode])
                with np.load(path) as bank:
                    query = self.packets[1]
                    visual = query[source][0] if source else None
                    np.testing.assert_array_equal(pack.transform(query["sensor"][0], visual, bank),
                                                  bank["features"][3])

    def test_reject_incomplete_or_inconsistent_tapes(self):
        for changed in (dict(unknown_terminal=True), dict(winner=np.full(4, 7)),
                        dict(actions=np.array([1., 1., 1.])), dict(post=np.zeros((3, 16)))):
            with self.subTest(changed=list(changed)):
                with self.assertRaises(ValueError):
                    list(pack.make_banks([dict(self.packets[0], **changed)]))


if __name__ == "__main__":
    unittest.main()
