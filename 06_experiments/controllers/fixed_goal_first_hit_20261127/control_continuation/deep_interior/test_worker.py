"""Regress two opportunities for accidentally binding a witnessed route to the wrong start."""

import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
for folder in (HERE, *[HERE.parent / p for p in ("branch_exploration", "anchor_routes", "landmark_evidence",
                                                  "familiar_routes", "route_memory")]):
    sys.path.insert(0, str(folder))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


worker = load("native_deep", HERE / "worker.py")
interior = load("interior_worker", HERE.parent / "interior_execution/worker.py")
from routes import Replay


class DeepStartTests(unittest.TestCase):
    def test_pooled_observable_key_and_time_alignment(self):
        def make(last_action, actions, winners):
            previous = [0] * 15 + [last_action]
            return dict(key=np.ones((19, 16), dtype=np.uint8),
                        actions=np.asarray(previous + actions), winner=np.asarray([16] * 17 + winners))
        left = make(0, [0, 3], [1, 2])
        right = make(0, [4, 3], [2, 1])
        other = make(4, [3, 4], [2, 1])
        bank = worker.make_bank([left, right, other])
        self.assertEqual(len(bank), 2)
        for packet, expected in ((left, [0, 4]), (other, [3, 3])):
            key = worker.query_key(packet)
            for g, first_action in zip((1, 2), expected):
                route = Replay(bank)
                self.assertEqual(route.choose(key, 16, g), first_action)
            blind = Replay(bank, blind=True)
            first = blind.choose(key, 16, 1)
            blind.begin()
            self.assertEqual(first, blind.choose(key, 16, 2))

    def test_snapshot_after_full_prefix_before_endpoint_is_encoded(self):
        basis = dict(seed=7, prefix=[4], signature=(10, 0), source=0)
        signatures = SimpleNamespace(_same_signature=lambda a, b: a == b)
        frames = []
        current = [10]
        def encode(obs, rec, command):
            frames.append(obs)
            return None, torch.full((1, 1165), obs, dtype=torch.float32), rec + obs
        def advance(a):
            current[0] += a + 1
            return current[0], False
        api = dict(replay=lambda seed, prefix: (10, 0), signature=lambda obs, rec: (obs, rec),
                   encode=encode, advance=advance)
        codes = lambda x, goals, expanded: ([int(x[0, 0]) % goals], [0])
        motors = [0, 1] * 8
        start, trace = interior.restore_query(api, signatures, basis, motors, codes)
        self.assertEqual(start["prefix"], [4] + motors)
        self.assertEqual(start["signature"], (frames[-1], sum(frames[:-1])))
        self.assertEqual(start["source"], frames[-1] % 16)
        self.assertEqual(len(trace), 17)
        self.assertEqual(trace[-2][0], interior.fingerprint(np.full(1149, frames[-2])))
        api["advance"] = lambda action: (10, True)
        with self.assertRaisesRegex(ValueError, "ended"):
            interior.restore_query(api, signatures, basis, motors, codes)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            interior.restore_query(api, signatures, dict(basis, signature=(999, 0)), motors, codes)


if __name__ == "__main__":
    unittest.main()
