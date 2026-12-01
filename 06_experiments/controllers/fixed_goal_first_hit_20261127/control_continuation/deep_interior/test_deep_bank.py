"""Reproducible exploration, signed content binding and prefix-gate fixtures."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "branch_exploration"))
from deep_bank import BLOCKS, DEPTH, HORIZON, NEW_TAPES, digest, packet, prefix, prepared, stream


class TestInteriorBank(unittest.TestCase):
    def test_registered_streams(self):
        for block in BLOCKS:
            expected = prefix(block)
            streams = [stream(block,i) for i in [0,*NEW_TAPES]]
            self.assertEqual(len(expected),DEPTH)
            self.assertEqual(len({s[DEPTH:].tobytes() for s in streams}),7)
            for i,actions in enumerate(streams):
                self.assertEqual(actions.shape,(DEPTH+HORIZON,))
                np.testing.assert_array_equal(actions,stream(block,i))
                np.testing.assert_array_equal(actions[:DEPTH],expected)
                self.assertTrue(np.all((actions >= 0) & (actions < 5)))

    def test_signed_packets_and_observed_prefix_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/"branch_exploration_20261201_r1"
            root=Path(tmp)/"deep"
            for folder in (base,root):
                folder.mkdir()
                (folder/"release.sha256").write_text(folder.name)
            archives = {}
            n = DEPTH+HORIZON
            def write_tape(block,t,flip=False):
                folder=root if t else base
                dest=folder/"tapes"/f"{block}_{t}"
                dest.mkdir(parents=True,exist_ok=True)
                name=dest/"tape.npz"
                keys=np.full((n+1,16),block,dtype=np.uint8)
                if flip:
                    keys[DEPTH,0] += 1
                np.savez(name,actions=stream(block,t),winner=np.zeros(n+1,dtype=int),
                         key=keys,unknown_terminal=False)
                sha=digest(name)
                binding=[digest(folder/"release.sha256"),digest(starts[block]),block,t]
                (dest/"receipt.json").write_text(json.dumps(dict(binding=binding,files={"tape.npz":sha})))
                return sha
            starts={}
            for block in BLOCKS:
                path=Path(tmp)/"independent_planner_64_20261130_r1"/f"block_{block:02}/starts/receipt.json"
                path.parent.mkdir(parents=True)
                path.write_text(str(block))
                starts[block]=path
                archives[block]=write_tape(block,0)
                for t in NEW_TAPES:
                    write_tape(block,t)
            with (patch("deep_bank.ARCHIVED",archives),
                  patch("deep_bank.BRANCH_RELEASE",digest(base/"release.sha256"))):
                rows,seals=prepared(root)
                self.assertEqual((len(rows),len(seals)),(14,14))
                write_tape(42,6,flip=True)
                with self.assertRaisesRegex(ValueError,"pre-command observations"):
                    prepared(root)
            with self.assertRaisesRegex(ValueError,"Invalid collection receipt"):
                packet(base/"tapes/34_0",[],stream(34,0),archives[34])


if __name__=="__main__":
    unittest.main()
