"""Retired Slurm identifiers need both terminal success and sealed command packets."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import advance


class TestDependencyImport(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.addCleanup(patch.stopall)
        patch.object(advance, "ROOT", self.root).start()
        (self.root / "submitted").mkdir()
        (self.root / "submitted/pilot_fresh_0").write_text("123")
        self.accounting = patch.object(advance.subprocess, "check_output").start()

    def test_pending_or_new_job_keeps_dependency(self):
        self.accounting.return_value = "123|PENDING|0:0|\n"
        self.assertEqual(advance.live_dependencies(["123"]), ["123"])
        self.accounting.side_effect = ["", "123\n"]
        self.assertEqual(advance.live_dependencies(["123"]), ["123"])

    def test_unsuccessful_job_is_rejected(self):
        self.accounting.return_value = "123|FAILED|1:0|\n"
        with self.assertRaisesRegex(ValueError, "Unsuccessful"):
            advance.live_dependencies(["123"])
        self.accounting.side_effect = ["", ""]
        with self.assertRaisesRegex(ValueError, "Unverified"):
            advance.live_dependencies(["123"])

    def test_completed_requires_every_matching_packet(self):
        self.accounting.return_value = "123|COMPLETED|0:0|\n"
        digest = hashlib.sha256(b"test").hexdigest()
        (self.root / "starts").mkdir()
        for path in ("starts/receipt.json", "policy.npz"):
            (self.root / path).write_bytes(b"test")
        for policy in ("one_step", "planned", "blind"):
            for cmd in range(16):
                packet = self.root / "packets/fresh/s0_r0" / policy / str(cmd)
                packet.mkdir(parents=True)
                (packet / "trials.jsonl").write_bytes(b"test")
                (packet / "receipt.json").write_text(json.dumps(
                    dict(binding=[digest, digest, "fresh", 0, 0, policy, cmd], files={"trials.jsonl":digest})))
        self.assertEqual(advance.live_dependencies(["123"]), [])
        (packet / "trials.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Invalid packet"):
            advance.live_dependencies(["123"])


if __name__ == "__main__":
    unittest.main()
