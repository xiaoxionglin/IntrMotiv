"""A partial replacement can be imported safely; an ambiguous sbatch reply stays blocked."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import replace_empty_pilot as repair


class Replacement(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.score = self.root / "score"
        (self.score / "jobs").mkdir(parents=True)
        self.pointers = [self.root / (k + ".id") for k in repair.KEYS]
        for p, number in zip(self.pointers, repair.ORIGINAL.values()):
            p.write_text(number + "\n")
        prior = dict(old=repair.ORIGINAL, commands={
            "discover":["sbatch","--time=04:00:00","run.sh","discover"],
            "pilot_fresh_0":["sbatch","--dependency=afterok:8967780","run.sh","0"],
            "pilot_fresh_8":["sbatch","--dependency=afterok:8967780","run.sh","8"],
            "pilot_score":["sbatch","--dependency=afterok:8967781:8967782","score.sh"]})
        for key, val in (("HERE",self.root),("SCORE",self.score),("POINTERS",self.pointers)):
            self.stack.enter_context(patch.object(repair,key,val))
        self.stack.enter_context(patch.object(repair,"snapshot",return_value=prior))

    def test_dry_run_then_submit_then_import(self):
        with patch.object(repair,"command",side_effect=["100","101","102","103"]) as scheduler:
            review=repair.register_pilot(False)["reviewed"]
            scheduler.assert_not_called()
            self.assertIn("--time=02:00:00",review["discover"])
            first=repair.register_pilot(True)
            self.assertIn("--dependency=afterok:101:102",first["reviewed"]["pilot_score"])
            self.assertEqual(repair.register_pilot(True),first)
            self.assertEqual(scheduler.call_count,4)
            self.assertEqual([p.read_text().strip() for p in self.pointers],["100","101","102","103"])

    def test_uncertain_sbatch_reply_never_retries(self):
        with patch.object(repair,"command",side_effect=OSError("connection interrupted")) as scheduler:
            with self.assertRaises(OSError):
                repair.register_pilot(True)
            with self.assertRaises(FileExistsError):
                repair.register_pilot(True)
            scheduler.assert_called_once()
            self.assertEqual(self.pointers[0].read_text().strip(),"8967780")


if __name__ == "__main__":
    unittest.main()
