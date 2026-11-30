import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import repair_full as repair
from verify_prefix import comparison


class PrefixChecks(unittest.TestCase):
    def test_subthreshold_state_difference_remains_a_real_mismatch(self):
        state=torch.tensor([1.,2.,3.])
        other=state.clone()
        other[1]=torch.nextafter(other[1],torch.tensor(float("inf")))
        report=comparison({"obs":torch.tensor([7]),"__state":state},{"obs":torch.tensor([7]),"__state":other})
        self.assertEqual(report["obs"]["different"],0)
        self.assertEqual(report["__state"]["different"],1)
        self.assertGreater(report["__state"]["max_absolute"],0.)
        self.assertNotEqual(report["__state"]["expected_sha256"],report["__state"]["observed_sha256"])

    def test_frozen_worker_preserves_sealed_commands_and_rejects_changed_bytes(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            packet=root/"packets/fresh/s14_r0/blind/4"
            packet.mkdir(parents=True)
            data=packet/"trials.jsonl"
            data.write_text("sealed\n")
            rec={"binding":["starts","table","fresh",14,0,"blind",4],"files":{"trials.jsonl":repair.digest(data)}}
            (packet/"receipt.json").write_text(json.dumps(rec))
            self.assertEqual(len(repair.sealed(root,"fresh",14)),1)
            data.write_text("changed\n")
            with self.assertRaisesRegex(ValueError,"Invalid existing packet"):
                repair.sealed(root,"fresh",14)

    def test_ambiguous_resubmission_keeps_its_marker(self):
        with TemporaryDirectory() as folder, patch.object(repair,"HERE",Path(folder)), patch.object(repair,"command",side_effect=OSError) as submit:
            with self.assertRaises(OSError):
                repair.print_or_submit("sample",["sbatch"],True)
            with self.assertRaises(FileExistsError):
                repair.print_or_submit("sample",["sbatch"],True)
            submit.assert_called_once()


if __name__=="__main__":
    unittest.main()
