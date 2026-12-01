"""Check uniform stopping projections and whole-seed contrasts on the signed prospective cohort."""

import gzip
import importlib.util
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("uniform_comparison", HERE / "compare.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


class ComparisonTests(unittest.TestCase):
    def test_terminal_tapes_keep_unknown_arrivals_and_zero_command_effect(self):
        primary = json.loads(gzip.decompress((HERE.parent / "native.json.gz").read_bytes()))
        rows = []
        for b in range(32):
            c = primary["coverage"][str(b)]
            # Artificial path: its only new winner is DG0, then the third action terminates.
            times = [None] * 16
            times[0] = 1
            if c["source"] in range(16):
                times[c["source"]] = 0
            row = {k:c[k] for k in ("seed", "depth", "attained", "source", "signature_sha256")}
            rows.append(dict(row, block=b, first_winner=times, observed_successors=2, executed=3,
                             physical_terminal=True, start_receipt_sha256=primary["receipts"][str(b)]["start"]))
        uniform = dict(primary_packet_sha256=compare.PRIMARY, records=rows,
                       atlas_sha256=primary["atlas_sha256"], acquisition_release_sha256=primary["acquisition_release"])
        output = compare.compare(primary, uniform, n_draws=32)
        panel = output['estimates']['all_potential_noninitial']
        target = panel['interior']['4']['uniform']
        self.assertEqual((output['actual_uniform_tapes'], output['projected_DG_outcomes']), (32, 512))
        self.assertEqual(target['time_including_misses']['bounds'], [3., 256.])
        self.assertEqual(target['arrival_pp']['bounds'], [0., 100.])
        self.assertEqual(target['order_pp']['paired_seed_ci95'], [0., 0.])
        self.assertEqual(panel['reset']['all']['ordered']['observed_hits'], 236)
        self.assertEqual(panel['interior']['all']['ordered']['eligible'], 250)
        uniform['records'][0]['start_receipt_sha256'] = 'mismatched'
        with self.assertRaisesRegex(ValueError, 'starts disagree'):
            compare.compare(primary, uniform, n_draws=32)

    def test_paired_seed_confidence_preserves_zero_when_effect_constant(self):
        import numpy as np
        values = np.ones((16, 2, 16, 6))
        keep = np.ones((16, 2, 16), dtype=bool)
        keep[:5, 0, 3] = False
        draws = np.random.default_rng(42).multinomial(16, [1/16] * 16, size=32)
        effect = compare.summarize(values-values, keep, draws)
        self.assertEqual(effect['eligible'], 507)
        self.assertEqual(effect['time_including_misses']['paired_seed_ci95'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
