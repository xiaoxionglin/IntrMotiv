from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from metrics_v2 import analyze, blind_prefixes, classify_routes, cohort_report, digest, independent_histories
from hpc_runs.first_hit_control.aggregate_evaluation import competing_first_records


def path(actions):
    trace = [dict(elapsed=i, position=[i,0], rotation=[0], dg=[1], winner=[0],
                  action=actions[i] if i < len(actions) else None) for i in range(len(actions)+1)]
    return dict(elapsed=len(actions), executed_actions=actions, trajectory=trace, successor_unknown=False)


class TestNativeMetricsV2(unittest.TestCase):
    def test_sealed_complete_pilot_and_behavioral_divergence(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"starts").mkdir()
            start_receipt = root/"starts/receipt.json"
            table = root/"policy.npz"
            start_receipt.write_text("{}")
            table.write_bytes(b"test policy")
            for source, policy, command in product((0,8), ("planned","one_step","blind"), range(16)):
                order = [source] + [g for g in range(16) if g != source]
                visited = order[:order.index(command)+1] if policy == "blind" else (
                    [source] if command == source else [source,command])
                n = len(visited)-1
                rows = []
                for g in range(16):
                    row = dict(policy=policy, source=source, repeat=0, command=command, target=g, cohort="fresh",
                               commanded=command==g, initially_at_command=source==command, initially_at_target=g==source,
                               issued=True, exact_start_verified=True, prefix_seed=51000, elapsed=n, censored=False,
                               successor_unknown=False, hit=g in visited, hit_time=visited.index(g) if g in visited else None)
                    if g == command:
                        row.update(path([1]*n))
                    rows.append(row)
                loc = root/"packets/fresh"/f"s{source}_r0"/policy/str(command)
                loc.mkdir(parents=True)
                file = loc/"trials.jsonl"
                file.write_text("\n".join(map(json.dumps, rows)))
                binding = [digest(start_receipt),digest(table),"fresh",source,0,policy,command]
                (loc/"receipt.json").write_text(json.dumps(dict(binding=binding,files={"trials.jsonl":digest(file)})))
            result = analyze(root, "pilot", "fresh")
            self.assertTrue(result["expand"])
            self.assertEqual(result["all_histories"]["reachability"]["other_command"], 28)
            seed_bootstrap = result["all_histories"]["policies"]["planned"]["discovery_seed_bootstrap"]
            self.assertEqual(seed_bootstrap["sampled_seeds"],1)
            self.assertIsNone(seed_bootstrap["identification_endpoint_envelope"])
            file = root/"packets/fresh/s0_r0/blind/5/trials.jsonl"
            lines = [json.loads(line) for line in file.read_text().splitlines()]
            lines[5]["trajectory"][1]["position"]=[99,0]
            file.write_text("\n".join(map(json.dumps,lines)))
            with self.assertRaisesRegex(ValueError,"binding"):
                analyze(root, "pilot", "fresh")
            receipt = file.parent/"receipt.json"
            binding = json.loads(receipt.read_text())
            binding["files"]["trials.jsonl"] = digest(file)
            receipt.write_text(json.dumps(binding))
            self.assertFalse(analyze(root, "pilot", "fresh")["qualified"])

    def test_accept_shared_stopped_prefix_and_detect_physical_or_dg_divergence(self):
        short, long = path([2]), path([2,3])
        self.assertTrue(blind_prefixes([short,long])["same_pose_and_dg"])
        for key, replacement in (("position",[99,0]), ("rotation",[3]), ("dg",[0]), ("winner",[])):
            changed = deepcopy(short)
            changed["trajectory"][1][key] = replacement
            result = blind_prefixes([long,changed])
            self.assertTrue(result["same_actions"])
            self.assertFalse(result["same_pose_and_dg"])
        changed = deepcopy(short)
        changed["executed_actions"] = [4]
        self.assertFalse(blind_prefixes([long,changed])["same_actions"])

    def test_withheld_screen_seeds_and_undiscovered_histories(self):
        histories = [(0,0), (8,0), (9,0), (10,0), (11,0)]
        seeds = {(0,0):10, (8,0):11, (9,0):11, (10,0):21}
        other, disjoint, pilot_seeds = independent_histories(histories, seeds)
        self.assertEqual(other, histories[2:])
        self.assertEqual(disjoint, [(10,0)])
        self.assertEqual(pilot_seeds, [10,11])

    def test_witnesses_require_competing_paths_and_preserve_unknown_reachability(self):
        goals = list(range(5))
        policies = ["p","q"]
        histories = [(0,0)]
        index = {}
        for policy, command, target in product(policies, goals, goals):
            # Both independent third-command trajectories (cmd 3) stop on 3,
            # encountering opposite orders for 1 and 2. Goal 4 has no witness.
            seq = [0,1,2,3] if command == 3 else [0]
            if policy == "q" and command == 3:
                seq = [0,2,1,3]
            when = seq.index(target) if target in seq else None
            index[policy,0,0,command,target] = dict(issued=True, target=target, hit=when is not None,
                hit_time=when, elapsed=len(seq)-1 if command in seq else 256, censored=False)
        reach, order = classify_routes(index,histories,goals,policies)
        self.assertEqual(reach[0,0,1], "other_command")
        self.assertEqual(reach[0,0,3], "own_command_only")
        self.assertEqual(reach[0,0,4], "unknown")
        self.assertEqual(order[0,0,1,2], "both")
        records = {p:competing_first_records(index,p,[0],goals,1,256) for p in policies}
        blind = {(0,0):dict(issued_commands=5,same_actions=True,same_pose_and_dg=True)}
        report = cohort_report(histories,index,blind,records,reach,order,goals,policies)
        self.assertEqual(sum(report["reachability"].values()),4)
        self.assertEqual(sum(report["third_command_unordered_pairs"].values()),6)
        self.assertEqual(report["policies"]["p"]["by_witnessed_order"]["both"]["declared_comparisons"],2)
        self.assertEqual(report["policies"]["p"]["first"]["declared_comparisons"],12)


if __name__ == "__main__":
    unittest.main()
