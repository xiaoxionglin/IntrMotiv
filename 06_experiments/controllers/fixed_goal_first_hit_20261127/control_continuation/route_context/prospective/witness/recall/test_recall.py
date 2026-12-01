"""Exercise all 32 independently issued commands through the native evaluator entry point."""

import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recall
from hpc_runs.first_hit_control.dmlab_evaluate import execute_trial
from hpc_runs.first_hit_control.runtime_adapter import GoalLayout


class RecallTests(unittest.TestCase):
    def test_shortest_broadest_and_earliest_ties(self):
        times = [[None] * 16 for _ in range(8)]
        times[0][2], times[0][3] = 4, 5
        times[1][2], times[1][8] = 1, 3
        times[2][2] = 1
        data = [dict(tape=i, first_winner=t) for i, t in enumerate(times)]
        selection = recall.select_tapes(data)
        self.assertEqual(selection["aware"][2], 1)
        self.assertEqual(selection["aware"][7], 0)
        self.assertEqual(selection["blind"], [0] * 16)

    def test_matched_trials_with_unknown_terminal_successors(self):
        banks, summaries = [], []
        def scores(w):
            v = np.zeros(16, dtype=np.float32)
            if w < 16:
                v[w] = 1
            return v
        def position(t):
            return [t, 0, 0]
        for i in range(8):
            actions = (np.arange(4) + i) % 5
            winners = [16] + list(actions[:3]); n = len(winners)
            bank = dict(actions=actions, winner=np.array(winners), scores=np.stack([scores(w) for w in winners]),
                        position=np.array([position(t) for t in range(n)]), rotation=np.zeros((n, 3)), physical_done=True)
            banks.append(bank)
            summaries.append(dict(tape=i, first_winner=[winners.index(g) if g in winners else None for g in range(16)]))
        signature = {"s": torch.tensor([1])}
        start = dict(seed=72515, prefix=[0]*16, signature=signature, source=16, repeat=0)
        state = dict(cost=0, t=0, w=16, resets=0)
        def replay(seed, prefix):
            state.update(t=0, w=16, resets=state["resets"] + 1, cost=state["cost"]+len(prefix))
            return 0, 0
        def advance(action):
            state.update(t=state["t"]+1, w=action, cost=state["cost"]+1)
            return state["t"], state["t"] == 4
        def encode(t, rec, command):
            core = torch.zeros(1, 1165)
            core[0, :1136:71] = torch.from_numpy(scores(state["w"]))
            return None, core, rec+1
        actor = SimpleNamespace(core=SimpleNamespace(Hippo_n_feature=16, expanded_length=71, core_output_size=1136),
                                action_space=SimpleNamespace(n=5))
        api = dict(actor=actor, device="cpu", replay=replay, advance=advance, encode=encode,
                   signature=lambda *args: signature, pose=lambda t: (position(t), [0, 0, 0]))
        select = recall.select_tapes(summaries)
        for mode, choices in select.items():
            policy = recall.TapeActor(mode, select, banks, GoalLayout(1165, 1149, 16))
            for g, tape in enumerate(choices):
                own = execute_trial(api, policy, policy="first_hit", start=start, command=g,
                                    targets=list(range(16)), horizon=256)[g]
                times, winners = recall.check_path(own, banks[tape], g, start)
                self.assertEqual(times[g], summaries[tape]["first_winner"][g])
                self.assertEqual(len(winners), own["elapsed"] + 1 - int(own["physical_done"]))
        self.assertEqual(state["resets"], 32)
        wrong = copy.deepcopy(own)
        wrong["trajectory"][1]["position"][1] = 9.
        with self.assertRaisesRegex(ValueError, "position"):
            recall.check_path(wrong, banks[tape], g, start)


if __name__ == "__main__":
    unittest.main()
