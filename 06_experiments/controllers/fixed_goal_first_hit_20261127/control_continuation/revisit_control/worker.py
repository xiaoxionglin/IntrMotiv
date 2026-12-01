"""Run predeclared recovery policies on NEMO2 using signed physical/recurrent prefixes."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

from revisit import Revisit

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "independent_planner_64_20261130_r1"


def run(block):
    spec = importlib.util.spec_from_file_location("independent_worker", OLD / "worker.py")
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.HERE = HERE
    table = previous.load(block)
    engine, plan, report, _ = table.environment()
    from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable, state_codes
    from hpc_runs.first_hit_control.runtime_adapter import GoalLayout
    parent = OLD / f"block_{block:02}" / "starts"
    engine.authenticated_packet(parent, [previous.SIGNED])
    starts = torch.load(parent / "starts.pt", map_location="cpu", weights_only=True)["fresh"][block % 16]
    assert len(starts) == 1
    start = starts[0]
    with np.load(table.WORK / "policy.npz") as fit:
        weights = fit["planned_action"].copy()
        weights[:, 4] = fit["one_step_action"][:, 4]
    class Acting(ActionTable):
        def forward(self, core, goals, remaining):
            _, state = state_codes(core.detach().cpu().numpy(), self.layout.goals, self.expanded)
            assert len(state) == 1
            s, g = int(state[0]), int(goals.item())
            selected = int(self.actions[s, g])
            action = self.choose(s, selected)
            scores = torch.zeros(1, self.action_count, device=core.device, dtype=core.dtype)
            scores[0, action] = 1
            return scores
    def callback(api, adapter, evaluator):
        for name in ("static", "revisit", "blind_revisit"):
            model = Acting(weights, GoalLayout(**report["layout"]), report["expanded"], report["actions"],
                           blind=name=="blind_revisit").eval()
            for goal in range(16):
                dest = table.WORK / "results" / f"{name}_{goal}"
                binding = [table.digest(HERE/"release.sha256"), table.digest(parent/"receipt.json"),
                           report["policy_sha256"], block, name, goal]
                if not dest.exists():
                    rng = Revisit(report["actions"], 20261201 + block)
                    model.choose = rng.choose if name != "static" else lambda s,a: a
                    before = api["decisions"]()
                    rows = evaluator.execute_trial(api,model,policy="first_hit",start=start,command=goal,
                                                   targets=list(range(16)),horizon=256)
                    rows.sort(key=lambda r:r["target"])
                    own = rows[goal]
                    if (not own["exact_start_verified"] or own["source"] != block%16
                            or [r["target"] for r in rows] != list(range(16))
                            or api["decisions"]()-before != len(start["prefix"])+own["elapsed"]):
                        raise ValueError("Invalid matched replay")
                    engine.gate_state(api,adapter,evaluator,plan)
                    result = dict(block=block,source=own["source"],seed=start["seed"],policy=name,
                                  command=goal,issued=True,elapsed=own["elapsed"],censored=own["censored"],
                                  times=[r["hit_time"] for r in rows],actions=own["executed_actions"])
                    with engine.packet(dest) as tmp:
                        engine.write(tmp/"compact.json", result)
                        engine.write(tmp/"trajectory.json", own)
                        engine.write(tmp/"receipt.json",dict(binding=binding,files={
                            n:table.digest(tmp/n) for n in ("compact.json","trajectory.json")}))
                engine.authenticated_packet(dest,binding)
    with engine.lock(table.WORK,"revisit"):
        engine.native(table.WORK,plan,callback)
    completed = [table.read(table.WORK/"results"/f"{name}_{g}"/"compact.json")
                 for name in ("static","revisit","blind_revisit") for g in range(16)]
    blind = [r for r in completed if r["policy"]=="blind_revisit"]
    longest = max(blind,key=lambda r:r["elapsed"])
    if any(r["actions"]!=longest["actions"][:r["elapsed"]] for r in blind):
        raise ValueError("Goal-blind trajectories diverged")
    engine.write(table.WORK/"outcomes.json",completed)


if __name__=="__main__":
    run(int(sys.argv[1]))
