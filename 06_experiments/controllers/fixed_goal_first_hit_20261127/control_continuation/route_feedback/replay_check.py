"""Count identified second-move changes after a logged, randomized first move."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.extend([str(HERE.parent),str(HERE.parent/"ordered_routes"),str(HERE.parent/"route_memory")])
from action_duration.score import replay_panel
from feedback import FeedbackRoutes
from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from hpc_runs.first_hit_control.support_analysis import file_hash


def audit(replay, library, fallback):
    seals = {name:sha for sha,name in (p.split() for p in (HERE.parent/"ordered_routes/expanded.sha256").read_text().splitlines())}
    if file_hash(library)!=seals["library.npz"] or file_hash(fallback)!=seals["corrected.npz"]:
        raise ValueError("Frozen native decision artifacts differ")
    panel = replay_panel(replay)
    origins = panel["rows"]
    with np.load(library) as lib, np.load(fallback) as fit, np.load(replay/"replay.npz") as data:
        agent = FeedbackRoutes(*(lib[k] for k in ("features","state","action","next_winner","terminal")),16)
        weights = fit["planned_action"]
        active, center, scale = (lib[k] for k in ("active","center","scale"))
        cuts = slice(int(lib["start"]),int(lib["stop"]))
        def features(x):
            return (x[:,cuts][:,active]-center)/scale
        before=features(data["core"][origins])
        successor=data["successor_core"][origins]
        after=features(successor)
        next_winner, next_state=state_codes(successor,16,71)
        valid=data["successor_core_valid"][origins] & ~data["physical_done"][origins]
    totals = [Counter() for g in range(16)]
    for i, current in enumerate(panel["current"]):
        state=panel["detail"][i]
        for g, counts in enumerate(totals):
            if current==g:
                continue
            counts["requests"]+=1
            agent.begin()
            first=agent.choose(before[i], state, current, g, 256, weights[state,g])
            if first!=panel["factual_action"][i]:
                continue
            counts["matched_first_action"]+=1
            if not valid[i] or next_winner[i]==g:
                continue
            counts["second_choice_observed"]+=1
            agent.choose(after[i],next_state[i],next_winner[i],g,255,weights[next_state[i],g])
            for k in ("mismatches","repeated_top_proposals","changed_rows","changed_actions"):
                counts[k]+=agent.stats()[k]
    return dict(heldout_origins=len(origins),heldout_episodes=len(panel["heldout"]),
                totals=dict(sum(totals,Counter())),by_goal=[dict(c) for c in totals])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("replay",type=Path)
    p.add_argument("library",type=Path)
    p.add_argument("fallback",type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
