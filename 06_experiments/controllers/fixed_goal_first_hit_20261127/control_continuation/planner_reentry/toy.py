"""An aliased dead end followed by a junction with two goal-specific exits."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"directed_then_recall"), str(ROOT/"route_memory")]
from hybrid import DirectedRecall


def run():
    # Physical states 0 and 1 share the junction observation. Action 2 escapes
    # state 0. At state 1, actions 0 and 1 reach different absorbing DGs.
    # Exploration once saw each goal after action 2 in a different context.
    state = np.array([0, 0])
    action = np.array([2, 2])
    winners = np.array([1, 2])
    features = np.zeros((2, 1))
    terminal = np.ones(2, dtype=bool)
    results = {}
    for resume in (False, True):
        controller = DirectedRecall(features, state, action, winners, terminal, 3,
                                    resume_planning=resume)
        hits = 0
        for goal in (1, 2):
            controller.begin()
            physical = 0
            for t in range(256):
                a = controller.choose([0], 0, 0, goal, 256-t, goal-1)
                if physical == 0:
                    physical = int(a == 2)
                elif a in (0, 1):
                    hits += a + 1 == goal
                    break
        results["return_to_planner" if resume else "continuous_recall"] = int(hits)
    return results

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
