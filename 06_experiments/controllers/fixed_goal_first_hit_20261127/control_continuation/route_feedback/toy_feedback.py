"""Replay routes at the same observed junction under fixed and changing hidden mappings."""
import json
import numpy as np
from feedback import FeedbackRoutes
from order import OrderedRoutes


def library(policy, **kwargs):
    # Four one-action tapes, with the smaller-index route preferred at each goal.
    actions = np.arange(4)
    return policy(np.zeros((4, 1)), np.zeros(4, int), actions, actions // 2,
                  np.ones(4, bool), 2, **kwargs)


def run():
    scores = []
    for changing in (False, True):
        for name, agent in (("ordered", library(OrderedRoutes)),
                            ("observe_only", library(FeedbackRoutes, feedback=False)),
                            ("feedback", library(FeedbackRoutes))):
            paths = {}
            rows = []
            for mapping in (0, 1):
                for goal in (0, 1):
                    hidden = mapping
                    agent.begin()
                    winners = []
                    actions = []
                    for t in range(2):
                        action = agent.choose([0.0], 0, 2, goal, 2-t, 0)
                        actions.append(int(action))
                        winner = action // 2 if action % 2 == hidden else 2
                        winners.append(int(winner))
                        if winner == goal:
                            break
                        if changing:
                            hidden = 1-hidden
                    paths[mapping,goal] = winners
                    rows.append(dict(mapping=mapping, goal=goal, actions=actions, winners=winners))
            def before(path, goal, rival):
                return goal in path and (rival not in path or path.index(goal) < path.index(rival))
            delta = [before(path,g,1-g) - before(paths[m,1-g],g,1-g) for (m,g),path in paths.items()]
            scores.append(dict(changing=changing, policy=name, trials=rows, requests=len(rows),
                               hits=sum(g in path for (m,g),path in paths.items()), order=float(np.mean(delta))))
    return scores


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
