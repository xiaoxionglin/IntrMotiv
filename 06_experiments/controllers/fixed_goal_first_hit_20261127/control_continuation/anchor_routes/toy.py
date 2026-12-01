"""Enumerate requested and swapped commands at familiar and aliased ring starts."""
import json
import numpy as np
from routes import Anchor, Replay

def run(minimum_tapes):
    bank = {}
    origins = [(start, sign) for start in range(7) for sign in (-1, 1)]
    for start, sign in origins:
        anchor = Anchor(start, goals=7)
        rng = np.random.default_rng(9071 + 2 * start + sign)
        for tape in range(12):
            actions = rng.integers(2, size=48)
            winners = (start + sign * np.cumsum(2 * actions - 1)) % 7
            anchor.observe(actions, winners)
            if tape+1 >= minimum_tapes and not anchor.missing:
                break
        bank[start, sign] = anchor
    results = {}
    for mode in ('recognized', 'blind', 'merged'):
        hits = 0
        comparisons = []
        for start, sign in origins:
            arrivals = {}
            for goal in set(range(7)) - {start}:
                agent = Replay(bank, blind=mode=='blind')
                winner = start
                times = {start: 0}
                for t in range(1, 49):
                    key = (start, 1 if mode=='merged' else sign)
                    action = agent.choose(key, winner, goal)
                    winner = (winner + sign * (2 * (action % 2) - 1)) % 7
                    times.setdefault(winner, t)
                    if winner == goal:
                        break
                hits += goal in times
                arrivals[goal] = times
            for g, own in arrivals.items():
                for rival, other in arrivals.items():
                    if rival == g:
                        continue
                    def first(times):
                        return int(times.get(g, 49) < times.get(rival, 49))
                    comparisons.append(first(own) - first(other))
        results[mode] = dict(hits=hits, requests=84, order=float(np.mean(comparisons)))
    return results

if __name__ == '__main__':
    print(json.dumps({n:run(n) for n in (1, 4)}, indent=2))
