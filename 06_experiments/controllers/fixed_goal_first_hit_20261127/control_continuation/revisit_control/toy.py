"""Goal-blind, goal-directed and full-state policies on a ring with aliased motor effects."""
import json
from revisit import Revisit


def experiment(size=7, budget=12, repeats=64):
    result = {}
    for informative in (False, True):
        for mode in ("static", "revisit", "blind_revisit", "oracle"):
            hits = time = order = comparisons = 0
            for source in range(size):
                for reversed_motor in (0, 1):
                    for repeat in range(repeats):
                        times = {}
                        for goal in range(size):
                            if goal == source:
                                continue
                            p = source
                            seen = {source: 0}
                            policy = Revisit(2, (source * 2 + reversed_motor) * repeats + repeat)
                            for step in range(1, budget + 1):
                                direction = int((goal - p) % size > size // 2)
                                desired = direction ^ (reversed_motor if informative or mode=="oracle" else 0)
                                # The wrong motor mapping moves in the opposite direction,
                                # trapping a stationary goal policy at the far side of the ring.
                                if mode == "blind_revisit":
                                    desired = 0
                                a = policy.choose(p, desired) if "revisit" in mode else desired
                                p = (p + (1 if (a ^ reversed_motor) == 0 else -1)) % size
                                seen.setdefault(p, step)
                                if p == goal:
                                    break
                            hits += goal in seen
                            time += seen.get(goal, budget)
                            times[goal] = seen
                        for g, path in times.items():
                            for c, rival in times.items():
                                if c == g:
                                    continue
                                first = lambda events: events.get(g, budget+1) < events.get(c, budget+1)
                                order += int(first(path)) - int(first(rival))
                                comparisons += 1
            n = size * (size-1) * 2 * repeats
            result[f"{'informative' if informative else 'aliased'}_{mode}"] = dict(
                requests=n, hits=hits, mean_time=time/n, order=order/comparisons)
    assert result["aliased_revisit"]["hits"] > result["aliased_static"]["hits"]
    assert result["aliased_revisit"]["order"] > result["aliased_blind_revisit"]["order"] == 0
    assert result["informative_static"] == result["informative_oracle"]
    return result


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
