"""Controlled, observation-only test of requests for two fields of one DG unit."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .geomem_tasks import load_source_module, DEFAULT_GEOMEM


# Endpoint observations intentionally coincide. Interior cue order is arbitrary.
CUES = ("G", "reed", "oak", "elm", "fern", "ash", "G")
CONTEXTS = (CUES[1], CUES[-2])
HORIZON = 8


def observe(state):
    return CUES[state[0]]


def collect(env, seed):
    """Only store observed cue, executed action and successor cue."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(128):
        state = env.states[rng.integers(len(env.states))]
        for _ in range(32):
            action = int(rng.integers(len(env.actions)))
            successor = env.step(state, env.actions[action])
            rows.append((observe(state), action, observe(successor)))
            state = successor
    return rows


def fit(rows, actions):
    """One shared table with a union channel and two adjoining-cue channels."""
    counts = Counter(rows)
    interior = CUES[1:-1]
    q = np.zeros((len(interior), 3, len(actions)))
    for _ in range(HORIZON):
        best = q.max(axis=2)
        for i, cue in enumerate(interior):
            for action in range(len(actions)):
                destinations = [(nxt, counts[cue, action, nxt]) for nxt in (*interior, "G")]
                total = sum(n for _, n in destinations)
                if not total:
                    raise ValueError("Missing factual state-action support")
                target = np.zeros(3)
                for nxt, n in destinations:
                    if not n:
                        continue
                    if nxt == "G":
                        # Stop at the first encounter with either component.
                        label = np.array([True, cue == CONTEXTS[0], cue == CONTEXTS[1]])
                    else:
                        label = 0.99 * best[interior.index(nxt)]
                    target += n / total * label
                q[i, :, action] = target
    return q


def rollout(env, q, start, channel):
    state = start
    path = [state[0]]
    for _ in range(HORIZON):
        i = CUES[1:-1].index(observe(state))
        action = int(q[i, channel].argmax())
        state = env.step(state, env.actions[action])
        path.append(state[0])
        if observe(state) == "G":
            break
    return path


def run(env, seed):
    replay = collect(env, seed)
    q = fit(replay, env.actions)
    result = {}
    for condition in ("identity", "context", "uninformative", "swapped"):
        trials = []
        for x in range(1, 6):
            for intended in (0, 1):
                channels = {"identity": [0], "context": [1 + intended],
                            "uninformative": [1, 2], "swapped": [2 - intended]}[condition]
                for channel in channels:
                    path = rollout(env, q, (x, 0), channel)
                    endpoint = {0: 0, 6: 1}.get(path[-1])
                    trials.append(dict(start=x, intention=intended, channel=channel,
                                       component=endpoint, steps=len(path)-1, path=path))
        def left_first(intention):
            subset = [r for r in trials if r["intention"] == intention]
            return sum(r["component"] == 0 for r in subset) / len(subset)
        result[condition] = dict(issued=len(trials), any_hits=sum(r["component"] is not None for r in trials),
            intended_hits=sum(r["component"] == r["intention"] for r in trials),
            mean_time_to_first_or_deadline=np.mean([r["steps"] for r in trials]),
            left_first_difference=left_first(0)-left_first(1), trials=trials)
    return dict(seed=seed, observed_interior_state_actions=len({(s,a) for s,a,_ in replay if s!="G"}),
                replay_sha256=hashlib.sha256(json.dumps(replay).encode()).hexdigest(), outcomes=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = DEFAULT_GEOMEM / "geomem-env/src/geomem_env/environment.py"
    env = load_source_module(source, "multifield").clamped_lattice(7, 1)
    protocol = args.output.parent / "predictions.md"
    result = dict(environment_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
                  implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  actions=env.actions, sensor=CUES, runs=[run(env, seed) for seed in (8, 99, 123)])
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
