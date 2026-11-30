"""Combine the two pilot-disjoint panels, preserving each panel's discovery-seed design."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def target_first(command, target, rival):
    times, elapsed, censored = command
    t, c = times[target], times[rival]
    if t is None and c is None and (censored or elapsed != 256):
        raise ValueError("Unidentified order in a held-out panel")
    return int(t is not None and (c is None or t < c))


def counts(panel):
    """Return wins minus reversals and the denominator for every history and goal."""
    out = np.zeros((len(panel), 16, 2), dtype=int)
    for i, (source, commands) in enumerate(panel):
        if set(commands) != set(range(16)):
            raise ValueError("Incomplete held-out command panel")
        eligible = set(commands) - {source}
        for g in eligible:
            for rival in eligible - {g}:
                out[i, g, 0] += (target_first(commands[g], g, rival)
                                 - target_first(commands[rival], g, rival))
                out[i, g, 1] += 1
    return out


def summarize(confirmation, earlier, fresh_results, reset_results):
    approved_seeds = fresh_results["pilot_seed_disjoint"]["known_discovery_seeds"]
    histories = {}
    for r in earlier["rows"]:
        if r["seed"] in approved_seeds and r["policy"] == "planned":
            key = (r["seed"], r["source"], r["repeat"])
            histories.setdefault(key, {})[r["goal"]] = (r["first_winner_times"], r["elapsed"], r["censored"])
    grouped = []
    for seed in approved_seeds:
        panel = [(k[1], v) for k, v in histories.items() if k[0] == seed]
        grouped.append(counts(panel).sum(axis=0))
    earlier_counts = np.stack(grouped)
    latest = []
    for b in range(64):
        rows = confirmation[str(b)]
        latest.append((b % 16, {r["command"]: (r["times"], r["elapsed"], r["censored"])
                               for r in rows if r["policy"] == "planned"}))
    reset_counts = counts(latest)
    rng = np.random.default_rng(20261130)
    def draws(values, selection):
        samples = values[selection].sum(axis=1)
        return samples[:, :, 0] / samples[:, :, 1]
    seeds = rng.integers(len(grouped), size=(10000, len(grouped)))
    independent = (rng.integers(4, size=(10000,16,4))*16 + np.arange(16)[None,:,None]).reshape(10000,64)
    old_draw = draws(earlier_counts, seeds)
    new_draw = draws(reset_counts, independent)
    old, new = earlier_counts.sum(axis=0), reset_counts.sum(axis=0)
    old_weight = old[:,1] / (old[:,1] + new[:,1])
    intervals = np.quantile(old_draw*old_weight + new_draw*(1-old_weight), [.025,.975], axis=0)
    with (HERE / "held_out_panels.csv").open("w", newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(["DG","earlier_eligible","replication_eligible","earlier_pp","replication_pp",
                         "combined_pp","combined_pointwise_low_pp","combined_pointwise_high_pp"])
        for g in range(16):
            a, b = old[g,0]/old[g,1], new[g,0]/new[g,1]
            original = fresh_results["pilot_seed_disjoint"]["policies"]["planned"]["by_goal"][str(g)]
            if not (np.allclose(original["first_bounds"], a)
                    and np.allclose(reset_results["policies"]["planned"]["targets"][str(g)]["first_bounds"], b)):
                raise ValueError("Disagreement with individual panel scores")
            effect = a*old_weight[g] + b*(1-old_weight[g])
            writer.writerow([g, old[g,1]//14, new[g,1]//14, 100*a, 100*b, 100*effect, *(100*intervals[:,g])])


if __name__ == "__main__":
    def load_archive(path):
        with gzip.open(path,"rt") as f:
            return json.load(f)
    full = HERE.parent / "full_results"
    summarize(load_archive(HERE / "outcomes.json.gz"), load_archive(full / "fresh_command_times.json.gz"),
              load_archive(full / "fresh_tables.json.gz"), json.loads((HERE / "order.json").read_text()))
