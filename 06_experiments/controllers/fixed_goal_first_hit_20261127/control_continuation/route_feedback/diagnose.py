"""Identify what compact native records prove about failed full-time route transfers."""
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PACKETS = (
    "ordered_routes/expanded.json.gz",
    "planner_reentry/native.json.gz",
    "directed_then_recall/native.json.gz",
    "competing_outcomes/native.json.gz",
)


def summary(goal=4):
    records = []
    for path in PACKETS:
        with gzip.open(BASE / path, "rt") as stream:
            records.extend(json.load(stream)["records"])
    queries = [r for r in records if r["policy"] == "transfer_ordered"
               and r["command"] == goal and r["source"] != goal]
    if len(queries) != 15 or len({q["block"] for q in queries}) != 15:
        raise ValueError("Expected 15 noninitial requests from distinct matched starts")

    misses = []
    for q in queries:
        if q["times"][goal] is not None:
            continue
        if not q["issued"] or q["elapsed"] != 256 or q["censored"]:
            raise ValueError("An unobserved endpoint or short horizon prevents the timeout inference")
        # Each successful selection predicts the requested goal by the remaining
        # deadline. A nonterminal timeout implies some predicted successor of
        # every selected prefix disagreed, including the last selected suffix.
        selected = q["retrievals"] - q["fallbacks"]
        replay_steps = q["elapsed"] - q["fallbacks"]
        if not 0 <= selected <= replay_steps <= q["elapsed"]:
            raise ValueError("Inconsistent route counts")
        edges = {tuple(edge) for edge in q["edges"]}
        vertices = {q["source"]} | {w for edge in edges for w in edge}
        # In a walk compressed over adjacent equal labels, every distinct
        # directed edge requires at least one transition. Silence is a label.
        minimum_reentries = len(edges) + 1 - len(vertices)
        key = (q["block"], q["seed"], q["source"])
        alternatives = [r for r in records if (r["block"],r["seed"],r["source"]) == key
                        and r["command"]==goal and r["issued"] and r["times"][goal] is not None]
        witness = min(((r["times"][goal],r["policy"]) for r in alternatives), default=None)
        misses.append(dict(block=q["block"], seed=q["seed"], replay_steps=replay_steps,
                           failed_selections=selected, fallbacks=q["fallbacks"],
                           activations=q["distinct"], minimum_label_reentries=minimum_reentries,
                           same_command_witness=witness))
    return dict(goal=goal, queries=len(queries), misses=misses,
                failed_selections=sum(r["failed_selections"] for r in misses),
                replayed_actions=sum(r["replay_steps"] for r in misses),
                fallback_actions=sum(r["fallbacks"] for r in misses))


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
