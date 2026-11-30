"""Verify the archived command-level data and export landmark-level decisions and failures."""
import csv
import gzip
import json
from pathlib import Path

from score import score

HERE = Path(__file__).resolve().parent


def order_parts(rows, source, goal):
    """Split the matched command contrast at the observed blind ordering probability."""
    paths = {(r["policy"], r["command"]): r for r in rows}

    def before(row, rival):
        target_time, rival_time = row["times"][goal], row["times"][rival]
        if target_time is None and rival_time is None and (
                not row["issued"] or row["censored"] or row["elapsed"] != 256):
            raise ValueError("A blind comparison has unidentified order")
        return int(target_time is not None and (rival_time is None or target_time < rival_time))

    promotion = suppression = 0
    for rival in set(range(16)) - {source, goal}:
        neutral = before(paths["blind", goal], rival)
        if neutral != before(paths["blind", rival], rival):
            raise ValueError("Command changed blind ordering")
        promotion += before(paths["planned", goal], rival) - neutral
        suppression += neutral - before(paths["planned", rival], rival)
    return promotion, suppression


def summarize():
    with gzip.open(HERE / "outcomes.json.gz", "rt") as data:
        blocks = {int(key): rows for key, rows in json.load(data).items()}
    verified = json.loads(json.dumps(score(blocks)))
    if verified != json.loads((HERE / "order.json").read_text()):
        raise ValueError("Archived commands disagree with the native scorer")

    with (HERE / "per_landmark.csv").open("w", newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(["DG", "eligible", "issued", "planned_arrivals", "planned_observed_misses",
                         "planned_unknown", "blind_arrivals", "other_command_witnesses",
                         "own_command_only_witnesses", "unwitnessed",
                         "planned_mean_decisions_lower", "planned_mean_decisions_upper",
                         "blind_mean_decisions_lower", "blind_mean_decisions_upper",
                         "planned_order_pp_lower", "planned_order_pp_upper",
                         "seed_interval_pp_low", "seed_interval_pp_high",
                         "target_vs_blind_order_pp", "blind_vs_rival_order_pp"])
        for goal in range(16):
            planned, blind = (verified["policies"][p]["targets"][str(goal)] for p in ("planned", "blind"))
            misses = 0
            witnesses = 0
            own_only = 0
            promotion = suppression = 0
            for block, rows in blocks.items():
                if block % 16 == goal:
                    continue
                above_blind, below_blind = order_parts(rows, block % 16, goal)
                promotion += above_blind
                suppression += below_blind
                own = next(r for r in rows if r["policy"] == "planned" and r["command"] == goal)
                misses += int(own["issued"] and not own["censored"] and own["times"][goal] is None)
                alternate = any(r["command"] not in (goal, block % 16) and r["times"][goal] is not None
                                for r in rows)
                witnesses += alternate
                own_only += int(not alternate and any(r["command"] == goal and r["times"][goal] is not None
                                                      for r in rows))
            unknown = planned["eligible"] - planned["hits"] - misses
            comparisons = planned["comparisons"]
            if abs((promotion + suppression)/comparisons - planned["first_bounds"][0]) > 1e-12:
                raise ValueError("Blind decomposition did not reproduce the matched effect")
            writer.writerow([goal, planned["eligible"], planned["issued"], planned["hits"], misses, unknown,
                             blind["hits"], witnesses, own_only, planned["eligible"] - witnesses - own_only,
                             *planned["time_bounds"], *blind["time_bounds"],
                             *(100 * v for v in planned["first_bounds"] + planned["bootstrap95"]),
                             100*promotion/comparisons, 100*suppression/comparisons])


if __name__ == "__main__":
    summarize()
