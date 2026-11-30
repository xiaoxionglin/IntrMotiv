"""Identify start/goal pairs admitting both encounter orders on third-command paths."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from .field_cue_lookup import digest, read_events


def first(left, right):
    if left["outcome"] == "hit" and right["outcome"] == "hit":
        return int(left["observed_time"]) < int(right["observed_time"])
    if left["outcome"] == "hit":
        return True
    if right["outcome"] == "hit":
        return False
    return None


def interval(left, right):
    witnessed = first(left, right)
    if witnessed is not None:
        return (int(witnessed),) * 2
    if left["outcome"] == right["outcome"] == "absent_by_deadline":
        return (0, 0)
    if left["outcome"] in ("terminal_unknown", "unissued"):
        return (0, 1)
    raise ValueError("An own or rival command stopped without its winner or known censor")


def analyze(original, stationary):
    a, b = map(read_events, (original, stationary))
    a_source = {k[1:]:r for k,r in a.items() if k[0] == "source"}
    b_source = {k[1:]:r for k,r in b.items() if k[0] == "source"}
    if a_source != b_source:
        raise ValueError("Paired cohorts have different baseline events")
    library = dict(ppo=a_source, finite={k[1:]:r for k,r in a.items() if k[0] == "first_hit"},
                   stationary={k[1:]:r for k,r in b.items() if k[0] == "first_hit"})
    sources = sorted({s for s, _, _, _ in a_source})
    if any(len(rows) != len(sources)*3*16*16 for rows in library.values()):
        raise ValueError("Expected complete start × command × target rows in each input panel")
    counts = Counter()
    scores = Counter()
    for source in sources:
        goals = sorted(set(range(16)) - {source})
        for rep in range(3):
            for g, c in combinations(goals, 2):
                orders = set()
                for rows in library.values():
                    for h in set(goals)-{g,c}:
                        w = first(rows[source,rep,h,g], rows[source,rep,h,c])
                        if w is not None:
                            orders.add(w)
                stratum = ("neither","one","both")[len(orders)]
                counts[stratum] += 1
                for goal, rival in ((g,c),(c,g)):
                    for name, rows in library.items():
                        own = interval(rows[source,rep,goal,goal], rows[source,rep,goal,rival])
                        alt = interval(rows[source,rep,rival,goal], rows[source,rep,rival,rival])
                        for panel in (stratum, "all"):
                            for group in (str(goal), "all"):
                                k = (panel,name,group)
                                scores[k,"n"] += 1
                                scores[k,"lo"] += own[0] - alt[1]
                                scores[k,"hi"] += own[1] - alt[0]
    output = [dict(panel=panel, policy=name,goal=group,pairs=n,
                   lower=scores[k,"lo"]/n, upper=scores[k,"hi"]/n)
              for (k,metric),n in scores.items() if metric=="n" for panel,name,group in [k]]
    return dict(sources=sources, inputs={p.name+":"+p.parent.name:digest(p) for p in (original,stationary)},
                source_sha256=digest(Path(__file__)), unordered_pair_counts=dict(counts), contrasts=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original","stationary","output"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    result = analyze(args.original, args.stationary)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
