"""Reconcile transfer misses with executed trajectories from the same native start."""
import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BANK = "route_feedback/exploration_bank"
PANELS = {
    "development": {
        "aware": (f"{BANK}/native.json.gz", "bank_replacement"),
        "blind": (f"{BANK}/native.json.gz", "bank_blind"),
        "original": ("ordered_routes/expanded.json.gz", "transfer_ordered"),
        "tapes": ("visual_routes/native.json.gz", "visualroute_bypass"),
    },
    "replication": {
        "aware": (f"{BANK}/replication.json.gz", "bankfresh_replacement"),
        "blind": (f"{BANK}/replication.json.gz", "bankfresh_blind"),
        "original": (f"{BANK}/replication.json.gz", "bankfresh_original"),
        "tapes": ("visual_routes/replication.json.gz", "visualfresh_bypass"),
        "exact": ("anchor_routes/native.json.gz", "select"),
    },
}


def load_panel(paths):
    tables, inputs = {}, {}
    for label, (filename, policy) in paths.items():
        blob = (ROOT / filename).read_bytes()
        inputs[filename] = hashlib.sha256(blob).hexdigest()
        rows = [r for r in json.loads(gzip.decompress(blob))["records"] if r["policy"] == policy]
        for r in rows:
            if not r["issued"] or r["censored"] or r["times"][r["source"]] != 0:
                raise ValueError(f"Unresolved matched start in {filename}")
        table = {(r["block"], r["command"]): r for r in rows}
        if len(rows) != len(table) or len(table) != 256:
            raise ValueError(f"Incomplete 16-start, 16-command panel in {filename}")
        tables[label] = table
    for key, row in tables["aware"].items():
        if any((table[key]["seed"], table[key]["source"]) != (row["seed"], row["source"])
               for table in tables.values()):
            raise ValueError(f"Historical alternatives use a different start at {key}")
    return tables, inputs


def deadline_intervals(times):
    intervals = []
    for start, stop in ((0, 64), (64, 128), (128, 192), (192, 256)):
        intervals.append(dict(start_exclusive=start, stop_inclusive=stop,
                              at_risk=sum(t is None or t > start for t in times),
                              new_hits=sum(t is not None and start < t <= stop for t in times)))
    return intervals


def diagnose(paths):
    tables, inputs = load_panel(paths)
    aware = tables["aware"]
    eligible = [key for key, row in aware.items() if row["source"] != key[1]]
    misses, comparisons = [], {}
    for b, g in eligible:
        row = aware[b, g]
        if row["times"][g] is not None:
            continue
        rival = {h: aware[b, h]["times"][g] for h in range(16)
                 if h != g and aware[b, h]["times"][g] is not None}
        alternatives = {label: table[b, g]["times"][g] for label, table in tables.items() if label != "aware"}
        misses.append(dict(block=b, source=row["source"], target=g, elapsed=row["elapsed"],
                           rival_commands_and_arrival_times=rival, own_command_times=alternatives,
                           retrievals=row["retrievals"], fallback_steps=row["fallbacks"],
                           distinct_winners=row["distinct"]))
    for label, table in tables.items():
        own = [table[key]["times"][key[1]] for key in eligible]
        weak = [table[key]["times"][4] for key in eligible if key[1] == 4]
        rescued = sum(aware[key]["times"][key[1]] is None and table[key]["times"][key[1]] is not None
                      for key in eligible)
        lost = sum(aware[key]["times"][key[1]] is not None and table[key]["times"][key[1]] is None
                   for key in eligible)
        comparisons[label] = dict(all_deadlines=deadline_intervals(own), dg4_deadlines=deadline_intervals(weak),
                                  gained_from_aware=rescued, lost_from_aware=lost)
    return dict(inputs=inputs, eligible=len(eligible), misses=misses, comparisons=comparisons)


if __name__ == "__main__":
    print(json.dumps({name: diagnose(paths) for name, paths in PANELS.items()}, indent=2))
