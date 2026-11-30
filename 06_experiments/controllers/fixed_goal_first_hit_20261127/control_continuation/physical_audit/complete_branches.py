"""Combine the verified historical first actions and the four-start native branch packet."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from branch_conflicts import summarize
from hpc_runs.first_hit_control.physical_crossings import Atlas, file_hash, load_field


HERE = Path(__file__).resolve().parent
BRANCHES = HERE.parent / "historical_branches"


def read(path):
    return json.loads(path.read_text())


def atlas_status(labels, bin_xy, target):
    if bin_xy[0] < 0:
        return "unassessed"
    return "mapped_component" if labels[target] > 0 else "surveyed_outside"


def analyze(field_path):
    archive_path = HERE / "branch_conflicts.json"
    archive = read(archive_path)
    starts = {(s["source"], s["repeat"]): dict(s, action_winners={
        int(a): w for a, w in s["action_winners"].items()}) for s in archive["starts"]}
    if summarize(starts)["all_cases"] != archive["all_cases"]:
        raise ValueError("Archived action-panel totals do not reproduce")

    inputs = read(BRANCHES / "inputs.json")
    receipt = read(BRANCHES / "native_result/receipt.json")
    packet = BRANCHES / "native_result/results.json"
    native = read(packet)
    field_audit = HERE.parents[1] / "runtime/field_reuse_audit.json"
    binding = [read(BRANCHES / "submission.json")["files_sha256"],
               inputs["engine_plan_sha256"], inputs["donor_checkpoint"]]
    if (file_hash(packet) != receipt["files"]["results.json"] or not native["qualified"]
            or native["binding"] != binding or receipt["binding"] != binding
            or read(field_audit)["artifacts"]["checkpoint"]["sha256"] != binding[-1]):
        raise ValueError("Results, source and independently mapped checkpoint must agree")
    atlas = Atlas(load_field(field_audit, field_path, 16))
    rows = []
    target = 11
    for record in inputs["starts"]:
        source, repeat = record["source"], record["repeat"]
        registered = starts[source, repeat]
        if registered["initial_dg"] != record["initial"]["dg"] or registered["seed"] != record["seed"]:
            raise ValueError("Start metadata differs from the historical audit")
        post = {int(a): v["post"] for a, v in record["archived"].items()}
        controls = 0
        tested = [v for v in native["trials"] if (v["source"], v["repeat"]) == (source, repeat)]
        for trial in tested:
            a = trial["action"]
            if trial["physical_done"] or trial["initial"] != record["initial"] or trial["seed"] != record["seed"]:
                raise ValueError("Matched start or successor unavailable")
            if trial["positive_control"]:
                if trial["post"] != post[a] or trial["post"]["winner"] != [target]:
                    raise ValueError("Positive control did not reproduce the archived action")
                controls += 1
            elif a in post:
                raise ValueError("New branch duplicates an archived outcome")
            post[a] = trial["post"]
        if controls != 1 or len(tested) != 3 or set(post) != set(range(5)):
            raise ValueError("Incomplete first-action panel")
        for a, successor in sorted(post.items()):
            winners = successor["winner"]
            if len(winners) > 1:
                raise ValueError("Ambiguous native winner")
            winner = winners[0] if winners else None
            if registered["action_winners"].setdefault(a, winner) != winner:
                raise ValueError("Winner disagrees with the historical action audit")
            pose = np.array([record["initial"]["pose"], successor["pose"]])
            labels, bins, support = atlas.classify(pose)
            rows.append(dict(source=source, repeat=repeat, action=a, winner=winner,
                             initial_field=atlas_status(labels[0], bins[0], target),
                             successor_field=atlas_status(labels[1], bins[1], target),
                             occupancy=support.tolist(), components=labels[:, target].tolist(),
                             xy_displacement=float(np.linalg.norm(pose[1, :2] - pose[0, :2]))))
    combined = summarize(starts)
    return dict(archive_sha256=file_hash(archive_path), native_sha256=file_hash(packet),
                atlas_sha256=file_hash(field_path), actions_covered=sum(len(s["action_winners"]) for s in starts.values()),
                all_cases=combined["all_cases"], by_target=combined["by_target"], target=target, branches=rows,
                native_hit_endpoint_status=dict(Counter(r["successor_field"] for r in rows if r["winner"] == target)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field_path", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.field_path), indent=2, allow_nan=False))
