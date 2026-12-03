"""Cross gate and motor inputs without changing executed actions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def audit_row(motor, exact, heading, true_key, visual_key, true_supported, visual_supported, target, remaining):
    true_center = 100 * np.asarray(true_key[:2])
    visual_center = 100 * np.asarray(visual_key[:2])
    near = np.linalg.norm(exact - target) <= 300
    visual_near = np.linalg.norm(visual_center - target) <= 300
    return dict(
        near=bool(near), visual_near=bool(visual_near),
        true_supported=bool(true_supported), visual_supported=bool(visual_supported),
        exact=motor.action(exact, heading, target, remaining),
        rounded=motor.action(true_center, 15 * true_key[2], target, remaining),
        visual=motor.action(visual_center, 15 * visual_key[2], target, remaining),
    )


def summarize(rows):
    counts = Counter(histories=len(rows))
    for row in rows:
        true_gate = row["near"] and not row["true_supported"]
        visual_gate = row["visual_near"] and not row["visual_supported"]
        counts.update(true_gate=int(true_gate), visual_gate=int(visual_gate),
                      both_gates=int(true_gate and visual_gate))
        if true_gate and row["exact"] >= 0:
            counts.update(oracle_actions=1, map_gate_closed=int(not visual_gate),
                          map_far=int(not row["visual_near"]),
                          map_route=int(row["visual_supported"]),
                          rounded_same=int(row["rounded"] == row["exact"]),
                          map_motor_same=int(row["visual"] == row["exact"]),
                          map_full_same=int(visual_gate and row["visual"] == row["exact"]))
    return counts


def posterior_support(keys, exact, yaw, target, graph_values, beliefs, arrival_steps, remaining):
    """Keep geographic support, filter support and modeled entry distinct."""
    location = 100 * keys[:, :2]
    heading_error = np.abs((15 * keys[:, 2] - yaw + 180) % 360 - 180)
    nearby = (np.linalg.norm(location - exact, axis=1) <= 100) & (heading_error <= 20)
    eligible = nearby & (np.linalg.norm(location - target, axis=1) <= 300) & (graph_values.max(axis=1) <= 0)
    arriving = eligible & (arrival_steps.min(axis=1) <= remaining)
    counts = Counter(oracle_histories=1, map_nearby=int(nearby.any()),
                     map_eligible=int(eligible.any()), map_entry=int(arriving.any()))
    for label, posterior in beliefs.items():
        for stage, mask in (("nearby", nearby), ("eligible", eligible), ("entry", arriving)):
            mass = float(posterior[mask].sum())
            counts[f"{label}_{stage}_positive"] = int(mass > 0)
            counts[f"{label}_{stage}_mass"] = mass
    return counts


def aggregate(folder, baseline_path):
    baseline = json.loads(baseline_path.read_text())
    reports = [json.loads(path.read_text()) for path in sorted(folder.glob("report_*.json"))]
    release, = {report["release"] for report in reports}
    assert {report["cohort"] for report in reports} == {baseline["cohort"]}
    by_key = {}
    counts = Counter()
    for report in reports:
        for row in report["rows"]:
            key = row["goal"], row["seed"], row["choice"]
            assert key not in by_key
            by_key[key] = row
    rows = []
    for old in baseline["rows"]:
        row = by_key.pop((old["goal"], old["seed"], old["choice"]))
        assert all(row[field] == old[field] for field in
                   ("trigger", "actions_sha256", "physical", "status", "worker"))
        stop = old["physical"]["times"][old["choice"]]
        expected = (128 if stop is None else stop) - row["trigger"]
        assert row["audit"]["histories"] == expected
        counts.update(row["audit"])
        if "belief_audit" in row:
            assert row["belief_audit"].get("oracle_histories", 0) == row["audit"].get("oracle_actions", 0)
            counts.update(row["belief_audit"])
        rows.append(row)
    assert not by_key
    return dict(release=release, cohort=baseline["cohort"], pooled=counts, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    print(json.dumps(aggregate(args.folder, args.baseline), indent=2))
