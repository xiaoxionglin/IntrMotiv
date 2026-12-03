"""Score paired visual and privileged pose access to the exact-entry graph."""
from collections import Counter
import json

import numpy as np

from score_belief_control import run as score_original
from score_branch_control import summarize_command
from score_route_order import digest, read_packet


def trace_summary(trace):
    counts = Counter(row["status"] for row in trace)
    return dict(decisions=len(trace), unknown=counts["unknown"], no_route=counts["no_route"],
                supported=counts["supported"], exact_mass_sum=sum(t["exact_mass"] for t in trace),
                spatial_mass_sum=sum(t["spatial_mass"] for t in trace),
                value_sum=sum(t.get("value", 0.) for t in trace),
                regret_sum=sum(t.get("regret", 0.) for t in trace),
                suboptimal=sum(t.get("regret", 0.) > 1e-10 for t in trace),
                fallback=sum(t["fallback"] for t in trace))


def run(root, goal, seed, variant="event_localization"):
    baseline = score_original(root, goal, seed)
    binding = [digest(root / f"{variant}_native_r1.sha256"), *baseline["binding"][1:]]
    reference_binding = [digest(root / "arrival_events_native_r1.sha256"), *baseline["binding"][1:]]
    paths = read_packet(root / variant / f"{goal}_{seed}", binding)
    original = read_packet(root / "arrival_events" / f"{goal}_{seed}", reference_binding)[-2:]
    candidate = {"event_localization": "arrival_events_pose_graph", "heading_support": "heading_support_graph",
                 "tight_endpoint": "tight_endpoint_graph"}[variant]
    modes = ("arrival_events_graph", candidate)
    assert [(p["mode"], p["choice"]) for p in paths] == [(mode, choice) for mode in modes for choice in (0, 1)]
    assert [{k: v for k, v in p.items() if k != "localization"} for p in paths[:2]] == original
    points = [t["position"] for t in json.loads((root / "physical_panel.json").read_text())[goal]["targets"]]
    result = []
    for path in paths:
        control = original[path["choice"]]
        row = dict(mode=path["mode"], choice=path["choice"], times=path["physical"]["times"],
                   changed_actions=sum(a != b for a, b in zip(path["actions"], control["actions"])),
                   **summarize_command(path, points))
        if "localization" in path:
            samples = path["localization"]
            assert len(samples) == len(path["actions"])
            visits = [t for t in row["times"] if t is not None]
            stop = min(visits, default=len(samples))
            row["visited"] = dict(first16=trace_summary(samples[:min(16, stop)]),
                                  before_either=trace_summary(samples[:stop]))
        if variant == "tight_endpoint":
            from score_endpoint_precision import outcome

            row["precision"] = outcome(np.asarray(path["position"]), np.asarray(points[path["choice"]]))
        result.append(row)
    return dict(binding=binding, baseline_parity=True, rows=result)
