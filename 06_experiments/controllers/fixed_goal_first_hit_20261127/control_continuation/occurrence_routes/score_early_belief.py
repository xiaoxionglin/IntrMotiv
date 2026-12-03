"""Verify exact baseline parity and score the native tie-break comparison."""
import argparse
import json
from pathlib import Path

from score_belief_control import run as score_original
from score_branch_control import summarize_command
from score_route_order import digest, read_packet


def run(root, goal, seed, variant="early", *, pilot_from_lookahead=False):
    if variant in ("event_localization", "heading_support", "tight_endpoint"):
        from score_event_localization import run as score_event_variant
        return score_event_variant(root, goal, seed, variant)
    baseline = score_original(root, goal, seed)
    references = read_packet(root / "pose_belief" / f"{goal}_{seed}", baseline["binding"])
    if variant == "shared_turns":
        original = references[:2]
        release, output, candidate = "shared_turns_native_r1", "shared_turns", "shared_turns_graph"
    elif variant == "visual_shared_turns":
        original = references[-2:]
        release, output, candidate = "visual_shared_turns_r1", "visual_shared_turns", "visual_shared_turns_graph"
    elif variant == "lookahead":
        original = references[-2:]
        release, output, candidate = "lookahead_native_r1", "lookahead", "lookahead_graph"
    elif variant == "arrival_events":
        original = references[-2:]
        release, output, candidate = "arrival_events_native_r1", "arrival_events", "arrival_events_graph"
    elif variant == "arrival_slack":
        original = references[-2:]
        release, output, candidate = "arrival_slack_native_r1", "arrival_slack", "arrival_slack_graph"
    elif variant == "retry_risk":
        original = references[-2:]
        release, output, candidate = "retry_risk_native_r1", "retry_risk", "retry_risk_graph"
    elif variant == "target_only":
        original = references[-2:]
        release, output, candidate = "target_only_native_r1", "target_only", "target_only_graph"
    else:
        original = references[-2:]
        release = "early_belief_r2" if variant == "early" else "compatible_belief_r1"
        output, candidate = f"{variant}_belief", f"{variant}_belief_graph"
    reuse_pilot = pilot_from_lookahead and (goal, seed) == (13, 847000)
    if reuse_pilot:
        if variant != "visual_shared_turns":
            raise ValueError("Only the visual shared-turn comparison can reuse the lookahead pilot")
        release, output = "lookahead_native_r1", "lookahead"
    binding = [digest(root / f"{release}.sha256"), *baseline["binding"][1:]]
    paths = read_packet(root / output / f"{goal}_{seed}", binding)
    modes = (original[0]["mode"], candidate)
    if reuse_pilot:
        modes = (original[0]["mode"], "lookahead_graph", candidate)
    elif variant == "lookahead":
        modes += ("visual_shared_turns_graph",)
    elif variant == "arrival_slack":
        modes += ("arrival_slack_retry_graph",)
    elif variant == "arrival_events":
        modes = (original[0]["mode"], "arrival_slack_graph", candidate)
    assert [(p["mode"], p["choice"]) for p in paths] == [(mode, choice) for mode in modes for choice in (0, 1)]
    assert original == paths[:2]
    if variant == "arrival_events":
        earlier_binding = [digest(root / "arrival_slack_native_r1.sha256"), *baseline["binding"][1:]]
        earlier = read_packet(root / "arrival_slack" / f"{goal}_{seed}", earlier_binding)
        assert earlier[:4] == paths[:4]
    if reuse_pilot:
        paths = paths[:2] + paths[-2:]
    points = [t["position"] for t in json.loads((root / "physical_panel.json").read_text())[goal]["targets"]]
    assert all(p["position"][0] == paths[0]["position"][0] for p in paths)
    if variant == "compatible":
        paths.extend(references[2:4])
    return dict(binding=binding, baseline_parity=True, rows=[
        dict(mode=p["mode"], choice=p["choice"], times=p["physical"]["times"],
             changed_actions=sum(a != b for a, b in zip(p["actions"], original[p["choice"]]["actions"])),
             **({"retry_adjustments": len(p["retry_adjustments"])} if "retry_adjustments" in p else {}),
             **summarize_command(p, points)) for p in paths
    ])


def panel(root, variant="early", *, pilot_from_lookahead=False):
    packets = [run(root, goal, seed, variant, pilot_from_lookahead=pilot_from_lookahead)
               for seed in range(847000, 847004) for goal in range(16)]
    return dict(packets=packets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("goal", type=int, nargs="?", choices=range(16))
    parser.add_argument("seed", type=int, nargs="?")
    parser.add_argument("--variant", choices=("early", "compatible", "shared_turns", "visual_shared_turns",
                                             "lookahead", "target_only", "retry_risk", "arrival_slack", "arrival_events",
                                             "event_localization", "heading_support", "tight_endpoint"),
                        default="early")
    parser.add_argument("--pilot-from-lookahead", action="store_true")
    args = parser.parse_args()
    if (args.goal is None) != (args.seed is None):
        parser.error("Provide both a goal and seed, or neither to score the panel")
    options = dict(pilot_from_lookahead=args.pilot_from_lookahead)
    if args.goal is None:
        result = panel(args.root, args.variant, **options)
    else:
        result = run(args.root, args.goal, args.seed, args.variant, **options)
    print(json.dumps(result, indent=2))
