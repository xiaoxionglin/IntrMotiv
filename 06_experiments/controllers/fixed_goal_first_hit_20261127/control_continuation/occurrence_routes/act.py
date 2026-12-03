"""Execute matched occurrence commands with the authenticated frozen DMLab worker."""
import argparse
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from bank import OccurrenceBank
from rollout import arrival, drive
from route_order import first_region, selected_suffix, target_first_table, zone
from score import tapes
from target import with_occurrence


def run(root, goal, seed, *, audit=False, visual_origin=False, pose_graph=False, branch_replica=None,
        pose_belief=False, prototype_graph=False, early_belief=False, compatible_belief=False,
        shared_turns=False, visual_shared_turns=False, lookahead=False, spread_replica=None,
        target_only=False, retry_risk=False, arrival_slack=False, arrival_events=False, event_localization=False, heading_support=False,
        endpoint_prospective=False, tight_endpoint=False, endpoint_memory=False, endpoint_memory_split=False):
    if not 847000 <= seed < 847016:
        raise ValueError("Unregistered reset seed")
    if endpoint_prospective:
        from endpoint_prospective import CONFIRMATION_SEEDS, PARITY_SEED, start_digest

        if seed != PARITY_SEED and seed not in CONFIRMATION_SEEDS:
            raise ValueError("Reset is outside the frozen confirmation cohort")
    member_release = root.parent / "membership_prospective_all_20261201_r1"
    subprocess.run(["sha256sum", "--quiet", "-c", "release.sha256"], cwd=member_release, check=True)
    manifest = ("endpoint_memory_split_native_r1.sha256" if endpoint_memory_split else
                "endpoint_memory_native_r1.sha256" if endpoint_memory else
                "tight_endpoint_native_r1.sha256" if tight_endpoint else
                "endpoint_prospective_native_r1.sha256" if endpoint_prospective else
                "heading_support_native_r1.sha256" if heading_support else
                "event_localization_native_r1.sha256" if event_localization else
                "arrival_events_native_r1.sha256" if arrival_events else
                "arrival_slack_native_r1.sha256" if arrival_slack else
                "retry_risk_native_r1.sha256" if retry_risk else
                "target_only_native_r1.sha256" if target_only else
                "spread_execution_r1.sha256" if spread_replica is not None else
                "lookahead_native_r1.sha256" if lookahead else
                "visual_shared_turns_r1.sha256" if visual_shared_turns else
                "shared_turns_native_r1.sha256" if shared_turns else
                "compatible_belief_r1.sha256" if compatible_belief else
                "early_belief_r2.sha256" if early_belief else
                "prototype_graph.sha256" if prototype_graph else "pose_belief.sha256" if pose_belief else
                "branch_control.sha256" if branch_replica is not None else
                "pose_graph.sha256" if pose_graph else "visual_origin.sha256" if visual_origin else
                "route_order.sha256" if audit else "execution.sha256")
    subprocess.run(["sha256sum", "--quiet", "-c", manifest], cwd=root, check=True)
    spec = importlib.util.spec_from_file_location(
        "occurrence_source_worker", root.parent / "action_model_native_20261130_r1/worker.py"
    )
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, plan, _, _ = table.environment()
    sys.path.insert(0, str(member_release))
    from membership import MembershipRoutes
    from policy import future_hits
    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes

    target_entry = json.loads((root / "physical_panel.json").read_text())[goal]
    targets = target_entry["targets"]
    if target_entry["goal"] != goal or len(targets) != 2:
        raise ValueError("This DG has no registered pair of occurrences")
    points = [t["position"] for t in targets]
    if np.linalg.norm(np.subtract(*points)) <= 400:
        raise ValueError("Physical command neighborhoods overlap")
    packets = [data for _, data in tapes(root)]
    library = OccurrenceBank(packets, MembershipRoutes)
    pose_model = None
    turn_model = None
    models = {}
    coverage_arms = {}
    branch_receipt = None
    localizer = None
    lookahead_observation = lookahead_transitions = None
    prototypes = None
    target_views = None
    retry_model = None
    event_model = None
    event_arms = {}
    belief_projection = {}
    memory_binding = []
    heading_model = None
    if pose_belief:
        from recover import projection_inputs
        from collect_branches import training_tapes
        from pose_support import pose_key
        from pose_belief import PoseBelief
        from pose_control import PoseModel

        capture = root.parent / "occurrence_projection_20261203_r1"
        visual = training_tapes(capture)
        archived = training_tapes(root)
        for a, b in zip(archived, visual, strict=True):
            for key in ("key", "actions", "position", "rotation"):
                if not np.array_equal(a[key], b[key]):
                    raise ValueError(f"Visual localization tape differs in {key}")
        pose_model = PoseModel(archived)
        localizer = PoseBelief(visual, pose_key)
        assert pose_model.index == localizer.index
        if arrival_events or event_localization or heading_support or endpoint_prospective or tight_endpoint or endpoint_memory:
            from arrival_events import ArrivalEvents

            event_model = ArrivalEvents(pose_model, archived)
        if endpoint_memory:
            from score_endpoint_replay import collection_binding, load_supplements

            collection = root.parent / "occurrence_endpoint_replay_20261203_r2"
            memory_binding = collection_binding(collection)
            qualification = json.loads((collection / "endpoint_replay.json").read_text())
            assert qualification["decisions_per_arm"] == 4096 and qualification["fresh_commands"] == 242
            for arm, additions in load_supplements(collection).items():
                if endpoint_memory_split and arm != "uniform":
                    continue
                name = f"{arm}_memory_graph"
                planning_graph = PoseModel(archived + additions)
                inference = PoseBelief(visual + additions, pose_key)
                assert planning_graph.index == inference.index
                coverage_arms[name] = (planning_graph, inference)
                event_arms[name] = ArrivalEvents(planning_graph, archived + additions)
            if endpoint_memory_split:
                from align_belief import align_belief

                augmented, augmented_localizer = coverage_arms["uniform_memory_graph"]
                coverage_arms["uniform_planner_only"] = (augmented, localizer)
                coverage_arms["uniform_localizer_only"] = (pose_model, augmented_localizer)
                event_arms["uniform_planner_only"] = event_arms["uniform_memory_graph"]
                event_arms["uniform_localizer_only"] = event_model
                belief_projection["uniform_planner_only"] = align_belief(localizer.index, augmented.index)
                belief_projection["uniform_localizer_only"] = align_belief(augmented_localizer.index, pose_model.index)
        if heading_support:
            from heading_backoff import HeadingBackoff

            heading_model = ArrivalEvents(pose_model, archived, heading_support=HeadingBackoff(archived))
        if event_localization:
            from event_localization import LocalizationTrace, known_index, pose_decision
        if retry_risk or arrival_slack:
            from stall_observation import RetryRisk, normalized_views

            retry_model = RetryRisk(visual)
        if spread_replica is not None:
            from score_spread import verify

            collection = root.parent / "occurrence_spread_20261203_r1"
            for name, additions in verify(collection, spread_replica).items():
                planning_graph = PoseModel(archived + additions)
                inference = PoseBelief(visual + additions, pose_key)
                assert planning_graph.index == inference.index
                coverage_arms[f"{name}_graph"] = (planning_graph, inference)
        if shared_turns or visual_shared_turns or lookahead:
            from shared_turns import SharedTurns

            turn_model = SharedTurns(archived)
        if lookahead:
            from belief_lookahead import observation_backup, observation_kernel

            lookahead_observation = observation_kernel(localizer)
            lookahead_transitions = turn_model.extend_filter(localizer)
        if prototype_graph:
            from score_visual_graph import select_views
            from visual_graph import VisualGraph, prototype_prefix

            examples = np.concatenate([t["projection_input"][:-1] for t in visual])
            prototypes = VisualGraph(visual, prototype_prefix(examples, 512))
            _, target_views, _ = next(select_views(list(tapes(capture)), [target_entry]))
    if pose_graph and not pose_belief:
        from pose_control import PoseModel

        if branch_replica is None:
            pose_model = PoseModel(packets)
        else:
            branch_work = root.parent / "occurrence_branches_20261203_r1"
            sys.path.insert(0, str(branch_work))
            from score_branches import read_replica
            from collect_branches import training_tapes

            arms = read_replica(branch_work, [table.digest(branch_work / "release.sha256"),
                                             table.digest(root / "release.sha256")], branch_replica)
            archived = training_tapes(root)
            models = {"base_graph": PoseModel(archived), **{
                f"{arm}_graph": PoseModel(archived + supplement) for arm, supplement in arms.items()
            }}
            branch_receipt = table.digest(branch_work / f"replica_{branch_replica}/receipt.json")
    visual_routes = None
    if visual_origin:
        from recover import projection_inputs
        from label_projection import normalized

        capture = root.parent / "occurrence_projection_20261203_r1"
        visual = []
        for primary, (_, captured) in zip(packets, tapes(capture), strict=True):
            for key in ("key", "actions", "position", "rotation"):
                if not np.array_equal(primary[key], captured[key]):
                    raise ValueError(f"Visual origin tape differs in {key}")
            visual.append(captured["projection_input"][:-1].astype(np.float32))
        original = library.routes
        visual_routes = MembershipRoutes(normalized(np.concatenate(visual)), original.state,
                                         original.action, original.next_winner, library.terminal, 16)
    regions = times = None
    if audit:
        starts = np.concatenate([p["position"][:-1, :2] for p in packets])
        regions, times = first_region(zone(starts, points), zone(library.next_position, points), library.terminal)
    with np.load(member_release / "corrected.npz") as fit:
        fallback = fit["planned_action"]
    output = ("endpoint_memory_split" if endpoint_memory_split else
              "endpoint_memory" if endpoint_memory else
              "tight_endpoint" if tight_endpoint else
              "endpoint_prospective" if endpoint_prospective else
              "heading_support" if heading_support else
              "event_localization" if event_localization else
              "arrival_events" if arrival_events else "arrival_slack" if arrival_slack else "retry_risk" if retry_risk else "target_only" if target_only else "spread_execution" if coverage_arms else
              "lookahead" if lookahead else "visual_shared_turns" if visual_shared_turns else
              "shared_turns" if shared_turns else "compatible_belief" if compatible_belief else
              "early_belief" if early_belief else
              "prototype_graph" if prototype_graph else "pose_belief" if pose_belief else "pose_graph" if pose_graph else "visual_origin" if visual_origin
              else "route_order" if audit else "execution")
    destination = (root / "branch_control" / f"{branch_replica}_{goal}_{seed}"
                   if branch_replica is not None else
                   root / output / f"{spread_replica}_{goal}_{seed}" if spread_replica is not None else
                   root / output / f"{goal}_{seed}")
    destination.parent.mkdir(exist_ok=True)
    binding = [table.digest(root / manifest), table.digest(root / "physical_panel.json"),
               table.digest(member_release / "release.sha256"), goal, seed]
    if branch_receipt is not None:
        binding.extend((branch_replica, branch_receipt))
    if visual_origin or pose_belief:
        binding.append(table.digest(capture / "release.sha256"))
    if spread_replica is not None:
        binding.extend((spread_replica, table.digest(collection / f"replica_{spread_replica}/receipt.json")))
    binding.extend(memory_binding)
    if destination.exists():
        engine.authenticated_packet(destination, binding)
        return

    def execute(api, adapter, evaluator):
        paths = []
        signature = None

        def verify_start(current):
            nonlocal signature
            if signature is None:
                signature = current
            elif not evaluator._same_signature(signature, current):
                raise ValueError("Physical or recurrent reset differs between policies")

        modes = ([("physical", choice) for choice in (0, 1)] +
                 [("target_first", choice) for choice in (0, 1)]) if audit else [
                     ("identity", 0), ("sensory", 0), ("sensory", 1), ("physical", 0), ("physical", 1),
                 ]
        if visual_origin:
            modes = [(mode, choice) for mode in ("target_first", "visual_origin") for choice in (0, 1)]
        if pose_graph:
            modes = [(mode, choice) for mode in ("target_first", "pose_graph") for choice in (0, 1)]
        if pose_belief:
            if endpoint_memory:
                names = ("arrival_events_graph", *event_arms)
            elif tight_endpoint:
                names = ("arrival_events_graph", "tight_endpoint_graph")
            elif endpoint_prospective:
                names = ("arrival_events_graph",)
            elif heading_support:
                names = ("arrival_events_graph", "heading_support_graph")
            elif event_localization:
                names = ("arrival_events_graph", "arrival_events_pose_graph")
            elif arrival_events:
                names = ("belief_graph", "arrival_slack_graph", "arrival_events_graph")
            elif arrival_slack:
                names = ("belief_graph", "arrival_slack_graph", "arrival_slack_retry_graph")
            elif retry_risk:
                names = ("belief_graph", "retry_risk_graph")
            elif target_only:
                names = ("belief_graph", "target_only_graph")
            elif coverage_arms:
                names = ("belief_graph", *coverage_arms)
            elif lookahead:
                names = ("belief_graph", "lookahead_graph", "visual_shared_turns_graph")
            elif visual_shared_turns:
                names = ("belief_graph", "visual_shared_turns_graph")
            elif shared_turns:
                names = ("pose_graph", "shared_turns_graph")
            elif compatible_belief:
                names = ("belief_graph", "compatible_belief_graph")
            elif early_belief:
                names = ("belief_graph", "early_belief_graph")
            elif prototype_graph:
                names = ("visual_graph", "prototype_graph")
            else:
                names = ("pose_graph", "visual_graph", "belief_graph")
            modes = [(mode, choice) for mode in names for choice in (0, 1)]
        if models:
            modes = [(mode, choice) for mode in models for choice in (0, 1)]
        original_routes = library.routes
        for mode, choice in modes:
            library.routes = visual_routes if mode == "visual_origin" else original_routes
            path_plans = []
            pose_fallback = []
            policy = None
            prototype_mode = mode == "prototype_graph"
            filtered = mode in ("belief_graph", "early_belief_graph", "compatible_belief_graph",
                                "visual_shared_turns_graph", "lookahead_graph", "target_only_graph", "retry_risk_graph",
                                "arrival_slack_graph", "arrival_slack_retry_graph",
                                "arrival_events_graph", "heading_support_graph",
                                "tight_endpoint_graph") or mode in coverage_arms
            position_free = filtered or mode == "visual_graph" or prototype_mode
            belief = None
            previous_visual = None
            retry_adjustments = []
            values = None
            moments = None
            pose_event = mode == "arrival_events_pose_graph"
            model, current_localizer = coverage_arms.get(
                mode, (models.get(mode, pose_model if mode == "pose_graph" or position_free or pose_event else None), localizer)
            )
            if mode in ("shared_turns_graph", "visual_shared_turns_graph", "lookahead_graph"):
                model = turn_model
            flags = prototypes.regions(target_views) if prototype_mode else None
            avoid_rival = mode != "target_only_graph"
            use_slack = mode in ("arrival_slack_graph", "arrival_slack_retry_graph")
            use_retry = mode in ("retry_risk_graph", "arrival_slack_retry_graph")
            trace = LocalizationTrace(pose_model) if event_localization and position_free else None
            project_belief = belief_projection.get(mode)
            if mode in event_arms:
                event_graph, values = event_arms[mode].solve(points, choice, arrival_slack=True)
            elif mode == "tight_endpoint_graph":
                event_graph, values = event_model.solve(points, choice, arrival_slack=True, target_radius=100)
            elif mode == "heading_support_graph":
                event_graph, values = heading_model.solve(points, choice, arrival_slack=True)
            elif mode == "arrival_events_graph" or pose_event:
                event_graph, values = event_model.solve(points, choice, arrival_slack=True)
            elif prototype_mode and flags is not None:
                policy, values = prototypes.dynamics.solve_regions(flags, choice)
            elif model is not None and not prototype_mode:
                options = {"arrival_slack": True} if use_slack else {}
                policy, values = model.solve(points, choice, avoid_rival=avoid_rival, **options)
                if mode == "early_belief_graph":
                    _, moments = model.arrival_moments(policy, values, prefer_early=True)
                if mode == "lookahead_graph":
                    from pose_support import zone as pose_zones

                    flags = pose_zones(model.position, points, model.width, choice)
                    continuation_q = [model.action_values(value) for value in values[:-1]]

            def graph_action(xy, yaw, remaining, fallback_action):
                if pose_event:
                    node = known_index(pose_model, xy, yaw)
                    decision = pose_decision(event_graph.action_values(values[remaining - 1]), node)
                else:
                    decision = model.lookup(xy, yaw, remaining, policy)
                pose_fallback.append(decision < 0)
                return fallback_action if decision < 0 else decision
            last_retrieval = 0

            def observe_plan(routes, step):
                nonlocal last_retrieval
                if routes.retrievals != last_retrieval:
                    last_retrieval = routes.retrievals
                    path_plans.append(dict(step=step, predicted=selected_suffix(routes, choice, regions, times)))

            if mode != "identity" and model is None:
                library.routes.times = with_occurrence(
                    library.identity_times, library.winner, library.terminal, goal,
                    library.label(targets, choice, "physical" if mode in ("target_first", "visual_origin") else mode), future_hits,
                )
            if mode in ("target_first", "visual_origin"):
                library.routes.times = target_first_table(library.routes.times, goal, choice, regions, times)
            context = projection_inputs(api["actor"]) if mode == "visual_origin" or position_free else nullcontext()
            if position_free and not prototype_mode:
                update_belief = (current_localizer.update_compatible if mode == "compatible_belief_graph"
                                 else current_localizer.update)
            with context as buffer:
                def current_visual():
                    return normalized(buffer.pop().astype(np.float32)[None])[0]

                def visual_action(previous_action, remaining, fallback_action):
                    nonlocal belief, previous_visual
                    visual = buffer.pop().astype(np.float32)
                    risk = None
                    if use_retry:
                        observed = normalized_views(visual)
                        risk = retry_model.estimate(previous_visual, observed, previous_action)
                        previous_visual = observed
                        if risk is not None:
                            retry_adjustments.append(len(pose_fallback))
                    if prototype_mode:
                        decision = -1 if flags is None else prototypes.belief_action(
                            visual, values[remaining - 1], flags)
                    else:
                        emission = current_localizer.likelihood(current_localizer.visual_candidates(visual)[0])
                        belief = update_belief(emission, belief if filtered else None, previous_action)
                        if mode in event_arms:
                            planning_belief = belief if project_belief is None else project_belief(belief)
                            decision = event_arms[mode].belief_action(planning_belief, event_graph, values[remaining - 1])
                        elif mode in ("arrival_events_graph", "heading_support_graph", "tight_endpoint_graph"):
                            decision = event_model.belief_action(belief, event_graph, values[remaining - 1])
                        elif mode == "lookahead_graph" and remaining >= 2:
                            q = observation_backup(belief, lookahead_transitions, lookahead_observation,
                                                   flags, choice, continuation_q[remaining - 2])[0]
                            decision = int(q.argmax()) if q.max() > 0 else -1
                        else:
                            decision = model.belief_action(
                                belief, values[remaining - 1], points, choice,
                                arrival_moment=None if moments is None else moments[remaining - 1],
                                avoid_rival=avoid_rival, retry_risk=risk,
                            )
                    pose_fallback.append(decision < 0)
                    return fallback_action if decision < 0 else decision

                def observe_localization(xy, yaw, remaining, action):
                    trace.observe(xy, yaw, belief, event_graph.action_values(values[remaining - 1]),
                                  action, pose_fallback[-1])

                path = drive(api, library, state_codes, goal, fallback, seed, common_start=verify_start,
                             route_observer=observe_plan if audit else None,
                             route_feature=current_visual if mode == "visual_origin" else None,
                             pose_action=graph_action if pose_event or (policy is not None and not position_free) else None,
                             sense_action=visual_action if position_free else None,
                             decision_observer=observe_localization if trace is not None else None)
            if endpoint_prospective:
                path["start_sha256"] = start_digest(signature)
            if use_retry:
                path["retry_adjustments"] = retry_adjustments
            if audit:
                path["retrievals"] = path_plans
            if trace is not None:
                path["localization"] = trace.rows
            if policy is not None or position_free or pose_event:
                path["pose_fallback"] = pose_fallback
            paths.append(dict(mode=mode, choice=choice, physical=arrival(path, points), **path))
        engine.gate_state(api, adapter, evaluator, plan)
        with engine.packet(destination) as tmp:
            engine.write(tmp / "paths.json", paths)
            engine.write(tmp / "receipt.json", dict(binding=binding, files={
                "paths.json": table.digest(tmp / "paths.json")}))
        engine.authenticated_packet(destination, binding)

    engine.native(table.WORK, plan, execute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal", type=int, choices=range(16))
    parser.add_argument("seed", type=int)
    parser.add_argument("--audit-order", action="store_true")
    parser.add_argument("--visual-origin", action="store_true")
    parser.add_argument("--pose-graph", action="store_true")
    parser.add_argument("--branch-replica", type=int, choices=range(4))
    parser.add_argument("--pose-belief", action="store_true")
    parser.add_argument("--prototype-graph", action="store_true")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--early-belief", action="store_true")
    variants.add_argument("--compatible-belief", action="store_true")
    variants.add_argument("--shared-turns", action="store_true")
    variants.add_argument("--visual-shared-turns", action="store_true")
    variants.add_argument("--lookahead", action="store_true")
    variants.add_argument("--spread-replica", type=int, choices=range(4))
    variants.add_argument("--target-only", action="store_true")
    variants.add_argument("--retry-risk", action="store_true")
    variants.add_argument("--arrival-slack", action="store_true")
    variants.add_argument("--arrival-events", action="store_true")
    variants.add_argument("--event-localization", action="store_true")
    variants.add_argument("--heading-support", action="store_true")
    variants.add_argument("--endpoint-prospective", action="store_true")
    variants.add_argument("--tight-endpoint", action="store_true")
    variants.add_argument("--endpoint-memory", action="store_true")
    variants.add_argument("--endpoint-memory-split", action="store_true")
    args = parser.parse_args()
    endpoint_memory = args.endpoint_memory or args.endpoint_memory_split
    belief = (args.pose_belief or args.prototype_graph or args.early_belief
              or args.compatible_belief or args.shared_turns or args.visual_shared_turns or args.lookahead
              or args.spread_replica is not None or args.target_only or args.retry_risk or args.arrival_slack or args.arrival_events or args.event_localization or args.heading_support or args.endpoint_prospective or args.tight_endpoint or endpoint_memory)
    graph = args.pose_graph or args.branch_replica is not None or belief
    run(Path.cwd(), args.goal, args.seed, audit=args.audit_order or args.visual_origin or graph,
        visual_origin=args.visual_origin, pose_graph=graph, branch_replica=args.branch_replica,
        pose_belief=belief, prototype_graph=args.prototype_graph, early_belief=args.early_belief,
        compatible_belief=args.compatible_belief, shared_turns=args.shared_turns,
        visual_shared_turns=args.visual_shared_turns, lookahead=args.lookahead, spread_replica=args.spread_replica,
        target_only=args.target_only, retry_risk=args.retry_risk, arrival_slack=args.arrival_slack,
        arrival_events=args.arrival_events, event_localization=args.event_localization,
        heading_support=args.heading_support, endpoint_prospective=args.endpoint_prospective,
        tight_endpoint=args.tight_endpoint, endpoint_memory=endpoint_memory,
        endpoint_memory_split=args.endpoint_memory_split)
