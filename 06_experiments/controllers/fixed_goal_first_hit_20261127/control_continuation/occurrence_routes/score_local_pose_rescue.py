"""Measure whether correct pose information rescues a missed local approach."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from collect_spread import capture
from endpoint_prospective import start_digest
from pose_support import pose_key
from recover import projection_inputs
from rollout import arrival
from score_endpoint_memory import run as score_pair
from score_endpoint_memory_panel import MODES
from score_endpoint_prospective import read as read_original
from score_memory_divergence import load_endpoint_memory
from score_route_order import digest, read_packet


def approach_step(positions, target, radius=300):
    samples = np.flatnonzero(np.linalg.norm(np.asarray(positions) - target, axis=1) <= radius)
    return int(samples[0]) if len(samples) else None


def release_name(union, transport, refine=False, relative=False, visual=None):
    if visual == "missing":
        return "local_pose_relative_missing_r1"
    if visual == "repeat":
        return "local_pose_relative_repeat_r1"
    if visual == "support":
        return "local_pose_belief_support_r1"
    if visual == "posterior":
        return "local_pose_relative_posterior_r1"
    if visual == "audit":
        return "local_pose_relative_audit_r1"
    if visual is not None:
        return "local_pose_visual_relative_native_r1"
    if relative:
        return "local_pose_relative_native_r1"
    if refine:
        return "local_pose_refine_native_r1"
    if transport:
        return "local_pose_transport_native_r1"
    return "local_pose_union_native_r1" if union else "local_pose_rescue_native_r1"


def run(root, goal, seed, *, union=False, transport=False, refine=False, relative=False, visual=None):
    name = release_name(union, transport, refine, relative, visual)
    relative = relative or visual in ("relative", "posterior", "repeat", "missing")
    union = union or transport or refine or relative or visual is not None
    release = root / f"{name}.sha256"
    subprocess.run(["sha256sum", "--quiet", "-c", release.name], cwd=root, check=True)
    spec = importlib.util.spec_from_file_location(
        "local_pose_source", root.parent / "action_model_native_20261130_r1/worker.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, plan, _, _ = table.environment()
    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes

    audit = root / "endpoint_memory_native_r1/miss_score.json"
    misses = json.loads(audit.read_text())
    assert misses["source"] == digest(root / "endpoint_memory_panel.json")
    eligible = [r for r in misses["failures"] if r["goal"] == goal and r["seed"] == seed
                and min(p["minimum"] for p in r["own"]) <= 300]
    assert eligible
    arms = ("union",) if union else (None, "replay", "uniform")
    points, models, localizers, plans, fallback = load_endpoint_memory(root, goal, arms)
    if transport or refine or relative or visual in ("audit", "support"):
        from collect_branches import training_tapes
        from score_endpoint_replay import load_supplements

        supplements = load_supplements(root.parent / "occurrence_endpoint_replay_20261203_r2")
        memory = training_tapes(root) + supplements["replay"] + supplements["uniform"]
    if relative or visual in ("audit", "support"):
        from relative_fallback import RelativeFallback, complete_action_values, visual_fallback

        motor = RelativeFallback.from_tapes(memory, models[0].actions)
    if refine:
        from adaptive_pose import AdaptiveArrivalEvents, AdaptivePose

        model = AdaptivePose(memory, points, preserve_parent=True)
        event = AdaptiveArrivalEvents(model, memory, backoff=True)
        models = [model]
        plans = [[event.solve(points, choice, arrival_slack=True) for choice in (0, 1)]]
    if transport:
        from arrival_events import labels
        from score_transport_observed_motion import action_rows, event_q, packet_rows, query_options

        motions = packet_rows(memory)
        indices = action_rows(models[0])
        origin_events = labels(motions[0], points)
    sealed = score_pair(root, goal, seed)
    source = root / "endpoint_memory" / f"{goal}_{seed}"
    paths = read_packet(source, sealed["binding"])
    reference = read_original(root, goal, seed, points)
    rows = []

    def execute(api, adapter, evaluator):
        for miss in eligible:
            choice = miss["choice"]
            possibilities = [p for p in paths if p["choice"] == choice]
            assert [p["mode"] for p in possibilities] == list(MODES)
            entries = [(step, i) for i, p in enumerate(possibilities)
                       if (step := approach_step(p["position"], points[choice])) is not None]
            trigger, i = min(entries)
            archived = possibilities[i]
            assert len(archived["actions"]) == 128 and not archived["native_done"]
            assert archived["physical"]["times"][choice] is None
            model_index = 0 if union else i
            graph, continuation = plans[model_index][choice]
            model = models[model_index]
            observations = graph.counts.reshape(-1, model.actions)[:model.size] if visual == "missing" else None
            winners, details = [], []
            status = Counter()
            relative_actions = 0
            belief = None
            audit_bins = []
            arrival_cache = {}
            wide_belief = None
            support_frames = []
            if visual == "support":
                from cosine_pose_likelihood import CosinePoseLikelihood

                cosine = CosinePoseLikelihood(localizers[model_index])

            def verify_start(signature):
                assert start_digest(signature) == reference[choice]["start_sha256"]

            def observe(_, core):
                winner, detail = state_codes(core.detach().cpu().numpy(), 16, 71)
                winners.append(int(winner[0]))
                details.append(int(detail[0]))

            def decide(position, rotation, remaining, forced):
                nonlocal relative_actions
                if 128 - remaining < trigger:
                    return forced
                key, = pose_key(position[None], rotation[None, 1], 100)
                node = model.lookup(position[:2], rotation[1]) if refine else model.index.get(key, -1)
                if node < 0:
                    status["absent"] += 1
                else:
                    value = continuation[remaining - 1]
                    if transport:
                        options = query_options(model, motions, indices, position[:2], rotation[1], key)
                        values = event_q([options], origin_events, points, choice, value)[0]
                    else:
                        values = graph.action_values(value)[node]
                    if values.max() > 0:
                        status["supported"] += 1
                        return int(values.argmax())
                    status["no_route"] += 1
                if relative and np.linalg.norm(position[:2] - points[choice]) <= 300:
                    action = motor.action(position[:2], rotation[1], points[choice], remaining)
                    if action >= 0:
                        relative_actions += 1
                        return action
                return int(fallback[details[-1], goal])

            def decide_visual(feature, previous, remaining, forced):
                nonlocal belief, relative_actions, wide_belief
                localizer = localizers[model_index]
                emission = localizer.likelihood(localizer.visual_candidates(feature)[0])
                belief = localizer.update(emission, belief, previous)
                if visual == "support":
                    similarity, _ = cosine.compare(feature)
                    wide_emission = cosine.emission(similarity[0], 61.10)
                    wide_belief = localizer.update(wide_emission, wide_belief, previous)
                if 128 - remaining < trigger:
                    return forced
                q = graph.action_values(continuation[remaining - 1])[:model.size]
                if visual in ("audit", "support"):
                    node = belief.argmax()
                    audit_bins.append((localizer.keys[node], q[node].max() > 0))
                if visual == "support":
                    support_frames.append((belief, wide_belief))
                if visual == "relative":
                    node = belief.argmax()
                    action = visual_fallback(motor, localizer.keys[node], q[node], points[choice], remaining)
                    if action >= 0:
                        status["no_route"] += 1
                        relative_actions += 1
                        return action
                expected = belief @ q
                if visual in ("posterior", "repeat", "missing"):
                    updated = complete_action_values(expected, belief, q, localizer.keys, points[choice],
                                                     points[1 - choice], motor, arrival_cache, remaining,
                                                     repeat=visual != "posterior", observations=observations)
                    original = int(expected.argmax()) if expected.max() > 0 else int(fallback[details[-1], goal])
                    if updated.max() > 0 and updated.argmax() != original:
                        status["no_route"] += 1
                        relative_actions += 1
                        return int(updated.argmax())
                if expected.max() > 0:
                    status["supported"] += 1
                    return int(expected.argmax())
                status["no_route"] += 1
                return int(fallback[details[-1], goal])

            policy = dict(pose_policy=decide) if visual is None else dict(action_policy=decide_visual)
            with projection_inputs(api["actor"]) as buffer:
                tape = capture(api, seed, archived["actions"], verify_start, buffer,
                               goal=goal, observe=observe, **policy)
            assert np.array_equal(tape["position"][:trigger + 1, :2], archived["position"][:trigger + 1])
            assert winners[:trigger + 1] == archived["winners"][:trigger + 1]
            assert tape["actions"][:trigger].tolist() == archived["actions"][:trigger]
            physical = arrival(dict(position=tape["position"][:, :2].tolist()), points)
            rows.append(dict(goal=goal, seed=seed, choice=choice, worker=archived["mode"], trigger=trigger,
                             original_times=archived["physical"]["times"], physical=physical,
                             status=status, closest=float(np.linalg.norm(
                                 tape["position"][:, :2] - points[choice], axis=1).min())))
            if relative:
                rows[-1]["relative_actions"] = relative_actions
            if visual:
                rows[-1]["actions_sha256"] = hashlib.sha256(
                    np.asarray(tape["actions"], dtype=np.uint8).tobytes()).hexdigest()
            if visual in ("audit", "support"):
                from relative_gate_audit import audit_row, posterior_support, summarize

                end = physical["times"][choice]
                stop = 128 if end is None else end
                positions = tape["position"][trigger:stop, :2]
                headings = tape["rotation"][trigger:stop, 1]
                queries = []
                belief_audit = Counter()
                for step, (xy, yaw, key, (map_key, supported)) in enumerate(zip(
                    positions, headings, pose_key(positions, headings, 100),
                    audit_bins[:stop-trigger], strict=True,
                ), trigger):
                    node = model.index.get(key, -1)
                    q = graph.action_values(continuation[127 - step])[:model.size]
                    row = audit_row(motor, xy, yaw, key, map_key, node >= 0 and q[node].max() > 0,
                                    supported, points[choice], 128 - step)
                    queries.append(row)
                    if visual == "support" and row["near"] and not row["true_supported"] and row["exact"] >= 0:
                        keys = localizers[model_index].keys
                        centers = keys[:, :2] * 100
                        local_nodes = np.flatnonzero((np.linalg.norm(centers - xy, axis=1) <= 100)
                                                     & (q.max(axis=1) <= 0))
                        times = np.full(q.shape, np.inf)
                        for k in local_nodes:
                            if k not in arrival_cache:
                                arrival_cache[k] = motor.arrival_steps(
                                    centers[k], 15 * keys[k, 2], points[choice], points[1 - choice])
                            times[k] = arrival_cache[k]
                        rank, wide = support_frames[step - trigger]
                        belief_audit.update(posterior_support(
                            keys, xy, yaw, points[choice], q, {"rank": rank, "wide": wide}, times, 128 - step))
                rows[-1]["audit"] = summarize(queries)
                if visual == "support":
                    rows[-1]["belief_audit"] = belief_audit
        engine.gate_state(api, adapter, evaluator, plan)

    engine.native(table.WORK, plan, execute)
    return dict(release=digest(release), cohort=digest(audit), source=digest(source / "paths.json"), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal", type=int, choices=range(16))
    parser.add_argument("seed", type=int, choices=range(847004, 847012))
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--union", action="store_true")
    variant.add_argument("--transport", action="store_true")
    variant.add_argument("--refine", action="store_true")
    variant.add_argument("--relative", action="store_true")
    variant.add_argument("--visual", choices=("baseline", "relative", "audit", "posterior", "support", "repeat", "missing"))
    args = parser.parse_args()
    root = Path.cwd()
    result = run(root, args.goal, args.seed, union=args.union, transport=args.transport,
                 refine=args.refine, relative=args.relative, visual=args.visual)
    name = release_name(args.union, args.transport, args.refine, args.relative, args.visual)
    prefix = "baseline" if args.visual == "baseline" else "report"
    target = root / name / f"{prefix}_{args.goal}_{args.seed}.json"
    temporary = target.with_suffix(f".{os.environ['SLURM_JOB_ID']}.tmp")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(target)
