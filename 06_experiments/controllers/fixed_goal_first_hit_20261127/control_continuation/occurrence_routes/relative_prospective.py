"""Fresh-reset matched test of the visual union graph and local arrival model."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np

from collect_branches import training_tapes
from collect_spread import capture
from endpoint_prospective import start_digest
from recover import projection_inputs
from relative_fallback import RelativeFallback, complete_action_values
from score_blind_dispatch import dispatch
from score_endpoint_replay import load_supplements
from score_memory_divergence import load_endpoint_memory
from score_route_order import digest, read_packet


RELEASE = "relative_prospective_r1"
CONTINGENT_RELEASE = "contingent_prospective_r1"
SEEDS = (847012, 847013, 847014, 847015)
MODES = ("union_visual", "repeat_visual")
CONTINGENT_MODES = ("union_visual", "contingent_visual")
HORIZON = 128
SEARCH_DEPTH = 3
SEARCH_MIN_MASS = .02
SEARCH_EXPANSIONS_PER_ACTION = 8


def binding(root, goal, seed, release=RELEASE):
    return [digest(root / f"{release}.sha256"), digest(root / "physical_panel.json"), goal, seed]


def run(root, goal, seeds, *, contingent=False):
    release = CONTINGENT_RELEASE if contingent else RELEASE
    subprocess.run(["sha256sum", "--quiet", "-c", f"{release}.sha256"], cwd=root, check=True)
    spec = importlib.util.spec_from_file_location(
        "relative_prospective_source", root.parent / "action_model_native_20261130_r1/worker.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, plan, _, _ = table.environment()
    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes

    points, models, localizers, plans, fallback = load_endpoint_memory(root, goal, ("union",))
    points = np.asarray(points)
    model, = models
    localizer, = localizers
    event_plans, = plans
    if contingent:
        from belief_lookahead import observation_kernel
        from contingent_bounds import action_bounds, action_kernels, prefer_certified_improvement, reactive_lower_values

        emissions = observation_kernel(localizer)
        prior = np.bincount(localizer.view_nodes, minlength=model.size).astype(float)
        prior /= prior.sum()
        search = []
        for graph, continuation in event_plans:
            kernels = action_kernels(graph)
            lower_q = reactive_lower_values(kernels, emissions, continuation, prior)
            search.append((kernels, lower_q))
    else:
        supplements = load_supplements(root.parent / "occurrence_endpoint_replay_20261203_r2")
        motor = RelativeFallback.from_tapes(training_tapes(root) + supplements["replay"] + supplements["uniform"],
                                            model.actions)

    def execute(api, adapter, evaluator):
        for seed in seeds:
            destination = root / release / f"{goal}_{seed}"
            inputs = binding(root, goal, seed, release)
            if destination.exists():
                engine.authenticated_packet(destination, inputs)
                continue
            if contingent:
                previous = read_packet(root / RELEASE / f"{goal}_{seed}", binding(root, goal, seed))
                rows = [row for row in previous if row["mode"] == "union_visual"]
                assert [row["choice"] for row in rows] == [0, 1]
                starts = {row["start"] for row in rows}
                modes = ("contingent_visual",)
            else:
                rows = []
                starts = set()
                modes = MODES

            def verify_start(signature):
                starts.add(start_digest(signature))
                assert len(starts) == 1

            for mode in modes:
                for choice, (graph, continuation) in enumerate(event_plans):
                    belief = None
                    changes = 0
                    certificates = []
                    detail = None
                    cache = {}

                    def observe(_, core):
                        nonlocal detail
                        _, detail_array = state_codes(core.detach().cpu().numpy(), 16, 71)
                        detail = detail_array[0]

                    def choose(feature, previous, remaining, forced):
                        nonlocal belief, changes
                        emission = localizer.likelihood(localizer.visual_candidates(feature)[0])
                        belief = localizer.update(emission, belief, previous)
                        q = graph.action_values(continuation[remaining - 1])[:model.size]
                        expected = belief @ q
                        default = int(expected.argmax()) if expected.max() > 0 else int(fallback[detail, goal])
                        if mode == "contingent_visual" and expected.max() > 0:
                            kernels, lower_q = search[choice]
                            bounds = action_bounds(belief, remaining, min(SEARCH_DEPTH, remaining), SEARCH_MIN_MASS,
                                                   kernels, emissions, continuation, model.size + choice,
                                                   lower_q=lower_q, max_expansions=SEARCH_EXPANSIONS_PER_ACTION)
                            decision = prefer_certified_improvement(bounds, default)
                            changes += int(decision != default)
                            if decision != default:
                                certificates.append(dict(step=HORIZON - remaining, incumbent=default,
                                                         selected=decision, lower=float(bounds[decision, 0]),
                                                         upper=float(bounds[default, 1])))
                            return decision
                        if mode == "repeat_visual":
                            updated = complete_action_values(expected, belief, q, localizer.keys, points[choice],
                                                             points[1 - choice], motor, cache, remaining, repeat=True)
                            if updated.max() > 0:
                                decision = int(updated.argmax())
                                changes += int(decision != default)
                                return decision
                        return default

                    with projection_inputs(api["actor"]) as buffer:
                        tape = capture(api, seed, np.zeros(HORIZON, dtype=int), verify_start, buffer,
                                       goal=goal, observe=observe, action_policy=choose)
                    rows.append(dict(mode=mode, choice=choice, start=next(iter(starts)), changes=changes,
                                     actions=tape["actions"].tolist(), position=tape["position"][:, :2].tolist()))
                    if contingent:
                        rows[-1]["certificates"] = certificates
            engine.gate_state(api, adapter, evaluator, plan)
            with engine.packet(destination) as tmp:
                engine.write(tmp / "paths.json", rows)
                engine.write(tmp / "receipt.json", dict(binding=inputs, files={"paths.json": digest(tmp / "paths.json")}))
            engine.authenticated_packet(destination, inputs)

    engine.native(table.WORK, plan, execute)


def score(root, *, contingent=False):
    release = CONTINGENT_RELEASE if contingent else RELEASE
    modes = CONTINGENT_MODES if contingent else MODES
    panel = json.loads((root / "physical_panel.json").read_text())
    points = [np.asarray([t["position"] for t in entry["targets"]]) for entry in panel]
    assert [entry["goal"] for entry in panel] == list(range(16))
    by_seed = {}
    totals = {mode: Counter() for mode in modes}
    occurrences = {mode: {} for mode in modes}
    paired = Counter()
    for seed in SEEDS:
        traces = {mode: {} for mode in modes}
        starts = set()
        initial = None
        changes = 0
        before_arrival = 0
        for goal in range(len(points)):
            rows = read_packet(root / release / f"{goal}_{seed}", binding(root, goal, seed, release))
            assert [(r["mode"], r["choice"]) for r in rows] == [(m, c) for m in modes for c in (0, 1)]
            if contingent:
                old = read_packet(root / RELEASE / f"{goal}_{seed}", binding(root, goal, seed))
                assert rows[:2] == [row for row in old if row["mode"] == "union_visual"]
                for row in rows[2:]:
                    proofs = row["certificates"]
                    assert len(proofs) == row["changes"]
                    steps = [proof["step"] for proof in proofs]
                    assert steps == sorted(set(steps))
                    for proof in proofs:
                        t = proof["step"]
                        assert 0 <= t < HORIZON
                        assert row["actions"][t] == proof["selected"] != proof["incumbent"]
                        assert proof["lower"] > proof["upper"]
                    target = points[goal][row["choice"]]
                    entries = np.flatnonzero(np.linalg.norm(np.asarray(row["position"]) - target, axis=1) <= 200)
                    before_arrival += sum(t < (entries[0] if len(entries) else HORIZON) for t in steps)
            for row in rows:
                trace = np.asarray(row["position"])
                assert trace.shape == (HORIZON + 1, 2) and len(row["actions"]) == HORIZON
                assert set(row["actions"]) <= set(range(5)) and 0 <= row["changes"] <= HORIZON
                starts.add(row["start"])
                initial = trace[0] if initial is None else initial
                assert len(starts) == 1 and np.array_equal(trace[0], initial)
                changes += row["changes"]
                traces[row["mode"]][goal, row["choice"]] = trace
            for old, new in zip(rows[:2], rows[2:], strict=True):
                if not new["changes"]:
                    assert old["actions"] == new["actions"] and old["position"] == new["position"]
        by_seed[seed] = {"changed_decisions": changes}
        if contingent:
            by_seed[seed]["certificates_before_arrival"] = int(before_arrival)
        scored = {mode: dispatch(grid, points, initial) for mode, grid in traces.items()}
        for mode, trials in scored.items():
            counts = Counter()
            for row in trials:
                k = f'{row["goal"]}:{row["choice"]}'
                event = dict(eligible=1, own_arrival=row["own_arrival"], own_first=row["own_first"],
                             blind_arrival=row["blind_arrival"], blind_first=row["blind_first"],
                             miss_with_witness=int(not row["own_arrival"] and bool(row["reached"])))
                counts.update(event)
                occurrences[mode].setdefault(k, Counter()).update(event)
            totals[mode].update(counts)
            by_seed[seed][mode] = counts
        for old, new in zip(*(scored[m] for m in modes), strict=True):
            assert (old["goal"], old["choice"]) == (new["goal"], new["choice"])
            for field in ("own_arrival", "own_first"):
                paired.update({f"{field}_gained": int(new[field] > old[field]),
                               f"{field}_lost": int(new[field] < old[field])})
    return dict(release=digest(root / f"{release}.sha256"), seeds=list(SEEDS), blind_draws_per_query=32,
                pooled=totals, paired=paired, by_seed=by_seed, by_occurrence=occurrences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--contingent", action="store_true")
    parser.add_argument("--goal", type=int, choices=range(16))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if args.score:
        print(json.dumps(score(Path.cwd(), contingent=args.contingent), indent=2))
    else:
        if args.goal is None:
            parser.error("--goal is required for native execution")
        run(Path.cwd(), args.goal, args.seeds, contingent=args.contingent)
