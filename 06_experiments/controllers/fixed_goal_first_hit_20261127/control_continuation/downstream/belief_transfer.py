"""Transfer the frozen visual belief worker by learning only a DG request."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiment import Manager, load_module


HORIZON = 128
TRAIN = 128
TEST = 64
ARMS = ("manager", "blind")
WORK = Path.cwd()
RELEASES = {
    "occurrence_bank_20261203_r1/pose_belief.sha256": "5b6307a3e22fa6ec55d55fccfb3197bd1d919c2068b2025013b9f6c45893b941",
    "occurrence_bank_20261203_r1/physical_panel.json": "78350563c44686857ccf2584f9f26af9dfb4fa3180e9cecd5455f812c6c2e115",
    "occurrence_projection_20261203_r1/release.sha256": "f57076dcd6706cac7be06e1f9b24d22fb3d74706d915fbde634a90f48a50bfd2",
    "membership_prospective_all_20261201_r1/release.sha256": "1642c16bae9f5a5fb6038ef6e7471e4d7902fa79ef648117f1dc7e6546d44d11",
}


ENDPOINT_RELEASE = {
    "occurrence_bank_20261203_r1/arrival_events_native_r1.sha256":
        "b295cb2fcd0a01b67c3846e7ab9d0cd9e48d0b99cae0f4e5ca835715265d35a9",
}


def worker_releases(worker):
    if worker not in ("endpoint", "whole-cell"):
        raise ValueError(f"Unknown worker {worker}")
    return RELEASES | (ENDPOINT_RELEASE if worker == "endpoint" else {})


def blind_commands(seed):
    """Balanced, reward-independent DG schedule, drawn before either phase."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(16) for _ in range((TRAIN + TEST) // 16)])


def reset_seeds(seed):
    return [860000 + 1000 * seed + i for i in range(TRAIN + TEST)]


def frozen_worker(base, table, worker):
    for name, digest in worker_releases(worker).items():
        path = base / name
        if table.digest(path) != digest:
            raise ValueError(f"Changed frozen input {name}")
        if path.suffix == ".sha256":
            subprocess.run(["sha256sum", "--quiet", "-c", path.name], cwd=path.parent, check=True)

    root = base / "occurrence_bank_20261203_r1"
    capture = base / "occurrence_projection_20261203_r1"
    sys.path.insert(0, str(root))
    if worker == "endpoint":
        sys.path.insert(0, str(root / "arrival_events_native_r1"))
        from collect_branches import training_tapes
        from recover import projection_inputs
    else:
        from belief_training import training_tapes
        from visual_recover import projection_inputs
    from pose_belief import PoseBelief
    from pose_control import PoseModel
    from pose_support import pose_key

    archived, visual = training_tapes(root), training_tapes(capture)
    for a, b in zip(archived, visual, strict=True):
        for key in ("key", "actions", "position", "rotation"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"Visual localization tape differs in {key}")
    model, localizer = PoseModel(archived), PoseBelief(visual, pose_key)
    assert model.index == localizer.index
    panel = json.loads((root / "physical_panel.json").read_text())
    assert [entry["goal"] for entry in panel] == list(range(16))
    points = [[target["position"] for target in entry["targets"]] for entry in panel]
    if worker == "endpoint":
        from arrival_events import ArrivalEvents

        events = ArrivalEvents(model, archived)
        plans = [[events.solve(targets, choice, arrival_slack=True) for choice in (0, 1)]
                 for targets in points]

        def plan_action(belief, command, occurrence, steps):
            graph, values = plans[command][occurrence]
            return events.belief_action(belief, graph, values[steps - 1])
    else:
        plans = [[model.solve(targets, choice)[1] for choice in (0, 1)] for targets in points]

        def plan_action(belief, command, occurrence, steps):
            return model.belief_action(
                belief, plans[command][occurrence][steps - 1], points[command], occurrence)

    with np.load(base / "membership_prospective_all_20261201_r1/corrected.npz") as fit:
        fallback = fit["planned_action"]
    return localizer, plan_action, fallback, projection_inputs


def run_trial(env, cfg, info, actor, device, worker, command, seed, *, occurrence=0, stop=False):
    import torch

    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes
    from sf_working_directories.IntrMotiv.evaluation import target_control_interventions as engine

    localizer, plan_action, fallback, projection_inputs = worker
    env.unwrapped.seed(seed)
    torch.manual_seed(seed)
    obs, _ = env.reset()
    image_hash = hashlib.sha256(obs["obs"].cpu().numpy().tobytes()).hexdigest()
    position, rotation = engine.evaluation_pose(env, obs)
    state = torch.zeros(1, engine.get_rnn_size(cfg), device=device)
    belief = previous = first_hit = first_end = None
    actions, winners, positions, graph_fallback, raw_scores = [], [], [], [], []
    with torch.no_grad(), projection_inputs(actor) as buffer:
        for t in range(HORIZON):
            head = actor.forward_head(engine.prepare_and_normalize_obs(actor, obs))
            core, state = actor.forward_core(head, state)
            core = engine.condition_for_target(actor, core, -1, command)
            winner, detail = (int(v[0]) for v in state_codes(core.detach().cpu().numpy(), 16, 71))
            if first_end is None:
                winners.append(winner)
                positions.append(np.asarray(engine.evaluation_pose(env, obs)[0]).reshape(-1)[:2].tolist())
            visual = buffer.pop().astype(np.float32)
            emission = localizer.likelihood(localizer.visual_candidates(visual)[0])
            belief = localizer.update(emission, belief, previous)
            decision = plan_action(belief, command, occurrence, HORIZON - t)
            action = int(fallback[detail, command]) if decision < 0 else decision
            if first_end is None:
                graph_fallback.append(decision < 0)
            actions.append(action)
            obs, _, term, trunc, infos = env.step(
                engine.preprocess_actions(info, torch.as_tensor([[action]], device=device)))
            previous = action
            if bool(engine.make_dones(term, trunc)[0]):
                stats = infos[0]["episode_extra_stats"]
                raw, = [float(v) for k, v in stats.items() if k.endswith("dmlab_raw_score")]
                assert raw in (0, 10)
                raw_scores.append(raw)
                if first_end is None:
                    first_end = t + 1
                    if raw == 10:
                        first_hit = first_end
                if stop:
                    break
                belief = previous = None
                state.zero_()
        else:
            if stop and first_end is None:
                head = actor.forward_head(engine.prepare_and_normalize_obs(actor, obs))
                core, _ = actor.forward_core(head, state)
                core = engine.condition_for_target(actor, core, -1, command)
                winner, _ = state_codes(core.detach().cpu().numpy(), 16, 71)
                winners.append(int(winner[0]))
                positions.append(np.asarray(engine.evaluation_pose(env, obs)[0]).reshape(-1)[:2].tolist())
    return dict(reset_seed=seed, image_hash=image_hash, position=np.asarray(position).tolist(),
                rotation=np.asarray(rotation).tolist(), goal=command, first_hit=first_hit,
                first_end=first_end, raw_scores=raw_scores, actions=actions, winners=winners,
                trajectory=positions, graph_fallback=graph_fallback)


def replay_manager(manager, rows, seeds):
    """Reconstruct the posterior and the RNG stream from committed trials."""
    for i, row in enumerate(rows):
        training = i < TRAIN
        assert row["reset_seed"] == seeds[i] and row["training"] == training
        goal = manager.choose(training)
        assert row["goal"] == goal
        if training:
            manager.update(goal, row["first_hit"] is not None)


def publish(path, result):
    tmp = path.with_suffix(f".{os.environ['SLURM_JOB_ID']}.tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(path)


def run(arm, seed, mode, variant, trial_range=None, manager_batch=None, fixed_goal=None):
    import deepmind_lab
    from sample_factory.algo.utils.make_env import make_env_func_batched
    from sf_working_directories.IntrMotiv.evaluation import target_control_interventions as engine
    from hpc_runs.first_hit_control.dmlab_evaluate import module_hash

    base = WORK.parent
    table = load_module("transfer_table", base / "action_model_native_20261130_r1/worker.py")
    _, plan, _, manifest = table.environment()
    worker = frozen_worker(base, table, variant)
    cfg_src = json.loads((table.WORK / "loader/config.json").read_text())
    runfiles = Path(cfg_src["dmlab_runfiles_path"])
    name = "openfield_map2_fixed_loc3"
    levels = runfiles / "baselab/game_scripts/levels"
    rewarded = (levels / (name + ".lua")).read_text()
    zero = (levels / (name + "_noreward.lua")).read_text()
    assert rewarded == zero.replace("quantity = 0,", "quantity = 10,") and rewarded != zero
    deepmind_lab.set_runfiles_path(str(runfiles))
    checkpoint = Path(manifest["source_checkpoint"])
    assert table.digest(checkpoint) == manifest["source_checkpoint_sha256"]
    cfg, env, info, actor, _, device = engine.load_policy_env(table.WORK / "loader", 100000, True, 0, checkpoint)
    env.close()
    assert module_hash(actor) == plan["expected_frozen"]["actor"]
    assert cfg.env == name + "_fixedlength_noreward" and cfg.dg_goal_input == "none"
    actor.requires_grad_(False).eval()
    if mode != "parity":
        cfg.env = name
    cfg.dmlab_use_level_cache = False
    cfg.dmlab_level_cache_path = str(WORK / "cache")
    def make_env():
        env_config = engine.AttrDict(worker_index=0, vector_index=0, env_id=0)
        created = make_env_func_batched(cfg, env_config=env_config, render_mode=None)
        created.unwrapped.reset_on_init = False
        return created

    def trial(command, reset_seed, **options):
        created = make_env()
        try:
            return run_trial(created, cfg, info, actor, device, worker, command, reset_seed, **options)
        finally:
            created.close()

    if mode == "parity":
        parity = []
        root = base / "occurrence_bank_20261203_r1"
        archive_dir, expected_mode = (
            ("arrival_events", "arrival_events_graph") if variant == "endpoint"
            else ("pose_belief", "belief_graph")
        )
        for goal in (4, 13):
            archive = root / archive_dir / f"{goal}_847000"
            receipt = json.loads((archive / "receipt.json").read_text())
            assert table.digest(archive / "paths.json") == receipt["files"]["paths.json"]
            for row in json.loads((archive / "paths.json").read_text()):
                if row["mode"] != expected_mode:
                    continue
                actual = trial(goal, 847000, occurrence=row["choice"], stop=True)
                for expected, observed in (("actions", "actions"), ("winners", "winners"),
                                           ("position", "trajectory"), ("pose_fallback", "graph_fallback")):
                    assert actual[observed] == row[expected], (
                        goal, row["choice"], expected,
                        next((i for i, (a, b) in enumerate(zip(actual[observed], row[expected])) if a != b), None),
                    )
                assert (actual["first_end"] is not None) == row["native_done"]
                parity.append(dict(goal=goal, occurrence=row["choice"], decisions=len(actual["actions"])))
        assert len(parity) == 4
        result = dict(worker=variant, parity=parity)
    else:
        manager = Manager(seed)
        schedule = blind_commands(seed)
        rows = []
        indices = [0, 1, TRAIN] if mode == "smoke" else range(TRAIN + TEST)
        if trial_range is not None:
            indices = range(*trial_range)
        seeds = reset_seeds(seed)
        identity = dict(arm=arm, seed=seed, horizon=HORIZON, frameskip=cfg.env_frameskip,
                        checkpoint=manifest["source_checkpoint_sha256"], actor=module_hash(actor),
                        level=table.digest(levels / (name + ".lua")), inputs=worker_releases(variant))
        progress = WORK / f"checkpoint_manager_{seed}.json"
        if manager_batch is not None:
            if (WORK / f"result_manager_{seed}.json").exists():
                raise FileExistsError(f"Manager {seed} already has a completed result")
            if progress.exists():
                previous = json.loads(progress.read_text())
                assert all(previous[key] == value for key, value in identity.items())
                rows = previous["rows"]
                assert 0 < len(rows) <= TRAIN + TEST
                replay_manager(manager, rows, seeds)
                assert previous["attempts"] == manager.attempts.tolist()
                assert previous["hits"] == manager.hits.tolist()
            indices = range(len(rows), min(len(rows) + manager_batch, TRAIN + TEST))

        def result_from_rows():
            return dict(identity, attempts=manager.attempts.tolist(), hits=manager.hits.tolist(), rows=rows)

        for i in indices:
            training = i < TRAIN
            if arm == "manager":
                goal = manager.choose(training)
            elif arm == "fixed":
                goal = fixed_goal
            else:
                goal = int(schedule[i])
            row = trial(goal, seeds[i])
            if training and arm == "manager":
                manager.update(goal, row["first_hit"] is not None)
            rows.append(dict(training=training, **row))
            if manager_batch is not None:
                publish(progress, result_from_rows())
            if len(rows) % 16 == 0:
                print(f"{arm} seed {seed}: {len(rows)} resets; {sum(r['first_hit'] is not None for r in rows)} initial pickups", flush=True)
        result = result_from_rows()
    assert module_hash(actor) == plan["expected_frozen"]["actor"]
    if manager_batch is not None and len(rows) < TRAIN + TEST:
        return
    suffix = "" if trial_range is None else f"_{trial_range[0]}_{trial_range[1]}"
    path = WORK / f"{mode}_{arm}_{seed}{suffix}.json"
    publish(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*ARMS, "fixed"))
    parser.add_argument("seed", type=int, choices=(1, 2, 3))
    parser.add_argument("mode", choices=("parity", "smoke", "result"))
    parser.add_argument("--worker", choices=("endpoint", "whole-cell"), required=True)
    slicing = parser.add_mutually_exclusive_group()
    slicing.add_argument("--blind-range", "--trial-range", dest="trial_range", type=int, nargs=2,
                         metavar=("START", "STOP"))
    slicing.add_argument("--manager-batch", type=int, metavar="TRIALS")
    parser.add_argument("--fixed-goal", type=int, choices=range(16))
    args = parser.parse_args()
    if args.trial_range is not None:
        start, stop = args.trial_range
        if args.arm == "manager" or args.mode != "result" or not 0 <= start < stop <= TRAIN + TEST:
            parser.error("--trial-range requires a valid half-open range for a blind or fixed result")
    if args.arm == "fixed":
        if args.fixed_goal is None or args.trial_range is None or start < TRAIN:
            parser.error("fixed dispatch requires a goal and a held-out trial range")
    elif args.fixed_goal is not None:
        parser.error("--fixed-goal requires the fixed arm")
    if args.manager_batch is not None and (
        args.arm != "manager" or args.mode != "result" or not 1 <= args.manager_batch <= TRAIN + TEST
    ):
        parser.error("--manager-batch requires a positive batch size for a manager result")
    run(args.arm, args.seed, args.mode, args.worker, args.trial_range, args.manager_batch, args.fixed_goal)
