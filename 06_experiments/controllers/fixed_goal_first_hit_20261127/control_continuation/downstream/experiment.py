"""One fixed-budget manager replication on the checkpoint map's rewarded twin."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np


class Manager:
    """Estimate the probability of a physical pickup under each sustained request."""
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.attempts = np.zeros(16, int)
        self.hits = np.zeros(16, int)

    def choose(self, training):
        if training:
            unseen = np.flatnonzero(self.attempts == 0)
            if unseen.size:
                return int(self.rng.choice(unseen))
            scores = self.rng.beta(1 + self.hits, 1 + self.attempts - self.hits)
        else:
            scores = (1 + self.hits) / (2 + self.attempts)
        return int(self.rng.choice(np.flatnonzero(scores == scores.max())))

    def update(self, goal, hit):
        self.attempts[goal] += 1
        self.hits[goal] += int(hit)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(mode, seed, smoke, *, panel_goal=None, second_goal=None):
    import torch

    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Requires a Slurm allocation")
    work = Path.cwd()
    base = work.parent
    release = base / "membership_prospective_all_20261201_r1"
    subprocess.run(["sha256sum", "--quiet", "-c", "release.sha256"], cwd=release, check=True)
    table = load_module("transfer_table", base / "action_model_native_20261130_r1/worker.py")
    _, plan, report, manifest = table.environment()
    sys.path.insert(0, str(release))
    from membership import MembershipBlindRoutes, MembershipRoutes
    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes
    from hpc_runs.first_hit_control.runtime_adapter import fixed_goal_input, GoalLayout
    from hpc_runs.first_hit_control.dmlab_evaluate import module_hash
    from sample_factory.algo.utils.make_env import make_env_func_batched
    from sf_working_directories.IntrMotiv.evaluation import target_control_interventions as engine
    import deepmind_lab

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
    cfg.env = name
    cfg.dmlab_use_level_cache = False
    cfg.dmlab_level_cache_path = str(work / "cache")
    with np.load(release / "corrected.npz") as fit:
        weights = fit["planned_action"]
    with np.load(release / "member/library.npz") as bank:
        args = [bank[k] for k in ("features", "state", "action", "next_winner", "terminal")]
        if mode == "blind":
            modal = np.stack([(weights == a).sum(axis=1) for a in range(actor.action_space.n)], axis=1).argmax(axis=1)
            routes = MembershipBlindRoutes(*args, 16, modal=modal)
        else:
            routes = MembershipRoutes(*args, 16)
        lo, hi, active, center, scale = (bank[k] for k in ("start", "stop", "active", "center", "scale"))
    layout = GoalLayout(**report["layout"])
    manager = Manager(seed)
    rows = []
    horizon = 128
    panel = panel_goal is not None
    switching_panel = second_goal is not None
    if switching_panel:
        assert panel and mode == "member"
        train, test = (1, 1) if smoke else (32, 48)
    else:
        train, test = (48, 48) if panel else ((2, 1) if smoke else (64, 32))
    env = make_env_func_batched(cfg, env_config=engine.AttrDict(worker_index=0, vector_index=0, env_id=0), render_mode=None)
    env.unwrapped.reset_on_init = False
    for i in range(train + test):
        training = i < train
        if panel:
            goal = panel_goal
            selection_start = 846000 if switching_panel else 843000
            reset_seed = (selection_start + i) if training else (844000 + i - train)
        else:
            goal = manager.choose(training)
            reset_seed = 810000 + seed * 1000 + (i if training else 500 + i - train)
        env.unwrapped.seed(reset_seed)
        torch.manual_seed(reset_seed)
        obs, _ = env.reset()
        signature = hashlib.sha256(obs["obs"].cpu().numpy().tobytes()).hexdigest()
        position, rotation = engine.evaluation_pose(env, obs)
        state = torch.zeros(1, engine.get_rnn_size(cfg), device=device)
        routes.begin()
        first_end = None
        first_hit = None
        raw_scores = []
        dg_times = [None] * 16
        command = goal
        ids = torch.tensor([command], device=device)
        prefix_actions = []
        with torch.no_grad():
            for t in range(horizon):
                if switching_panel and t == horizon // 2 and second_goal != command:
                    # Discard the old destination, preserving the worker's observation history.
                    routes.cursor = None
                    command = second_goal
                    ids = torch.tensor([command], device=device)
                head = actor.forward_head(engine.prepare_and_normalize_obs(actor, obs))
                core, state = actor.forward_core(head, state)
                # The blind worker has no command input through its observation features.
                conditioned = engine.condition_for_target(actor, core, -1, command)
                x = fixed_goal_input(conditioned, ids, layout).cpu().numpy()
                w, s = state_codes(x, 16, report["expanded"])
                if first_end is None and w[0] < 16 and dg_times[w[0]] is None:
                    dg_times[w[0]] = t
                feature = (x[0, int(lo):int(hi)][active] - center) / scale
                if mode == "blind" and (int(lo) <= layout.goal_start < int(hi) or int(lo) < layout.goal_start + 16 <= int(hi)):
                    mask = np.arange(int(lo), int(hi))[active]
                    assert not np.any((mask >= layout.goal_start) & (mask < layout.goal_start + 16))
                action = routes.choose(feature, int(s[0]), int(w[0]), command, horizon-t, int(weights[s[0],command]))
                if t < horizon // 2 and first_end is None:
                    prefix_actions.append(action)
                obs, _, term, trunc, infos = env.step(engine.preprocess_actions(info, torch.tensor([[action]], device=device)))
                if bool(engine.make_dones(term, trunc)[0]):
                    stats = infos[0]["episode_extra_stats"]
                    score, = [float(v) for k,v in stats.items() if k.endswith("dmlab_raw_score")]
                    assert score in (0, 10)
                    raw_scores.append(score)
                    if first_end is None:
                        first_end = t + 1
                        if score == 10:
                            first_hit = first_end
                    routes.begin()
                    state.zero_()
        if training and not panel:
            manager.update(goal, first_hit is not None)
        rows.append(dict(training=training, reset_seed=reset_seed, image_hash=signature,
                         position=np.asarray(position).tolist(), rotation=np.asarray(rotation).tolist(),
                         goal=goal, first_hit=first_hit, first_end=first_end, raw_scores=raw_scores,
                         dg_times=dg_times,
                         prefix_actions_sha256=hashlib.sha256(bytes(prefix_actions)).hexdigest()))
    assert module_hash(actor) == plan["expected_frozen"]["actor"]
    env.close()
    result = dict(mode=mode, seed=seed, horizon=horizon, checkpoint=manifest["source_checkpoint_sha256"],
                  release=table.digest(release/"release.sha256"), level=table.digest(levels/(name+".lua")),
                  frameskip=cfg.env_frameskip, attempts=manager.attempts.tolist(), hits=manager.hits.tolist(), rows=rows)
    filename = f"panel_{mode}_{panel_goal}.json" if panel else f"{'smoke' if smoke else 'result'}_{mode}_{seed}.json"
    if switching_panel:
        result["second_goal"] = second_goal
        result["switch_after"] = horizon // 2
        filename = f"switch_{panel_goal}_{second_goal}.json" if not smoke else "switch_smoke.json"
    temp = work / (filename + f".{os.environ['SLURM_JOB_ID']}.tmp")
    temp.write_text(json.dumps(result))
    temp.replace(work / filename)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["member", "blind"])
    p.add_argument("seed", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--panel-goal", type=int, choices=range(16))
    p.add_argument("--second-goal", type=int, choices=range(16))
    args = p.parse_args()
    run(args.mode, args.seed, args.smoke, panel_goal=args.panel_goal, second_goal=args.second_goal)
