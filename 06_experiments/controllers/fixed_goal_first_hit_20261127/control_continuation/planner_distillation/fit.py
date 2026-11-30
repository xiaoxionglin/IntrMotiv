"""Imitate the learned planner's actions in the existing decoder + action head."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from hpc_runs.first_hit_control.neural import evaluate_readout, state_digest
from hpc_runs.first_hit_control.projected_grid import ENVIRONMENT, SETTINGS, finite_view, fixed_config, load_environment
from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.stationary_readout import StationaryReadout, original_classes, summarize_trials
from hpc_runs.first_hit_control.stationary_replay_cli import RUNTIME_FILES, construct_stationary
from hpc_runs.first_hit_control.support_analysis import certified_layout, file_hash

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from action_model_grid.run import GRID_ARCHIVE, SEEDS, fit_transition, solve_grid
from two_action.estimate import effects, paired_terms

VARIANTS = ("final_layer", "decoder_and_final_layer")


def action_logits(model, inputs):
    """Supply the original goal input separately for each candidate command."""
    goals = model.layout.goals
    ids = torch.arange(goals).repeat(len(inputs))
    raw = model(inputs.repeat_interleave(goals, dim=0), ids)
    return raw.reshape(len(inputs), goals, -1)


def imitate(model, inputs, targets, current, variant, seed):
    if variant not in VARIANTS:
        raise ValueError("Unknown original actor fit")
    if targets.shape != (len(inputs), model.layout.goals):
        raise ValueError("One teacher action is required for each state and goal")
    labels = torch.tensor(targets, dtype=torch.long)
    eligible = torch.as_tensor(current)[:, None] != torch.arange(model.layout.goals)
    model.decoder.requires_grad_(variant == "decoder_and_final_layer")
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.0003)
    order_rng = np.random.default_rng(seed)
    initial_decoder = state_digest(model.decoder)
    for _ in range(16):
        order = order_rng.permutation(len(inputs))
        for start in range(0, len(order), 128):
            rows = order[start:start + 128]
            logits = action_logits(model, inputs[rows])
            mask = eligible[rows]
            loss = F.cross_entropy(logits[mask], labels[rows][mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
    if variant == "final_layer" and state_digest(model.decoder) != initial_decoder:
        raise ValueError("Frozen decoder changed")
    return model.eval()


def grid(output):
    if (output / "grid.json").exists():
        raise FileExistsError(output / "grid.json")
    env = finite_view(load_environment(ENVIRONMENT))
    config = fixed_config()
    decoder, action, paths = original_classes()
    archived = {row["seed"]: row for row in json.loads(
        (HERE.parent / "action_model_grid/results.json").read_text())["grid"]}
    report = dict(design=file_hash(HERE / "design.md"), source=file_hash(__file__),
                  runtime={p.name: file_hash(p) for p in paths}, seeds={})
    for seed in SEEDS:
        raw = GRID_ARCHIVE / f"reward_free_seed_{seed}.npz"
        with np.load(raw, allow_pickle=False) as data:
            ca3 = torch.from_numpy(data["ca3"])
            current = ca3[:, :, 0].argmax(1).numpy()
            p, _ = fit_transition(current, data["action"], data["successor_dg"].argmax(1), (16, 4, 16))
        teacher = solve_grid(p)
        replay_sha = file_hash(raw)
        saved = json.loads((GRID_ARCHIVE / f"seed_{seed}/projected/summary.json").read_text())
        if saved["dataset_sha256"] != replay_sha or archived[seed]["replay_sha256"] != replay_sha:
            raise ValueError("Grid teacher or earlier direct learner used a different replay")
        fits = report["seeds"][seed] = {"replay": replay_sha,
              "teacher_hits": archived[seed]["conditions"]["factual"]["rollout"]["expected_hits"],
              "teacher_first": archived[seed]["conditions"]["factual"]["rollout"]["mean_first"]}
        for name in VARIANTS:
            torch.manual_seed(seed)
            model = StationaryReadout(16, config, decoder, action, SETTINGS, action_count=4)
            if state_digest(model) != saved["initial_parameter_sha256"]:
                raise ValueError("Toy initialization differs from the original action-head experiment")
            imitate(model, ca3, teacher[current], current, name, seed)
            trials = evaluate_readout(model, env, np.eye(16, dtype=np.float32), tuple(range(16)), config, seed)
            summary, first = summarize_trials(trials, env, config)
            if len(first) != 3360 or summary["n_nontrivial_pairs"] != 240:
                raise ValueError("Incomplete grid panel")
            summary["hits"] = sum(r["success"] for r in trials if r["route"] == "first_hit")
            summary["final_state_sha256"] = state_digest(model)
            fits[name] = summary
    report["teacher_results_sha256"] = file_hash(HERE.parent / "action_model_grid/results.json")
    dump(output / "grid.json", report)


@torch.no_grad()
def predict(model, core):
    return np.concatenate([action_logits(model, batch).argmax(2).numpy() for batch in core.split(128)])


def agreement(selected, teacher, current):
    goals = np.arange(teacher.shape[1])
    eligible = current[:, None] != goals
    correct = selected == teacher
    # At a state where commands g and c call for different teacher actions, ask
    # how often the student supplies BOTH actions in the intended direction.
    opportunity = (eligible[:, :, None] & eligible[:, None, :] &
                   (teacher[:, :, None] != teacher[:, None, :]))
    both = opportunity & correct[:, :, None] & correct[:, None, :]
    by_goal = [(float(correct[mask, g].mean()) if mask.any() else None)
               for g, mask in enumerate(eligible.T)]
    return dict(eligible=int(eligible.sum()), teacher_agreement=float(correct[eligible].mean()),
                per_goal_agreement=by_goal,
                ordered_different_action_pairs=int(opportunity.sum()),
                both_correct_given_distinct_actions=float(both.sum() / opportunity.sum()) if opportunity.any() else None)


def native(replay, runtime, output):
    for name in ["native.json", *(variant + ".pt" for variant in VARIANTS)]:
        if (output / name).exists():
            raise FileExistsError(output / name)
    frozen = HERE.parent / "randomized_native"
    fit = json.loads((frozen / "report.json").read_text())
    meta = json.loads((replay / "metadata.json").read_text())
    inputs = {n: file_hash(replay / n) for n in ("replay.npz", "metadata.json", "decoder_state.pt")}
    if (inputs["replay.npz"] != fit["replay_sha256"] or inputs["metadata.json"] != fit["metadata_sha256"] or
        inputs["decoder_state.pt"] != meta["decoder_state_sha256"] or file_hash(frozen / "policy.npz") != fit["policy_sha256"]):
        raise ValueError("Native teacher, donor or replay differs from archived artifacts")
    if not (output / "grid.json").is_file():
        raise ValueError("Complete the grid experiment before native replay scoring")
    layout, expanded, actions = certified_layout(meta)
    source = torch.load(replay / "decoder_state.pt", weights_only=True)
    snapshot = dict(source, eligibility=meta["eligibility"], fit_config={"horizon": 1}, gamma=.99)
    with np.load(frozen / "policy.npz", allow_pickle=False) as tables:
        table = tables["planned_action"]
    with np.load(replay / "replay.npz", allow_pickle=False) as data:
        episode, flag, done, acts = (data[k] for k in ("episode_id", "random_action", "physical_done", "action"))
        tr, ts = episode_split(episode, 1/3, 99)
        train, test = tr[flag[tr]], ts[flag[ts]]
        if not np.array_equal(episode[1:] != episode[:-1], done[:-1]) or fit["test_episodes"] != np.unique(episode[test]).tolist():
            raise ValueError("Episode boundaries or held-out histories changed")
        live = ~done[test]
        nxt = test + live.astype(int)
        if (nxt >= len(flag)).any() or np.any(episode[nxt] != episode[test]):
            raise ValueError("Uncertified successor action")
        core = data["core"]
        train_core, test_core, next_core = (torch.tensor(core[r]) for r in (train, test, nxt))
        del core
        activity = data["successor_dg"]
        winner = np.where(activity.max(axis=1) > 0, activity.argmax(axis=1), layout.goals)
        if not data["successor_valid"][np.concatenate([test, nxt[live & flag[nxt]]])].all():
            raise ValueError("Unknown required successor")
    train_current, train_state = state_codes(train_core.numpy(), layout.goals, expanded)
    current, test_state = state_codes(test_core.numpy(), layout.goals, expanded)
    _, next_state = state_codes(next_core.numpy(), layout.goals, expanded)
    next_random = live & flag[nxt]
    blocks = episode[test]
    draws = np.random.default_rng(311).integers(len(np.unique(blocks)), size=(2000, len(np.unique(blocks))))
    def series(first, second):
        return paired_terms(current, winner[test], np.where(next_random, winner[nxt], layout.goals),
                            first, second, acts[test], acts[nxt], next_random, live, actions, meta["random_action_probability"])
    initial = table[test_state]
    teacher = series(initial, table[next_state])
    native_previous = json.loads((HERE.parent / "two_action/results.json").read_text())["policies"]["planned_action"]
    teacher_result = effects(teacher["cumulative"], teacher["eligible"], blocks, draws)
    if not np.isclose(native_previous["cumulative"]["delta"], teacher_result["delta"], rtol=0, atol=1e-12):
        raise ValueError("Held-out native teacher score parity failed")
    report = dict(inputs=inputs, teacher_sha256=fit["policy_sha256"], code_sha256=file_hash(__file__),
                  protocol_sha256=file_hash(HERE / "design.md"), grid_sha256=file_hash(output / "grid.json"),
                  runtime_sha256={n:file_hash(runtime/n) for n in RUNTIME_FILES}, train_rows=len(train), test_rows=len(test),
                  test_episodes=np.unique(blocks).tolist(), teacher=teacher_result, students={})
    for name in VARIANTS:
        torch.manual_seed(99)
        model = construct_stationary(snapshot, runtime)
        model.decoder.load_state_dict(source["decoder_state_dict"], strict=True)
        model.action_parameterization.load_state_dict(source["action_head_state_dict"], strict=True)
        imitate(model, train_core, table[train_state], train_current, name, 99)
        selected = predict(model, test_core)
        observed = series(selected, predict(model, next_core))
        result = dict(agreement=agreement(selected, initial, current))
        for measure in ("first", "incremental", "cumulative", "second_choice_given_first_target"):
            result[measure] = effects(observed[measure], observed["eligible"], blocks, draws)
            student_delta = observed[measure][0] - observed[measure][1]
            teacher_delta = teacher[measure][0] - teacher[measure][1]
            diff = effects((student_delta, teacher_delta), teacher["eligible"], blocks, draws)
            result[measure]["difference_from_teacher"] = dict(estimate=diff["delta"], interval=diff["interval"])
        weights = output / (name + ".pt")
        torch.save(model.state_dict(), weights)
        result["weights_sha256"] = file_hash(weights)
        report["students"][name] = result
    dump(output / "native.json", report)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("grid", "native"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--runtime", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "grid":
        grid(args.output)
    else:
        if args.replay is None or args.runtime is None:
            parser.error("Native replay and runtime paths required")
        native(args.replay, args.runtime, args.output)
