"""Test whether existing pre-action sensory features improve one-step landmark choices."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from hpc_runs.first_hit_control.randomized_action_probe import model_tables, state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.support_analysis import file_hash

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dg_strength.probe import compare


def fit_readout(base, features, actions, winners, by_action):
    """Fit linear log-odds corrections shared across states to the factual outcomes."""
    n, n_actions, categories = base.shape
    log_offset = np.log(base[np.arange(n), actions])
    groups = actions if by_action else np.zeros(n, dtype=int)
    shape = (n_actions if by_action else 1, features.shape[1], categories)
    # Equal weight shrinkage for each fitted coefficient, with no tuning on test episodes.
    def objective(flat):
        weights = flat.reshape(shape)
        gradient = weights.copy()
        loss = .5 * np.sum(weights**2)
        for group, group_weights in enumerate(weights):
            selected = groups == group
            x, y = features[selected], winners[selected]
            logits = log_offset[selected] + x @ group_weights
            rows = np.arange(len(y))
            loss += (logsumexp(logits, axis=1) - logits[rows, y]).sum()
            error = softmax(logits, axis=1)
            error[rows, y] -= 1
            gradient[group] += x.T @ error
        return loss, gradient.ravel()

    result = minimize(objective, np.zeros(shape).ravel(), method="L-BFGS-B", jac=True,
                      options={"ftol": 1e-12, "maxiter": 800})
    if not result.success:
        raise ValueError(result.message)
    return result.x.reshape(shape)


def predict(base, features, weights):
    correction = np.einsum("nd,adc->nac", features, weights)
    return softmax(np.log(base) + correction, axis=2)


def score_witnesses(base, fitted, center, scale, active, start, stop, goals, expanded):
    """Score frozen readouts against all executed actions at four selected historical starts."""
    directory = ROOT / "historical_branches" / "native_result"
    receipt = json.loads((directory / "receipt.json").read_text())
    if any(file_hash(directory / name) != digest for name, digest in receipt["files"].items()):
        raise ValueError("Historical branch evidence changed")
    pairs = json.loads((directory / "results.json").read_text())["pairs"]
    records = []
    with np.load(directory / "initial_cores.npz") as cores:
        for pair in pairs:
            for repeat, successful in zip(pair["repeats"], pair["actions_reaching_DG11"], strict=True):
                key = f"s{pair['source']}_r{repeat}"
                core = cores[key]
                _, state = state_codes(core, goals, expanded)
                x = (core[:, start:stop][:, active] - center[active]) / scale[active]
                chosen = {"smoothed_baseline": int(base[state][0, :, 11].argmax())}
                for name, weights in fitted.items():
                    chosen[name] = int(predict(base[state], x, weights)[0, :, 11].argmax())
                records.append(dict(start=key, successful_actions=successful, chosen=chosen))
    return records


def fork_check():
    """Two equally likely contexts have opposite optimal actions for the same target."""
    x = np.repeat([-1., 1.], 40)[:, None]
    actions = np.tile([0, 1], 40)
    winners = np.bitwise_xor(actions, x[:, 0] > 0)
    base = np.full((len(actions), 2, 2), .5)
    rates = {}
    for name, by_action in (("shared", False), ("action_specific", True)):
        model = fit_readout(base, x, actions, winners, by_action)
        policy = predict(base, x, model)[:, :, 1].argmax(axis=1)
        rates[name] = np.mean(np.bitwise_xor(policy, x[:, 0] > 0)).item()
    if rates != {"shared": .5, "action_specific": 1.}:
        raise ValueError("Synthetic fork failed")
    return rates


def run(replay):
    fork = fork_check()
    archive, certificate = replay / "replay.npz", replay / "metadata.json"
    frozen = ROOT / "randomized_native"
    report = json.loads((frozen / "report.json").read_text())
    meta = json.loads(certificate.read_text())
    if (file_hash(archive) != report["replay_sha256"] or file_hash(certificate) != report["metadata_sha256"]
            or file_hash(frozen / "policy.npz") != report["policy_sha256"]
            or file_hash(Path(sys.modules[model_tables.__module__].__file__)) != report["source_sha256"]):
        raise ValueError("Replay, metadata or frozen policy hash differs")
    goals, actions = report["layout"]["goals"], report["actions"]
    expanded = report["expanded"]
    start, stop = meta["eligibility"]["half_open_slices"]["physical_bypass"]
    if start != goals * expanded or stop != report["layout"]["goal_start"]:
        raise ValueError("Unexpected pre-command sensory slice")
    with np.load(archive) as data:
        episodes, action, flag = data["episode_id"], data["action"], data["random_action"]
        train, test = (rows[flag[rows]] for rows in episode_split(episodes, 1/3, 99))
        if (len(train) != report["training_rows"] or len(test) != report["test_rows"]
                or not data["successor_valid"][np.r_[train, test]].all()
                or not data["successor_core_valid"][np.r_[train, test]].all()):
            raise ValueError("Randomized split or successor validity differs")
        core = data["core"]
        current, state = state_codes(core, goals, expanded)
        sensory = core[:, start:stop].astype(float)
        del core
        following, successor = state_codes(data["successor_core"], goals, expanded)
        dg = data["successor_dg"]
        if not np.array_equal(following, np.where(dg.max(axis=1) > 0, dg.argmax(axis=1), goals)):
            raise ValueError("Successor winner differs from detector")
        done = data["physical_done"]
    model = model_tables(current[train], state[train], action[train], following[train], successor[train],
                         done[train], goals, actions, history=True, sham=False)
    with np.load(frozen / "policy.npz") as policy:
        if not np.array_equal(model["one_step_action"], policy["one_step_action"]):
            raise ValueError("Base one-step actions differ from the frozen fit")
    states = len(model["stratum"])
    global_id = states + goals + 1
    counts = np.zeros((global_id + 1, actions), dtype=int)
    strata = np.r_[state[train], states + current[train], np.full(len(train), global_id)]
    np.add.at(counts, (strata, np.tile(action[train], 3)), 1)
    count = counts[model["stratum"], :, None]
    # The same one total pseudo-observation was used by the earlier DG-strength probe.
    base = (np.rint(model["conditional"] * count) + 1/(goals + 1)) / (count + 1)
    center, scale = sensory[train].mean(axis=0), sensory[train].std(axis=0)
    if not np.isfinite(sensory).all():
        raise ValueError("Nonfinite sensory input")
    active = np.ptp(sensory[train], axis=0) > 0
    x = (sensory[:, active] - center[active]) / scale[active]
    inputs = (current[test], action[test], following[test], episodes[test], np.full(len(test), 1/actions))
    fitted = {name: fit_readout(base[state[train]], x[train], action[train], following[train], separate)
              for name, separate in (("shared", False), ("action_specific", True))}
    predictions = {name: predict(base[state[test]], x[test], weights) for name, weights in fitted.items()}
    comparisons = {}
    for name, first, second in (
        ("shared_vs_baseline", base[state[test]], predictions["shared"]),
        ("action_specific_vs_baseline", base[state[test]], predictions["action_specific"]),
        ("action_specific_vs_shared", predictions["shared"], predictions["action_specific"]),
        ("action_specific_vs_original", model["conditional"][state[test]], predictions["action_specific"]),
    ):
        panel = compare(first, second, *inputs)
        comparisons[name] = {k: panel[k] for k in (
            "requests", "changed_actions", "brier_gain", "action_contrast_brier_gain",
            "steering_first", "steering_second", "steering_gain", "observed_hits", "eligible_per_goal")}
    witnesses = score_witnesses(base, fitted, center, scale, active, start, stop, goals, expanded)
    return dict(replay_sha256=report["replay_sha256"], checkpoint_sha256=report["checkpoint_sha256"],
                episodes_train=len(np.unique(episodes[train])), episodes_test=len(np.unique(episodes[test])),
                randomized_train=len(train), randomized_test=len(test), sensory_slice=[start, stop],
                varying_columns=np.flatnonzero(active).tolist(), fork=fork, comparisons=comparisons,
                historical_branches=witnesses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.replay), indent=2, allow_nan=False) + "\n")
