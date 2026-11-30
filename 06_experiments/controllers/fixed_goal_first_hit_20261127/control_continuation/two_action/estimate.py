"""Two-decision command intervention on whole-episode held-out randomized DMLab replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable
from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.support_analysis import certified_layout, file_hash

HERE = Path(__file__).resolve().parent


def paired_terms(
    current,
    first_winner,
    second_winner,
    policy_first,
    policy_next,
    action_first,
    action_next,
    second_random_live,
    live,
    actions,
    random_probability,
):
    """Target averages over its eligible rivals at issuance, including jointly absent silent starts."""
    goals = np.arange(policy_first.shape[1])
    eligible = current[:, None] != goals
    pairs = (
        eligible[:, :, None] & eligible[:, None, :] & (goals[:, None] != goals[None, :])
    )
    rivals = eligible.sum(axis=1) - 1
    if (rivals <= 0).any():
        raise ValueError("Need at least two absent competing identities")

    def mean_rival(x):
        return x.sum(axis=2) / rivals[:, None]

    def arms(event, weights):
        return (weights * mean_rival(event), mean_rival(event * weights[:, None, :]))

    first = first_winner[:, None] == goals
    second = second_winner[:, None] == goals
    unresolved = pairs & ~first[:, :, None] & ~first[:, None, :] & live[:, None, None]
    match1 = action_first[:, None] == policy_first
    match2 = (action_next[:, None] == policy_next) & second_random_live[:, None]
    sequence = match1 & match2
    weight1 = actions * match1
    weight2 = actions / random_probability * match2
    event2 = unresolved & second[:, :, None]
    a1, b1 = arms(pairs & first[:, :, None], weight1)
    a2, b2 = arms(event2, weight1 * weight2)
    # Hold the first action under g fixed, then issue rival c at the second decision.
    changed_second = weight1 * mean_rival(event2 * weight2[:, None, :])
    support_own, support_alt = arms(unresolved, sequence)
    return dict(
        eligible=eligible,
        pairs=int(pairs.sum()),
        first=(a1, b1),
        incremental=(a2, b2),
        cumulative=(a1 + a2, b1 + b2),
        second_choice_given_first_target=(a2, changed_second),
        own_support=support_own,
        rival_support=support_alt,
    )


def effects(arms, eligible, episodes, draws):
    own, alternate = arms
    denominator = eligible.sum(axis=0)
    delta = own - alternate
    groups, idx = np.unique(episodes, return_inverse=True)
    block_num = np.zeros((len(groups), eligible.shape[1]))
    block_den = np.zeros_like(block_num)
    np.add.at(block_num, idx, delta)
    np.add.at(block_den, idx, eligible)
    num, den = block_num[draws].sum(axis=1), block_den[draws].sum(axis=1)
    return dict(
        own=float(own.sum() / denominator.sum()),
        rival=float(alternate.sum() / denominator.sum()),
        delta=float(delta.sum() / denominator.sum()),
        interval=np.quantile(
            num.sum(axis=1) / den.sum(axis=1), [0.025, 0.975]
        ).tolist(),
        per_goal=(delta.sum(axis=0) / denominator).tolist(),
        per_goal_interval=np.quantile(num / den, [0.025, 0.975], axis=0).T.tolist(),
    )


def support(weight, episodes):
    """Kish support uses origin-level weights after averaging over a target's eligible rivals."""
    total = weight.sum(axis=0)
    square = (weight**2).sum(axis=0)
    return dict(
        distinct_origins=int((weight.sum(axis=1) > 0).sum()),
        per_goal_matched_origins=(weight > 0).sum(axis=0).tolist(),
        per_goal_kish=np.divide(
            total**2, square, out=np.zeros_like(total), where=square > 0
        ).tolist(),
        per_goal_contributing_episodes=[
            len(np.unique(episodes[weight[:, g] > 0])) for g in range(weight.shape[1])
        ],
    )


def run(replay):
    fit_dir = HERE.parent / "randomized_native"
    meta = json.loads((replay / "metadata.json").read_text())
    fit = json.loads((fit_dir / "report.json").read_text())
    policy_path = fit_dir / "policy.npz"
    raw = replay / "replay.npz"
    if (
        meta["random_action_probability"] != 0.2
        or file_hash(raw) != fit["replay_sha256"]
        or file_hash(replay / "metadata.json") != fit["metadata_sha256"]
        or file_hash(policy_path) != fit["policy_sha256"]
    ):
        raise ValueError(
            "Replay, randomization or frozen tables differ from declared artifacts"
        )
    layout, expanded, actions = certified_layout(meta)
    if actions != 5:
        raise ValueError("Expected C05 five-action interface")
    goals = layout.goals
    with np.load(raw, allow_pickle=False) as data:
        episodes, dones, flag, valid, acts = [
            data[k]
            for k in (
                "episode_id",
                "physical_done",
                "random_action",
                "successor_valid",
                "action",
            )
        ]
        if not np.array_equal(episodes[1:] != episodes[:-1], dones[:-1]):
            raise ValueError("Episode partition disagrees with physical terminals")
        _, test = episode_split(episodes, 1 / 3, 99)
        rows = test[flag[test]]
        live = ~dones[rows]
        if (rows[live] + 1 >= len(acts)).any():
            raise ValueError("Live origin at an incomplete replay tail")
        # Terminal rows never index a new episode or supply a subsequent action.
        nxt = rows.copy()
        nxt[live] += 1
        if (
            not valid[rows].all()
            or not valid[nxt[live & flag[nxt]]].all()
            or not np.array_equal(episodes[rows], episodes[nxt])
        ):
            raise ValueError(
                "Required action/response on the original episode is unknown"
            )
        core = data["core"]
        current, state = state_codes(core[rows], goals, expanded)
        next_current, next_state = state_codes(core[nxt], goals, expanded)
        del core
        dg = data["successor_dg"]
        winner = np.where(dg.max(axis=1) > 0, dg.argmax(axis=1), goals)
        if not np.array_equal(winner[rows[live]], next_current[live]):
            raise ValueError("Genuine successor DG differs from next pre-action input")
    eps = episodes[rows]
    if np.unique(eps).tolist() != fit["test_episodes"] or len(rows) != fit["test_rows"]:
        raise ValueError("Held-out origins differ from original one-step analysis")
    next_random = live & flag[nxt]
    next_win = np.where(next_random, winner[nxt], goals)
    report = dict(
        replay_sha256=file_hash(raw),
        policy_sha256=file_hash(policy_path),
        metadata_sha256=fit["metadata_sha256"],
        protocol_sha256=file_hash(HERE / "design.md"),
        source_sha256=file_hash(__file__),
        heldout_episodes=len(np.unique(eps)),
        randomized_origins=len(rows),
        terminal_after_first=int((~live).sum()),
        second_random_live=int(next_random.sum()),
        distinct_episodes_second_random=len(np.unique(eps[next_random])),
        policies={},
    )
    draws = np.random.default_rng(311).integers(
        len(np.unique(eps)), size=(2000, len(np.unique(eps)))
    )
    with np.load(policy_path, allow_pickle=False) as archive:
        for name in ("one_step_action", "planned_action", "blind"):
            table = ActionTable(
                archive["planned_action" if name == "blind" else name],
                layout,
                expanded,
                actions,
                blind=name == "blind",
            ).actions.numpy()
            series = paired_terms(
                current,
                winner[rows],
                next_win,
                table[state],
                table[next_state],
                acts[rows],
                acts[nxt],
                next_random,
                live,
                actions,
                meta["random_action_probability"],
            )
            eligible = series["eligible"]
            result = {
                k: effects(series[k], eligible, eps, draws)
                for k in (
                    "first",
                    "incremental",
                    "cumulative",
                    "second_choice_given_first_target",
                )
            }
            if name != "blind":
                previous = fit["models"]["winner_and_trace"][name]
                if not np.allclose(
                    [
                        previous["requested_arrival"],
                        previous["alternate_command_arrival"],
                        *previous["bootstrap_interval"],
                    ],
                    [
                        result["first"]["own"],
                        result["first"]["rival"],
                        *result["first"]["interval"],
                    ],
                    rtol=0,
                    atol=1e-12,
                ) or not np.allclose(
                    previous["per_goal_difference"],
                    result["first"]["per_goal"],
                    rtol=0,
                    atol=1e-12,
                ):
                    raise ValueError(
                        "First-decision intervention failed parity with archived panel"
                    )
            else:
                if any(
                    np.max(np.abs(section["per_goal"])) > 1e-12
                    for section in result.values()
                ):
                    raise ValueError(
                        "Command-independent paths must have zero matched effect"
                    )
            report["requests"] = int(eligible.sum())
            report["per_goal_requests"] = eligible.sum(axis=0).tolist()
            report["directed_comparisons"] = series["pairs"]
            result["own_two_action_support"] = support(series["own_support"], eps)
            result["rival_two_action_support"] = support(series["rival_support"], eps)
            result["own_positive_step2_event_origins_per_goal"] = (
                (series["incremental"][0] > 0).sum(axis=0).tolist()
            )
            result["rival_positive_step2_event_origins_per_goal"] = (
                (series["incremental"][1] > 0).sum(axis=0).tolist()
            )
            report["policies"][name] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    args = parser.parse_args()
    (HERE / "results.json").write_text(
        json.dumps(run(args.replay), indent=2, allow_nan=False) + "\n"
    )
