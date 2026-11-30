"""One previous executed action as a disambiguating input to a frozen one-step readout."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from hpc_runs.first_hit_control.geomem_tasks import DEFAULT_GEOMEM, load_source_module
from hpc_runs.first_hit_control.randomized_action_probe import model_tables, state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.support_analysis import file_hash

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from action_duration.score import cluster_interval
from two_action.estimate import effects, support


def read(path):
    return json.loads(path.read_text())


def previous_actions(action, episode, step, done, actions):
    """Take the predecessor before selecting interventions or splitting episodes."""
    starts = np.r_[True, episode[1:] != episode[:-1]]
    if (not np.array_equal(starts[1:], done[:-1]) or np.any(step[starts] != 0)
            or not np.array_equal(step[1:][~starts[1:]], step[:-1][~starts[1:]] + 1)):
        raise ValueError("Episode boundaries or collection time stamps disagree")
    previous = np.full(len(action), actions)
    within = np.flatnonzero(~starts)
    previous[within] = action[within - 1]
    return previous


def condition(base, state, previous, action, following, context_count):
    states, actions, outcomes = base.shape
    counts = np.zeros((states, context_count, actions, outcomes), dtype=int)
    np.add.at(counts, (state, previous, action, following), 1)
    denominators = counts.sum(axis=-1)
    supported = denominators.min(axis=-1) > 0
    result = np.broadcast_to(base[:, None], counts.shape).copy()
    result[supported] = counts[supported] / denominators[supported, :, None]
    return result, supported, denominators


def toy():
    source = DEFAULT_GEOMEM / "geomem-env/src/geomem_env/environment.py"
    if file_hash(source) != read(HERE.parent/"action_model_grid/results.json")["geomem_sha256"]:
        raise ValueError("Canonical GeoMem fork source changed")
    geomem = load_source_module(source, "previous_motor_fork")
    output = {}
    for length in (4, 1):
        env = geomem.aliased_t_maze(corridor_length=length)
        logged = []
        for approach in range(2):
            route = [f"C{approach}"] + ["F"] * (length - 1)
            state = ()
            for motor in route:
                state = env.step(state, motor)
            previous = ("C0", "C1", "F").index(route[-1])
            for turn in range(2):
                for replicate in range(20):  # Enumerate the 85:15 actuator probabilities exactly.
                    physical = env.step(state, ("L", "R")[turn ^ (replicate < 3)])
                    if physical[1] not in (length, length + 1):
                        raise ValueError("Expected physical arm entry")
                    winner = int(physical[1] == length + 1) ^ approach
                    logged.append((previous, turn, winner))
        prev, turns, outcome = np.asarray(logged).T
        # Both approaches present the identical junction code to the readout.
        base = np.stack([np.bincount(outcome[turns == a], minlength=2)/(turns == a).sum() for a in range(2)])[None]
        ctx, _, _ = condition(base, np.zeros_like(prev), prev, turns, outcome, 3)
        models = {"base": np.repeat(base, len(prev), axis=0), "previous": ctx[0, prev]}
        scores = {}
        for name, pred in models.items():
            policy = pred.argmax(axis=1)
            matches = policy == turns[:, None]
            hit = outcome[:, None] == np.arange(2)
            own = float((2*matches*hit).mean())
            rival = float((2*matches[:, ::-1]*hit).mean())
            scores[name] = dict(arrival=own, selectivity=own-rival,
                                multiclass_brier=float(brier(pred[np.arange(len(prev)), turns], outcome).mean()))
        output[str(length)] = dict(last_motor_actions=np.unique(prev).tolist(), scores=scores)
    return dict(geomem_sha256=file_hash(source), corridor_length=output)


def brier(prob, outcome):
    return (prob**2).sum(axis=-1) - 2*prob[np.arange(len(outcome)), outcome] + 1


def evaluate_panel(base, context, current, previous, action, winner, eps, mu, enabled):
    n, actions, outcomes = base.shape
    goals = outcomes - 1
    episodes, groups = np.unique(eps, return_inverse=True)
    draws = np.random.default_rng(311).integers(len(episodes), size=(2000, len(episodes)))
    observed = np.arange(n), action
    uniform_weight = 1/(actions*mu)
    eligible = current[:, None] != np.arange(goals)
    event = (winner[:, None] == np.arange(goals)) & eligible

    def mean_interval(values):
        return dict(mean=float(values.mean()), interval=cluster_interval(values, np.ones(n), groups, draws))

    def arms(policy):
        match = (policy == action[:, None]) & eligible
        own = match/mu[:, None]
        rival = (match.sum(axis=1, keepdims=True) - match)/((eligible.sum(axis=1)-1)*mu)[:, None]
        return (own*event, rival*event), support(own, eps)

    report = dict(origins=n, episodes=len(episodes), eligible_requests=int(eligible.sum()),
                  eligible_per_goal=eligible.sum(axis=0).tolist(), observed_arrivals=event.sum(axis=0).tolist(),
                  context_supported_rows=int(enabled.sum()),
                  context_supported_requests=(eligible & enabled[:, None]).sum(axis=0).tolist(),
                  rows_by_previous_action=np.bincount(previous, minlength=actions+1).tolist(),
                  supported_by_previous_action=np.bincount(previous[enabled], minlength=actions+1).tolist())
    full_gain = uniform_weight * (brier(base[observed], winner) - brier(context[observed], winner))
    pooled_gain = uniform_weight * (brier(base.mean(axis=1), winner) - brier(context.mean(axis=1), winner))
    report["brier"] = dict(
        base=mean_interval(uniform_weight*brier(base[observed],winner)),
        previous=mean_interval(uniform_weight*brier(context[observed],winner)),
        improvement=mean_interval(full_gain), pooled_improvement=mean_interval(pooled_gain),
        action_contrast_improvement=mean_interval(full_gain-pooled_gain))
    base_pi, ctx_pi = (v[:, :, :goals].argmax(axis=1) for v in (base, context))
    differing = (base_pi != ctx_pi) & eligible
    report.update(changed_actions=int(differing.sum()), changed_actions_per_goal=differing.sum(axis=0).tolist())
    base_arms, base_support = arms(base_pi)
    ctx_arms, ctx_support = arms(ctx_pi)
    report["steering"] = dict(base=effects(base_arms, eligible, eps, draws),
                              previous=effects(ctx_arms, eligible, eps, draws),
                              paired_change=effects(tuple(c-b for c,b in zip(ctx_arms, base_arms)), eligible, eps, draws),
                              base_support=base_support, previous_support=ctx_support)
    return report


def run(replay):
    fit = HERE.parent / "randomized_native"
    prop = HERE.parent / "behavior_propensity/fit"
    frozen, prop_report = read(fit/"report.json"), read(prop/"report.json")
    inputs = {key: file_hash(path) for key, path in {
        "replay": replay/"replay.npz", "metadata": replay/"metadata.json", "greedy_actions": fit/"policy.npz",
        "propensities": prop/"heldout_probabilities.npz", "base_code": Path(sys.modules[model_tables.__module__].__file__)
    }.items()}
    if (inputs["replay"] != frozen["replay_sha256"] or inputs["metadata"] != frozen["metadata_sha256"]
            or inputs["propensities"] != prop_report["probabilities_sha256"] or inputs["greedy_actions"] != frozen["policy_sha256"]
            or inputs["base_code"] != frozen["source_sha256"] or inputs["replay"] != prop_report["binding"]["inputs"]["replay.npz"]):
        raise ValueError("Replay, readout, base implementation or propensity artifact differs")
    goals, actions = frozen["layout"]["goals"], frozen["actions"]
    with np.load(replay/"replay.npz") as data:
        action, episode, done = data["action"], data["episode_id"], data["physical_done"]
        previous = previous_actions(action, episode, data["time_in_episode"], done, actions)
        random = data["random_action"]
        train_all, test = episode_split(episode, 1/3, 99)
        train, test_uniform = train_all[random[train_all]], test[random[test]]
        if (np.unique(episode[train]).tolist() != frozen["training_episodes"]
                or np.unique(episode[test]).tolist() != frozen["test_episodes"]
                or len(train) != frozen["training_rows"] or len(test_uniform) != frozen["test_rows"]
                or not data["successor_valid"][np.r_[train,test]].all()):
            raise ValueError("Episode split, intervention count or successor coverage differs")
        current, states = state_codes(data["core"], goals, frozen["expanded"])
        successor_winner, successor_states = state_codes(data["successor_core"][train], goals, frozen["expanded"])
        dg = data["successor_dg"]
        winner = np.where(dg.max(axis=1)>0, dg.argmax(axis=1), goals)
        if not np.array_equal(successor_winner, winner[train]) or not data["successor_core_valid"][train].all():
            raise ValueError("Randomized training successor mismatch")
    model = model_tables(current[train], states[train], action[train], winner[train], successor_states, done[train], goals,
                         actions, history=True, sham=False)
    base = model["conditional"]
    with np.load(fit/"policy.npz") as locked:
        if not np.array_equal(base[:, :, :goals].argmax(axis=1), locked["one_step_action"]):
            raise ValueError("Reconstructed probabilities failed greedy-action parity")
    context, enabled, counts = condition(base, states[train], previous[train], action[train], winner[train], actions+1)
    with np.load(prop/"heldout_probabilities.npz") as artifact:
        if not np.array_equal(artifact["rows"], test):
            raise ValueError("Certified mixture and held-out row orders differ")
        mu = artifact["mixture"][np.arange(len(test)),action[test]]
    panels = {}
    for name, rows, propensity in [("randomized_override", test_uniform, np.full(len(test_uniform),1/actions)),
                                    ("all_origins", test, mu)]:
        state, prev = states[rows], previous[rows]
        panels[name] = evaluate_panel(base[state], context[state, prev], current[rows], prev, action[rows], winner[rows],
                                      episode[rows], propensity, enabled[state,prev])
        panels[name]["genuine_terminal_origins"] = int(done[rows].sum())
        minimum = counts[state,prev].min(axis=-1)
        values, frequencies = np.unique(minimum, return_counts=True)
        panels[name]["rows_by_rarest_training_action_count"] = dict(zip(map(str, values), map(int, frequencies)))
    original = frozen["models"]["winner_and_trace"]["one_step_action"]
    if (not np.isclose(panels["randomized_override"]["brier"]["base"]["mean"], original["brier_action"])
            or not np.isclose(panels["randomized_override"]["steering"]["base"]["delta"], original["difference"])):
        raise ValueError("Baseline predictions or randomized selectivity failed original parity")
    return dict(inputs=inputs, design_sha256=file_hash(HERE/"design.md"), code_sha256=file_hash(__file__),
                train_randomized=len(train), train_episodes=len(np.unique(episode[train])),
                training_contexts_observed=int((counts.sum(axis=-1)>0).sum()), training_contexts_supported=int(enabled.sum()),
                toy=toy(), panels=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.replay), indent=2, allow_nan=False)+"\n")
