"""Compare factual action models, action shuffles and aliased-state controls in GeoMem."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from hpc_runs.first_hit_control.geomem_tasks import DEFAULT_GEOMEM, load_source_module


HERE = Path(__file__).resolve().parent
GRID_ARCHIVE = HERE.parents[1] / "projected_grid_r1"
GEOMEM_SOURCE = DEFAULT_GEOMEM / "geomem-env/src/geomem_env/environment.py"
SEEDS = (8, 99, 123)
GAMMA = 0.99
HORIZON = 16


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_transition(current, actions, following, dimensions, permutation_seed=None):
    """Count all factual outcomes; shuffle within the current observable state if requested."""
    if permutation_seed is not None:
        rng = np.random.default_rng(permutation_seed)
        actions = actions.copy()
        for state in np.unique(current):
            mask = current == state
            actions[mask] = rng.permutation(actions[mask])
    counts = np.zeros(dimensions, dtype=int)
    np.add.at(counts, (current, actions, following), 1)
    support = counts.sum(axis=2)
    if np.any(support == 0):
        raise ValueError("An evaluated state-action has no factual support")
    return counts / support[:, :, None], support


def solve_grid(transition):
    """Each identity corresponds to one synthetic winner in the same observed state space."""
    goal_event = np.eye(len(transition), dtype=bool)
    best = np.zeros(goal_event.shape)
    for _ in range(10000):
        successor = np.where(goal_event, 1.0, GAMMA * best)
        q = transition @ successor
        new_best = q.max(axis=1)
        if np.max(np.abs(new_best - best)) < 1e-13:
            return q.argmax(axis=1)
        best = new_best
    raise RuntimeError("Value iteration did not converge")


def intervention_matrix(env):
    """The actual environment is used for execution and fresh action tests only."""
    index = {state: idx for idx, state in enumerate(env.states)}
    return np.array([[index[env.step(state, action)] for action in env.actions] for state in env.states])


def rollout_grid(policy, dynamics, independent_command=False):
    """Keep full paths internally so externally scored commands can share one blind trajectory."""
    n = len(dynamics)
    records = []
    for start in range(n):
        first = np.full((n, n), HORIZON + 1, dtype=int)
        for command in range(n):
            state = start
            for time in range(1, HORIZON + 1):
                state = dynamics[state, policy[state, command]]
                first[command, state] = min(time, first[command, state])
        for goal in range(n):
            if goal == start:
                continue
            substitutes = list(range(n)) if independent_command else [goal]
            times = first[substitutes, goal]
            contrasts = []
            for rival in range(n):
                if rival in (start, goal):
                    continue
                paired = substitutes if independent_command else [rival]
                own = first[substitutes, goal] < first[substitutes, rival]
                alternative = first[paired, goal] < first[paired, rival]
                contrasts.append(float(own.mean() - alternative.mean()))
            records.append((goal, float((times <= HORIZON).mean()),
                            float(np.minimum(times, HORIZON).mean()), np.mean(contrasts)))
    rows = np.asarray(records)
    by_goal = {}
    for g in range(n):
        subset = rows[rows[:, 0] == g]
        by_goal[g] = dict(requests=len(subset), expected_hits=float(subset[:, 1].sum()),
                          mean_steps=float(subset[:, 2].mean()), mean_first=float(subset[:, 3].mean()))
    return dict(requests=len(rows), ordered_comparisons=len(rows) * (n - 2),
                expected_hits=float(rows[:, 1].sum()), mean_steps=float(rows[:, 2].mean()),
                mean_first=float(rows[:, 3].mean()), per_goal=by_goal)


def archived_grid(seed, replay_hash):
    directory = GRID_ARCHIVE / f"seed_{seed}" / "projected"
    summary = json.loads((directory / "summary.json").read_text())
    if summary["dataset_sha256"] != replay_hash:
        raise ValueError("Archived direct policy used a different replay")
    with (directory / "trials.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["route"] == "first_hit" and r["start"] != r["goal"]]
    with (directory / "competing_first.csv").open() as handle:
        order = list(csv.DictReader(handle))
    if len(rows) != 240 or len(order) != 3360:
        raise ValueError("Incomplete archived direct-policy panel")
    return dict(requests=len(rows), ordered_comparisons=len(order),
                hits=sum(int(r["success"]) for r in rows),
                mean_steps=float(np.mean([int(r["decisions"]) for r in rows])),
                shortest_fraction=summary["shortest_success_fraction"],
                mean_first=float(np.mean([float(r["contrast"]) for r in order])),
                per_goal=summary["per_goal"], summary_sha256=digest(directory / "summary.json"),
                paths_sha256=digest(directory / "trials.csv"),
                ordering_sha256=digest(directory / "competing_first.csv"))


def evaluate_grid(env, seed):
    replay = GRID_ARCHIVE / f"reward_free_seed_{seed}.npz"
    with np.load(replay, allow_pickle=False) as archive:
        current, following = archive["ca3"][:, :, 0], archive["successor_dg"]
        if not all(np.all((obs == 0) | (obs == 1)) and np.all(obs.sum(axis=1) == 1)
                   for obs in (current, following)):
            raise ValueError("The control assumes unambiguous one-hot cues")
        observations, actions, successors = current.argmax(1), archive["action"], following.argmax(1)
    dynamics = intervention_matrix(env)
    results = {}
    for tag, shuffle in (("factual", None), ("action_shuffle", seed + 20)):
        p, support = fit_transition(observations, actions, successors, (16, 4, 16), shuffle)
        policy = solve_grid(p)
        observed_modes = p.argmax(axis=2)
        truth = np.eye(16)[dynamics]
        results[tag] = dict(rollout=rollout_grid(policy, dynamics),
                            supported_actions=int(support.size), minimum_count=int(support.min()),
                            interventions=int(dynamics.size),
                            correct_modal_prediction=int(np.sum(observed_modes == dynamics)),
                            multiclass_brier=float(np.square(p - truth).sum(axis=2).mean()))
        if shuffle is None:
            results["independent_command"] = rollout_grid(policy, dynamics, independent_command=True)
    return dict(seed=seed, replay_sha256=digest(replay), transitions=len(actions),
                archived_neural=archived_grid(seed, digest(replay)), conditions=results)


class Fork:
    """Only this environment adapter accesses physical positions or actuator perturbations."""

    def __init__(self, geomem):
        self.env = geomem.aliased_t_maze(corridor_length=4)
        self.observe = lambda s: geomem.sensory_alias_key(self.env, s)

    def prefix(self, context):
        state = self.env.step((), f"C{context}")
        cue = self.observe(state)
        if cue not in (("initial_cue", 0), ("initial_cue", 1)):
            raise ValueError("Initial public cue contract changed")
        for _ in range(3):
            state = self.env.step(state, "F")
        if self.observe(state) != ("corridor", 3):
            raise ValueError("The two forks must share their current observation")
        return state, int(cue[1])

    def turn(self, fork, action, slip):
        successor = self.env.step(fork, ("L", "R")[action ^ int(slip)])
        context, arm = successor
        if arm not in (4, 5):
            raise ValueError("Fork ended before an arm entry")
        return int((arm == 5) ^ context)


def evaluate_fork(fork, seed, slip_probability):
    rng = np.random.default_rng(seed)
    public_history, issued, events = [], [], []
    for _ in range(4096):
        junction, cue = fork.prefix(int(rng.integers(2)))
        action = int(rng.integers(2))
        event = fork.turn(junction, action, rng.random() < slip_probability)
        public_history.append(cue)
        issued.append(action)
        events.append(event)
    cue, actions, outcome = map(np.asarray, (public_history, issued, events))
    # Fresh lawful interventions from both grounded prefixes; average actuator noise analytically.
    truth = np.zeros((2, 2, 2))
    for context in range(2):
        junction, _ = fork.prefix(context)
        for a in range(2):
            for slip, weight in ((False, 1 - slip_probability), (True, slip_probability)):
                truth[context, a, fork.turn(junction, a, slip)] += weight
    results = {}
    for tag, use_cue, shuffle in (("current_only", False, None), ("with_history", True, None),
                                  ("history_action_shuffle", True, seed + 20)):
        state = cue if use_cue else np.zeros_like(cue)
        p, count = fit_transition(state, actions, outcome, (1 + int(use_cue), 2, 2), shuffle)
        estimate = p if use_cue else np.repeat(p, 2, axis=0)
        policy = estimate.argmax(axis=1)
        predicted_a = estimate[:, :, 0]
        true_a = truth[:, :, 0]
        loss = true_a * (1 - predicted_a)**2 + (1 - true_a) * predicted_a**2
        ranked = np.take_along_axis(truth, policy[:, None, :], axis=1)[:, 0, :] == truth.max(axis=1)
        results[tag] = dict(
            min_support=int(count.min()), correct_greedy_choices=int(ranked.sum()), choices=4,
            brier_a=float(loss.mean()), predicted_p_a_by_context_turn=predicted_a.tolist(),
            commands={mode: score_fork(truth, policy, mode) for mode in ("requested", "independent", "swapped")})
    replay_array = np.stack([cue, actions, outcome], axis=1).astype(np.uint8)
    return dict(seed=seed, slip=slip_probability, exploration_episodes=len(issued),
                train_replay_sha256=hashlib.sha256(replay_array.tobytes()).hexdigest(),
                true_p_a_by_context_turn=truth[:, :, 0].tolist(),
                conditions=results)


def score_fork(truth, policy, mode):
    target_first, a_first = np.zeros((2, 2)), np.zeros((2, 2))
    for context in range(2):
        for goal in range(2):
            substitute = {"requested": [goal], "independent": [0, 1], "swapped": [1 - goal]}[mode]
            turns = policy[context, substitute]
            target_first[context, goal] = truth[context, turns, goal].mean()
            a_first[context, goal] = truth[context, turns, 0].mean()
    return dict(context_command_requests=4, intended_first=float(target_first.mean()),
                target_first_by_context_command=target_first.tolist(),
                mean_first=float((a_first[:, 0] - a_first[:, 1]).mean()))


def main():
    recorded_grid = json.loads((GRID_ARCHIVE / "pre_data_manifest.json").read_text())
    if (recorded_grid["environment_sha256"] != digest(GEOMEM_SOURCE)
            or recorded_grid["config"]["horizon"] != HORIZON):
        raise ValueError("Archived neural comparison requires the same GeoMem dynamics and deadline")
    geomem = load_source_module(GEOMEM_SOURCE, "action_interventions")
    grid, fork = geomem.clamped_lattice(4, 4), Fork(geomem)
    result = dict(protocol_sha256=digest(HERE / "protocol.md"), implementation_sha256=digest(Path(__file__)),
                  geomem_sha256=digest(GEOMEM_SOURCE), grid=[evaluate_grid(grid, seed) for seed in SEEDS],
                  fork=[evaluate_fork(fork, seed, slip) for slip in (0., .15) for seed in SEEDS])
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
