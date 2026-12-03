"""Conservative reset-context dispatch using paired command outcomes."""
import numpy as np


NEIGHBORHOODS = (3, 5, 9, 17, None)


def pose_distance(reference, query):
    """Use the archive's 100-unit spatial and 15-degree heading scales."""
    displacement = (reference[:, :2] - query[:2]) / 100
    heading = ((reference[:, 2] - query[2] + 180) % 360 - 180) / 15
    return np.square(displacement).sum(axis=1) + heading**2


def select(outcomes, reference, query, default, neighbors):
    """Select a better command only if the paired gain outlives one success."""
    if len(outcomes) == 0:
        return int(default)
    if neighbors is not None:
        order = np.argsort(pose_distance(reference, query), kind="stable")[:neighbors]
        outcomes = outcomes[order]
    differences = outcomes.astype(np.int8) - outcomes[:, [default]]
    advantage = differences.sum(axis=0) - (differences > 0).any(axis=0)
    choice = int(advantage.argmax())
    return choice if advantage[choice] > 0 else int(default)


def choose_all(outcomes, reference, query, defaults, neighbors, eligible):
    return np.array([select(outcomes[eligible[:, t], t], reference[eligible[:, t]], query, default, neighbors)
                     for t, default in enumerate(defaults)])


def calibrate(outcomes, states, eligible, defaults, neighborhoods=NEIGHBORHOODS):
    """Choose one neighborhood from training resets only, preferring broader support on a tie."""
    counts = {}
    targets = np.arange(outcomes.shape[1])
    for k in neighborhoods:
        hits = 0
        for i, query in enumerate(states):
            reference = np.arange(len(states)) != i
            train, valid = outcomes[reference], eligible[reference]
            direct = defaults if defaults is not None else (train & valid[:, :, None]).sum(axis=0).argmax(axis=1)
            choice = choose_all(train, states[reference], query, direct, k, valid)
            hits += int(np.count_nonzero(outcomes[i, targets, choice] & eligible[i]))
        counts[k] = hits
    return max(neighborhoods, key=lambda k: (counts[k], len(states) if k is None else k)), counts
