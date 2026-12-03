"""Measure whether frozen view change identifies a physically stalled action."""
import numpy as np


def stall_threshold(distance, stalled):
    """Minimize balanced classification error using training examples only."""
    distance, stalled = np.asarray(distance), np.asarray(stalled, dtype=bool)
    positives = int(stalled.sum())
    negatives = len(stalled) - positives
    if not positives or not negatives:
        raise ValueError("Calibration requires both outcomes for the action")
    sort = np.argsort(distance, kind="stable")
    values, labels = distance[sort], stalled[sort]
    last = np.r_[values[:-1] < values[1:], True]
    gain = (np.cumsum(labels) / positives - np.cumsum(~labels) / negatives)
    thresholds = np.r_[np.nextafter(values[0], -np.inf), values[last]]
    return float(thresholds[np.argmax(np.r_[0., gain[last]])])


def same_action_counts(actions, stalled, action):
    """Count next outcomes given the previous outcome and the same action."""
    pair = (actions[:-1] == action) & (actions[1:] == action)
    batches = (pair & ~stalled[:-1], pair & stalled[:-1])
    return [[int(use.sum()), int((use & stalled[1:]).sum())] for use in batches]


def corrected_action_value(exit_probability, exit_value, current_value):
    """Keep the original conditional exit values and update the exit mass."""
    return current_value + exit_probability * (exit_value - current_value)


def normalized_views(views):
    views = np.asarray(views, dtype=np.float32)
    return views / np.maximum(np.linalg.norm(views, axis=-1, keepdims=True), 1e-12)


def stall_samples(tape):
    views = normalized_views(tape["projection_input"])
    distance = np.linalg.norm(np.diff(views, axis=0), axis=1)
    stalled = np.linalg.norm(np.diff(tape["position"][:, :2], axis=0), axis=1) <= 1
    return distance, stalled, tape["actions"]


class RetryRisk:
    """An action-specific increase in the observed stall rate after a cue."""

    def __init__(self, packets):
        samples = [stall_samples(tape) for tape in packets]
        distance, stalled, actions = (np.concatenate(part) for part in zip(*samples, strict=True))
        self.thresholds, self.risks = [], []
        for a in range(5):
            use = actions == a
            cutoff = stall_threshold(distance[use], stalled[use])
            counts = np.zeros(2, dtype=int)
            stall_counts = np.zeros(2, dtype=int)
            for delta, truth, seq in samples:
                pair = (seq[:-1] == a) & (seq[1:] == a)
                detected = delta[:-1] <= cutoff
                for cue in (False, True):
                    group = pair & (detected == cue)
                    counts[int(cue)] += np.count_nonzero(group)
                    stall_counts[int(cue)] += np.count_nonzero(group & truth[1:])
            without, with_cue = (stall_counts + 1) / (counts + 2)
            self.thresholds.append(cutoff)
            self.risks.append(float(max(0., (with_cue - without) / (1 - without))))

    def estimate(self, previous, current, action):
        if previous is None or action is None:
            return None
        distance = np.linalg.norm(current - previous)
        if distance <= self.thresholds[action] and self.risks[action] > 0:
            return action, self.risks[action]
        return None
