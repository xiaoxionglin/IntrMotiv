"""Measure and enforce physical first-region order on recorded route suffixes."""
import numpy as np


def zone(position, targets):
    """Return one of two disjoint physical regions, or -1 outside both."""
    inside = np.linalg.norm(np.asarray(position)[:, None] - np.asarray(targets)[None], axis=-1) <= 200
    if np.any(inside.sum(axis=1) > 1):
        raise ValueError("Overlapping registration regions")
    return np.where(inside.any(axis=1), inside.argmax(axis=1), -1)


def first_region(start_regions, successor_regions, terminal, horizon=128):
    """First region and time from each origin, including time zero."""
    labels = np.full(len(terminal), -1, dtype=int)
    time = np.full(len(terminal), horizon + 1, dtype=int)
    successor_label, delay = -1, horizon + 1
    for i in range(len(terminal) - 1, -1, -1):
        if terminal[i]:
            successor_label, delay = -1, horizon + 1
        if successor_regions[i] >= 0:
            successor_label, delay = int(successor_regions[i]), 1
        else:
            delay = min(delay + 1, horizon + 1)
        if start_regions[i] >= 0:
            labels[i], time[i] = start_regions[i], 0
        elif delay <= horizon:
            labels[i], time[i] = successor_label, delay
    return labels, time


def target_first_table(times, goal, choice, labels, first_time):
    """Reject suffixes whose first new physical region is a rival or unavailable."""
    selected = (labels == choice) & (first_time > 0) & (first_time <= times[:, goal])
    table = times.copy()
    table[~selected, goal] = 0
    return table


def selected_suffix(routes, choice, regions, times):
    """Classify the selected action suffix relative to the intended command."""
    if routes.cursor is None:
        return "fallback"
    origin = routes.cursor - 1
    delay = times[origin]
    if delay == 0:
        return "already_inside"
    if delay > routes.end - origin:
        return "neither"
    return "target" if regions[origin] == choice else "rival"
