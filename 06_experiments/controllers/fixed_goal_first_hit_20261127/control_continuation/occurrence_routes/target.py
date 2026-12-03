"""Specialize the existing per-DG route time table to an observed endpoint."""

import numpy as np


def with_occurrence(identity_times, successors, terminal, winner, matched, future_hits):
    """Replace one goal column, retaining rival timing and tape boundaries.

    Matched is a boolean over observed successor observations in tape order.
    Callers can supply a sensory query or a physical oracle mask against the
    same tape rows. Origin features and motor sequences stay fixed.
    """
    successors = np.asarray(successors)
    terminal = np.asarray(terminal)
    matched = np.asarray(matched)
    if matched.dtype != np.bool_ or terminal.shape != successors.shape or matched.shape != successors.shape:
        raise ValueError("Occurrence labels must describe each recorded successor")
    if len(identity_times) != len(successors) or not 0 <= winner < identity_times.shape[1]:
        raise ValueError("Occurrence winner is outside the original target table")
    # Use one synthetic winner to reuse the existing first-hit recurrence.
    hit = matched & (successors == winner)
    selected = future_hits(np.where(hit, 0, 1), terminal, 1)[:, 0]
    table = identity_times.copy()
    table[:, winner] = selected
    return table


def sensory_matches(features, reference, radius):
    """Match a frozen observation exemplar in standardized sensory space."""
    if radius < 0:
        raise ValueError("Occurrence radius must be nonnegative")
    return np.linalg.norm(features - reference, axis=1) <= radius
