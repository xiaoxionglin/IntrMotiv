"""Compare worker predictions against a common visual evidence distribution."""

import numpy as np


def predictive_evidence(predicted, emission, background, recovery):
    """Score one action's predicted occupancy, retaining shared recovery mass."""
    retained = (1 - recovery) * predicted
    return (emission * retained).sum(axis=-1) + np.maximum(0., 1 - retained.sum(axis=-1)) * background


def choose_action(worker_values, evidence, fallback):
    """Dispatch the worker with greatest evidence-weighted route value."""
    maxima = worker_values.max(axis=-1)
    ranking = maxima * evidence
    selected = ranking.argmax(axis=-1)
    # Index one is the established replay worker.
    selected = np.where(ranking[..., 1] == ranking.max(axis=-1), 1, selected)
    actions = worker_values.argmax(axis=-1)
    decision = np.take_along_axis(actions, selected[..., None], axis=-1)[..., 0]
    return np.where(maxima.max(axis=-1) > 0, decision, fallback), selected
