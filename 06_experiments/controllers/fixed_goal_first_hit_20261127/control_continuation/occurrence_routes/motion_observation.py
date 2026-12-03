"""Fit motion observations from matched pairs of frozen visual features."""
import numpy as np

from goal_decoder import ridge


def fit_motion(features, successor, motion, actions):
    models = {}
    for action in np.unique(actions):
        take = actions == action
        x, y = features[take], motion[take]
        pair = np.column_stack((x, successor[take] - x))
        models[action] = (y.mean(axis=0), ridge(x, y), ridge(pair, y))
    return models


def estimates(models, features, successor, actions):
    if not set(np.unique(actions)) <= models.keys():
        raise ValueError("A held-out action was absent during motion fitting")
    output = {key: np.empty((len(features), 3)) for key in ("action", "current_view", "view_change")}
    for action, (mean, current, temporal) in models.items():
        take = actions == action
        x = features[take]
        output["action"][take] = mean
        output["current_view"][take] = x @ current[0] + current[1]
        pair = np.column_stack((x, successor[take] - x))
        output["view_change"][take] = pair @ temporal[0] + temporal[1]
    return output
