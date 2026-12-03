"""Reweight an empirical transition row using a predicted body-frame motion."""
import numpy as np


def predict_motion_weighted(belief, origins, successors, motion, prediction, variance):
    use = belief[origins] > 0
    source = origins[use]
    destination = successors[use]
    residual = (motion[use] - prediction) / np.sqrt(variance)
    score = -0.5 * np.square(residual).sum(axis=1)
    largest = np.full(len(belief), -np.inf)
    np.maximum.at(largest, source, score)
    mass = np.exp(score - largest[source])
    denom = np.bincount(source, weights=mass, minlength=len(belief))
    weight = mass / denom[source] * belief[source]
    return np.bincount(destination, weights=weight, minlength=len(belief))
