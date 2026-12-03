"""Qualify cross-tape visual matches by their observed action consequences."""
import numpy as np


def witness_scores(initial, future, word_agreement, length):
    """Keep only references that executed the same requested primitive word."""
    valid = word_agreement[..., :length].all(axis=-1)
    score = (initial + future[..., :length].mean(axis=-1)) / 2
    return np.where(valid, score, -np.inf)
