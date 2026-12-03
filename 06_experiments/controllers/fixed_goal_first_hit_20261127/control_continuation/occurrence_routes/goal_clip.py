"""Ground the marked frame of an archived clip from both directions."""
import numpy as np


def clip_beliefs(localizer, emissions, actions, center):
    """Return one-sided and combined beliefs over the centered observation."""
    forward = localizer.update_compatible(emissions[0])
    for step in range(1, center + 1):
        forward = localizer.update_compatible(emissions[step], forward, actions[step - 1])
    backward = localizer.update_compatible(emissions[-1])
    for step in range(len(actions) - 1, center - 1, -1):
        backward = localizer.update_compatible(emissions[step], backward, actions[step], reverse=True)

    center_view = emissions[center]
    weights = np.divide(forward * backward, center_view, where=center_view > 0,
                        out=np.zeros_like(forward))
    combined = weights / weights.sum() if weights.sum() > 0 else center_view / center_view.sum()
    return forward, backward, combined
