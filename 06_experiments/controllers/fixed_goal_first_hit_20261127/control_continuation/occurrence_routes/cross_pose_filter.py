"""Filter with an explicit choice of visual memory and action dynamics."""

from align_belief import align_belief


class CrossPoseFilter:
    def __init__(self, visual, dynamics):
        self.visual = visual
        self.dynamics = dynamics
        self.to_dynamics = align_belief(visual.index, dynamics.index)
        self.to_visual = align_belief(dynamics.index, visual.index)

    def update(self, emission, previous, action):
        if previous is None:
            weights = emission
        else:
            predicted = self.dynamics.transitions[action] @ self.to_dynamics(previous)
            retained = (1 - self.visual.recovery) * self.to_visual(predicted)
            background = max(0., 1 - retained.sum()) / len(emission)
            weights = emission * (retained + background)
        return weights / weights.sum()
