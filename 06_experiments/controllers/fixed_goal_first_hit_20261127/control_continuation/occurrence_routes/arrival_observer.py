"""Estimate physical endpoint occupancy from the existing visual belief."""
import numpy as np
from scipy.sparse import csr_matrix


def joint_posterior(event, state_mass, emission, previous, transition, recovery):
    """Combine observed transition outcomes with the same recovery as the pose filter."""
    predicted = (1 - recovery) * (transition @ previous)
    background = max(0., 1 - predicted.sum()) / len(predicted)
    evidence = float(emission @ (predicted + background))
    joint = (1 - recovery) * event + background * state_mass
    if evidence <= 0:
        raise ValueError("Visual evidence has no probability under the filter")
    return (joint @ emission) / evidence


class ArrivalObserver:
    def __init__(self, model, packets, centers):
        self.model = model
        centers = np.asarray(centers)
        position = np.concatenate([t["position"][1:, :2] for t in packets])
        self.inside_center = np.linalg.norm(centers[:, None] - model.position[None], axis=-1) <= 200
        event = np.linalg.norm(centers[:, None] - position[None], axis=-1) <= 200
        n = model.size
        total_by_destination = np.maximum(np.bincount(model.successors, minlength=n), 1)
        self.membership = np.array([np.bincount(model.successors, weights=hits, minlength=n)
                                    / total_by_destination for hits in event])
        self.transitions = []
        sample = model.rows // model.actions
        for action in range(model.actions):
            rows, indices = np.nonzero(event & (model.rows % model.actions == action))
            destinations = rows * n + model.successors[indices]
            origin = sample[indices]
            mass = 1 / model.counts[model.rows[indices]]
            self.transitions.append(csr_matrix((mass, (destinations, origin)), shape=(len(centers) * n, n)))

    def predict(self, localizer, emission, previous=None, action=None):
        posterior = localizer.update(emission, previous, action)
        by_state = self.membership @ posterior
        by_center = self.inside_center[:, posterior.argmax()]
        if previous is None:
            return posterior, by_center, by_state, by_state
        event = (self.transitions[action] @ previous).reshape(self.membership.shape)
        by_event = joint_posterior(event, self.membership, emission, previous,
                                   localizer.transitions[action], localizer.recovery)
        return posterior, by_center, by_state, np.clip(by_event, 0., 1.)
