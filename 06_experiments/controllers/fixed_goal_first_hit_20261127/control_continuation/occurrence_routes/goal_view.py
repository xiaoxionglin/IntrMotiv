"""Ground an example goal view to a target center in the existing pose graph."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


class GoalView:
    def __init__(self, localizer, width=100, radius=200):
        centers = localizer.keys[:, :2] * width
        self.centers, self.center_index = np.unique(centers, axis=0, return_inverse=True)
        neighbors = cKDTree(self.centers).query_ball_point(centers, radius)
        lengths = [len(indices) for indices in neighbors]
        self.footprint = csr_matrix(
            (np.ones(sum(lengths)), (np.concatenate(neighbors), np.repeat(np.arange(len(centers)), lengths))),
            shape=(len(self.centers), len(centers)),
        )
        self.localizer = localizer

    def center(self, candidate_nodes):
        """Maximize retrieved location mass within the arrival tolerance."""
        likelihood = self.localizer.likelihood(candidate_nodes)
        mass = self.footprint @ likelihood
        candidates = np.flatnonzero(mass == mass.max())
        # A plateau can contain several centers. First prefer a location
        # represented by a candidate, using its best rank to break that tie.
        local = self.center_index[candidate_nodes]
        tied_local = local[np.isin(local, candidates)]
        return int(tied_local[0] if len(tied_local) else candidates[0])
