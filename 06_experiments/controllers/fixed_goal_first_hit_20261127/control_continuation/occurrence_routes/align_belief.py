"""Match belief and planning states by key when their archives differ."""

import numpy as np


def align_belief(source, destination):
    """Project belief to the planner, leaving unmodeled mass without action value."""
    shared = [(i, destination[key]) for key, i in source.items() if key in destination]
    origins = np.asarray([i for i, _ in shared], dtype=int)
    targets = np.asarray([j for _, j in shared], dtype=int)

    def project(posterior):
        belief = np.zeros(len(destination), dtype=posterior.dtype)
        belief[targets] = posterior[origins]
        return belief

    return project
