"""Estimate target occupancy without aggregating labels within pose bins."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize


def votes(candidate_frames, stored_labels):
    weights = 1 / np.arange(1, candidate_frames.shape[1] + 1)
    weights /= weights.sum()
    return np.einsum("qkg,k->qg", stored_labels[candidate_frames], weights)


def history_features(evidence, history):
    """Build causal target/rival evidence independently for every tape."""
    features = []
    timeline = np.arange(len(evidence))
    for lag in range(history):
        available = timeline >= lag
        at = np.maximum(0, timeline - lag)
        own = evidence[at] * available[:, None]
        rival = own[:, np.arange(own.shape[1]) ^ 1]
        features.extend((own, rival))
    return np.stack(features, axis=-1)


class ArrivalReadout:
    def __init__(self, features, truth, regularizer=.001):
        x = features.reshape(-1, features.shape[-1])
        y = truth.astype(float).ravel()
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 1e-6)
        z = (x - self.mean) / self.scale

        def objective(parameters):
            weights, bias = parameters[:-1], parameters[-1]
            logits = z @ weights + bias
            residual = expit(logits) - y
            penalty = regularizer * np.square(weights).sum() / 2
            loss = (np.logaddexp(0., logits) - y * logits).mean() + penalty
            gradient = np.r_[z.T @ residual / len(z) + regularizer * weights, residual.mean()]
            return loss, gradient

        result = minimize(objective, np.zeros(z.shape[1]+1), jac=True, method="L-BFGS-B")
        if not result.success:
            raise RuntimeError(f"Arrival readout fit failed: {result.message}")
        self.weights, self.bias = result.x[:-1], result.x[-1]

    def predict(self, features):
        standardized = (features - self.mean) / self.scale
        return expit(standardized @ self.weights + self.bias)

    def parameters(self):
        return dict(mean=self.mean.tolist(), scale=self.scale.tolist(),
                    weights=self.weights.tolist(), bias=float(self.bias))


def predict_arrival(parameters, features):
    standardized = (features - parameters["mean"]) / parameters["scale"]
    return expit(standardized @ parameters["weights"] + parameters["bias"])
