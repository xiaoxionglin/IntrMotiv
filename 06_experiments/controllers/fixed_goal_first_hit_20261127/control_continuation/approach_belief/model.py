"""Binary hidden-context transition model with a scalar causal filter and first-hit planning."""
import numpy as np
from scipy.sparse import csr_matrix


def posterior(prior, likelihood, switch):
    weight = prior * likelihood
    total = weight.sum(axis=-1, keepdims=True)
    observed = np.divide(weight, total, out=prior.copy(), where=total > 0)
    return (1-switch)*observed + switch*observed[..., ::-1]


def plan(kernels, winners, goals, switch, discount=.99):
    """Last successor category denotes terminal failure; terminal hits use separate categories."""
    states, actions = kernels.shape[1:3]
    goal_event = winners[:, None] == np.arange(goals)
    value = np.zeros((2, states, goals))
    sparse = [csr_matrix(row.reshape(states*actions, -1)) for row in kernels]
    for _ in range(4000):
        prior_value = (1-switch)*value + switch*value[::-1]
        q = []
        for m, mat in enumerate(sparse):
            live = goal_event[:states] + (~goal_event[:states]) * discount * prior_value[m]
            payoff = np.concatenate((live, goal_event[states:]), axis=0)
            q.append((mat @ payoff).reshape(states, actions, goals))
        q = np.stack(q)
        updated = q.max(axis=2)
        if np.max(np.abs(updated-value)) < 1e-10:
            return q
        value = updated
    raise RuntimeError("First-hit planning did not converge")


def smooth(emission, episodes, steps, switch):
    """Forward/backward probabilities at observed transitions, accounting for gaps."""
    n = len(episodes)
    alpha = np.empty(n)
    beta = np.empty(n)
    start = np.r_[True, episodes[1:] != episodes[:-1]]
    gaps = np.r_[1, np.maximum(1, np.diff(steps))]
    mix = (1 - (1-2*switch)**gaps)/2
    for i, (l0,l1) in enumerate(emission):
        p = .5 if start[i] else mix[i] + (1-2*mix[i])*alpha[i-1]
        alpha[i] = p*l0/(p*l0+(1-p)*l1)
    beta[-1] = .5
    for i in range(n-2,-1,-1):
        if start[i+1]:
            beta[i] = .5
            continue
        b = beta[i+1]
        l, r = emission[i+1] * [b, 1-b]
        beta[i] = mix[i+1] + (1-2*mix[i+1])*l/(l+r)
    gain = alpha*beta
    return gain/(gain+(1-alpha)*(1-beta))


def fit(state, action, successor, episode, step, pooled, initial, switch, prior_count=5):
    """MAP-like smoothed categorical updates, conditional on observed states and actions."""
    states, actions, outcomes = pooled.shape
    responsibility = initial.copy()
    for iteration in range(80):
        emissions = []
        kernels = []
        for mass in (responsibility, 1-responsibility):
            counts = prior_count * pooled.copy()
            np.add.at(counts, (state,action,successor), mass)
            probs = counts/counts.sum(axis=-1, keepdims=True)
            kernels.append(probs)
            emissions.append(probs[state,action,successor])
        new = smooth(np.stack(emissions,axis=1), episode, step, switch)
        change = np.mean(np.abs(new-responsibility))
        if change < 1e-4:
            break
        responsibility = new
    return np.stack(kernels), dict(iterations=iteration+1, mean_update=float(change))
