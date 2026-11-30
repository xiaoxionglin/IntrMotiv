"""Pure prefix checks copied verbatim from the sealed metrics_v2 scorer."""

def compare_prefix(longest, current):
    shared = min(len(longest), len(current))
    return (current if len(current) > len(longest) else longest), longest[:shared] == current[:shared]


def blind_prefixes(rows):
    action_ref, observation_ref = [], []
    action_ok = observation_ok = True
    for row in rows:
        actions, trace = row["executed_actions"], row["trajectory"]
        # A physical terminal takes an action but does not yield a certified final observation.
        if len(actions) != row["elapsed"] or len(trace) != len(actions) + 1 - int(row["successor_unknown"]):
            raise ValueError("Incomplete blind trace")
        observed = []
        for i, state in enumerate(trace):
            if state["elapsed"] != i:
                raise ValueError("Blind trace has a decision-time gap")
            # The outgoing action is censored at the end of a shorter trajectory.
            observed.append(tuple(state[k] for k in ("position", "rotation", "dg", "winner")))
        action_ref, same_actions = compare_prefix(action_ref, actions)
        observation_ref, same_observations = compare_prefix(observation_ref, observed)
        action_ok &= same_actions
        observation_ok &= same_observations
    return dict(issued_commands=len(rows), same_actions=action_ok, same_pose_and_dg=observation_ok)
