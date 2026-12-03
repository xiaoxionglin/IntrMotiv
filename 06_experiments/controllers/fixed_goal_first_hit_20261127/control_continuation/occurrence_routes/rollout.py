"""Measure physical arrival with the same worker, route bank and deadline."""
import numpy as np


def drive(api, bank, state_codes, goal, fallback, seed, horizon=128, *, common_start=None, route_observer=None, route_feature=None, pose_action=None, sense_action=None,
          decision_observer=None):
    """Run one frozen command from an unscreened reset and retain decision-time poses."""
    obs, state = api["fresh"](seed)
    if common_start is not None:
        common_start(api["signature"](obs, state))
    bank.routes.begin()
    position, winners, actions = [], [], []
    done = False
    for step in range(horizon + 1):
        _, core, state = api["encode"](obs, state, goal)
        x = core.detach().cpu().numpy()
        winner, detail = (int(v[0]) for v in state_codes(x, 16, 71))
        pose, rotation = api["pose"](obs)
        position.append(np.asarray(pose).reshape(-1)[:2].tolist())
        winners.append(winner)
        if step == horizon:
            break
        default = int(fallback[detail, goal])
        if sense_action is not None:
            action = sense_action(actions[-1] if actions else None, horizon - step, default)
        elif pose_action is None:
            feature = (bank.origin.apply(x[0, 1136:1149]) if route_feature is None else route_feature())
            action = bank.routes.choose(feature, detail, winner, goal, horizon - step, default)
            if route_observer is not None:
                route_observer(bank.routes, step)
        else:
            yaw = float(np.asarray(rotation).reshape(-1)[1])
            action = pose_action(position[-1], yaw, horizon - step, default)
        if decision_observer is not None:
            yaw = float(np.asarray(rotation).reshape(-1)[1])
            decision_observer(position[-1], yaw, horizon - step, action)
        actions.append(action)
        obs, done = api["advance"](action)
        if done:
            break
    return dict(position=position, winners=winners, actions=actions, native_done=bool(done))


def arrival(path, targets, radius=200):
    """Return first observed physical entry times and the first region reached."""
    position = np.asarray(path["position"])
    if position.ndim != 2 or position.shape[1] != 2 or not np.isfinite(position).all():
        raise ValueError("Invalid decision-time physical trajectory")
    distance = np.linalg.norm(position[:, None] - np.asarray(targets)[None], axis=-1)
    times = [int(i[0]) if len(i) else None for i in
             (np.flatnonzero(distance[:, idx] <= radius) for idx in range(2))]
    present = [i for i in range(2) if times[i] is not None]
    first = min(present, key=lambda i: times[i]) if present else None
    if len(present) == 2 and times[0] == times[1]:
        raise ValueError("Expected disjoint command neighborhoods")
    return dict(times=times, first=first, already_inside=0 in times)
