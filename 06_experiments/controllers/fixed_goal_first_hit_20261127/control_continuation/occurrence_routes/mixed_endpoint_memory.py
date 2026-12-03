"""Counterbalance replay and uniform tapes at a fixed memory budget."""

from collect_endpoint_replay import ARMS, REPLICAS, plan


def assignments():
    """Return column selections in the verified supplement's loading order."""
    commands = plan(0, pilot=True) + [entry for replica in REPLICAS for entry in plan(replica)]
    assert len(commands) == len(set(commands)) == 32
    # Each consecutive group of eight came from one replica.
    return tuple(tuple(ARMS[(index + variant) % 2] for index in range(len(commands)))
                 for variant in (0, 1))


def mix_supplements(supplements):
    assert all(len(supplements[arm]) == 32 for arm in ARMS)
    return {f"mixed_{i}": [supplements[arm][j] for j, arm in enumerate(assignment)]
            for i, assignment in enumerate(assignments())}
