"""Retrospective contextual dispatch on the signed older DG membership panel."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import tarfile

import numpy as np

from contextual_dispatch import calibrate, choose_all
from score_panel import load_panel


def score(archive):
    with tempfile.TemporaryDirectory() as path, tarfile.open(archive, "r:gz") as packed:
        expected = {"panel_blind_0.json", *(f"panel_member_{i}.json" for i in range(16))}
        for member in packed.getmembers():
            if member.isfile():
                name = Path(member.name).name
                assert name in expected
                expected.remove(name)
                with packed.extractfile(member) as file:
                    (Path(path) / name).write_bytes(file.read())
        assert not expected
        rows = load_panel(Path(path))

    def pose(row):
        return [*np.ravel(row["position"])[:2], np.ravel(row["rotation"])[1]]

    state = np.array([pose(r) for r in rows[0]])
    phase = np.array([r["training"] for r in rows[0]])
    times = np.asarray([[[-1 if t is None else t for t in r["dg_times"]] for r in arm]
                        for arm in rows]).transpose(1, 2, 0)
    initially_active = times == 0
    assert np.all(initially_active == initially_active[:, :, :1])
    eligible = ~initially_active[:, :, 0]
    hits = times >= 0
    choices = np.arange(16)
    targets = np.tile(choices, (np.count_nonzero(~phase), 1))
    indices = np.flatnonzero(~phase)[:, None]
    direct = hits[indices, targets, targets + 1]

    def select_all(outcomes, valid, defaults, *, fit_default=False):
        train = outcomes[phase]
        k, fit = calibrate(train, state[phase], valid[phase], None if fit_default else defaults)
        selected = {}
        for label, neighbors in (("fixed", None), ("contextual", k)):
            selected[label] = np.stack([choose_all(train, state[phase], p, defaults, neighbors, valid[phase])
                                        for p in state[~phase]])
        return k, {str(k): int(value) for k, value in fit.items()}, selected

    k, fit, selected = select_all(hits[:, :, 1:], eligible, choices)
    dg = dict(eligible=int(eligible[~phase].sum()), direct=int((eligible[~phase] & direct).sum()),
              blind=int((eligible[~phase] & hits[~phase, :, 0]).sum()),
              uniform_dispatch=float((eligible[~phase] * hits[~phase, :, 1:].mean(axis=2)).sum()),
              witnessed=int((eligible[~phase] & hits[~phase, :, 1:].any(axis=2)).sum()),
              neighbors=k, calibration=fit, by_route={})
    for label, alternative in selected.items():
        arrived = hits[indices, targets, alternative + 1]
        dg["by_route"][label] = dict(
            arrived=int((eligible[~phase] & arrived).sum()),
            overrides=int((eligible[~phase] & (alternative != targets)).sum()),
            gained=int((eligible[~phase] & arrived & ~direct).sum()),
            lost=int((eligible[~phase] & ~arrived & direct).sum()),
        )

    pickup = np.asarray([[row["first_hit"] is not None for row in arm] for arm in rows]).T
    default = int(pickup[phase, 1:].sum(axis=0).argmax())
    k, fit, selected = select_all(pickup[:, None, 1:], np.ones((len(state), 1), dtype=bool),
                                  [default], fit_default=True)
    default_hits = pickup[~phase, default + 1]
    physical = dict(trials=int(np.count_nonzero(~phase)), default_command=default,
                    default_pickups=int(default_hits.sum()), blind=int(pickup[~phase, 0].sum()),
                    uniform_dispatch=float(pickup[~phase, 1:].mean(axis=1).sum()),
                    witnessed=int(pickup[~phase, 1:].any(axis=1).sum()), neighbors=k, calibration=fit, by_route={})
    for label, alternative in selected.items():
        arrived = pickup[indices, alternative + 1]
        physical["by_route"][label] = dict(
            pickups=int(arrived.sum()), overrides=int((alternative != default).sum()),
            gained=int((arrived & ~default_hits[:, None]).sum()),
            lost=int((~arrived & default_hits[:, None]).sum()),
        )

    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    return dict(archive_sha256=checksum, train_resets=int(phase.sum()),
                held_out_resets=int(np.count_nonzero(~phase)), dg=dg, physical=physical)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.archive), indent=2))
