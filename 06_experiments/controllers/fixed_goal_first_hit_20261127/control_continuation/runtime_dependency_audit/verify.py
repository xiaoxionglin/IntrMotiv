"""Verify an isolated SciPy supplement against the byte-pinned native acting release."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import scipy
import torch
import hpc_runs.first_hit_control as package


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def independent_state(cores, goals, expanded):
    trace = cores[:, : goals * expanded].reshape(len(cores), goals, expanded)
    by_slot = np.where(trace.max(1) > 0, trace.argmax(1), goals)
    now = by_slot[:, 0]
    context = np.full(len(cores), goals)
    for slot in by_slot[:, 1:].T:
        eligible = (context == goals) & (slot != now) & (slot < goals)
        context[eligible] = slot[eligible]
    return now * (goals + 1) + context


def verify(native, wheel_dir, wheel, replay):
    if not Path(scipy.__file__).resolve().is_relative_to(wheel_dir.resolve()):
        raise ValueError("Interpreter did not load the supplied isolated wheel")
    package.__path__.insert(0, str(native / "overlay"))
    from hpc_runs.first_hit_control import randomized_action_probe as probe
    from hpc_runs.first_hit_control import randomized_action_adapter as acting
    from hpc_runs.first_hit_control.runtime_adapter import GoalLayout

    report = json.loads((native / "report.json").read_text())
    if (
        not all(
            Path(m.__file__).resolve().is_relative_to(native.resolve())
            for m in (probe, acting)
        )
        or sha(Path(probe.__file__)) != report["source_sha256"]
        or sha(native / "policy.npz") != report["policy_sha256"]
        or sha(replay) != report["replay_sha256"]
    ):
        raise ValueError("Native code, frozen fit, policy or replay pin differs")
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "files.sha256"], check=True, cwd=native
    )
    if (
        pytest.main(
            [
                "-q",
                "-p",
                "no:cacheprovider",
                str(native / "test_randomized_action_adapter.py"),
            ]
        )
        != 0
    ):
        raise RuntimeError("The original deployment tests failed")
    layout = GoalLayout(**report["layout"])
    with np.load(replay, allow_pickle=False) as archive:
        cores = archive["core"]
    counts = {}
    with np.load(native / "policy.npz", allow_pickle=False) as fit:
        for label, name, blind in (
            ("requested_immediate", "one_step_action", False),
            ("requested_planned", "planned_action", False),
            ("command_blind", "planned_action", True),
        ):
            table = fit[name]
            actor = acting.ActionTable(
                table, layout, report["expanded"], report["actions"], blind=blind
            )
            if blind:
                expected = np.repeat(
                    np.apply_along_axis(
                        lambda row: np.bincount(
                            row, minlength=report["actions"]
                        ).argmax(),
                        1,
                        table,
                    )[:, None],
                    layout.goals,
                    axis=1,
                )
            else:
                expected = table
            decisions = 0
            for i in range(0, len(cores), 128):
                sample = cores[i : i + 128]
                states = independent_state(sample, layout.goals, report["expanded"])
                ids = torch.arange(layout.goals).repeat(len(sample))
                inputs = torch.as_tensor(sample).repeat_interleave(layout.goals, 0)
                got = (
                    actor(inputs, ids, None)
                    .argmax(1)
                    .numpy()
                    .reshape(len(sample), layout.goals)
                )
                if not np.array_equal(got, expected[states]):
                    raise ValueError(f"Native actions differ for {label} at block {i}")
                decisions += got.size
            counts[label] = decisions
    return dict(
        scope="local Python import and frozen C05 action qualification",
        wheel_sha256=sha(wheel),
        numpy_version=np.__version__,
        torch_version=torch.__version__,
        scipy_version=scipy.__version__,
        original_test_module_passed=True,
        n_cores=len(cores),
        actions_equal=counts,
        frozen_manifest_sha256=sha(native / "files.sha256"),
        frozen_fit_sha256=report["source_sha256"],
        frozen_table_sha256=report["policy_sha256"],
        frozen_replay_sha256=report["replay_sha256"],
        verifier_sha256=sha(Path(__file__)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "wheel-dir", "wheel", "replay", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.native, args.wheel_dir, args.wheel, args.replay)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
