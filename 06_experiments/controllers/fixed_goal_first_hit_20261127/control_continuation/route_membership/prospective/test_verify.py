"""Small matched paths test native role bindings, sensors, stops, fields and paired bounds."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from hpc_runs.first_hit_control.physical_crossings import Atlas
from hpc_runs.intrmotiv_study.spatial_contract import SpatialBounds

spec = importlib.util.spec_from_file_location(
    "membership_prospective_verify", Path(__file__).with_name("verify.py")
)
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def save(path, data):
    path.write_text(json.dumps(data))


def fixture(root):
    folder = root / "member/results/16_route_4"
    folder.mkdir(parents=True)
    origin = dict(
        block=16,
        seed=72500,
        source=16,
        position=[0.0, 0.0, 0.0],
        rotation=[0.0, 0.0, 0.0],
        planned_prefix=[1] * 16,
    )
    times = [None] * 16
    times[4] = 1
    row = dict(
        block=16,
        source=16,
        seed=72500,
        policy="member",
        command=4,
        issued=True,
        elapsed=1,
        censored=False,
        start_depth=16,
        times=times,
    )
    track = []
    for t, ids in enumerate(([], [4])):
        track.append(
            dict(
                elapsed=t,
                remaining=256 - t,
                action=1 if t == 0 else None,
                position=[float(t), 0.0, 0.0],
                rotation=origin["rotation"],
                winner=ids,
                exclusive=ids,
                dg=[float(g in ids) for g in range(16)],
            )
        )
    path = dict(
        command=4,
        target=4,
        issued=True,
        source=16,
        commanded=True,
        repeat=0,
        policy="first_hit",
        prefix_seed=72500,
        prefix_actions=[1] * 16,
        horizon=256,
        exact_start_verified=True,
        hit_time=1,
        elapsed=1,
        censored=False,
        physical_done=False,
        hit=True,
        trajectory_end_observed=True,
        executed_actions=[1],
        trajectory=track,
    )
    save(folder / "compact.json", row)
    save(folder / "trajectory.json", path)

    def seal():
        save(
            folder / "receipt.json",
            dict(
                binding=["release", "start", 16, "member", 4],
                files={
                    f: v.digest(folder / f) for f in ("compact.json", "trajectory.json")
                },
            ),
        )

    seal()
    return folder, origin, path, seal


class TestDG4(unittest.TestCase):
    def test_trial_authentication_and_spatial_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder, origin, path, seal = fixture(root)
            atlas = Atlas(
                dict(
                    bounds=SpatialBounds(-2, 2, -2, 2),
                    occupancy=np.ones((4, 4)),
                    components=np.ones((4, 4, 16), dtype=int),
                )
            )

            def check():
                return v.read_trial(root, "member", origin, "release", "start", atlas)

            _, _, out = check()
            self.assertEqual(
                (out["hit_time"], out["mapped_entry"], out["pose_samples"]), (1, 0, 2)
            )
            with self.assertRaisesRegex(ValueError, "Archived receipt"):
                v.read_trial(root, "member", origin, "release", "start", atlas, "bad")
            path["trajectory"][1]["winner"] = [3]
            save(folder / "trajectory.json", path)
            with self.assertRaisesRegex(ValueError, "bytes differ"):
                check()
            seal()
            with self.assertRaisesRegex(ValueError, "Cross-label times"):
                check()
            path["trajectory"][1]["winner"] = [4]
            path["trajectory"][1]["dg"][4] = 0
            save(folder / "trajectory.json", path)
            seal()
            with self.assertRaisesRegex(ValueError, "Saved detector events"):
                check()

    def test_previous_blind_is_a_matched_path_not_an_identical_controller(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, path, _ = fixture(Path(tmp))
            other = deepcopy(path)
            self.assertTrue(
                v.compare_prefix(path, other)["identical_actions_and_sensory_path"]
            )
            other["executed_actions"][0] = 2
            other["trajectory"][1]["position"][0] = 9.0
            self.assertEqual(
                v.compare_prefix(path, other)["verified_common_observations"], 1
            )
            other["trajectory"][0]["position"][0] = 9.0
            with self.assertRaisesRegex(ValueError, "Identical action prefix"):
                v.compare_prefix(path, other)

    def test_discordance_censor_and_paired_sampling(self):
        def row(t, censored=False):
            return dict(
                hit_time=t,
                censored=censored,
                elapsed=15 if censored else t or 256,
                mapped_entry=None,
                unsurveyed=1,
                outside_atlas=0,
                pose_samples=20,
            )

        records = []
        for i, (tested, reference) in enumerate(
            ((row(2), row(None)), (row(None), row(3)), (row(None, True), row(None)))
        ):
            records.append(
                dict(
                    seed=72500 + i,
                    policies=dict(
                        member=tested,
                        member_blind=reference,
                        ordered=reference,
                        ordered_blind=reference,
                    ),
                )
            )
        a = v.summarize(records, draws=100)
        change = a["paired_seed_contrasts"]["member_minus_ordered"]
        self.assertEqual(
            (change["rescued"], change["lost"], change["unresolved_pairs"]), (1, 1, 1)
        )
        self.assertEqual(change["arrival"]["bounds"], [0, 1 / 3])
        self.assertEqual(
            a["policies"]["member"]["restricted_time"]["bounds"],
            [(2 + 256 + 15) / 3, (2 + 256 + 256) / 3],
        )
        self.assertEqual(
            a["paired_seed_contrasts"]["ordered_minus_ordered_blind"]["arrival"][
                "percentile95"
            ],
            [0.0, 0.0],
        )


if __name__ == "__main__":
    unittest.main()
