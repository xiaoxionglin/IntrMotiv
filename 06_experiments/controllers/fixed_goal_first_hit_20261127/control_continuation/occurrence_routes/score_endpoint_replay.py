"""Audit support gains from matched frozen-policy replay and uniform collection."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from collect_endpoint_replay import ARMS, BUDGET, REPLICAS, plan, uniform_word
from endpoint_prospective import CONFIRMATION_SEEDS
from pose_support import pose_key
from score import tapes
from score_early_belief import run as score_pair
from score_endpoint_prospective import read
from score_native_support import SpatialSupport, path_support
from score_route_order import digest, read_packet


def verify(root, replica, pilot=False):
    bank = root.parent / "occurrence_bank_20261203_r1"
    source = root.parent / "action_model_native_20261130_r1/worker.py"
    folder = (root / ("pilot" if pilot else f"replica_{replica}")).resolve()
    release = digest(folder.parent / "release.sha256")
    receipt = json.loads((folder / "receipt.json").read_text())
    manifest = digest(bank / "arrival_events_native_r1.sha256")
    assert receipt["binding"] == [release, digest(source), manifest, replica, pilot]
    if pilot:
        assert release == "288ee427a7e29fde23869c99619e4c9481af743a16320c846d9c4257f80e2b74"
    assert receipt["files"] == {name: digest(folder / name) for name in ("tapes.npz", "commands.json")}
    record = json.loads((folder / "commands.json").read_text())
    assert record["seed"] == 847000 + replica and len(record["start_sha256"]) == 64
    expected = plan(replica, pilot)
    assert [(r["goal"], r["choice"]) for r in record["commands"]] == expected
    by_arm = {arm: [] for arm in ARMS}
    names = ("actions", "position", "rotation", "projection_input")
    with np.load(folder / "tapes.npz") as packet:
        for (goal, choice), entry in zip(expected, record["commands"], strict=True):
            trial = score_pair(bank, goal, record["seed"], "arrival_events")
            folder_name = bank / "arrival_events" / f"{goal}_{record['seed']}"
            assert entry["path_sha256"] == digest(folder_name / "paths.json")
            path = read_packet(folder_name, trial["binding"])[-2+choice]
            assert path["mode"] == "arrival_events_graph" and path["choice"] == choice
            for arm in ARMS:
                tape = {field: packet[f"{arm}_{goal}_{choice}_{field}"] for field in names}
                assert len(tape["actions"]) == BUDGET
                assert all(len(tape[name]) == BUDGET + 1 and np.isfinite(tape[name]).all() for name in names[1:])
                by_arm[arm].append(tape)
            replay, uniform = (by_arm[arm][-1] for arm in ARMS)
            assert np.array_equal(replay["actions"], path["actions"])
            assert np.array_equal(replay["position"][:, :2], path["position"])
            assert np.array_equal(uniform["actions"], uniform_word(replica, goal, choice))
            assert all(np.array_equal(replay[name][0], uniform[name][0]) for name in names[1:])
    return by_arm


def exact_support(tapes):
    rows, successors = set(), set()
    for tape in tapes:
        nodes = pose_key(tape["position"], tape["rotation"][:, 1], 100)
        for start, action, end in zip(nodes[:-1], tape["actions"], nodes[1:], strict=True):
            rows.add((start, action))
            successors.add((start, action, end))
    return rows, successors


def coverage(tapes, probe, paths):
    rows, successors = exact_support(tapes)
    probe_rows, probe_successors = exact_support(probe)
    spatial = SpatialSupport(tapes)
    native = {"first16": Counter(), "before_region": Counter()}
    for path in paths:
        for window, counts in path_support(path, spatial).items():
            native[window].update(counts)
    return dict(observed_queries=len(rows & probe_rows), probe_queries=len(probe_rows),
                observed_outcomes=len(successors & probe_successors), probe_outcomes=len(probe_successors),
                prospective=native)


def load_supplements(root):
    additions = verify(root, 0, pilot=True)
    for replica in REPLICAS:
        verified = verify(root, replica)
        for arm in ARMS:
            additions[arm].extend(verified[arm])
    assert all(len(episodes) == 32 for episodes in additions.values())
    return additions


def collection_binding(root):
    return [digest(root / "release.sha256"), digest(root / "score_endpoint_replay.sha256"),
            digest(root / "endpoint_replay.json"), digest(root / "pilot/receipt.json"),
            *[digest(root / f"replica_{r}/receipt.json") for r in REPLICAS]]


def run(root, pilot=False):
    if pilot:
        verify(root, 0, True)
        return dict(authenticated=True, seed=847000, decisions_per_arm=BUDGET)
    bank = root.parent / "occurrence_bank_20261203_r1"
    projection = root.parent / "occurrence_projection_20261203_r1"
    archive = list(tapes(projection))
    train, probe = ([t for b, t in archive if b < 44], [t for b, t in archive if b >= 44])
    panel = json.loads((bank / "physical_panel.json").read_text())
    targets = [[target["position"] for target in item["targets"]] for item in panel]
    paths = []
    for seed in CONFIRMATION_SEEDS:
        for goal in range(len(targets)):
            paths.extend(p for p in read(bank, goal, seed, targets[goal]) if not p["physical"]["already_inside"])
    assert len(paths) == 242
    additions = load_supplements(root)
    return dict(fresh_commands=len(paths), decisions_per_arm=BUDGET * len(additions["replay"]),
                baseline=coverage(train, probe, paths),
                supplements={arm: coverage(train + extra, probe, paths) for arm, extra in additions.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve(), args.pilot), indent=2))
