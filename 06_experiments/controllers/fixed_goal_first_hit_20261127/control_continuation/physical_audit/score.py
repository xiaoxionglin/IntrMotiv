"""Score pose-based control on canonical, receipt-bound first-hit DMLab packets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hpc_runs.first_hit_control.aggregate_evaluation import file_hash, contrast_summary
from hpc_runs.first_hit_control.physical_crossings import (
    Atlas,
    pack_path,
    pair_score,
    own_summary,
    paired_summary,
)
from hpc_runs.first_hit_control.trace_analysis import load_field


GOALS = tuple(range(16))
POLICIES = ("one_step", "planned", "blind")
PILOT_SOURCES = (0, 8)


def read(path):
    return json.loads(path.read_text())


def verify_packet(directory, binding, filename):
    receipt = read(directory / "receipt.json")
    if receipt["binding"] != binding or receipt["files"] != {
        filename: file_hash(directory / filename)
    }:
        raise ValueError(f"Packet binding or files mismatch at {directory}")
    return receipt


def read_command(root, prefix_binding, key):
    cohort, source, repeat, policy, command = key
    directory = (
        root / "packets" / cohort / f"s{source}_r{repeat}" / policy / str(command)
    )
    verify_packet(directory, [*prefix_binding, *key], "trials.jsonl")
    with (directory / "trials.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    if sorted(row["target"] for row in rows) != list(GOALS):
        raise ValueError("Incomplete or duplicate set of scored targets")
    for row in rows:
        identity = tuple(
            row[k] for k in ("cohort", "source", "repeat", "policy", "command")
        )
        if identity != key or row["commanded"] != (row["target"] == command):
            raise ValueError("Row does not belong to saved packet")
    return next(row for row in rows if row["commanded"]), file_hash(
        directory / "receipt.json"
    )


class FootprintDistances:
    """Distance in world XY coordinates to rectangular occupied component bins."""

    def __init__(self, atlas):
        bounds, labels = atlas.field["bounds"], atlas.field["components"]
        occupancy = atlas.field["occupancy"] > 0
        origin = np.array([bounds.x_min, bounds.y_min])
        width = (
            np.array([bounds.x_max - bounds.x_min, bounds.y_max - bounds.y_min])
            / labels.shape[:2]
        )
        self.rectangles = []
        for g in range(atlas.goals):
            bins = np.argwhere((labels[:, :, g] > 0) & occupancy)
            if not len(bins):
                raise ValueError(f"No surveyed footprint for DG {g}")
            low = origin + bins * width
            self.rectangles.append((low, low + width))

    def running_minimum(self, xy, goal):
        low, high = self.rectangles[goal]
        point = xy[:, None, :]
        gap = np.maximum(np.maximum(low - point, point - high), 0)
        distance = np.sqrt(np.square(gap).sum(axis=2)).min(axis=1)
        return np.minimum.accumulate(distance)


def movement(xy, yaw):
    if len(xy) < 2:
        raise ValueError("Movement requires a successor pose")
    delta = np.diff(xy, axis=0)
    same = np.all(delta == 0, axis=1)
    turned = (np.diff(yaw) + 180) % 360 - 180 != 0
    return dict(
        whole_yaw_only=bool(same.all() and turned.any()),
        whole_pose_static=bool(same.all() and not turned.any()),
        last_step_yaw_only=bool(same[-1] and turned[-1]),
        any_xy_translation=bool(not same.all()),
        max_xy_excursion=float(np.linalg.norm(xy - xy[:1], axis=1).max()),
    )


def compact_path(row, atlas, distances):
    path = pack_path(row, atlas)
    if path is None:
        return None
    path["approach"] = np.stack(
        [distances.running_minimum(path["xy"], goal) for goal in range(atlas.goals)]
    )
    steps = np.linalg.norm(np.diff(path["xy"], axis=0), axis=1)
    path["jump_seen"] = np.r_[False, np.maximum.accumulate(steps > 250)]
    pose0 = row["trajectory"][0]
    path["start"] = (
        row["prefix_seed"],
        tuple(row["prefix_actions"]),
        tuple(pose0["position"]),
        tuple(pose0["rotation"]),
        tuple(pose0["dg"]),
    )
    path["motion"] = None
    if row["hit_time"] is not None and row["hit_time"] > 0:
        yaw = np.array([sample["rotation"][1] for sample in row["trajectory"]])
        path["motion"] = movement(path["xy"], yaw)
    return path


def paired(own, other, source, goal, rival):
    result = pair_score(own, other, goal, rival)
    result.update(
        source=source, goal=goal, rival=rival, distance_difference=None, jump=None
    )
    if not result["missing"]:
        limit = result["limit"]
        result["distance_difference"] = float(
            other["approach"][goal, limit] - own["approach"][goal, limit]
        )
        result["jump"] = bool(own["jump_seen"][limit] or other["jump_seen"][limit])
    return result


def approach_summary(pairs, sources):
    valid = [r for r in pairs if not r["missing"]]
    aligned = [
        dict(
            source=r["source"],
            lower=r["distance_difference"],
            upper=r["distance_difference"],
        )
        for r in valid
    ]
    summary = contrast_summary(aligned, sources)
    return dict(
        declared=len(pairs),
        observed=len(valid),
        missing=len(pairs) - len(valid),
        observed_mean=summary["point_estimate_if_fully_identified"],
        observed_source_cluster_interval=summary["source_cluster_bootstrap"][
            "identification_endpoint_envelope"
        ],
    )


def score_group(own, pairs, sources):
    motion = [p["motion"] for p, _ in own if p is not None and p["motion"] is not None]
    excursions = [m["max_xy_excursion"] for m in motion]
    sensitivity = [
        r for r in pairs if r["stratum"] == "initial_neither" and r["jump"] is False
    ]
    return dict(
        own=own_summary(own),
        winner_motion=dict(
            noninitial_hits=len(motion),
            **{
                k: sum(m[k] for m in motion)
                for k in (
                    "whole_yaw_only",
                    "whole_pose_static",
                    "last_step_yaw_only",
                    "any_xy_translation",
                )
            },
            max_xy_excursion_quartiles=np.quantile(
                excursions, [0.25, 0.5, 0.75]
            ).tolist()
            if excursions
            else None,
        ),
        footprint_order=paired_summary(pairs, sources),
        neither_initial_footprint_order=paired_summary(
            [r for r in pairs if r["stratum"] == "initial_neither"], sources
        ),
        approach=approach_summary(pairs, sources),
        neither_initial_no_jump_approach=approach_summary(sensitivity, sources),
    )


def analyze(root, audit_path, field_path, phase, cohort):
    sources, repeats = (
        (PILOT_SOURCES, range(1)) if phase == "pilot" else (GOALS, range(3))
    )
    if phase == "pilot" and cohort != "fresh":
        raise ValueError("Pilot uses fresh histories")
    audit, fit = read(audit_path), read(root / "report.json")
    if (
        audit["all_recorded_checks_passed"] is not True
        or audit["artifacts"]["checkpoint"]["sha256"] != fit["checkpoint_sha256"]
    ):
        raise ValueError(
            "Independent atlas and action model have different donor provenance"
        )
    policy_sha = file_hash(root / "policy.npz")
    if fit["policy_sha256"] != policy_sha:
        raise ValueError("Model report differs from executed policy")
    release_sha = file_hash(root / "files.sha256")
    verify_packet(root / "starts", [release_sha], "starts.pt")
    binding = [file_hash(root / "starts/receipt.json"), policy_sha]
    atlas = Atlas(load_field(audit_path, field_path, len(GOALS)))
    distances = FootprintDistances(atlas)
    start_keys, output = {}, {}
    packet_hash = hashlib.sha256()
    for policy in POLICIES:
        own, pairs = [], []
        for source in sources:
            for repeat in repeats:
                paths = {}
                for goal in GOALS:
                    row, receipt_sha = read_command(
                        root, binding, (cohort, source, repeat, policy, goal)
                    )
                    packet_hash.update(receipt_sha.encode())
                    paths[goal] = compact_path(row, atlas, distances)
                    if paths[goal] is not None:
                        local_key = source, repeat
                        if (
                            start_keys.setdefault(local_key, paths[goal]["start"])
                            != paths[goal]["start"]
                        ):
                            raise ValueError(
                                "Requests or policies differ in initial pose, cue, or replay prefix"
                            )
                    if goal != source:
                        own.append((paths[goal], goal))
                for goal in GOALS:
                    if goal != source:
                        pairs.extend(
                            paired(paths[goal], paths[rival], source, goal, rival)
                            for rival in GOALS
                            if rival not in (goal, source)
                        )
        output[policy] = score_group(own, pairs, sources)
        output[policy]["per_target"] = {
            g: score_group(
                [(p, label) for p, label in own if label == g],
                [r for r in pairs if r["goal"] == g],
                sources,
            )
            for g in GOALS
        }
    return dict(
        schema="intrmotiv/native-physical-command-audit/v1",
        cohort=cohort,
        phase=phase,
        sources=list(sources),
        repeats=len(repeats),
        posed_histories=len(start_keys),
        atlas_sha256=file_hash(field_path),
        field_audit_sha256=file_hash(audit_path),
        starts_receipt_sha256=binding[0],
        source_release_manifest_sha256=release_sha,
        policy_sha256=policy_sha,
        donor_sha256=fit["checkpoint_sha256"],
        sorted_loop_packet_receipt_digest=packet_hash.hexdigest(),
        scorer_sha256=file_hash(__file__),
        results=output,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "field-audit", "field-npz", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--cohort", choices=("original", "fresh"), required=True)
    parser.add_argument("--phase", choices=("pilot", "full"), required=True)
    args = parser.parse_args()
    result = analyze(
        args.root, args.field_audit, args.field_npz, args.phase, args.cohort
    )
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
