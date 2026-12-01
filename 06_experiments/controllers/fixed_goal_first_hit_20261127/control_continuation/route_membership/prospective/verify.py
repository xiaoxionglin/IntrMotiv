"""Verify the frozen DG4-only intervention against its archived exact-start panel."""

import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np


TARGET = 4
HORIZON = 256
BLOCKS = range(16, 32)
MODES = ("member", "blind")
ROLES = ("member", "member_blind", "ordered", "ordered_blind")
OLD = "route_context_prospective_20261201_r1"
PACKET_SHA = "7f49d2cba620b99ee62beb9d15340c169790051f4bbc1005997144024b4694f6"
OLD_RELEASE = "80911420f03af7e58f1c9919f2c698ecfccf74692cf417704df29c61e2db5c0b"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(test, message):
    if not test:
        raise ValueError(message)


def read_trial(root, mode, start, release, start_sha, atlas, required_receipt=None):
    """Check capture, exact start, complete time series and the first-arrival stop."""
    from hpc_runs.first_hit_control.physical_crossings import pack_path

    block, seed = start["block"], start["seed"]
    folder = root / mode / "results" / f"{block}_route_{TARGET}"
    path = folder / "receipt.json"
    rec_sha = digest(path)
    require(
        required_receipt is None or rec_sha == required_receipt,
        f"Archived receipt differs at {folder}",
    )
    files = {f: digest(folder / f) for f in ("compact.json", "trajectory.json")}
    require(
        read(path)
        == dict(binding=[release, start_sha, block, mode, TARGET], files=files),
        f"Trial role, release, origin or bytes differ at {folder}",
    )
    row = read(folder / "compact.json")
    trial = read(folder / "trajectory.json")
    trace = trial["trajectory"]
    actions = trial["executed_actions"]
    times = [
        next((i for i, x in enumerate(trace) if g in x["winner"]), None)
        for g in range(16)
    ]
    require(
        (
            row["policy"],
            row["block"],
            row["command"],
            row["seed"],
            row["source"],
            row["start_depth"],
        )
        == (mode, block, TARGET, seed, start["source"], 16),
        "Compact trial identity differs",
    )
    require(
        (
            trial["command"],
            trial["target"],
            trial["prefix_seed"],
            trial["horizon"],
            trial["source"],
            trial["prefix_actions"],
        )
        == (TARGET, TARGET, seed, HORIZON, start["source"], start["planned_prefix"]),
        "Native command or prefix differs",
    )
    require(
        trial["issued"]
        and row["issued"]
        and trial["exact_start_verified"]
        and trace[0]["position"] == start["position"]
        and trace[0]["rotation"] == start["rotation"],
        "Native origin differs",
    )
    require(
        row["times"] == times
        and row["elapsed"] == trial["elapsed"] == len(actions) <= HORIZON
        and all(type(a) is int and 0 <= a < 5 for a in actions),
        "Cross-label times or actions differ",
    )
    hit = times[TARGET]
    require(
        trial["hit_time"] == hit
        and trial["censored"]
        == row["censored"]
        == (trial["physical_done"] and hit is None)
        and (
            hit == len(actions)
            if hit is not None
            else row["censored"] or len(actions) == HORIZON
        ),
        "Native first-arrival stopping/censor rule differs",
    )
    field = pack_path(
        trial, atlas
    )  # authenticates DG, winner, source, pose, and action-time alignment
    visits = field["visits"][TARGET]
    summary = dict(
        source=start["source"],
        seed=seed,
        block=block,
        issued=True,
        hit_time=hit,
        elapsed=len(actions),
        censored=row["censored"],
        component_first_times=visits,
        mapped_entry=min(visits.values(), default=None),
        pose_samples=field["samples"],
        unsurveyed=field["unmapped"],
        outside_atlas=field["outside"],
        receipt_sha256=rec_sha,
    )
    if "feedback_stats" in row:
        stats = row["feedback_stats"]
        require(
            set(stats)
            == {
                "continuation_checks",
                "comparable",
                "discrete_unmatched",
                "outside_radius",
                "changed_action",
            }
            and all(type(x) is int and x >= 0 for x in stats.values())
            and 0
            <= stats["changed_action"]
            <= stats["outside_radius"]
            <= stats["comparable"]
            and stats["comparable"] + stats["discrete_unmatched"]
            == stats["continuation_checks"]
            <= len(actions),
            "Membership continuation counts differ",
        )
        summary["feedback_stats"] = stats
    return row, trial, summary


def observations(path):
    return [
        (x["position"], x["rotation"], x["dg"], x["winner"], x["exclusive"])
        for x in path["trajectory"]
    ]


def compare_prefix(path, reference):
    """Equal actions from a common start require equal recorded poses and sensory observations."""
    left, right = path["executed_actions"], reference["executed_actions"]
    n = next(
        (i for i, (a, b) in enumerate(zip(left, right)) if a != b),
        min(len(left), len(right)),
    )
    a, b = observations(path), observations(reference)
    count = min(n + 1, len(a), len(b))
    require(
        count > 0 and a[:count] == b[:count],
        "Identical action prefix led to different observed states",
    )
    require(
        n < min(len(left), len(right)) or (len(left) == len(right) and a == b),
        "Identical DG4 action prefix with incompatible stopping time",
    )
    return dict(
        identical_actions_and_sensory_path=left == right,
        verified_common_actions=n,
        verified_common_observations=count,
        first_different_action=n if left != right else None,
    )


def measure(row):
    """Sharp time bounds given an observed winner, a complete path, or a terminal missing successor."""
    hit, censored = row["hit_time"], row["censored"]
    arrival = float(hit is not None)
    lower = hit if hit is not None else row["elapsed"] if censored else HORIZON
    upper = hit if hit is not None else HORIZON
    return np.asarray(
        [[arrival, float(bool(arrival or censored))], [lower, upper]], dtype=float
    )


def describe(stats, samples):
    means = stats.mean(axis=0)
    boot = stats[samples].mean(axis=1)
    return {
        name: dict(
            bounds=means[i].tolist(),
            percentile95=[
                float(np.quantile(boot[:, i, 0], 0.025)),
                float(np.quantile(boot[:, i, 1], 0.975)),
            ],
        )
        for i, name in enumerate(("arrival", "restricted_time"))
    }


def summarize(records, draws=10000, seed=261218):
    seeds = [r["seed"] for r in records]
    require(
        len(seeds) == len(set(seeds)) and bool(seeds),
        "Seed panel is empty or duplicated",
    )
    samples = np.random.default_rng(seed).integers(len(seeds), size=(draws, len(seeds)))
    by_role = {
        role: np.stack([measure(r["policies"][role]) for r in records])
        for role in ROLES
    }
    policies, contrasts = {}, {}
    for role, values in by_role.items():
        rows = [r["policies"][role] for r in records]
        policies[role] = dict(
            seeds=len(rows),
            hits=sum(r["hit_time"] is not None for r in rows),
            censored=sum(r["censored"] for r in rows),
            mean_time_counting_nonhits_at_horizon=float(
                np.mean(
                    [
                        r["hit_time"] if r["hit_time"] is not None else HORIZON
                        for r in rows
                    ]
                )
            ),
            mapped=sum(r["mapped_entry"] is not None for r in rows),
            with_unknown_pose=sum(
                r["unsurveyed"] + r["outside_atlas"] > 0 for r in rows
            ),
            unmapped_entries_possible=sum(
                r["mapped_entry"] is None
                and (r["unsurveyed"] + r["outside_atlas"] > 0 or r["censored"])
                for r in rows
            ),
            observed_poses=sum(r["pose_samples"] for r in rows),
            unsurveyed_poses=sum(r["unsurveyed"] for r in rows),
            outside_poses=sum(r["outside_atlas"] for r in rows),
            **describe(values, samples),
        )
    for role, other in (
        ("member", "member_blind"),
        ("member", "ordered"),
        ("member", "ordered_blind"),
        ("member_blind", "ordered_blind"),
        ("ordered", "ordered_blind"),
    ):
        differences = by_role[role] - by_role[other][:, :, ::-1]
        known = (by_role[role][:, 0, 0] == by_role[role][:, 0, 1]) & (
            by_role[other][:, 0, 0] == by_role[other][:, 0, 1]
        )
        hit = by_role[role][:, 0, 0].astype(bool)
        base = by_role[other][:, 0, 0].astype(bool)
        contrasts[f"{role}_minus_{other}"] = dict(
            rescued=int(np.sum(known & hit & ~base)),
            lost=int(np.sum(known & ~hit & base)),
            both_hit=int(np.sum(known & hit & base)),
            neither_hit=int(np.sum(known & ~hit & ~base)),
            unresolved_pairs=int(np.sum(~known)),
            **describe(differences, samples),
        )
    return dict(
        policies=policies,
        paired_seed_contrasts=contrasts,
        bootstrap=dict(draws=draws, seed=seed, unit="reset seed"),
    )


def accounting(root):
    jobs = {}
    ids = set()
    for b in BLOCKS:
        for mode in MODES:
            path = root / "jobs" / f"{mode}_{b}_4.json"
            rec = read(path)
            require(
                rec["command"][-4:] == [str(root / "run.sh"), mode, str(b), "4"]
                and f"--chdir={root}" in rec["command"]
                and str(rec["job"]).isdigit()
                and rec["job"] not in ids,
                f"Unexpected Slurm trial registration {path}",
            )
            ids.add(rec["job"])
            jobs[path.name] = digest(path)
    for count in range(13):
        status = subprocess.check_output(
            [
                "sacct",
                "-X",
                "-n",
                "-P",
                "-j",
                ",".join(sorted(ids)),
                "-o",
                "JobIDRaw,State,ExitCode,Elapsed",
            ],
            text=True,
        ).splitlines()
        if (
            {r.split("|")[0] for r in status} == ids
            and len(status) == len(ids)
            and all(r.split("|")[1:3] == ["COMPLETED", "0:0"] for r in status)
        ):
            return dict(jobs=jobs, sacct=status)
        if count != 12:
            time.sleep(5)
    raise ValueError(f"Incomplete acquisition history: {status}")


def run(root):
    import starts
    from hpc_runs.first_hit_control.physical_crossings import Atlas
    from hpc_runs.first_hit_control.trace_analysis import load_field

    old = root.parent / OLD
    packet = old / "native.complete.json.gz"
    require(
        digest(packet) == PACKET_SHA and digest(old / "release.sha256") == OLD_RELEASE,
        "Wrong archived all-goal panel",
    )
    previous = json.loads(gzip.decompress(packet.read_bytes()))
    require(
        previous["release"] == OLD_RELEASE
        and previous["acquisition_release"] == digest(old / "starts.sha256"),
        "Archived acquisition or native release differs",
    )
    prior = {
        (r["block"], r["policy"]): r
        for r in previous["records"]
        if r["depth"] == 16 and r["command"] == TARGET
    }
    require(len(prior) == 32, "Archived DG4 panel differs")
    release = digest(root / "release.sha256")
    audit = (
        root.parent / "full_analysis_recovery_release_20261130/field_reuse_audit.json"
    )
    field = Path(read(audit)["artifacts"]["common_panel_fields"]["path"])
    require(
        digest(audit) == previous["atlas_audit_sha256"]
        and digest(field) == previous["atlas_sha256"],
        "Independent field atlas differs",
    )
    atlas = Atlas(load_field(audit, field, 16))
    records = []
    for b in BLOCKS:
        key = str(b)
        start, meta = starts.read_start(old, b)
        coverage = previous["coverage"][key]
        start_sha = digest(old / f"block_{b:02}" / "starts/receipt.json")
        require(
            start is not None
            and meta["attained"]
            and meta["source"] != TARGET
            and meta["block"] == b
            and (meta["depth"], meta["seed"], len(meta["planned_prefix"]))
            == (16, 72500 + b - 16, 16)
            and all(
                meta[k] == coverage[k]
                for k in (
                    "seed",
                    "depth",
                    "source",
                    "attained",
                    "position",
                    "rotation",
                    "signature_sha256",
                )
            )
            and start_sha == previous["receipts"][key]["start"],
            "Changed prospective start",
        )
        roles, paths = {}, {}
        for folder, mode, role in (
            (old, "ordered", "ordered"),
            (old, "blind", "ordered_blind"),
            (root, "member", "member"),
            (root, "blind", "member_blind"),
        ):
            is_old = folder == old
            receipt = previous["receipts"][key]["trials"][mode]["4"] if is_old else None
            compact, paths[role], scored = read_trial(
                folder,
                mode,
                meta,
                OLD_RELEASE if is_old else release,
                start_sha,
                atlas,
                receipt,
            )
            if is_old:
                archived = prior[b, mode]
                require(
                    all(archived[k] == v for k, v in compact.items())
                    and scored["mapped_entry"] == archived["mapped_entry"]
                    and scored["unsurveyed"] + scored["outside_atlas"]
                    == archived["unknown"],
                    "Archived score differs",
                )
            else:
                require("feedback_stats" in scored, "Membership rule counters absent")
            roles[role] = scored
        require(
            all(
                observations(path)[0] == observations(paths["ordered"])[0]
                for path in paths.values()
            ),
            "Controller arms received different sensory starts",
        )
        records.append(
            dict(
                block=b,
                seed=meta["seed"],
                source=meta["source"],
                start_receipt_sha256=start_sha,
                signature_sha256=meta["signature_sha256"],
                DG4_witness_in_earlier_panel=TARGET in coverage["witnessed"],
                policies=roles,
                member_vs_ordered=compare_prefix(paths["member"], paths["ordered"]),
                blind_vs_original_blind=compare_prefix(
                    paths["member_blind"], paths["ordered_blind"]
                ),
            )
        )
    return dict(
        schema="intrmotiv/prospective-matched-DG4-only/v1",
        release=release,
        archived_release=OLD_RELEASE,
        archived_packet_sha256=PACKET_SHA,
        atlas_sha256=previous["atlas_sha256"],
        records=records,
        scores=summarize(records),
        accounting=accounting(root),
        scope="One nominal DG4 command per arm and seed. Common-action sensory prefixes are checked against the earlier paths. A within-panel command-swap effect cannot be estimated.",
    )


if __name__ == "__main__":
    print(
        json.dumps(
            run(Path(__file__).resolve().parent), separators=(",", ":"), allow_nan=False
        )
    )
