"""Pair one realized goal-free stream per native start with independently issued archived commands."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parents[2]
sys.path.extend([str(SHARED), str(SHARED.parents[3])])
from revisit_control.score import metrics


HORIZON = 256
SEEDS = range(72500, 72516)
GOALS = range(16)
MODES = ("uniform", "ordered", "blind")
PRIMARY = "7f49d2cba620b99ee62beb9d15340c169790051f4bbc1005997144024b4694f6"


def intervals(hit_time, unknown, elapsed, order):
    """Projection or command outcome, in percentage points and decisions.

    If the episode ends, its last executed primitive has an unobserved successor.
    That primitive is the earliest possible first hit for any as-yet-unseen identity.
    """
    hit = hit_time is not None
    lo = hit_time if hit else (elapsed if unknown else HORIZON)
    hi = hit_time if hit else HORIZON
    return [100. * hit, 100. * (hit or unknown), lo, hi, 100. * order[0], 100. * order[1]]


def summarize(values, eligible, draws):
    """Sum per seed first: both depths and all DGs remain paired on every bootstrap draw."""
    # values: seed × depth × DG × outcome bound; eligible: seed × depth × DG.
    per_seed = np.where(eligible[..., None], values, 0).sum(axis=(1, 2))
    counts = eligible.sum(axis=(1, 2))
    requests = int(counts.sum())
    if not requests:
        return dict(eligible=0)
    boot_counts = draws @ counts
    valid = boot_counts > 0
    estimate = per_seed.sum(axis=0) / requests
    boot = (draws[valid] @ per_seed) / boot_counts[valid, None]
    result = dict(eligible=requests, resampled_draws_with_data=int(valid.sum()))
    for i, key in enumerate(("arrival_pp", "time_including_misses", "order_pp")):
        j = i * 2
        result[key] = dict(bounds=estimate[j:j + 2].tolist(),
                           paired_seed_ci95=[float(np.quantile(boot[:, j], .025)),
                                             float(np.quantile(boot[:, j + 1], .975))] if len(boot) else None)
    return result


def compare(primary, uniform, *, n_draws=10000, random_seed=20261203):
    if uniform["primary_packet_sha256"] != PRIMARY:
        raise ValueError("The uniform study did not use the published prospective cohort")
    by_block = {r["block"]: r for r in uniform["records"]}
    if len(uniform["records"]) != 32 or set(by_block) != set(range(32)):
        raise ValueError("Missing or duplicate assigned uniform streams")
    by_command = {(r["block"], r["policy"], r["command"]): r for r in primary["records"]}
    expected = {(b, mode, g) for b in range(32) for mode in MODES[1:] for g in GOALS}
    if len(by_command) != len(primary["records"]) or set(by_command) != expected:
        raise ValueError("Missing or duplicate archived commanded trials")
    for uniform_key, primary_key in (("acquisition_release_sha256", "acquisition_release"), ("atlas_sha256", "atlas_sha256")):
        if uniform[uniform_key] != primary[primary_key]:
            raise ValueError(f"Different prospective evidence in {uniform_key}")

    shape = (len(SEEDS), 2, len(GOALS))
    eligible = np.ones(shape, dtype=bool)
    grounded = np.zeros(shape, dtype=bool)
    data = {m: np.zeros((*shape, 6), dtype=float) for m in MODES}
    start_results = {}
    for b in range(32):
        u, original = by_block[b], primary["coverage"][str(b)]
        i, depth = b % len(SEEDS), b // len(SEEDS)
        seed = SEEDS[i]
        if ((u["seed"], u["depth"]) != (seed, 16 * depth) or
                any(u[k] != original[k] for k in ("seed", "depth", "source", "attained", "signature_sha256")) or
                u["start_receipt_sha256"] != primary["receipts"][str(b)]["start"]):
            raise ValueError(f"Uniform and archived starts disagree for block {b}")
        issued = u["attained"]
        source = u["source"]
        grounded[i, depth] = issued
        if source in GOALS:
            eligible[i, depth, source] = False
        start_row = dict(seed=seed, depth=16*depth, source=source, attained=issued, policies={})
        for mode in MODES:
            if mode == "uniform":
                times = u["first_winner"] if issued else [None] * 16
                if len(times) != 16 or (issued and any(
                        t is not None and not 0 <= t <= u["observed_successors"] for t in times)):
                    raise ValueError("Invalid projected first-hit times")
                canceled = [issued and u["physical_terminal"] and t is None for t in times]
                elapsed = [u["executed"] if issued else 0] * 16
                order = {g: (0., 0.) for g in GOALS}  # Every command reuses one path by definition.
            else:
                rows = [by_command[b, mode, g] for g in GOALS]
                if any((r["source"], r["seed"], r["depth"], r["issued"]) !=
                       (source, seed, 16 * depth, issued) for r in rows):
                    raise ValueError("Archived trial has a different start or availability")
                times = [r["times"][g] for g, r in enumerate(rows)]
                canceled = [r["censored"] and t is None for r, t in zip(rows, times)]
                elapsed = [r["elapsed"] for r in rows]
                order = {x["goal"]: x["order"] for x in metrics(rows, horizon=HORIZON)} if issued else {}
            for g in GOALS:
                if not issued:
                    # No observation exists, so retain every potentially noninitial request.
                    bounds = intervals(None, True, 1, (0., 0.) if mode == "uniform" else (-1., 1.))
                else:
                    bounds = intervals(times[g], canceled[g], elapsed[g], order.get(g, (0., 0.)))
                data[mode][i, depth, g] = bounds
            start_mean = data[mode][i, depth, eligible[i, depth]].mean(axis=0)
            start_row["policies"][mode] = dict(first_hit_by_DG=times,
                 eligible=int(eligible[i, depth].sum()), arrival_pp=start_mean[:2].tolist(),
                 time_including_misses=start_mean[2:4].tolist(), order_pp=start_mean[4:].tolist(),
                 censored_or_unissued_DGs=[g for g in GOALS if canceled[g] or not issued],
                 noninitial_observed_hits=int(sum(eligible[i, depth, g] and times[g] is not None for g in GOALS)))
        start_results[b] = start_row

    widths = np.array([1, 0, 3, 2, 5, 4])
    # Identification bounds on a difference use the opposite bound of the paired control.
    for mode in MODES[1:]:
        data[f"{mode}_minus_uniform"] = data[mode] - data["uniform"][..., widths]
    rng = np.random.default_rng(random_seed)
    draws = rng.multinomial(len(SEEDS), [1/len(SEEDS)] * len(SEEDS), size=n_draws)
    scopes = {"all_potential_noninitial": eligible}
    if not grounded.all():
        scopes["attained_noninitial"] = eligible & grounded
    results = {}
    for scope, mask in scopes.items():
        stratified = {}
        for label, ix in (("reset", [0]), ("interior", [1]), ("both_depths", [0, 1])):
            result = {}
            for g in [None, *GOALS]:
                use = mask[:, ix, :].copy()
                if g is not None:
                    use &= np.arange(16) == g
                groups = {}
                for name, all_values in data.items():
                    values = all_values[:, ix, :, :]
                    out = summarize(values, use, draws)
                    if name in MODES:
                        out["observed_hits"] = int((values[..., 0] * use).sum()/100)
                        out["unresolved"] = int(((values[..., 1]-values[..., 0]) * use).sum()/100)
                    groups[name] = out
                result["all" if g is None else str(g)] = groups
            stratified[label] = result
        results[scope] = stratified
    acquired = sum(bool(x["attained"]) for x in by_block.values())
    return dict(actual_uniform_tapes=acquired, projected_DG_outcomes=16*acquired,
                actual_archived_commands={m:sum(r["issued"] for (b, mode, g),r in by_command.items() if mode == m) for m in MODES[1:]},
                originally_assigned_starts=32, initially_satisfied_by_depth=(~eligible).sum(axis=(0, 2)).tolist(),
                physical_terminal_uniform_tapes=sum(x["attained"] and x["physical_terminal"] for x in by_block.values()),
                per_start=start_results, estimates=results,
                scope="All sixteen registered seeds on one donor and map, each at reset and after its sixteen-action prefix; no filtering by winner or outcome.",
                interpretation="The uniform projections stop one realized tape at each goal's first winner. Their command-order contrast is identically zero by construction. The ordered and blind records are separately executed commands. Percentile intervals resample whole seeds, pairing all arms and both depths. These intervals describe variation across the selected seeds with their sampled paths; they do not measure repeated-stream variation at one given start.",
                draw_count=n_draws, bootstrap_seed=random_seed)


def read(path):
    data = path.read_bytes()
    return data, json.loads(gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uniform", type=Path, nargs="?", default=HERE / "native.json")
    parser.add_argument("--primary", type=Path, default=HERE.parent / "native.json.gz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    uniform_bytes, uniform = read(args.uniform)
    primary_bytes, primary = read(args.primary)
    if hashlib.sha256(primary_bytes).hexdigest() != PRIMARY or uniform["primary_packet_sha256"] != PRIMARY:
        raise ValueError("The archived controls are not from the registered prospective release")
    report = compare(primary, uniform)
    report["input_sha256"] = {"primary": PRIMARY, "uniform": hashlib.sha256(uniform_bytes).hexdigest()}
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(output, end="")
    else:
        args.output.write_text(output)
