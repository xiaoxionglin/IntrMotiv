"""Reconcile the frozen panel with newly executed, previously unsupported requests."""
import gzip
import json
from pathlib import Path

import numpy as np

import extend
import extra_register
import verify
from deep_bank import DEPTH, NEW_TAPES, digest, prefix
from extra_worker import make_extended_bank
from native_deep import make_bank, query_key
from register import BLOCKS, MODES


ORIGINAL_PACKET = "8da7bf83fab8dafd5295aedaa5f4155d1794681dc34dacfc0dd1a8f0b52fa39e"


def selected(anchor, mode, goal):
    return anchor.blind if mode == "blind" else anchor.routes.get(goal, anchor.blind)


def identical_policy_choice(before, after, mode, goal):
    """The entire initial action tape and every expected winner determine playback."""
    first, second = selected(before, mode, goal), selected(after, mode, goal)
    return (before.source == after.source and np.array_equal(first.actions, second.actions) and
            np.array_equal(first.winners, second.winners))


def certified_trial(directory, binding):
    names = ("compact.json", "trajectory.json")
    receipt = directory / "receipt.json"
    if verify.read(receipt) != dict(binding=binding, files={f: digest(directory / f) for f in names}):
        raise ValueError(f"Native packet checksum or binding mismatch at {directory}")
    return verify.read(directory / names[0]), verify.read(directory / names[1]), digest(receipt)


def run(root):
    from hpc_runs.first_hit_control.physical_crossings import Atlas, pack_path
    from hpc_runs.first_hit_control.trace_analysis import load_field

    original = root.parent / extend.BASE_NAME
    complete = original / "native.complete.json.gz"
    if digest(complete) != ORIGINAL_PACKET or digest(original / "release.sha256") != extend.BASE_RELEASE:
        raise ValueError("The original deep-origin release or complete outcomes changed")
    prior = json.loads(gzip.decompress(complete.read_bytes()))
    packets, hashes = extend.prepared(root)
    n = 1 + len(NEW_TAPES)
    old_count = len(BLOCKS) * n
    before = make_bank(packets[:old_count])
    after = make_extended_bank(packets)
    signature = digest(root / "release.sha256")
    if prior["release"] != extend.BASE_RELEASE or prior["tapes"] != hashes[:old_count]:
        raise ValueError("Parent run and tape hashes differ")
    old_rows = {(r["block"], r["policy"], r["command"]): r for r in prior["records"]}
    expected = {(b, m, g) for b in BLOCKS for m in MODES for g in range(16)}
    if set(old_rows) != expected or len(old_rows) != len(prior["records"]):
        raise ValueError("Original native command panel is incomplete")
    override = {(b, "aware", g) for b in BLOCKS for g in prior["coverage"][str(b)]["pooled_unwitnessed"]}
    if override != {(extend.BLOCK, "aware", 10)}:
        raise ValueError("The registered new query differs from the original support gap")
    audit = root.parent / "full_analysis_recovery_release_20261130/field_reuse_audit.json"
    atlas_path = Path(verify.read(audit)["artifacts"]["common_panel_fields"]["path"])
    atlas = Atlas(load_field(audit, atlas_path, 16))
    if digest(atlas_path) != prior["atlas_sha256"]:
        raise ValueError("The independent physical-field atlas changed")
    records, coverage = [], {}
    for i, block in enumerate(BLOCKS):
        approach = prefix(block)
        key = query_key(packets[i * n])
        initial, expanded = before[key], after[key]
        own_packets = packets[i * n:(i + 1) * n]
        if block == extend.BLOCK:
            own_packets = [*own_packets, *packets[old_count:]]
        own = {int(w) for p in own_packets for w in p["winner"][DEPTH + 1:]} - {16, initial.source}
        starts = root.parent / "independent_planner_64_20261130_r1" / f"block_{block:02}/starts"
        start_sha = digest(starts / "receipt.json")
        for mode in MODES:
            for goal in range(16):
                old = old_rows[block, mode, goal]
                fresh = (block, mode, goal) in override
                origin = root if fresh else original
                release, tape_hashes = (signature, hashes) if fresh else (extend.BASE_RELEASE, hashes[:old_count])
                trial = origin / "results" / f"{block}_{mode}_{goal}"
                raw, path, seal = certified_trial(trial, [release, start_sha, tape_hashes, block, approach, mode, goal])
                if fresh:
                    if any(raw[k] != old[k] for k in ("seed", "source", "pose", "rotation", "prefix", "query_key")):
                        raise ValueError("New query did not start at the same physical and recurrent origin")
                    winners, _ = verify.verify_trial(raw, path, block=block, mode=mode, goal=goal,
                                                      approach=approach, key=key, anchor=expanded)
                    field = pack_path(path, atlas)
                    row = dict(raw, mapped_entry=min(field["visits"][goal].values(), default=None),
                               unknown=field["outside"] + field["unmapped"], distinct=len(set(winners) - {16}),
                               edges=sorted({(a, b) for a, b in zip(winners, winners[1:]) if a != b}))
                else:
                    if any(old[k] != v for k, v in raw.items()):
                        raise ValueError("Original certified compact and complete outcomes disagree")
                    if not identical_policy_choice(initial, expanded, mode, goal):
                        raise ValueError(f"Cannot reuse a changed action or expected-winner sequence at {trial}")
                    verify.verify_trial(raw, path, block=block, mode=mode, goal=goal,
                                        approach=approach, key=key, anchor=initial)
                    row = dict(old)
                row.update(same_origin_witness=goal in own, pooled_witness=goal in expanded.routes,
                           route_supported=goal in expanded.routes, fresh=fresh, receipt_sha256=seal)
                records.append(row)
        observed = {g for r in records if r["block"] == block
                    for g, t in enumerate(r["times"]) if t is not None} | own
        coverage[block] = dict(source=initial.source, approach=approach, same_origin_witnesses=sorted(own),
                               pooled_witnesses=sorted(expanded.routes), pooled_unwitnessed=expanded.missing,
                               tapes_at_key=sum(query_key(p) == key for p in packets),
                               observed_reachable=sorted(observed), unassessed=sorted(set(range(16)) - observed))
    verify.tasks = extra_register.tasks
    return dict(records=records, scores=verify.summarize(records), coverage=coverage, tapes=hashes,
                origins_share_query_key=prior["origins_share_query_key"], release=signature,
                parent_packet_sha256=ORIGINAL_PACKET, parent_release=extend.BASE_RELEASE,
                atlas_sha256=prior["atlas_sha256"], parent_accounting=prior["accounting"],
                accounting=verify.accounting(root))


if __name__ == "__main__":
    print(json.dumps(run(Path(__file__).resolve().parent), separators=(",", ":"), allow_nan=False))
