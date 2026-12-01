"""Verify the executed routes, blind shared prefixes, physical fields and Slurm receipts."""
import json
from pathlib import Path
import subprocess
import time

from deep_bank import DEPTH, HORIZON, NEW_TAPES, digest, prefix, prepared
from native_deep import make_bank, query_key
from paired_scores import aggregate, metrics
from register import BLOCKS, MODES, tasks


def read(path):
    return json.loads(path.read_bytes())


def accounting(root):
    ids = [read(root / "jobs" / (name + ".json"))["job"]
           for name, *_ in tasks() if name != "physical"]
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated collection or evaluation job receipt")
    for attempt in range(13):
        output = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", ",".join(ids),
                                          "-o", "JobIDRaw,State,ExitCode,Elapsed"], text=True).splitlines()
        if ({x.split("|")[0] for x in output} == set(ids) and
                all(x.split("|")[1:3] == ["COMPLETED", "0:0"] for x in output)):
            return output
        if attempt < 12:
            time.sleep(5)
    raise ValueError("Collection or native trial job accounting incomplete: " + str(output))


def verify_trial(row, path, *, block, mode, goal, approach, key, anchor):
    trace = path["trajectory"]
    actions = path["executed_actions"]
    winners = [sample["winner"][0] if sample["winner"] else 16 for sample in trace]
    key_list = [key[0].hex(), key[1], key[2].hex()]
    source = winners[0]
    times = [winners.index(g) if g in winners else None for g in range(16)]
    if (not path["exact_start_verified"] or not row["issued"] or not path["issued"] or
            (row["block"], row["policy"], row["command"]) != (block, mode, goal) or
            path["command"] != goal or path["horizon"] != HORIZON or
            path["source"] != source or row["source"] != source or anchor.source != source or
            list(path["prefix_actions"][-DEPTH:]) != approach or row["prefix"] != approach or
            row["origin"] != key[2].hex() or row["query_key"] != key_list or
            row["pose"] != trace[0]["position"] or row["rotation"] != trace[0]["rotation"] or
            row["times"] != times or path["hit_time"] != times[goal] or
            path["elapsed"] != len(actions) or row["elapsed"] != len(actions) or
            row["seed"] != path["prefix_seed"] or row["censored"] != path["censored"]):
        raise ValueError(f"Trial or observation mismatch for {block}/{mode}/{goal}")
    selected = anchor.blind if mode == "blind" else anchor.routes.get(goal, anchor.blind)
    exact = (actions == selected.actions[:len(actions)].tolist() and
             winners[1:] == selected.winners[:len(actions)].tolist())
    supported = goal in anchor.routes
    if (not row["approach_matched"] or row["prefix_verified"] != exact or
            (goal != source and row["route_supported"] != supported)):
        raise ValueError("Exploration route and live prefix accounting disagree")
    observations = [(s["position"], s["rotation"], s["dg"]) for s in trace]
    return winners, (actions, observations)


def summarize(records):
    scores = {}
    for mode in MODES:
        by_block, pooled = {}, []
        for block in BLOCKS:
            panel = [r for r in records if (r["policy"], r["block"]) == (mode, block)]
            calculated = metrics(panel, horizon=HORIZON)
            for item in calculated:
                row = next(r for r in panel if r["command"] == item["goal"])
                item.update(supported=row["route_supported"], exact=row["prefix_verified"])
            by_block[block] = aggregate(calculated)
            pooled.extend(calculated)
        total = aggregate(pooled)
        total.update(already_satisfied=len(BLOCKS) * 16 - len(pooled),
                     witnessed=sum(s["supported"] for s in pooled),
                     prefix_verified=sum(s["exact"] for s in pooled),
                     unsupported_arrivals=sum(s["hit"] and not s["supported"] for s in pooled))
        groups = {g: [s for s in pooled if s["goal"] == g] for g in range(16)}
        scores[mode] = dict(all=total, by_start=by_block,
                            by_goal={g: aggregate(group) if group else {"requests": 0}
                                     for g, group in groups.items()})
    return scores


def run(root):
    from hpc_runs.first_hit_control.physical_crossings import Atlas, pack_path
    from hpc_runs.first_hit_control.trace_analysis import load_field

    signature = digest(root / "release.sha256")
    packets, hashes = prepared(root)
    bank = make_bank(packets)
    audit = root.parent / "full_analysis_recovery_release_20261130/field_reuse_audit.json"
    atlas_path = Path(read(audit)["artifacts"]["common_panel_fields"]["path"])
    atlas = Atlas(load_field(audit, atlas_path, 16))
    records, coverage = [], {}
    tapes_per_origin = len(NEW_TAPES) + 1
    origin_keys = [query_key(packets[i * tapes_per_origin]) for i in range(len(BLOCKS))]
    for i, block in enumerate(BLOCKS):
        approach = list(prefix(block))
        key = origin_keys[i]
        anchor = bank[key]
        own_packets = packets[i * tapes_per_origin:(i + 1) * tapes_per_origin]
        own = {int(w) for packet in own_packets for w in packet["winner"][DEPTH + 1:]} - {16, anchor.source}
        coverage[block] = dict(source=anchor.source, same_origin_witnesses=sorted(own),
                               pooled_witnesses=sorted(anchor.routes), pooled_unwitnessed=anchor.missing,
                               tapes_at_key=sum(query_key(p) == key for p in packets), approach=approach)
        starts = root.parent / "independent_planner_64_20261130_r1" / f"block_{block:02}/starts"
        origin_signatures, blind = set(), []
        for mode in MODES:
            for goal in range(16):
                folder = root / "results" / f"{block}_{mode}_{goal}"
                files = {f: digest(folder / f) for f in ("trajectory.json", "compact.json")}
                expected = [signature, digest(starts / "receipt.json"), hashes, block, approach, mode, goal]
                if read(folder / "receipt.json") != dict(binding=expected, files=files):
                    raise ValueError(f"Packet checksum or binding mismatch at {folder}")
                row, path = read(folder / "compact.json"), read(folder / "trajectory.json")
                winners, prefix_data = verify_trial(row, path, block=block, mode=mode, goal=goal,
                                                    approach=approach, key=key, anchor=anchor)
                origin_signatures.add((row["seed"], tuple(row["pose"]), tuple(row["rotation"]), row["origin"]))
                if mode == "blind":
                    blind.append(prefix_data)
                field = pack_path(path, atlas)
                row.update(mapped_entry=min(field["visits"][goal].values(), default=None),
                           same_origin_witness=goal in own, pooled_witness=goal in anchor.routes,
                           unknown=field["outside"] + field["unmapped"], distinct=len(set(winners) - {16}),
                           edges=sorted({(a, b) for a, b in zip(winners, winners[1:]) if a != b}))
                records.append(row)
        if len(origin_signatures) != 1:
            raise ValueError(f"Queries started at different physical origins on block {block}")
        common, poses = max(blind, key=lambda x: len(x[0]))
        if any(a != common[:len(a)] or p != poses[:len(p)] for a, p in blind):
            raise ValueError("The nominal command changed the blind trajectory")
        observed = {g for r in records if r["block"] == block
                    for g, t in enumerate(r["times"]) if t is not None} | own
        coverage[block].update(observed_reachable=sorted(observed),
                               unassessed=sorted(set(range(16)) - observed))
    return dict(records=records, scores=summarize(records), coverage=coverage, tapes=hashes,
                origins_share_query_key=origin_keys[0] == origin_keys[1],
                release=signature, atlas_sha256=digest(atlas_path), accounting=accounting(root))


if __name__ == "__main__":
    print(json.dumps(run(Path(__file__).resolve().parent), separators=(",", ":"), allow_nan=False))
