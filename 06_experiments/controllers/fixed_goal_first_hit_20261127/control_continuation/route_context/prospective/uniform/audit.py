"""Verify the executed tapes and project all requested first hits from each common path."""
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from uniform import HORIZON, PRIMARY_SHA, WITNESS_RELEASE, origin, reference, starts, stream
from verify import score_tape


ATLAS_SHA = "a7848b1e8ed0cd526bd87c90d41f348af4008c7f1a8074a51801756df2dc3eb7"


def physical_projection(scores, position, times, atlas):
    """Score each goal's physical path only until its winner or the final observed frame."""
    labels, bins, _ = atlas.classify(position)
    winners = np.where(scores.max(axis=1) > 0, scores.argmax(axis=1), 16).tolist()
    mapped, unknown = [], []
    for g, t in enumerate(times):
        length = len(scores) if t is None else t + 1
        inside = np.flatnonzero(labels[:length, g] > 0)
        mapped.append(int(inside[0]) if inside.size else None)
        unknown.append(int((bins[:length, 0] < 0).sum()))
    edges = sorted({(a,b) for a,b in zip(winners,winners[1:]) if a != b})
    return dict(mapped_entry=mapped, unknown=unknown, edges=edges)


def accounting(root):
    jobs = {}
    for seed in starts.SEEDS:
        rec = json.loads((root / "jobs" / f"uniform_{seed}.json").read_bytes())
        if (rec["command"][-2:] != [str(root/"run.sh"), str(seed)] or
                f"--chdir={root}" not in rec["command"] or not rec["job"].isdigit()):
            raise ValueError(f"Unverified scheduler receipt for {seed}")
        jobs[seed] = rec["job"]
    if len(set(jobs.values())) != len(starts.SEEDS):
        raise ValueError("Duplicated uniform job")
    for i in range(13):
        lines = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", ",".join(jobs.values()),
                                         "-o", "JobIDRaw,State,ExitCode,Elapsed"], text=True).splitlines()
        if ({r.split("|")[0] for r in lines} == set(jobs.values()) and
                all(r.split("|")[1:3] == ["COMPLETED","0:0"] for r in lines)):
            return dict(jobs=jobs, sacct=lines)
        if i < 12:
            time.sleep(5)
    raise ValueError("Uniform job accounting incomplete")


def run(root):
    from hpc_runs.first_hit_control.physical_crossings import Atlas
    from hpc_runs.first_hit_control.trace_analysis import load_field

    previous = reference(root)
    _, parent = previous
    audit = root.parent / "full_analysis_recovery_release_20261130/field_reuse_audit.json"
    fields = Path(json.loads(audit.read_bytes())["artifacts"]["common_panel_fields"]["path"])
    if starts.digest(fields) != ATLAS_SHA or parent["atlas_sha256"] != ATLAS_SHA:
        raise ValueError("Physical atlas differs from the original command panel")
    atlas = Atlas(load_field(audit, fields, 16))
    records = []
    for b in range(32):
        start, meta, seal = origin(root, b, previous)
        folder = root / "tapes" / str(b)
        files = {} if start is None else {"tape.npz":starts.digest(folder / "tape.npz")}
        receipt = folder / "receipt.json"
        if (json.loads(receipt.read_bytes()) != dict(binding=seal, files=files) or
                (folder/"tape.npz").exists() != (start is not None)):
            raise ValueError("Tape and signed start differ")
        seed, depth = meta["seed"], meta["depth"]
        row = dict(block=b, seed=seed, depth=depth, source=meta["source"], attained=meta["attained"],
                   start_receipt_sha256=seal[2], signature_sha256=meta["signature_sha256"],
                   tape_sha256=files.get("tape.npz"), receipt_sha256=starts.digest(receipt))
        if start is None:
            row.update(first_winner=[None]*16, executed=0, physical_terminal=False, observed_successors=0,
                       mapped_entry=[None]*16, unknown=[None]*16, edges=[])
        else:
            with np.load(folder / "tape.npz") as data:
                row.update(score_tape(data, stream(seed, depth), meta))
                row.update(physical_projection(data["scores"], data["position"], row["first_winner"], atlas))
        records.append(row)
    return dict(primary_packet_sha256=PRIMARY_SHA, release_sha256=starts.digest(root / "release.sha256"),
                acquisition_release_sha256=parent["acquisition_release"], witness_release_sha256=WITNESS_RELEASE,
                atlas_sha256=ATLAS_SHA, horizon=HORIZON, records=records, accounting=accounting(root))


if __name__ == "__main__":
    print(json.dumps(run(Path(__file__).resolve().parent), separators=(",", ":"), allow_nan=False))
