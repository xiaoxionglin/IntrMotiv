"""Read-only compact per-request projection from the sealed native policy packets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


POLICIES = ("one_step", "planned", "distilled", "blind")
TABLE = "action_model_native_20261130_r1"
STUDENT_PILOT = "action_model_distilled_native_20261130_r1"
STUDENT_FULL = "action_model_distilled_full_20261130_r1"
STARTS_HASH = "f79194bf0da307bbe5ae6195f6c58e5411382fe0a628a8cbe684f252e82b44e1"
TABLE_HASH = "9e25f7c150185670c192aea629daee8b0226944dd69d236af926e86604581db0"
STUDENT_HASH = "8554fd46fdf3354d57b6d00ff10482d874ad19e6e52f6dd8297a9a943e39f32c"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def own_record(base, key):
    source, repeat, policy, goal = key
    release = TABLE if policy != "distilled" else (
        STUDENT_PILOT if (source,repeat) in ((0,0),(8,0)) else STUDENT_FULL)
    path = base/release/"packets/fresh"/f"s{source}_r{repeat}"/policy/str(goal)
    receipt_bytes = (path/"receipt.json").read_bytes()
    receipt = json.loads(receipt_bytes)
    raw = (path/"trials.jsonl").read_bytes()
    policy_sha = STUDENT_HASH if policy == "distilled" else TABLE_HASH
    if (receipt["binding"] != [STARTS_HASH,policy_sha,"fresh",*key]
            or receipt["files"] != {"trials.jsonl":sha(raw)}):
        raise ValueError(f"Unauthenticated trajectory at {path}")
    rows = [json.loads(line) for line in raw.splitlines()]
    if (len(rows)!=16 or sorted(row["target"] for row in rows)!=list(range(16))
            or any((row["cohort"],row["source"],row["repeat"],row["policy"],row["command"]) != ("fresh",*key)
                   or row["commanded"] != (row["target"]==goal) for row in rows)):
        raise ValueError(f"Lost a complete DMLab command at {path}")
    row, = [x for x in rows if x["commanded"]]
    if not row["issued"] or not row["exact_start_verified"] or row["horizon"]!=256:
        raise ValueError("A sealed native start was unissued or changed")
    if (row["initially_at_command"] != (source==goal) or bool(row["hit"]) != (row["hit_time"] is not None)
            or row["censored"] != (row["physical_done"] and not row["hit"])
            or (row["hit"] and row["hit_time"]!=row["elapsed"])
            or (not row["hit"] and not row["censored"] and row["elapsed"]!=256)):
        raise ValueError("Native stop timing or own request outcome is inconsistent")
    ordered = sorted(rows,key=lambda r:r["target"])
    first_winner_times = [r["hit_time"] for r in ordered]
    known = [t for t in first_winner_times if t is not None]
    if (first_winner_times[source] != 0 or len(set(known)) != len(known)
            or any(t<0 or t>row["elapsed"] for t in known)
            or any(bool(q["hit"]) != (q["hit_time"] is not None) or q["elapsed"]!=row["elapsed"]
                   for q in rows)):
        raise ValueError("Inconsistent native first-occurrence times on a command path")
    return dict(source=source,repeat=repeat,policy=policy,goal=goal,seed=row["prefix_seed"],
                decision_start=len(row["prefix_actions"]),elapsed=row["elapsed"],
                hit_time=row["hit_time"],censored=row["censored"],first_winner_times=first_winner_times,
                receipt_sha256=sha(receipt_bytes))


def extract(base, pilot_only):
    if sha((base/TABLE/"starts/receipt.json").read_bytes()) != STARTS_HASH:
        raise ValueError("Different sealed start panel")
    histories = [(0,0),(8,0)] if pilot_only else [(s,r) for s in range(16) for r in range(3)]
    rows = [own_record(base,(s,r,p,g)) for s,r in histories for p in POLICIES for g in range(16)]
    return dict(schema="intrmotiv/bound-fresh-requests/v1",cohort="pilot" if pilot_only else "all",
                starts_receipt=STARTS_HASH,table_sha256=TABLE_HASH,student_sha256=STUDENT_HASH,rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_workspace",type=Path)
    parser.add_argument("--pilot-only",action="store_true")
    args = parser.parse_args()
    json.dump(extract(args.analysis_workspace,args.pilot_only),sys.stdout,separators=(",",":"),allow_nan=False)
    sys.stdout.write("\n")
