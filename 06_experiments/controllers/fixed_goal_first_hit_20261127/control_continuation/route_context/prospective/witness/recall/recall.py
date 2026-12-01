"""Execute all post-discovery DG requests from one fixed interior on their own native paths."""

import argparse
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
WITNESS = "prospective_witness_20261201_r1"
WITNESS_RELEASE = "ffa105fdadf6feba207bb4837fa593b49adf1a30766d1fc6c8d543c417cbe8df"
GOALS = range(16)
HORIZON = 256
ATLAS_SHA = "a7848b1e8ed0cd526bd87c90d41f348af4008c7f1a8074a51801756df2dc3eb7"


def select_tapes(tapes):
    """Use the earliest witnessed arrival; keep the earliest broadest tape for blind and fallback."""
    if len(tapes) != 8 or [t["tape"] for t in tapes] != list(range(8)):
        raise ValueError("Eight certified tapes in acquisition order are required")
    broadest = max(range(8), key=lambda i: sum(t is not None for t in tapes[i]["first_winner"]))
    aware = []
    for g in GOALS:
        hits = [(t["first_winner"][g], t["tape"]) for t in tapes if t["first_winner"][g] is not None]
        aware.append(min(hits)[1] if hits else broadest)
    return {"aware": aware, "blind": [broadest] * 16}


class TapeActor(torch.nn.Module):
    def __init__(self, mode, selection, bank, layout):
        super().__init__()
        self.selection = selection[mode]
        self.bank = bank
        self.layout = layout

    def forward(self, core, commands, remaining):
        stream = self.bank[self.selection[int(commands.item())]]["actions"]
        step = HORIZON - int(remaining.item())
        if not 0 <= step < len(stream):
            raise ValueError("Restored execution overran the selected discovery stream")
        logits = core.new_zeros((1, 5))
        logits[0, int(stream[step])] = 1
        return logits


def check_path(path, tape, command, start):
    """Compute first arrivals from the executed observation sequence and verify exact tape replay."""
    ix = np.flatnonzero(tape["winner"] == command)
    expected_hit = int(ix[0]) if len(ix) else None
    n = expected_hit if expected_hit is not None else len(tape["actions"])
    ended = expected_hit is None and bool(tape["physical_done"])
    observed = n + 1 - int(ended)
    trace = path["trajectory"]
    winners = [s["winner"][0] if s["winner"] else 16 for s in trace]
    times = [winners.index(g) if g in winners else None for g in GOALS]
    if (not path["issued"] or not path["exact_start_verified"] or
            (path["source"], path["prefix_seed"], path["prefix_actions"]) !=
            (start["source"], start["seed"], start["prefix"]) or
            (path["command"], path["target"], path["horizon"]) != (command, command, HORIZON) or
            path["elapsed"] != n or len(trace) != observed or
            path["physical_done"] != ended or path["censored"] != ended or
            path["hit_time"] != times[command] or times[command] != expected_hit or
            not np.array_equal(path["executed_actions"], tape["actions"][:n]) or
            not np.array_equal(winners, tape["winner"][:observed])):
        raise ValueError("Executed stop, action or winner prefix does not reproduce the selected tape")
    for trial_key, tape_key in (("dg", "scores"), ("position", "position"), ("rotation", "rotation")):
        if not np.array_equal([s[trial_key] for s in trace], tape[tape_key][:observed]):
            raise ValueError(f"Executed {trial_key} differs from the selected tape")
    return times, winners


def load_bank(root):
    from verify import run as verify_acquisition
    from starts import digest

    if digest(root / "release.sha256") != WITNESS_RELEASE:
        raise ValueError("Unregistered acquisition release")
    summary = verify_acquisition(root)
    # JSON encodes integer by-goal keys as strings.
    if json.loads(json.dumps(summary)) != json.loads((root / "witness.complete.json").read_bytes()):
        raise ValueError("Acquisition publication differs from its authenticated tapes")
    bank = []
    for info in summary["tapes"]:
        data = (root / "tapes" / str(info["tape"]) / "tape.npz").read_bytes()
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise ValueError("The selected acquisition tape changed")
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            tape = {k: archive[k] for k in ("scores", "position", "rotation", "actions", "physical_done")}
        dg = tape["scores"]
        tape["winner"] = np.where(dg.max(axis=1) > 0, dg.argmax(axis=1), 16)
        bank.append(tape)
    return summary, bank


def audit(root, start, summary, bank, selection, engine, seal):
    from hpc_runs.first_hit_control.physical_crossings import Atlas, pack_path
    from hpc_runs.first_hit_control.trace_analysis import load_field
    from paired_scores import aggregate, metrics
    from starts import digest

    field_info = root.parent / "full_analysis_recovery_release_20261130/field_reuse_audit.json"
    atlas_file = Path(json.loads(field_info.read_bytes())["artifacts"]["common_panel_fields"]["path"])
    if digest(atlas_file) != ATLAS_SHA:
        raise ValueError("Wrong physical atlas")
    atlas = Atlas(load_field(field_info, atlas_file, 16))
    records, scores, receipts = [], {}, {}
    for mode, choices in selection.items():
        rows = []
        for g, tape in enumerate(choices):
            dest = root / "results" / f"{mode}_{g}"
            binding = [*seal, mode, g, tape]
            engine.authenticated_packet(dest, binding)
            if set(json.loads((dest / "receipt.json").read_bytes())["files"]) != {"trajectory.json"}:
                raise ValueError("Unexpected trial receipt files")
            receipts[f"{mode}_{g}"] = digest(dest / "receipt.json")
            path = json.loads((dest / "trajectory.json").read_bytes())
            times, winners = check_path(path, bank[tape], g, start)
            field = pack_path(path, atlas)
            rows.append(dict(seed=start["seed"], source=start["source"], policy=mode, command=g, tape=tape,
                             issued=True, elapsed=path["elapsed"], censored=path["censored"], times=times,
                             supported=any(t["first_winner"][g] is not None for t in summary["tapes"]),
                             mapped_entry=min(field["visits"][g].values(), default=None),
                             unknown=field["unmapped"] + field["outside"], distinct=len(set(winners) - {16}),
                             edges=sorted({(a, b) for a, b in zip(winners, winners[1:]) if a != b})))
        # Every blind path equals the same signed tape through stopping, tested above.
        items = metrics(rows, horizon=HORIZON)
        scores[mode] = {"all": aggregate(items), "by_goal": {r["goal"]: r for r in items}}
        records.extend(rows)
    return dict(seed=start["seed"], source=start["source"], prefix=start["prefix"], release=seal[0],
                inputs=seal[1:], atlas_sha256=ATLAS_SHA, issued=len(records), scores=scores, records=records,
                total_executed_actions=sum(r["elapsed"] for r in records),
                total_restoration_actions=len(records) * len(start["prefix"]), receipts=receipts)


def run(root, phase):
    import acquire
    import starts

    witness = root.parent / WITNESS
    summary, bank = load_bank(witness)
    start, _ = acquire.origin(witness)
    selection = select_tapes(summary["tapes"])
    table = starts.table_for(root, acquire.BLOCK)
    engine, plan, _, _ = table.environment()
    seal = [starts.digest(root / "release.sha256"), WITNESS_RELEASE, starts.digest(witness / "witness.complete.json"),
            acquire.START_SHA, [t["sha256"] for t in summary["tapes"]]]

    def recall(api, adapter, evaluator):
        for mode, choices in selection.items():
            actor = TapeActor(mode, selection, bank, adapter.layout).eval()
            for g, tape in enumerate(choices):
                dest = root / "results" / f"{mode}_{g}"
                binding = [*seal, mode, g, tape]
                if not dest.exists():
                    before = api["decisions"]()
                    rows = evaluator.execute_trial(api, actor, policy="first_hit", start=start,
                                                   command=g, targets=list(GOALS), horizon=HORIZON)
                    rows.sort(key=lambda t: t["target"])
                    if [t["target"] for t in rows] != list(GOALS):
                        raise ValueError("Missing cross-target results")
                    own = rows[g]
                    times, _ = check_path(own, bank[tape], g, start)
                    if times != [r["hit_time"] for r in rows] or api["decisions"]() - before != len(start["prefix"]) + own["elapsed"]:
                        raise ValueError("Decision cost or executed first-hit times differ")
                    engine.gate_state(api, adapter, evaluator, plan)
                    with engine.packet(dest) as tmp:
                        engine.write(tmp / "trajectory.json", own)
                        engine.write(tmp / "receipt.json", dict(binding=binding, files={
                            "trajectory.json": starts.digest(tmp / "trajectory.json")}))
                engine.authenticated_packet(dest, binding)
    with engine.lock(table.WORK, "recall"):
        if phase == "execute":
            engine.native(table.WORK, plan, recall)
            return
        # Load the same atlas implementation and silent-start support as the earlier physical audit.
        import hpc_runs.first_hit_control as package
        package.__path__[:0] = [str(root), str(root.parent / "physical_crossings_1130_r1")]
        out = audit(root, start, summary, bank, selection, engine, seal)
        data = gzip.compress(json.dumps(out, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
        tmp = root / "recall.complete.tmp"
        tmp.write_bytes(data)
        tmp.replace(root / "recall.complete.json.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("execute", "audit"))
    run(HERE, parser.parse_args().phase)
