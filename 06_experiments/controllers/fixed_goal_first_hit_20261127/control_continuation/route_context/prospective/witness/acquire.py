"""Execute a prespecified goal-free search from the unassessed prospective interior."""
import gzip
import json
from pathlib import Path

import numpy as np
import torch

import starts


HERE = Path(__file__).resolve().parent
PRIMARY = "route_context_prospective_20261201_r1"
PRIMARY_SHA = "7f49d2cba620b99ee62beb9d15340c169790051f4bbc1005997144024b4694f6"
START_SHA = "266fc6b6a9320babf3a9880b415d4c934fa8367f1377712aa032668076394242"
BLOCK = 31
SEED = 72515
TAPES = range(8)
HORIZON = 256


def actions(tape):
    if tape not in TAPES:
        raise ValueError("Unregistered exploration tape")
    return np.random.default_rng([20261202, SEED, tape]).integers(5, size=HORIZON)


def origin(root):
    primary = root.parent / PRIMARY
    archive = primary / "native.complete.json.gz"
    if (starts.digest(archive) != PRIMARY_SHA or
            starts.digest(primary / f"block_{BLOCK:02}/starts/receipt.json") != START_SHA):
        raise ValueError("The controller results or prospective start changed")
    previous = json.loads(gzip.decompress(archive.read_bytes()))
    entry, receipt = starts.read_start(primary, BLOCK)
    retained = previous["coverage"][str(BLOCK)]
    if (entry is None or entry["seed"] != SEED or entry["source"] != 16 or
            len(entry["prefix"]) != 16 or retained["unassessed"] != [4] or
            receipt["signature_sha256"] != retained["signature_sha256"] or
            previous["receipts"][str(BLOCK)]["start"] != START_SHA):
        raise ValueError("The restored endpoint differs from the original support gap")
    return entry, receipt


def rollout(api, evaluator, start, stream):
    before = api["decisions"]()
    obs, state = api["replay"](start["seed"], start["prefix"])
    signature = api["signature"](obs, state)
    if not evaluator._same_signature(signature, start["signature"]):
        raise ValueError("Goal-free tape failed exact restoration")
    signature_sha = starts.signature_hash(signature)
    count = 0
    ended = False
    scores, positions, rotations = [], [], []
    while True:
        _, core, state = api["encode"](obs, state)
        dg = evaluator.current_core_dg(api["actor"], core)[0].detach().cpu().numpy()
        if dg.shape != (16,) or not np.isfinite(dg).all():
            raise ValueError("Invalid frozen DG readout")
        scores.append(dg.copy())
        position, rotation = api["pose"](obs)
        positions.append(torch.as_tensor(position).detach().cpu().numpy().reshape(-1).copy())
        rotations.append(torch.as_tensor(rotation).detach().cpu().numpy().reshape(-1).copy())
        if count == len(stream):
            break
        obs, ended = api["advance"](int(stream[count]))
        count += 1
        if ended:
            break  # The final successor can be an autoreset observation.
    if api["decisions"]() - before != len(start["prefix"]) + count:
        raise ValueError("Incomplete decision accounting")
    return dict(actions=stream[:count], scores=np.stack(scores), position=np.stack(positions),
                rotation=np.stack(rotations), physical_done=bool(ended),
                signature_sha256=np.asarray(signature_sha))


def run(root):
    streams = [actions(t) for t in TAPES]
    start, _ = origin(root)
    table = starts.table_for(root, BLOCK)
    engine, plan, _, _ = table.environment()
    release = starts.digest(root / "release.sha256")

    def collect(api, adapter, evaluator):
        for tape, stream in enumerate(streams):
            dest = root / "tapes" / str(tape)
            binding = [release, PRIMARY_SHA, START_SHA, tape]
            if not dest.exists():
                data = rollout(api, evaluator, start, stream)
                engine.gate_state(api, adapter, evaluator, plan)
                with engine.packet(dest) as tmp:
                    np.savez_compressed(tmp / "tape.npz", **data)
                    engine.write(tmp / "receipt.json", dict(binding=binding, files={
                        "tape.npz": starts.digest(tmp / "tape.npz")}))
            engine.authenticated_packet(dest, binding)
    with engine.lock(table.WORK, "witness"):
        engine.native(table.WORK, plan, collect)


if __name__ == "__main__":
    run(HERE)
