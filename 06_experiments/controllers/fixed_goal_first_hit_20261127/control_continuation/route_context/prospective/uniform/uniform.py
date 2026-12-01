"""Collect a single independent uniform-action path at each of the 32 signed origins."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from acquire import HORIZON, PRIMARY, PRIMARY_SHA, rollout
import starts


HERE = Path(__file__).resolve().parent
WITNESS_RELEASE = "ffa105fdadf6feba207bb4837fa593b49adf1a30766d1fc6c8d543c417cbe8df"


def stream(seed, depth):
    if seed not in starts.SEEDS or depth not in (0, 16):
        raise ValueError("Unregistered random reference origin")
    return np.random.default_rng([20261203, seed, depth]).integers(5, size=HORIZON)


def reference(root):
    primary = root.parent / PRIMARY
    archive = primary / "native.complete.json.gz"
    witness = root.parent / "prospective_witness_20261201_r1"
    if (starts.digest(archive) != PRIMARY_SHA or
            starts.digest(witness / "release.sha256") != WITNESS_RELEASE):
        raise ValueError("Changed native reference release")
    signed = {line.split()[1]: line.split()[0] for line in (witness / "release.sha256").read_text().splitlines()}
    if any(starts.digest(root / name) != signed[name] for name in ("acquire.py", "verify.py", "starts.py")):
        raise ValueError("Collection or DG scoring differs from the signed witness study")
    packet = json.loads(gzip.decompress(archive.read_bytes()))
    if starts.digest(primary / "starts.sha256") != packet["acquisition_release"]:
        raise ValueError("Prospective acquisition release differs from the original audit")
    return primary, packet


def origin(root, block, previous):
    primary, packet = previous
    start, meta = starts.read_start(primary, block)
    if (meta["signature_sha256"] != packet["coverage"][str(block)]["signature_sha256"] or
            starts.digest(primary/f"block_{block:02}/starts/receipt.json") != packet["receipts"][str(block)]["start"]):
        raise ValueError("Changed physical and recurrent start")
    binding = [starts.digest(root / "release.sha256"), PRIMARY_SHA, packet["receipts"][str(block)]["start"], block]
    return start, meta, binding


def collect(root, seed):
    random_actions = [stream(seed,d) for d in (0, 16)]
    previous = reference(root)
    first = seed - starts.SEEDS.start
    blocks = (first, first + len(starts.SEEDS))
    table = starts.table_for(root, first)
    engine, plan, _, _ = table.environment()

    def run(api, adapter, evaluator):
        for block, actions in zip(blocks, random_actions):
            start, _, seal = origin(root, block, previous)
            dest = root / "tapes" / str(block)
            if not dest.exists():
                data = None if start is None else rollout(api, evaluator, start, actions)
                engine.gate_state(api, adapter, evaluator, plan)
                with engine.packet(dest) as tmp:
                    files = {}
                    if data is not None:
                        np.savez_compressed(tmp / "tape.npz", **data)
                        files["tape.npz"] = starts.digest(tmp / "tape.npz")
                    engine.write(tmp / "receipt.json", dict(binding=seal, files=files))
            engine.authenticated_packet(dest, seal)
    with engine.lock(table.WORK, "uniform_pair"):
        engine.native(table.WORK, plan, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=starts.SEEDS)
    collect(HERE, parser.parse_args().seed)
