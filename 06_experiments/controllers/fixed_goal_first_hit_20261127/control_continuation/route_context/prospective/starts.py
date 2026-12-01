"""Publish unscreened reset and random-prefix states before prospective command evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
SIGNED = "178e63c4daa5928cf019b56ab6c9832d6487b8d1c056259ec5aafee2e6b8b576"
SEEDS = range(72500, 72516)
DEPTH = 16


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule(block):
    if block not in range(2 * len(SEEDS)):
        raise ValueError(f"Unregistered logical block {block}")
    seed = SEEDS[block % len(SEEDS)]
    length = DEPTH if block >= len(SEEDS) else 0
    actions = np.random.default_rng([20261201, seed]).integers(5, size=length).tolist()
    return seed, actions


def signature_hash(signature):
    """Canonical digest over every physical input tensor plus the complete prior recurrent state."""
    if not {"__position", "__rotation", "__state"} < set(signature):
        raise ValueError("Incomplete original observation or recurrent-state signature")
    output = hashlib.sha256()
    for name, value in sorted(signature.items()):
        x = torch.as_tensor(value).detach().cpu().contiguous()
        if x.is_floating_point() and not torch.isfinite(x).all():
            raise ValueError(f"Nonfinite {name} in captured start")
        output.update(json.dumps([name, str(x.dtype), list(x.shape)]).encode())
        output.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return output.hexdigest()


def pose(signature):
    return tuple(torch.as_tensor(signature[k]).flatten().tolist() for k in ("__position", "__rotation"))


def winner(api, evaluator, core):
    active = evaluator._goal_ids(evaluator.current_core_dg(api["actor"], core), "winner")
    if len(active) > 1 or any(g not in range(16) for g in active):
        raise ValueError("Unexpected C05 winner labels")
    return active[0] if active else 16


def capture(api, evaluator, seed, actions):
    """Run one goal-independent discovery path and verify every attained endpoint by exact replay."""
    before = api["decisions"]()
    obs, state = api["fresh"](seed)
    endpoints = []
    for t in range(len(actions) + 1):
        signature = None
        if t in (0, len(actions)):
            signature = {name: torch.as_tensor(value).detach().cpu().clone()
                         for name, value in api["signature"](obs, state).items()}
        _, core, state = api["encode"](obs, state)
        if signature is not None:
            endpoints.append((dict(source=winner(api, evaluator, core), repeat=0, seed=seed,
                                   prefix=actions[:t], signature=signature), t))
        if t == len(actions):
            break
        obs, ended = api["advance"](actions[t])
        if ended:
            endpoints.append((None, t + 1))
            break
    if len(endpoints) != 2 or api["decisions"]() - before != endpoints[-1][1]:
        raise ValueError("Native acquisition decision count differs from the executed prefix")
    for start, _ in endpoints:
        if start is None:
            continue
        before = api["decisions"]()
        obs, state = api["replay"](seed, start["prefix"])
        if not evaluator._same_signature(api["signature"](obs, state), start["signature"]):
            raise ValueError("Prospective start failed physical and recurrent replay")
        _, core, _ = api["encode"](obs, state)
        if (winner(api, evaluator, core) != start["source"] or
                api["decisions"]() - before != len(start["prefix"])):
            raise ValueError("Unstable DG winner or incorrect replay cost")
    return endpoints


def metadata(root, block, start, cost):
    seed, planned = schedule(block)
    if start is None:
        if not 0 < cost <= len(planned):
            raise ValueError("Invalid cost for a prefix ending at a physical terminal")
        source = position = rotation = signature = None
    else:
        if ((start["seed"], start["repeat"], start["prefix"]) != (seed, 0, planned) or
                start["source"] not in range(17) or cost != len(planned)):
            raise ValueError("Captured start differs from its fixed ungated schedule")
        source = start["source"]
        signature = signature_hash(start["signature"])
        position, rotation = pose(start["signature"])
    return dict(binding=[SIGNED], release_sha256=digest(root / "starts.sha256"),
                block=block, seed=seed, depth=len(planned), planned_prefix=planned,
                executed_prefix=planned[:cost], prefix_cost=cost,
                verification_cost=0 if start is None else len(planned),
                attained=start is not None, source=source, position=position,
                rotation=rotation, signature_sha256=signature)


def read_start(root, block):
    """Authenticate the physical state, or an explicitly unissued early-terminal endpoint."""
    root = Path(root)
    folder = root / f"block_{block:02}" / "starts"
    payload = folder / "starts.pt"
    receipt = json.loads((folder / "receipt.json").read_bytes())
    files = {"starts.pt": digest(payload)}
    if receipt["files"] != files:
        raise ValueError("Start packet content changed")
    panel = torch.load(payload, map_location="cpu", weights_only=True)["fresh"]
    start = None
    if panel:
        if len(panel) != 1:
            raise ValueError("Expected one unscreened start")
        source, rows = next(iter(panel.items()))
        if len(rows) != 1 or rows[0]["source"] != source:
            raise ValueError("Unverified current DG identity")
        start = rows[0]
    if receipt != dict(metadata(root, block, start, receipt["prefix_cost"]), files=files):
        raise ValueError("Acquisition signature, release, or prefix binding differs")
    return start, receipt


def table_for(root, block):
    """Create the existing native loader/cache under the supplied workspace root."""
    import independent_worker

    if independent_worker.SIGNED != SIGNED:
        raise ValueError("Original frozen native release differs")
    independent_worker.HERE = Path(root)
    return independent_worker.load(block)


def acquire(root, seed):
    if seed not in SEEDS:
        raise ValueError("Unregistered prospective seed")
    first = seed - SEEDS.start
    blocks = (first, first + len(SEEDS))
    _, actions = schedule(blocks[1])  # Draw all 16 actions before loading the environment.
    tables = [table_for(root, b) for b in blocks]
    engine, plan, _, _ = tables[0].environment()
    destinations = [table.WORK / "starts" for table in tables]
    with engine.lock(tables[0].WORK, "acquire_pair"):
        if all(d.exists() for d in destinations):
            for block in blocks:
                read_start(root, block)
            return

        def callback(api, adapter, evaluator):
            endpoints = capture(api, evaluator, seed, actions)
            engine.gate_state(api, adapter, evaluator, plan)
            for block, dest, (start, cost) in zip(blocks, destinations, endpoints):
                record = metadata(root, block, start, cost)
                if dest.exists():
                    _, prior = read_start(root, block)
                    if any(prior[k] != v for k, v in record.items()):
                        raise ValueError("Acquisition replay disagrees with already published sibling")
                    continue
                with engine.packet(dest) as tmp:
                    panel = {} if start is None else {start["source"]: [start]}
                    torch.save({"fresh": panel}, tmp / "starts.pt")
                    engine.write(tmp / "receipt.json", dict(record, files={"starts.pt": digest(tmp / "starts.pt")}))
                read_start(root, block)
        engine.native(tables[0].WORK, plan, callback)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    acquire(HERE, parser.parse_args().seed)
