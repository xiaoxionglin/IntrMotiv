"""Recover physical endpoint labels for the signed reward-free exploration tapes."""
import argparse
from contextlib import contextmanager, nullcontext
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SOURCE = BASE / "landmark_evidence_20261201_r1"
ORIGINS = BASE / "independent_planner_64_20261130_r1"


@contextmanager
def projection_inputs(actor):
    """Observe the unchanged DG projection input without adding a forward pass."""
    buffer = []

    def store(_module, args):
        x, = args
        if x.ndim != 2 or x.shape[0] != 1 or not torch.isfinite(x).all():
            raise ValueError("Invalid DG projection feature")
        buffer[:] = [x[0].detach().cpu().to(torch.float16).numpy().copy()]

    handle = actor.encoder.DG_projection.register_forward_pre_hook(store)
    try:
        yield buffer
    finally:
        handle.remove()


def run(block, capture_projection=False):
    assert block in range(32, 48)
    sys.path.insert(0, str(SOURCE))
    from memory import fingerprint

    spec = importlib.util.spec_from_file_location("independent_worker", ORIGINS / "worker.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    parent = ORIGINS / f"block_{block:02}/starts"
    old.HERE = HERE / "shards" / str(block)
    old.HERE.mkdir(parents=True, exist_ok=True)
    table = old.load(block)
    engine, plan, _, _ = table.environment()
    engine.authenticated_packet(parent, [old.SIGNED])
    start_sha = table.digest(parent / "receipt.json")
    source_sha = table.digest(SOURCE / "release.sha256")
    assert source_sha == "4084810346e52c6ec3ba8a7ec844383412e11aa2809ad53d0f5659a8ad052c82"
    start = torch.load(parent / "starts.pt", map_location="cpu", weights_only=True)["fresh"][block % 16][0]

    def callback(api, adapter, evaluator):
        for tape in range(4):
            path = SOURCE / "tapes" / f"{block}_{tape}"
            engine.authenticated_packet(path, [source_sha, start_sha, block, tape])
            source_tape = path / "tape.npz"
            seal = [table.digest(HERE / "release.sha256"), table.digest(source_tape), block, tape]
            dest = HERE / "tapes" / f"{block}_{tape}"
            if dest.exists():
                engine.authenticated_packet(dest, seal)
                continue
            with np.load(source_tape) as archive:
                data = dict(archive)
            assert len(data["actions"]) == 256 and not data["unknown_terminal"]
            obs, state = api["replay"](start["seed"], start["prefix"])
            assert evaluator._same_signature(start["signature"], api["signature"](obs, state))
            positions, rotations, projected = [], [], []
            observer = projection_inputs(api["actor"]) if capture_projection else nullcontext()
            with observer as buffer:
                for t in range(257):
                    _, core, state = api["encode"](obs, state, 0)
                    if buffer is not None:
                        if len(buffer) != 1:
                            raise ValueError("No current DG projection input")
                        projected.append(buffer.pop())
                    x = core.detach().cpu().numpy()
                    assert np.array_equal(np.frombuffer(fingerprint(x[0, :1149]), dtype=np.uint8), data["key"][t])
                    pose, rotation = api["pose"](obs)
                    positions.append(torch.as_tensor(pose).cpu().numpy().reshape(-1).copy())
                    rotations.append(torch.as_tensor(rotation).cpu().numpy().reshape(-1).copy())
                    if t < 256:
                        obs, done = api["advance"](int(data["actions"][t]))
                        assert not done
            engine.gate_state(api, adapter, evaluator, plan)
            if capture_projection:
                data["projection_input"] = np.stack(projected)
            with engine.packet(dest) as tmp:
                np.savez_compressed(tmp / "tape.npz", position=positions, rotation=rotations, **data)
                (tmp / "receipt.json").write_text(json.dumps(dict(binding=seal, files={
                    "tape.npz": table.digest(tmp / "tape.npz")})))
            engine.authenticated_packet(dest, seal)

    with engine.lock(table.WORK, "occurrence"):
        engine.native(table.WORK, plan, callback)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", type=int)
    parser.add_argument("--capture-projection", action="store_true")
    args = parser.parse_args()
    run(args.block, args.capture_projection)
