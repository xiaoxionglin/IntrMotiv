"""Fit matched route lookup features to the 64 signed, goal-blind C05 tapes."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


TAPE_RELEASE = "4084810346e52c6ec3ba8a7ec844383412e11aa2809ad53d0f5659a8ad052c82"
TAPE_LIST = "d82ad3a6290c8f082efc75f22f3bbdb9d7f169eedef3246e42c260315c3bf2d6"
VISUAL_SOURCE = {"bypass": None, "raw": "logits", "rectified": "post"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def block_scaling(rows):
    """Fit z-score scales multiplied by sqrt(active width) to transition origins."""
    rows = np.asarray(rows, dtype=np.float64)
    std = rows.std(axis=0)
    active = std > 1e-8
    return active, rows.mean(axis=0)[active], std[active] * np.sqrt(active.sum())


def transform(sensor, visual, bank):
    """Encode a single origin or a batch, using the frozen active-channel scales."""
    sensor = np.asarray(sensor, dtype=np.float64)
    blocks = [(sensor[..., bank["active"]] - bank["center"]) / bank["scale"]]
    if str(bank["mode"]) != "bypass":
        if visual is None:
            raise ValueError("Selected visual bank requires the current DG scores")
        visual = np.asarray(visual, dtype=np.float64)
        blocks.append((visual[..., bank["visual_active"]] - bank["visual_center"]) /
                      bank["visual_scale"])
    features = np.concatenate(blocks, axis=-1).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Invalid live route observation")
    return features


def transition_rows(packets):
    """Pair each action with its observed successor, resetting at every tape end."""
    def concatenate(key, index):
        return np.concatenate([p[key][index] for p in packets])

    ends = []
    for packet in packets:
        actions = packet["actions"]
        n = len(actions)
        if (actions.shape != (n,) or not n or bool(packet["unknown_terminal"]) or
                packet["state"].shape != (n + 1,) or packet["winner"].shape != (n + 1,) or
                any(packet[k].shape != (n + 1, d) for k, d in
                    (("logits", 16), ("post", 16), ("sensor", 13))) or
                any(not np.isfinite(packet[k]).all() for k in ("logits", "post", "sensor")) or
                any(not np.issubdtype(packet[k].dtype, np.integer)
                    for k in ("state", "winner", "actions")) or
                np.any((actions < 0) | (actions >= 5)) or
                np.any((packet["state"] < 0) | (packet["state"] >= 289))):
            raise ValueError("Invalid native tape dimensions, observations or action codes")
        post = packet["post"]
        winner = np.where(post.max(axis=1) > 0, post.argmax(axis=1), 16)
        if (not np.array_equal(winner, packet["winner"]) or
                not np.array_equal(winner, packet["state"] // 17)):
            raise ValueError("Stored winner and post-threshold DG/trace code disagree")
        ends.append(np.arange(n) == n - 1)
    origins = {k: concatenate(k, slice(None, -1)) for k in ("sensor", "logits", "post")}
    rows = dict(state=concatenate("state", slice(None, -1)).astype(np.int16),
                action=concatenate("actions", slice(None)).astype(np.int8),
                next_winner=concatenate("winner", slice(1, None)).astype(np.int8),
                terminal=np.concatenate(ends))
    return origins, rows


def make_banks(packets):
    origins, rows = transition_rows(packets)
    sensor = origins["sensor"]
    active, center, scale = block_scaling(sensor)
    if not active.any():
        raise ValueError("Bypass bank has no varying sensory channel")
    for mode, source in VISUAL_SOURCE.items():
        visual = origins[source] if source else None
        visual_rows = visual if source else np.empty((len(sensor), 0))
        vactive, vcenter, vscale = block_scaling(visual_rows)
        model = dict(mode=np.asarray(mode), start=1136, stop=1149,
                     active=active, center=center, scale=scale,
                     visual_active=vactive, visual_center=vcenter, visual_scale=vscale)
        yield mode, dict(**rows, **model, features=transform(sensor, visual, model))


def pack(calibration, out, release):
    # The canonical loader authenticates tape contents against their exact start
    # receipts and the collection release. At deployment its directory is on PYTHONPATH.
    from fit import load_tapes

    if digest(calibration / "release.sha256") != TAPE_RELEASE:
        raise ValueError("Unexpected calibration release")
    packets, hashes = load_tapes(calibration)
    if (hashlib.sha256("\n".join(hashes).encode()).hexdigest() != TAPE_LIST or
            len(packets) != 64 or any(len(p["actions"]) != 256 for p in packets)):
        raise ValueError("Unexpected training tape collection")
    report = dict(calibration_release_sha256=TAPE_RELEASE, tape_sha256=hashes,
                  blocks=list(range(32, 48)), tapes=len(packets), rows=16384,
                  outputs={})
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        files = {}
        for mode, bank in make_banks(packets):
            name = f"{mode}/library.npz"
            (stage / mode).mkdir()
            np.savez_compressed(stage / name, **bank)
            files[name] = digest(stage / name)
            report["outputs"][mode] = dict(path=name, sha256=files[name],
                                           bypass_channels=int(bank["active"].sum()),
                                           visual_channels=int(bank["visual_active"].sum()))
        (stage / "banks.json").write_text(json.dumps(report, indent=2) + "\n")
        files["banks.json"] = digest(stage / "banks.json")
        receipt = dict(binding=[digest(release), TAPE_RELEASE], files=files)
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        names = [*files, "receipt.json"]
        for name in names:
            if (out / name).exists() and digest(out / name) != digest(stage / name):
                raise ValueError(f"Different fitted artifacts already exist at {out / name}")
        for name in names:
            dest = out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            (stage / name).replace(dest)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--release", type=Path,
                        default=Path(__file__).resolve().with_name("release.sha256"))
    args = parser.parse_args()
    print(json.dumps(pack(args.calibration.resolve(), args.out, args.release)["outputs"]))
