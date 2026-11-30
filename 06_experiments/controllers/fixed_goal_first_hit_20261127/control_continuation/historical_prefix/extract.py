"""Stream only the historical same-start panel arrays from pinned NEMO study files."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys


WORKSPACE = Path(
    "/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/"
    "first_hit_control_20261127"
)


def trusted_path(name):
    path = Path(name).resolve()
    if WORKSPACE not in path.parents:
        raise ValueError("Path outside the original study workspace")
    return path


def emit(stream, payload):
    stream.write(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode() + b"\n")


def own_trace(row, policy):
    trace, actions = row["trajectory"], row["executed_actions"]
    if not row["issued"] or not row["exact_start_verified"] or row["horizon"] != 256:
        raise ValueError("Uncertified native trajectory")
    if len(trace) != len(actions) + 1 - int(row["physical_done"]):
        raise ValueError("Wrong detector/action length")
    native_actions = actions + ([] if row["physical_done"] else [None])
    if [step["action"] for step in trace] != native_actions:
        raise ValueError("Native observation/action misalignment")
    if [step["elapsed"] for step in trace] != list(range(len(trace))):
        raise ValueError("Missing detector observation")
    binary = b"".join(struct.pack("<16f", *step["dg"]) for step in trace)
    return dict(type="path", policy=policy, source=row["source"], repeat=row["repeat"],
                command=row["command"], seed=row["prefix_seed"], prefix=row["prefix_actions"],
                actions=actions, hit_time=row["hit_time"], physical_done=row["physical_done"],
                elapsed=row["elapsed"], horizon=row["horizon"],
                poses=[s["position"] + s["rotation"] for s in trace[:2]], dg=base64.b64encode(binary).decode())


def extract(schema, stream):
    with gzip.GzipFile(filename="<stdout>", fileobj=stream, mode="wb", compresslevel=1, mtime=0) as out:
        for spec in schema["starts"]:
            path = trusted_path(spec["path"])
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != spec["sha256"]:
                raise ValueError(f"Changed start file {path}")
            emit(out, dict(type="starts", sources=spec["sources"], sha256=digest,
                           body=base64.b64encode(raw).decode()))
        for spec in schema["traces"]:
            path = trusted_path(spec["path"])
            digest, count = hashlib.sha256(), 0
            with path.open("rb") as source:
                for line in source:
                    digest.update(line)
                    row = json.loads(line)
                    policy = spec["policies"].get(row["policy"])
                    if policy is not None and row["commanded"] is True:
                        emit(out, own_trace(row, policy))
                        count += 1
            if digest.hexdigest() != spec["sha256"]:
                raise ValueError(f"Changed trajectory shard {path}")
            emit(out, dict(type="verified", path=spec["path"], sha256=digest.hexdigest(), rows=count))


if __name__ == "__main__":
    extract(json.load(sys.stdin), sys.stdout.buffer)
