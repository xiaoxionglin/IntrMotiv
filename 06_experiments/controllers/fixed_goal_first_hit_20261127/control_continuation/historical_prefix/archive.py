"""Load byte-bound C05 trajectories and recheck their complete common-start panel."""

import base64
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from hpc_runs.first_hit_control.reused_control import signature_hash

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "18b5053e74df73f790a0eebf7f9c7f2e17ae47f1c367bbbe40141b6e0fa93366"
DEPTHS = (1, 2, 4, 8, 16, 64, 256)


def load_archive(path):
    """Return native starts by (source,repeat), normalized own rows, and source receipts."""
    contents = Path(path).read_bytes()
    if hashlib.sha256(contents).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Historical extract differs from the authenticated transfer")
    manifest = json.loads((HERE / "inputs.json").read_text())
    starts, paths, receipts = {}, [], []
    sealed = {tuple(v["sources"]): v["sha256"] for v in manifest["starts"]}
    observed_shards = {}
    initial_dg = {}
    identities = set()
    with gzip.open(io.BytesIO(contents), "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["type"] == "starts":
                raw = base64.b64decode(row["body"], validate=True)
                keys = tuple(row["sources"])
                if row["sha256"] != sealed.pop(keys) or hashlib.sha256(raw).hexdigest() != row["sha256"]:
                    raise ValueError("Retained native start bytes changed")
                panel = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
                if set(panel) != set(keys):
                    raise ValueError("Inconsistent retained source identities")
                for source, histories in panel.items():
                    for repeat, start in enumerate(histories):
                        if (start["source"], start["repeat"]) != (source, repeat):
                            raise ValueError("Retained source and history disagree")
                        starts[source, repeat] = start
                continue
            if row["type"] == "verified":
                if row["path"] in observed_shards:
                    raise ValueError("Duplicate input shard")
                observed_shards[row["path"]] = row["sha256"]
                receipts.append(row)
                continue
            if row["type"] != "path":
                raise ValueError("Unknown extract member")
            key = row["source"], row["repeat"]
            identity = (*key, row["policy"], row["command"])
            if identity in identities:
                raise ValueError("Duplicate archived trajectory")
            identities.add(identity)
            start = starts[key]
            signature = start["signature"]
            pose = np.concatenate([signature[k].numpy().ravel() for k in ("__position", "__rotation")])
            dg = np.frombuffer(base64.b64decode(row["dg"], validate=True), dtype="<f4").reshape(-1, 16)
            actions = row["actions"]
            if (start["seed"] != row["seed"] or start["prefix"] != row["prefix"]
                    or not np.array_equal(row["poses"][0], pose)
                    or not np.array_equal(dg[0], initial_dg.setdefault(key, dg[0]))
                    or not np.isfinite(dg).all() or dg[0].max() <= 0 or dg[0].argmax() != key[0]
                    or len(actions) != row["elapsed"] or len(dg) != 1 + len(actions) - int(row["physical_done"])
                    or len(row["poses"]) != min(2, len(dg)) or row["horizon"] != 256
                    or any(a not in range(5) for a in actions)):
                raise ValueError(f"Archive lost start, observation, or action alignment for {identity}")
            row["dg"] = dg
            paths.append(row)
    expected = {(s, r, p, c) for s in range(16) for r in range(3)
                for p in ("ppo", "finite", "stationary") for c in range(16)}
    if (sealed or observed_shards != {x["path"]: x["sha256"] for x in manifest["traces"]}
            or sum(r["rows"] for r in receipts) != len(paths)
            or identities != expected or len(starts) != 48):
        raise ValueError("Incomplete historical start or command panel")
    return starts, paths, receipts


def coverage(starts, paths):
    """Describe the factual support without evaluating any candidate table."""
    groups = defaultdict(list)
    for row in paths:
        groups[row["source"], row["repeat"]].append(tuple(row["actions"]))
    records = []
    for key, group in sorted(groups.items()):
        first = sorted({a[0] for a in group if a})
        counts = {h: len({a[:h] for a in group if len(a) >= h}) for h in DEPTHS}
        records.append(dict(source=key[0], repeat=key[1], first_actions=first,
                            signature_sha256=signature_hash(starts[key]["signature"]),
                            distinct_prefixes=counts))
    return dict(starts=records, first_action_count_histogram=dict(sorted(Counter(
        len(r["first_actions"]) for r in records).items())),
        distinct_prefixes_summed_across_starts={h: sum(r["distinct_prefixes"][h] for r in records)
                                                for h in DEPTHS})
