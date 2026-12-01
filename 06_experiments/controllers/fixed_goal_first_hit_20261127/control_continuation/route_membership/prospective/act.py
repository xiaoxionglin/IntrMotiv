"""Replay DG4 from every retained prospective sixteen-action interior."""
import argparse
from functools import partial
import gzip
import json
from pathlib import Path

import numpy as np

from membership import MembershipBlindRoutes, MembershipRoutes
import native
import starts


HERE = Path(__file__).resolve().parent
PRIMARY = "route_context_prospective_20261201_r1"
PRIMARY_SHA = "7f49d2cba620b99ee62beb9d15340c169790051f4bbc1005997144024b4694f6"
BLOCKS = range(16, 32)
MODES = ("member", "blind")
GOAL = 4


def start_provider(block):
    baseline = HERE.parent / PRIMARY
    archive = baseline / "native.complete.json.gz"
    if block not in BLOCKS or starts.digest(archive) != PRIMARY_SHA:
        raise ValueError("Unexpected block or prospective baseline packet")
    previous = json.loads(gzip.decompress(archive.read_bytes()))
    receipt = baseline / f"block_{block:02}/starts/receipt.json"
    start, meta = starts.read_start(baseline, block)
    if (starts.digest(receipt) != previous["receipts"][str(block)]["start"] or
            meta["depth"] != 16 or meta["seed"] != 72500 + block - 16 or
            meta["signature_sha256"] != previous["coverage"][str(block)]["signature_sha256"]):
        raise ValueError("Previously certified start binding differs")
    return receipt, start, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("block", type=int, choices=BLOCKS)
    parser.add_argument("goal", type=int, choices=[GOAL])
    args = parser.parse_args()
    if args.mode == "member":
        native.RouteLibrary = MembershipRoutes
    else:
        with np.load(HERE / "corrected.npz") as fit:
            table = fit["planned_action"]
        counts = np.stack([(table == action).sum(axis=1) for action in range(5)], axis=1)
        native.RouteLibrary = partial(MembershipBlindRoutes, modal=counts.argmax(axis=1))
    native.HERE = HERE / args.mode
    native.run(args.block, "route", [args.goal], start_provider=start_provider, policy_label=args.mode)


if __name__ == "__main__":
    main()
