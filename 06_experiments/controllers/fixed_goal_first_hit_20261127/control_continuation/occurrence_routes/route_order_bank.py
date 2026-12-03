"""Audit first-region order at observed reward-free origins using the frozen worker."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from bank import OccurrenceBank
from route_order import first_region, selected_suffix, target_first_table, zone
from score import tapes
from target import with_occurrence


def run(root):
    release = root.parent / "membership_prospective_all_20261201_r1"
    subprocess.run(["sha256sum", "--quiet", "-c", "release.sha256"], cwd=release, check=True)
    sys.path.insert(0, str(release))
    from membership import MembershipRoutes
    from policy import future_hits

    packets = [tape for _, tape in tapes(root)]
    bank = OccurrenceBank(packets, MembershipRoutes)
    origin_pose = np.concatenate([t["position"][:-1, :2] for t in packets])
    origin_winner = np.concatenate([t["winner"][:-1] for t in packets])
    panel = json.loads((root / "physical_panel.json").read_text())
    rows = []
    for item in panel:
        goal, targets = item["goal"], item["targets"]
        points = [t["position"] for t in targets]
        origin_zone = zone(origin_pose, points)
        regions, times = first_region(origin_zone, zone(bank.next_position, points), bank.terminal)
        sample = np.arange(0, len(origin_pose), 16)
        sample = sample[origin_zone[sample] == -1]
        for choice in (0, 1):
            base = with_occurrence(bank.identity_times, bank.winner, bank.terminal, goal,
                                   bank.label(targets, choice, "physical"), future_hits)
            for mode in ("physical", "target_first"):
                bank.routes.times = base if mode == "physical" else target_first_table(
                    base, goal, choice, regions, times)
                counts = dict(target=0, rival=0, already_inside=0, neither=0, fallback=0)
                for i in sample:
                    bank.routes.begin()
                    bank.routes.choose(bank.routes.features[i], int(bank.routes.state[i]),
                                       int(origin_winner[i]), goal, 128, 0)
                    counts[selected_suffix(bank.routes, choice, regions, times)] += 1
                rows.append(dict(goal=goal, choice=choice, mode=mode, origins=len(sample), outcomes=counts))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.bank), indent=2))
